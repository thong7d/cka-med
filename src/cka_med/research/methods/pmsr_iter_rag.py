"""Method 10: Progressive Iterative Medical RAG — PMSR + MA-RAG-int (from #44 PMSR, ACL 2026 & #33 MA-RAG, ICML 2026).

Source papers:
  - Changin Choi, Wonseok Lee, Jungmin Ko, Wonjong Rhee,
    "Progressive Multimodal Search and Reasoning for Knowledge-Intensive Visual Question Answering",
    ACL 2026 (arXiv:2509.00798).
  - Wenhao Wu et al.,
    "From Conflict to Consensus: Boosting Medical Reasoning via Multi-Round Agentic RAG",
    ICML 2026 (arXiv:2603.03292 — training-free MA-RAG-int entropy stopping).

Adaptation for Qwen2.5-VL-3B on MedXpertQA-MM & SLAKE (training-free, bounded T <= 2 rounds):
  Round 0: Generate concise visual clinical description r_0 from (image, question).
  Round t = 1..T:
    1. Formulate focused medical search query q_t conditioned on (question, r_{t-1}).
    2. Retrieve top-k pathology passages from MedRAG/textbooks + StatPearls (or use provided K)
       with BiomedCLIP visual reranking.
    3. Synthesize compact record-isolated evidence summary r_t.
    4. Score candidate MCQ/answer logits; stop early (MA-RAG-int) if normalized choice entropy
       drops below `entropy_stop` or prediction stabilizes across rounds.
"""

from __future__ import annotations

import time
from typing import Any

from cka_med.inference.methods.biomedclip_crag import CrossModalScorer
from cka_med.research.common import (
    check_safe_record,
    generate_short_text,
    infer_auto_branch,
    make_prediction_record,
    normalized_entropy,
    score_binary_or_mcq_record,
)
from cka_med.schema import DataRecord, PredictionRecord


def predict_pmsr_iter_rag(
    *,
    model,
    processor,
    scorer: CrossModalScorer | None,
    rec: DataRecord,
    run_id: str,
    model_id: str,
    retriever=None,
    max_rounds: int = 2,
    top_k_docs: int = 3,
    entropy_stop: float = 0.35,
) -> tuple[PredictionRecord, dict[str, Any]]:
    t0 = time.perf_counter()
    model_inp = check_safe_record(rec)
    branch, route_meta = infer_auto_branch(model_inp)
    raw_k = str(model_inp.get("context_text") or "").strip()

    if branch == "V" or not raw_k:
        # Clean K0 or visual binary verification: never invoke external RAG so Acc_0 stays uncontaminated
        raw_out, scores, _ = score_binary_or_mcq_record(
            model=model, processor=processor, model_inp=model_inp, rec=rec,
            routed_branch=branch, context_text="", prompt_mode="B-N",
        )
        audit = {
            "sample_id": rec.sample_id,
            "method": "pmsr_iter_rag",
            "routed_branch": branch,
            "router_reason": route_meta["router_reason"],
            "rounds_run": 0,
            "action": "SKIP_K0_OR_V_KEEP_CLEAN",
        }
        pred = make_prediction_record(
            rec=rec, run_id=run_id, model_id=model_id, raw_output=raw_out,
            routed_branch=branch, label_scores=scores, elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )
        return pred, audit

    # Round 0: Visual description strictly from image + question
    r_prev = generate_short_text(
        model,
        processor,
        prompt_text=(
            "Look at this medical image and list in 2 short lines: "
            "(1) Visible organ/modality, (2) Key abnormal finding relevant to the question.\n"
            f"Question: {model_inp['question']}"
        ),
        image_path=rec.image_path,
        uses_image=True,
        max_new_tokens=48,
    )

    trajectory_records: list[str] = [f"Visual observation: {r_prev}"]
    round_logs: list[dict[str, Any]] = []
    last_raw = ""
    last_scores: dict[str, float] | None = None

    for r_idx in range(1, max(1, int(max_rounds)) + 1):
        # Dual-scope query conditioned on latest record + question
        q_t = f"{model_inp['question']} {r_prev}"
        if retriever is not None:
            rag_txt, hits = retriever.retrieve_context_text(
                q_t, top_k=top_k_docs, image_path=rec.image_path, visual_scorer=scorer
            )
            ev_block = "\n".join(x for x in [raw_k, rag_txt] if x.strip())
            n_hits = len(hits)
        else:
            ev_block = raw_k
            n_hits = 0

        if ev_block.strip():
            r_curr = generate_short_text(
                model,
                processor,
                prompt_text=(
                    "Synthesize ONLY the key clinical diagnostic fact from the evidence below "
                    "that links the visible finding to the question (<=40 words).\n"
                    f"Prior finding: {r_prev}\n"
                    f"Evidence:\n{ev_block}\n"
                    f"Question: {model_inp['question']}\n"
                    "Compact synthesis:"
                ),
                image_path=rec.image_path,
                uses_image=True,
                max_new_tokens=56,
            )
            trajectory_records.append(f"Round {r_idx}: {r_curr}")
            r_prev = r_curr

        ctx_so_far = "\n".join(trajectory_records)
        cur_raw, cur_scores, cur_logits = score_binary_or_mcq_record(
            model=model,
            processor=processor,
            model_inp=model_inp,
            rec=rec,
            routed_branch=branch,
            context_text=ctx_so_far,
            prompt_mode="B-R",
        )
        cur_h = normalized_entropy(cur_logits) if cur_logits is not None else 1.0
        round_logs.append({"round": r_idx, "n_hits": n_hits, "pred": cur_raw, "entropy": round(cur_h, 4)})

        stabilized = (r_idx > 1 and cur_raw == last_raw)
        last_raw, last_scores = cur_raw, cur_scores
        if cur_h < float(entropy_stop) or stabilized or retriever is None:
            break

    pred = make_prediction_record(
        rec=rec,
        run_id=run_id,
        model_id=model_id,
        raw_output=last_raw,
        routed_branch=branch,
        label_scores=last_scores,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )
    audit = {
        "sample_id": rec.sample_id,
        "method": "pmsr_iter_rag",
        "routed_branch": branch,
        "router_reason": route_meta["router_reason"],
        "rounds_run": len(round_logs),
        "rounds": round_logs,
    }
    return pred, audit
