"""Method 3: Wiki-PRF Processing-Retrieval-Filtering Compression (from #43 Wiki-PRF, NeurIPS 2025).

Source paper:
  Yuyang Hong, Jiaqi Gu, Qi Yang, Lubin Fan, Yue Wu, Ying Wang, Kun Ding, Shiming Xiang,
  Jieping Ye, "Knowledge-based Visual Question Answer with Multimodal Processing, Retrieval
  and Filtering", NeurIPS 2025 (arXiv:2510.14605).

Adaptation for CKA-MedVQA (zero-shot 3B branch proven in Table 1 of Wiki-PRF):
  1. Processing: Inspect medical image + question to extract concise visual/clinical query terms
     (strictly without flipping medical images, preserving left/right anatomical polarity).
  2. Retrieval: Fetch top clinical passages from MedRAG/textbooks + StatPearls (if retriever given)
     or inspect provided context_text K.
  3. Filtering/Compression: Prompt Qwen2.5-VL to distill noisy/long passages into <=3 compact,
     image-verified clinical facts strictly relevant to the question before final MCQ/VQA scoring.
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
    score_binary_or_mcq_record,
)
from cka_med.schema import DataRecord, PredictionRecord


def build_prf_filter_prompt(question: str, raw_passages: str) -> str:
    return (
        "You are a medical evidence filter. Look at the medical image and clinical question below.\n"
        "From the retrieved passages, extract ONLY 2-3 short factual bullet points that are directly "
        "consistent with the image and useful to answer the question. Discard contradictory or irrelevant text. "
        "If none of the passages match the image, output exactly: NONE.\n\n"
        f"Question: {question.strip()}\n\n"
        f"Retrieved Passages:\n{raw_passages.strip()}\n\n"
        "Filtered Clinical Facts:"
    )


def predict_wiki_prf_compress(
    *,
    model,
    processor,
    scorer: CrossModalScorer | None,
    rec: DataRecord,
    run_id: str,
    model_id: str,
    retriever=None,
    top_k_docs: int = 3,
    max_filter_tokens: int = 80,
) -> tuple[PredictionRecord, dict[str, Any]]:
    t0 = time.perf_counter()
    model_inp = check_safe_record(rec)
    branch, route_meta = infer_auto_branch(model_inp)
    raw_k = str(model_inp.get("context_text") or "").strip()

    retrieved_hits: list[dict[str, Any]] = []
    if branch == "J" and raw_k and retriever is not None:
        # Step 1 (Processing): build visual-conditioned query for MedRAG/textbooks + StatPearls
        vis_summary = generate_short_text(
            model,
            processor,
            prompt_text=(
                "Describe the key anatomical structure and abnormal visual finding in this medical image "
                "in one short clinical phrase (<=15 words)."
            ),
            image_path=rec.image_path,
            uses_image=True,
            max_new_tokens=24,
        )
        aug_query = f"{model_inp['question']} {vis_summary}"
        rag_text, retrieved_hits = retriever.retrieve_context_text(
            aug_query,
            top_k=top_k_docs,
            image_path=rec.image_path,
            visual_scorer=scorer,
        )
        combined_k = "\n".join(x for x in [raw_k, rag_text] if x.strip())
    else:
        vis_summary = ""
        combined_k = raw_k

    # Step 3 (Filtering / Compression)
    if combined_k.strip():
        filt_prompt = build_prf_filter_prompt(model_inp["question"], combined_k)
        filtered_facts = generate_short_text(
            model,
            processor,
            prompt_text=filt_prompt,
            image_path=rec.image_path,
            uses_image=True,
            max_new_tokens=max_filter_tokens,
        )
        if filtered_facts.strip().upper().startswith("NONE"):
            filtered_facts = ""
    else:
        filtered_facts = ""

    prompt_mode = "B-N" if not filtered_facts else "B-R"
    raw_out, scores, _ = score_binary_or_mcq_record(
        model=model,
        processor=processor,
        model_inp=model_inp,
        rec=rec,
        routed_branch=branch,
        context_text=filtered_facts,
        prompt_mode=prompt_mode,
    )
    pred = make_prediction_record(
        rec=rec,
        run_id=run_id,
        model_id=model_id,
        raw_output=raw_out,
        routed_branch=branch,
        label_scores=scores,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )
    audit = {
        "sample_id": rec.sample_id,
        "method": "wiki_prf_compress",
        "routed_branch": branch,
        "router_reason": route_meta["router_reason"],
        "vis_summary": vis_summary,
        "n_rag_hits": len(retrieved_hits),
        "filtered_facts": filtered_facts,
    }
    return pred, audit
