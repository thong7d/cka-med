"""Method 2: Adaptive Retrieved Context Selection — RCS (from #24 MMed-RAG, ICLR 2025).

Source paper:
  Peng Xia, Kangyu Zhu, Haoran Li, Tianze Wang, Weijia Shi, Sheng Wang, Linjun Zhang,
  James Zou, Huaxiu Yao, "MMed-RAG: Versatile Multimodal RAG System for Medical Vision
  Language Models", ICLR 2025 (arXiv:2410.13085).

Core mechanism (Sec. 3.2, Adaptive Retrieved Context Selection):
  Given sorted similarity scores S_1 >= S_2 >= ... >= S_m > 0 for candidate retrieved items,
  compute log-ratio drop u_i = log(S_i / S_{i+1}). Truncate dynamically at the first index i
  where u_i > gamma (sharp relevance gap), combined with a minimum similarity floor tau_min.
"""

from __future__ import annotations

import math
import time
from typing import Any

from cka_med.inference.methods.biomedclip_crag import CrossModalScorer
from cka_med.research.common import (
    check_safe_record,
    infer_auto_branch,
    make_prediction_record,
    score_binary_or_mcq_record,
)
from cka_med.schema import DataRecord, PredictionRecord


def select_rcs_context(
    *,
    image_path: str,
    context_text: str,
    scorer: CrossModalScorer,
    gamma: float = 0.08,
    tau_min: float = 0.30,
    max_keep: int = 3,
) -> dict[str, Any]:
    """Apply MMed-RAG Adaptive Retrieved Context Selection (log-ratio gap cutoff)."""
    lines = [ln.strip() for ln in str(context_text or "").splitlines() if ln.strip()]
    if not lines:
        return {"kept_text": "", "cutoff_k": 0, "max_sim": None, "ratios": []}

    sims = scorer.score_lines(image_path, lines)
    ranked = sorted(zip(lines, sims), key=lambda kv: kv[1], reverse=True)
    max_sim = float(ranked[0][1])
    if max_sim < float(tau_min):
        return {
            "kept_text": "",
            "cutoff_k": 0,
            "max_sim": round(max_sim, 4),
            "ratios": [],
            "scores": [{"note": ln, "sim": round(float(sc), 4)} for ln, sc in ranked],
        }

    kept = [ranked[0][0]]
    ratios: list[float] = []
    for i in range(len(ranked) - 1):
        if len(kept) >= int(max_keep):
            break
        s_curr = max(float(ranked[i][1]), 1e-6)
        s_next = max(float(ranked[i + 1][1]), 1e-6)
        u_i = math.log(s_curr / s_next)
        ratios.append(round(u_i, 4))
        if u_i > float(gamma) or s_next < float(tau_min):
            break
        kept.append(ranked[i + 1][0])

    return {
        "kept_text": "\n".join(kept),
        "cutoff_k": len(kept),
        "max_sim": round(max_sim, 4),
        "ratios": ratios,
        "scores": [{"note": ln, "sim": round(float(sc), 4)} for ln, sc in ranked],
    }


def predict_mmed_rcs(
    *,
    model,
    processor,
    scorer: CrossModalScorer,
    rec: DataRecord,
    run_id: str,
    model_id: str,
    gamma: float = 0.08,
    tau_min: float = 0.35,
    max_keep: int = 3,
    retriever=None,
) -> tuple[PredictionRecord, dict[str, Any]]:
    t0 = time.perf_counter()
    model_inp = check_safe_record(rec)
    branch, route_meta = infer_auto_branch(model_inp)
    raw_k = str(model_inp.get("context_text") or "").strip()

    if branch == "J" and raw_k and retriever is not None:
        rag_txt, _ = retriever.retrieve_context_text(
            model_inp["question"], top_k=5, image_path=rec.image_path, visual_scorer=scorer
        )
        raw_k = "\n".join(x for x in [raw_k, rag_txt] if x.strip())

    rcs = select_rcs_context(
        image_path=rec.image_path,
        context_text=raw_k,
        scorer=scorer,
        gamma=gamma,
        tau_min=tau_min if branch == "V" else min(0.20, tau_min),
        max_keep=max_keep,
    )
    prompt_mode = "B-N" if not rcs["kept_text"] else "B-R"
    raw_out, scores, _ = score_binary_or_mcq_record(
        model=model,
        processor=processor,
        model_inp=model_inp,
        rec=rec,
        routed_branch=branch,
        context_text=rcs["kept_text"],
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
        "method": "mmed_rcs",
        "routed_branch": branch,
        "router_reason": route_meta["router_reason"],
        "rcs": rcs,
    }
    return pred, audit
