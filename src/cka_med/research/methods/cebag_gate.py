"""Method 4: CEBaG Deterministic Hallucination / Uncertainty Gate (from #17 CEBaG, MICCAI 2026).

Source paper:
  "Deterministic Hallucination Detection in Medical VQA via Confidence-Evidence Bayesian Gain",
  MICCAI 2026 (https://papers.miccai.org/miccai-2026/0267-Paper6556.html).

Core mechanism (3 deterministic forward passes, parameter-free):
  Computes CEBaG score = sigma * (1 + E), combining:
    - sigma: predictive confidence spread / uncertainty (for single-token binary/MCQ: 1 - max_prob
      or normalized entropy; for multi-token answer: std of token probabilities)
    - E = |G| / L: visual evidence magnitude, where G = log P(y | I, q) - log P(y | q) (text-only)
      measures pointwise mutual information between the answer and the image.

Application in CKA-MedVQA:
  Extends binary Entropy Gate from Axis V to multi-choice / open Axis J:
    - If K0 has low hallucination risk (cebag_score < tau_cebag AND positive visual gain G > 0),
      trust clean visual K0 and skip noisy external K.
    - Otherwise invoke external/retrieved knowledge K.
"""

from __future__ import annotations

import math
import time
from typing import Any

import torch
import torch.nn.functional as F

from cka_med.inference.prompts import render_prompt
from cka_med.inference.qwen_runner import get_binary_choice_token_ids
from cka_med.research.common import (
    build_mcq_prompt,
    check_safe_record,
    forward_choice_logits,
    get_mcq_choice_token_ids,
    infer_auto_branch,
    is_single_letter_mcq,
    make_prediction_record,
    normalized_entropy,
    score_binary_or_mcq_record,
)
from cka_med.schema import DataRecord, PredictionRecord


def compute_cebag_choice_score(z_img: torch.Tensor, z_txt: torch.Tensor) -> dict[str, float]:
    """Compute CEBaG signals on a K-way choice logit pair (image vs text-only)."""
    logp_img = F.log_softmax(z_img.float(), dim=-1)
    logp_txt = F.log_softmax(z_txt.float(), dim=-1)
    p_img = logp_img.exp()
    best_i = int(torch.argmax(p_img).item())

    # Visual evidence gain G = log P(y* | I, q) - log P(y* | q)
    gain_g = float((logp_img[best_i] - logp_txt[best_i]).item())
    evidence_e = abs(gain_g)
    # Uncertainty proxy sigma on K-way distribution: normalized entropy in [0, 1]
    h_norm = normalized_entropy(z_img)
    # High uncertainty OR negative visual gain (image weakens text-prior answer) raises risk
    cebag = float(h_norm * (1.0 + evidence_e))
    return {
        "best_idx": best_i,
        "max_prob": round(float(p_img[best_i].item()), 4),
        "entropy": round(h_norm, 4),
        "visual_gain_G": round(gain_g, 4),
        "evidence_E": round(evidence_e, 4),
        "cebag_score": round(cebag, 4),
    }


def predict_cebag_gate(
    *,
    model,
    processor,
    scorer=None,
    rec: DataRecord,
    run_id: str,
    model_id: str,
    tau_cebag: float = 0.40,
    min_visual_gain: float = 0.05,
    retriever=None,
) -> tuple[PredictionRecord, dict[str, Any]]:
    t0 = time.perf_counter()
    model_inp = check_safe_record(rec)
    branch, route_meta = infer_auto_branch(model_inp)
    raw_k = str(model_inp.get("context_text") or "").strip()

    # Pass 1 & 2: K0 with image vs K0 text-only
    k0_inp = dict(model_inp)
    k0_inp["context_text"] = ""
    choices = list(model_inp.get("answer_choices") or [])

    if branch == "V":
        tok_a, tok_b = get_binary_choice_token_ids(processor)
        tok_ids = [tok_a, tok_b]
        labels = ["A", "B"]
        prompt_k0, _ = render_prompt(k0_inp, mode="B-N", rendering_version=rec.rendering_version)
    elif is_single_letter_mcq(choices):
        labels, tok_ids = get_mcq_choice_token_ids(processor, choices)
        prompt_k0 = build_mcq_prompt(k0_inp, context_text="")
    else:
        # Open-ended short J: fall back directly to standard scoring
        ctx = raw_k
        if retriever is not None and not ctx:
            ctx, _ = retriever.retrieve_context_text(model_inp["question"], top_k=3, image_path=rec.image_path, visual_scorer=scorer)
        raw_out, scores, _ = score_binary_or_mcq_record(
            model=model, processor=processor, model_inp=model_inp, rec=rec,
            routed_branch=branch, context_text=ctx, prompt_mode="B-R" if ctx else "B-N",
        )
        pred = make_prediction_record(
            rec=rec, run_id=run_id, model_id=model_id, raw_output=raw_out,
            routed_branch=branch, label_scores=scores, elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )
        return pred, {"sample_id": rec.sample_id, "method": "cebag_gate", "action": "OPEN_J_FALLBACK"}

    z_img_k0 = forward_choice_logits(
        model, processor, prompt_text=prompt_k0, image_path=rec.image_path,
        uses_image=True, choice_token_ids=tok_ids,
    )
    z_txt_k0 = forward_choice_logits(
        model, processor, prompt_text=prompt_k0, image_path=None,
        uses_image=False, choice_token_ids=tok_ids,
    )
    cebag = compute_cebag_choice_score(z_img_k0, z_txt_k0)

    # Gate decision: if confident AND visually grounded (G >= min_visual_gain), keep clean K0
    confident_visual = (cebag["cebag_score"] < float(tau_cebag)) and (cebag["visual_gain_G"] >= float(min_visual_gain))

    if confident_visual or (not raw_k and retriever is None):
        probs = F.softmax(z_img_k0, dim=-1)
        best_i = int(torch.argmax(probs).item())
        raw_out = labels[best_i]
        scores = (
            {"yes": float(probs[0].item()), "no": float(probs[1].item())}
            if branch == "V"
            else {lbl.lower(): float(probs[i].item()) for i, lbl in enumerate(labels)}
        )
        action = "GATE_KEEP_K0"
    else:
        ctx = raw_k
        if branch == "J" and retriever is not None:
            rag_text, _ = retriever.retrieve_context_text(
                model_inp["question"], top_k=3, image_path=rec.image_path, visual_scorer=scorer
            )
            ctx = "\n".join(x for x in [raw_k, rag_text] if x.strip())
        raw_out, scores, _ = score_binary_or_mcq_record(
            model=model, processor=processor, model_inp=model_inp, rec=rec,
            routed_branch=branch, context_text=ctx, prompt_mode="B-R" if ctx else "B-N",
        )
        action = "GATE_USE_K"

    pred = make_prediction_record(
        rec=rec, run_id=run_id, model_id=model_id, raw_output=raw_out,
        routed_branch=branch, label_scores=scores, elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )
    audit = {
        "sample_id": rec.sample_id,
        "method": "cebag_gate",
        "routed_branch": branch,
        "router_reason": route_meta["router_reason"],
        "action": action,
        "cebag": cebag,
    }
    return pred, audit
