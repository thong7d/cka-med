"""Method 9: Counter-Evidence Verification — CoEV (from #31 CoEV, MICCAI 2026).

Source paper:
  Nan Zhou, Ke Zou, Meng Liu, Linchao He, Jiaqi Zhu, Yi Zhang, Hu Chen, Huazhu Fu,
  "Hallucination Detection and Correction in Medical VLMs via Counter-Evidence Verification",
  MICCAI 2026 (https://papers.miccai.org/miccai-2026/paper/0281_paper.pdf, arXiv:2606.18609).

Core mechanism (training-free plug-and-play counterfactual masking probe):
  1. Run initial prediction on (I, q, K) yielding candidate answer y* with confidence p_orig(y*).
  2. Construct a counterfactual masked image M(I, B) erasing the central anatomical/ROI region
     (fraction `mask_frac` of H x W, zeroed out) and re-score p_masked(y*).
  3. Compute Counter-Evidence Confidence Drop: delta_ce = p_orig(y*) - p_masked(y*).
     - If y* was truly grounded in visual evidence, masking the anatomy drops confidence (delta_ce >= eps).
     - If y* persists unchanged even when the anatomy is blacked out (delta_ce < eps), the model is
       relying on text-prior / external-K shortcut! Reject K and fall back to clean visual K0.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from cka_med.inference.prompts import render_prompt
from cka_med.inference.qwen_runner import get_binary_choice_token_ids
from cka_med.research.common import (
    check_safe_record,
    forward_choice_logits,
    infer_auto_branch,
    make_prediction_record,
    score_binary_or_mcq_record,
)
from cka_med.schema import DataRecord, PredictionRecord


def mask_central_anatomical_roi(pil_img: Image.Image, *, mask_frac: float = 0.55) -> Image.Image:
    """Create counterfactual masked image M(I, B) by zeroing out the central anatomical ROI."""
    arr = np.asarray(pil_img.convert("RGB"), dtype=np.uint8).copy()
    h, w, _ = arr.shape
    mh = max(1, int(round(h * float(mask_frac))))
    mw = max(1, int(round(w * float(mask_frac))))
    y0 = (h - mh) // 2
    x0 = (w - mw) // 2
    arr[y0 : y0 + mh, x0 : x0 + mw, :] = 0
    return Image.fromarray(arr, mode="RGB")


def predict_coev_verify(
    *,
    model,
    processor,
    scorer=None,
    rec: DataRecord,
    run_id: str,
    model_id: str,
    mask_frac: float = 0.55,
    min_drop_eps: float = 0.05,
    retriever=None,
) -> tuple[PredictionRecord, dict[str, Any]]:
    t0 = time.perf_counter()
    model_inp = check_safe_record(rec)
    branch, route_meta = infer_auto_branch(model_inp)
    raw_k = str(model_inp.get("context_text") or "").strip()

    if branch == "V":
        tok_a, tok_b = get_binary_choice_token_ids(processor)
        prompt_k0, _ = render_prompt(model_inp, mode="B-N", rendering_version=rec.rendering_version)
        prompt_kk, _ = render_prompt(model_inp, mode="B-R" if raw_k else "B-N", rendering_version=rec.rendering_version)

        z_orig = forward_choice_logits(
            model, processor, prompt_text=prompt_kk, image_path=rec.image_path,
            uses_image=True, choice_token_ids=[tok_a, tok_b],
        )
        p_orig = F.softmax(z_orig, dim=-1)
        best_i = int(torch.argmax(p_orig).item())

        if not raw_k:
            p_final = p_orig
            delta_ce = 0.0
            action = "EMPTY_K"
        else:
            with Image.open(rec.image_path) as im:
                masked_im = mask_central_anatomical_roi(im, mask_frac=mask_frac)
            z_masked = forward_choice_logits(
                model, processor, prompt_text=prompt_kk, image_path=rec.image_path,
                uses_image=True, choice_token_ids=[tok_a, tok_b], pil_image_override=masked_im,
            )
            p_masked = F.softmax(z_masked, dim=-1)
            delta_ce = float((p_orig[best_i] - p_masked[best_i]).item())

            if delta_ce < float(min_drop_eps):
                # Answer unaffected by erasing visual evidence -> external text shortcut; fall back to K0
                z_k0 = forward_choice_logits(
                    model, processor, prompt_text=prompt_k0, image_path=rec.image_path,
                    uses_image=True, choice_token_ids=[tok_a, tok_b],
                )
                p_final = F.softmax(z_k0, dim=-1)
                action = "COEV_REJECT_K_FALLBACK_K0"
            else:
                p_final = p_orig
                action = "COEV_VISUALLY_GROUNDED"

        p_yes, p_no = float(p_final[0].item()), float(p_final[1].item())
        raw_out = "A" if p_yes >= p_no else "B"
        scores: dict[str, float] | None = {"yes": p_yes, "no": p_no}
        audit = {
            "sample_id": rec.sample_id,
            "method": "coev_verify",
            "routed_branch": branch,
            "router_reason": route_meta["router_reason"],
            "action": action,
            "delta_ce": round(delta_ce, 4),
        }
    else:
        ctx = raw_k
        if raw_k and retriever is not None:
            rag_txt, _ = retriever.retrieve_context_text(model_inp["question"], top_k=3, image_path=rec.image_path, visual_scorer=scorer)
            ctx = "\n".join(x for x in [raw_k, rag_txt] if x.strip())
        raw_out, scores, _ = score_binary_or_mcq_record(
            model=model, processor=processor, model_inp=model_inp, rec=rec,
            routed_branch=branch, context_text=ctx, prompt_mode="B-R" if ctx else "B-N",
        )
        audit = {
            "sample_id": rec.sample_id,
            "method": "coev_verify",
            "routed_branch": branch,
            "router_reason": route_meta["router_reason"],
            "action": "JOINT_PASSTHROUGH",
        }

    pred = make_prediction_record(
        rec=rec, run_id=run_id, model_id=model_id, raw_output=raw_out,
        routed_branch=branch, label_scores=scores, elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )
    return pred, audit
