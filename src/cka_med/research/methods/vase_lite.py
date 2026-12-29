"""Method 5: VASE-Lite — Vision-Amplified Semantic Entropy Gate (from #27 VASE, MICCAI 2025).

Source paper:
  Zehui Liao, Shishuai Hu, Ke Zou, Mengyuan Jin, Yanning Zhang, Huazhu Fu, Liangli Zhen, Yong Xia,
  "Vision-Amplified Semantic Entropy for Hallucination Detection in Medical Visual Question
  Answering", MICCAI 2025 (arXiv:2503.20504).

Adaptation (VASE-Lite deterministic logit version for fast 3B inference):
  Instead of 20 stochastic generations + DeBERTa-MNLI clustering, estimates the vision-amplified
  predictive distribution directly on choice probabilities:
    p_vase = normalize(max(eps, p_clean + alpha_v * (p_clean - p_noisy)))
  where p_noisy is obtained from a Gaussian+Poisson corrupted image. Measures VSE = H(p_vase):
  if the answer distribution changes minimally under heavy image corruption (low visual sensitivity),
  flags text-prior reliance and suppresses conflicting external K by falling back to clean visual p_clean.
"""

from __future__ import annotations

import hashlib
import math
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


def add_gaussian_poisson_noise(pil_img: Image.Image, *, sigma: float = 0.25, seed: int = 42) -> Image.Image:
    """Apply deterministic Gaussian + Poisson visual noise following VASE (MICCAI 2025)."""
    arr = np.asarray(pil_img.convert("RGB"), dtype=np.float32) / 255.0
    rng = np.random.default_rng(int(seed))
    poisson_scale = 30.0
    noisy_p = rng.poisson(np.clip(arr * poisson_scale, 0.0, 255.0)).astype(np.float32) / poisson_scale
    noisy_g = noisy_p + rng.normal(0.0, float(sigma), size=arr.shape).astype(np.float32)
    out = np.clip(noisy_g * 255.0, 0.0, 255.0).round().astype(np.uint8)
    return Image.fromarray(out, mode="RGB")


def compute_vase_distribution(p_clean: torch.Tensor, p_noisy: torch.Tensor, alpha_v: float = 1.0) -> tuple[torch.Tensor, float]:
    """Compute vision-amplified distribution p_vase and normalized entropy VSE."""
    pc = p_clean.float()
    pn = p_noisy.float()
    p_amp = (pc + float(alpha_v) * (pc - pn)).clamp(min=1e-6)
    p_vase = p_amp / p_amp.sum()
    k = int(p_vase.numel())
    vse = float(-(p_vase * torch.log(p_vase)).sum().item() / max(math.log(float(k)), 1e-6))
    return p_vase, vse


def predict_vase_lite(
    *,
    model,
    processor,
    scorer=None,
    rec: DataRecord,
    run_id: str,
    model_id: str,
    alpha_v: float = 1.0,
    noise_sigma: float = 0.25,
    vse_threshold: float = 0.45,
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

        z_kk_clean = forward_choice_logits(
            model, processor, prompt_text=prompt_kk, image_path=rec.image_path,
            uses_image=True, choice_token_ids=[tok_a, tok_b],
        )
        p_kk_clean = F.softmax(z_kk_clean, dim=-1)

        if not raw_k:
            p_final = p_kk_clean
            vse_val = 0.0
            vis_shift = 0.0
            action = "EMPTY_K"
        else:
            seed = int(hashlib.sha256(rec.sample_id.encode("utf-8")).hexdigest()[:8], 16)
            with Image.open(rec.image_path) as im:
                noisy_img = add_gaussian_poisson_noise(im, sigma=noise_sigma, seed=seed)
            z_kk_noisy = forward_choice_logits(
                model, processor, prompt_text=prompt_kk, image_path=rec.image_path,
                uses_image=True, choice_token_ids=[tok_a, tok_b], pil_image_override=noisy_img,
            )
            p_kk_noisy = F.softmax(z_kk_noisy, dim=-1)
            p_vase, vse_val = compute_vase_distribution(p_kk_clean, p_kk_noisy, alpha_v=alpha_v)
            vis_shift = float(torch.abs(p_kk_clean - p_kk_noisy).mean().item())

            # If high VSE OR minimal visual shift under noise (text-K dominates!), fall back to K0
            if vse_val > float(vse_threshold) or vis_shift < 0.05:
                z_k0 = forward_choice_logits(
                    model, processor, prompt_text=prompt_k0, image_path=rec.image_path,
                    uses_image=True, choice_token_ids=[tok_a, tok_b],
                )
                p_final = F.softmax(z_k0, dim=-1)
                action = "FALLBACK_K0_TEXT_DOMINATED"
            else:
                p_final = p_vase
                action = "ACCEPT_VASE"

        p_yes, p_no = float(p_final[0].item()), float(p_final[1].item())
        raw_out = "A" if p_yes >= p_no else "B"
        scores: dict[str, float] | None = {"yes": p_yes, "no": p_no}
        audit = {
            "sample_id": rec.sample_id,
            "method": "vase_lite",
            "routed_branch": branch,
            "router_reason": route_meta["router_reason"],
            "action": action,
            "vse": round(vse_val, 4),
            "vis_shift": round(vis_shift, 4),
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
            "method": "vase_lite",
            "routed_branch": branch,
            "router_reason": route_meta["router_reason"],
            "action": "JOINT_PASSTHROUGH",
        }

    pred = make_prediction_record(
        rec=rec, run_id=run_id, model_id=model_id, raw_output=raw_out,
        routed_branch=branch, label_scores=scores, elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )
    return pred, audit
