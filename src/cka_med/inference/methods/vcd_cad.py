"""VCD (CVPR 2024) & CAD (NAACL 2024) inference for CKA-MedVQA.

References:
  - VCD: Leng et al., "Mitigating Object Hallucinations in Large Vision-Language Models
    through Visual Contrastive Decoding", CVPR 2024 (arXiv:2311.16922).
  - CAD: Shi et al., "Trusting Your Evidence: Hallucinate Less with Context-Aware Decoding",
    NAACL 2024 (arXiv:2305.14739).
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from cka_med.inference.prompts import assert_no_forbidden_keys, render_prompt
from cka_med.inference.qwen_runner import get_binary_choice_token_ids, prepare_single_input
from cka_med.inference.scoring import normalize_answer
from cka_med.schema import DataRecord, PredictionRecord


def add_vcd_diffusion_noise(
    pil_img: Image.Image,
    *,
    noise_step: int = 500,
    num_steps: int = 1000,
    seed: int = 42,
) -> Image.Image:
    """Apply VCD forward Gaussian diffusion noise (Eq. 2 of Leng et al., CVPR 2024).

    Uses a linear beta schedule from 1e-4 to 0.02 and a deterministic per-sample seed.
    """
    step = max(0, min(int(noise_step), int(num_steps) - 1))
    betas = np.linspace(1e-4, 0.02, num_steps, dtype=np.float64)
    alphas = 1.0 - betas
    alpha_bar = float(np.prod(alphas[: step + 1]))

    arr = np.asarray(pil_img.convert("RGB"), dtype=np.float32) / 255.0
    arr_scaled = arr * 2.0 - 1.0  # [-1, 1]
    rng = np.random.default_rng(int(seed))
    eps = rng.standard_normal(size=arr_scaled.shape).astype(np.float32)

    noisy = math.sqrt(alpha_bar) * arr_scaled + math.sqrt(1.0 - alpha_bar) * eps
    noisy_01 = np.clip((noisy + 1.0) * 0.5, 0.0, 1.0)
    return Image.fromarray((noisy_01 * 255.0).round().astype(np.uint8), mode="RGB")


def compute_vcd_logits(
    logits_clean: torch.Tensor,
    logits_noisy: torch.Tensor,
    *,
    alpha: float = 1.0,
    beta_apc: float = 0.1,
) -> torch.Tensor:
    """Compute VCD contrastive logits with Adaptive Plausibility Constraint (APC).

    Formula (Eq. 4-5, Leng et al., CVPR 2024):
      z_cd = (1 + alpha) * z_clean - alpha * z_noisy
      Keep tokens where p_clean(y) >= beta_apc * max_w p_clean(w); mask others to -inf.
    """
    zc = logits_clean.float()
    zn = logits_noisy.float()
    if float(alpha) == 0.0:
        return zc

    z_cd = (1.0 + float(alpha)) * zc - float(alpha) * zn
    if float(beta_apc) > 0.0:
        probs_c = F.softmax(zc, dim=-1)
        cutoff = float(beta_apc) * probs_c.max(dim=-1, keepdim=True).values
        keep_mask = probs_c >= cutoff
        # Never mask out all tokens
        if torch.any(keep_mask):
            z_cd = torch.where(keep_mask, z_cd, torch.full_like(z_cd, float("-inf")))
    return z_cd


def compute_cad_logits(
    logits_with_ctx: torch.Tensor,
    logits_no_ctx: torch.Tensor,
    *,
    beta: float = 0.5,
) -> torch.Tensor:
    """Compute Context-Aware Decoding logits (Shi et al., NAACL 2024).

    z_cad = (1 + beta) * z(I, q, K) - beta * z(I, q, K0)
    Amplifies tokens supported by external context K (useful for Joint J tasks).
    """
    zw = logits_with_ctx.float()
    zn = logits_no_ctx.float()
    if float(beta) == 0.0:
        return zw
    return (1.0 + float(beta)) * zw - float(beta) * zn


def _prepare_pil_input(
    processor,
    *,
    prompt_text: str,
    pil_img: Image.Image,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": pil_img},
                {"type": "text", "text": prompt_text},
            ],
        }
    ]
    chat_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[chat_text], images=[pil_img], padding=True, return_tensors="pt")
    if "pixel_values" not in inputs or inputs["pixel_values"].numel() == 0:
        raise RuntimeError("Image tensor missing or empty in VCD multimodal preparation.")
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}


def _deterministic_seed(sample_id: str, base_seed: int = 42) -> int:
    h = hashlib.sha256(f"{base_seed}:{sample_id}".encode("utf-8")).hexdigest()
    return int(h[:8], 16)


@torch.inference_mode()
def _greedy_cad_generate(
    model,
    processor,
    *,
    inputs_ctx: dict[str, torch.Tensor],
    inputs_no_ctx: dict[str, torch.Tensor],
    beta: float,
    max_new_tokens: int = 16,
) -> str:
    """Short-answer greedy CAD decoding without fragile manual KV-cache mRoPE hacks.

    SLAKE J answers are 1-4 tokens, so short uncached iterative decoding is fast and
    100% compatible across all transformers Qwen2.5-VL versions.
    """
    eos_id = processor.tokenizer.eos_token_id
    cur_ctx_ids = inputs_ctx["input_ids"]
    cur_ctx_mask = inputs_ctx["attention_mask"]
    cur_no_ids = inputs_no_ctx["input_ids"]
    cur_no_mask = inputs_no_ctx["attention_mask"]

    static_ctx = {k: v for k, v in inputs_ctx.items() if k not in ("input_ids", "attention_mask")}
    static_no = {k: v for k, v in inputs_no_ctx.items() if k not in ("input_ids", "attention_mask")}

    generated: list[int] = []
    for _ in range(int(max_new_tokens)):
        out_ctx = model(input_ids=cur_ctx_ids, attention_mask=cur_ctx_mask, **static_ctx)
        out_no = model(input_ids=cur_no_ids, attention_mask=cur_no_mask, **static_no)
        z_cad = compute_cad_logits(out_ctx.logits[0, -1, :], out_no.logits[0, -1, :], beta=beta)
        next_tok = int(torch.argmax(z_cad).item())
        if eos_id is not None and next_tok == eos_id:
            break
        generated.append(next_tok)

        tok_tensor = torch.tensor([[next_tok]], device=cur_ctx_ids.device, dtype=cur_ctx_ids.dtype)
        one_mask = torch.ones((1, 1), device=cur_ctx_mask.device, dtype=cur_ctx_mask.dtype)
        cur_ctx_ids = torch.cat([cur_ctx_ids, tok_tensor], dim=1)
        cur_ctx_mask = torch.cat([cur_ctx_mask, one_mask], dim=1)
        cur_no_ids = torch.cat([cur_no_ids, tok_tensor], dim=1)
        cur_no_mask = torch.cat([cur_no_mask, one_mask], dim=1)

    return processor.tokenizer.decode(generated, skip_special_tokens=True).strip()


@torch.inference_mode()
def predict_record_vcd_cad(
    *,
    model,
    processor,
    rec: DataRecord,
    run_id: str,
    model_id: str,
    vcd_alpha: float = 1.0,
    vcd_beta_apc: float = 0.1,
    noise_step: int = 500,
    apply_vcd_on_k0: bool = False,
    cad_beta_j: float = 0.0,
    seed: int = 42,
    rendering_version: str | None = None,
    max_new_tokens_j: int = 20,
) -> tuple[PredictionRecord, dict[str, Any]]:
    """Run VCD (for V tasks) and optional CAD (for J tasks with context)."""
    t0 = time.perf_counter()
    model_inp = rec.to_model_input_dict(allow_oracle=False)
    assert_no_forbidden_keys(model_inp)

    img_p = Path(rec.image_path)
    if "mask" in img_p.name.lower():
        raise ValueError(f"Forbidden mask image path: {img_p}")

    rver = rendering_version or rec.rendering_version
    device = next(model.parameters()).device
    raw_k = str(model_inp.get("context_text") or "").strip()

    if rec.task_type == "V":
        tok_a, tok_b = get_binary_choice_token_ids(processor)
        prompt_text, _ = render_prompt(model_inp, mode="B-R", rendering_version=rver)
        inputs_clean = prepare_single_input(
            processor,
            prompt_text=prompt_text,
            image_path=rec.image_path,
            uses_image=True,
            device=device,
        )
        out_clean = model(**inputs_clean)
        z_clean = out_clean.logits[0, -1, [tok_a, tok_b]].float()

        use_vcd = bool(raw_k) or bool(apply_vcd_on_k0)
        if use_vcd and float(vcd_alpha) != 0.0:
            with Image.open(img_p) as im:
                pil_noisy = add_vcd_diffusion_noise(
                    im,
                    noise_step=noise_step,
                    seed=_deterministic_seed(rec.sample_id, base_seed=seed),
                )
            inputs_noisy = _prepare_pil_input(
                processor,
                prompt_text=prompt_text,
                pil_img=pil_noisy,
                device=device,
            )
            out_noisy = model(**inputs_noisy)
            z_noisy = out_noisy.logits[0, -1, [tok_a, tok_b]].float()
            z_final = compute_vcd_logits(
                z_clean,
                z_noisy,
                alpha=vcd_alpha,
                beta_apc=vcd_beta_apc,
            )
            noisy_list = [round(float(x), 4) for x in z_noisy.tolist()]
        else:
            z_final = z_clean
            noisy_list = None

        probs = F.softmax(z_final, dim=-1)
        p_yes, p_no = float(probs[0].item()), float(probs[1].item())
        raw_out = "A" if p_yes >= p_no else "B"
        norm_ans, abstained, valid = normalize_answer(raw_out, task_type="V")
        scores = {"yes": p_yes, "no": p_no}
        audit = {
            "sample_id": rec.sample_id,
            "method": "VCD-CAD",
            "task_type": rec.task_type,
            "condition": rec.condition,
            "vcd_applied": use_vcd and float(vcd_alpha) != 0.0,
            "z_clean": [round(float(x), 4) for x in z_clean.tolist()],
            "z_noisy": noisy_list,
            "z_final": [round(float(x), 4) if math.isfinite(float(x)) else str(x) for x in z_final.tolist()],
        }
    else:
        prompt_kk, _ = render_prompt(model_inp, mode="B-R", rendering_version=rver)
        inputs_kk = prepare_single_input(
            processor,
            prompt_text=prompt_kk,
            image_path=rec.image_path,
            uses_image=True,
            device=device,
        )
        if raw_k and float(cad_beta_j) > 0.0:
            prompt_k0, _ = render_prompt(model_inp, mode="B-N", rendering_version=rver)
            inputs_k0 = prepare_single_input(
                processor,
                prompt_text=prompt_k0,
                image_path=rec.image_path,
                uses_image=True,
                device=device,
            )
            raw_out = _greedy_cad_generate(
                model,
                processor,
                inputs_ctx=inputs_kk,
                inputs_no_ctx=inputs_k0,
                beta=cad_beta_j,
                max_new_tokens=min(int(max_new_tokens_j), 16),
            )
            cad_applied = True
        else:
            prompt_len = inputs_kk["input_ids"].shape[1]
            gen_ids = model.generate(
                **inputs_kk,
                max_new_tokens=max_new_tokens_j,
                do_sample=False,
            )
            raw_out = processor.tokenizer.decode(gen_ids[0, prompt_len:], skip_special_tokens=True).strip()
            cad_applied = False

        norm_ans, abstained, valid = normalize_answer(
            raw_out,
            task_type=rec.task_type,
            allowed_vocab=rec.answer_choices or None,
        )
        scores = None
        audit = {
            "sample_id": rec.sample_id,
            "method": "VCD-CAD",
            "task_type": rec.task_type,
            "condition": rec.condition,
            "cad_applied": cad_applied,
            "cad_beta_j": float(cad_beta_j),
        }

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    pred = PredictionRecord(
        run_id=run_id,
        model_id=model_id,
        group_id=rec.group_id,
        sample_id=rec.sample_id,
        image_id=rec.image_id,
        condition=rec.condition,
        task_type=rec.task_type,
        context_pack_id=rec.context_pack_id,
        oracle_context=rec.oracle_context,
        raw_output=raw_out,
        normalized_answer=norm_ans,
        label_scores=scores,
        abstained=abstained,
        valid_output=valid,
        error=None,
        latency_ms=elapsed_ms,
    )
    return pred, audit
