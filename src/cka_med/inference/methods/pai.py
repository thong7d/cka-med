"""PAI (ECCV 2024) — Paying More Attention to Image for CKA-MedVQA.

Reference:
  Shi Liu, Kecheng Zheng, Wei Chen, "Paying More Attention to Image: A Training-Free
  Method for Alleviating Hallucination in LVLMs", ECCV 2024 (arXiv:2407.21771, github.com/LALBJ/PAI).

Implementation notes for Qwen2.5-VL (compatible with both SDPA and Eager attention):
  1. Locate visual token positions in `input_ids` using `model.config.image_token_id`
     (default 151655 `<|image_pad|>`).
  2. Attach temporary `forward_pre_hook`s to target LLM decoder layers [start_layer, end_layer)
     that add a positive bias `+attn_boost` to the 4D additive `attention_mask` on columns
     corresponding to visual tokens for non-visual query tokens. Mathematically, adding
     `+attn_boost` before softmax amplifies visual attention weights by `exp(attn_boost)`
     without breaking SDPA fused kernels.
  3. Optionally apply PAI Logits Refinement (subtracting pure-text shift on binary V tasks).
  4. Always remove all hooks in a `finally` block so the model state stays completely clean.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import time
from typing import Any

import torch
import torch.nn.functional as F

from cka_med.inference.adaptive_gate import compute_contrastive_logits
from cka_med.inference.prompts import assert_no_forbidden_keys, render_prompt
from cka_med.inference.qwen_runner import get_binary_choice_token_ids, prepare_single_input
from cka_med.inference.scoring import normalize_answer
from cka_med.schema import DataRecord, PredictionRecord


def find_llm_decoder_layers(model) -> list[torch.nn.Module]:
    """Locate the transformer decoder layer list across Qwen2.5-VL / PEFT / generic wrappers."""
    candidates = [
        ("model", "language_model", "layers"),
        ("model", "layers"),
        ("language_model", "layers"),
        ("base_model", "model", "model", "language_model", "layers"),
        ("base_model", "model", "model", "layers"),
        ("layers",),
    ]
    for path in candidates:
        cur = model
        ok = True
        for attr in path:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and hasattr(cur, "__len__") and len(cur) > 0:
            return list(cur)
    raise RuntimeError("Could not locate decoder layers on model for PAI attention intervention.")


def get_visual_token_mask(input_ids: torch.Tensor, image_token_id: int) -> torch.Tensor:
    """Return boolean mask [seq_len] marking visual tokens in batch item 0."""
    return input_ids[0] == int(image_token_id)


def build_pai_4d_attention_bias(
    *,
    visual_mask: torch.Tensor,
    q_len: int,
    k_len: int,
    attn_boost: float,
    device: torch.device,
    dtype: torch.dtype,
    existing_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Create or augment a 4D additive attention mask [1, 1, q_len, k_len] with +attn_boost on visual keys.

    Works identically for prefill (q_len == k_len) and cached decode steps (q_len == 1).
    """
    if existing_mask is not None and existing_mask.ndim == 4:
        mask = existing_mask.clone().to(device=device, dtype=dtype)
    else:
        mask = torch.zeros((1, 1, q_len, k_len), device=device, dtype=dtype)
        if q_len > 1:
            neg_inf = torch.finfo(dtype).min
            causal = torch.triu(
                torch.full((q_len, k_len), neg_inf, device=device, dtype=dtype),
                diagonal=k_len - q_len + 1,
            )
            mask[0, 0] = causal

    vis_cols = torch.zeros(k_len, device=device, dtype=torch.bool)
    n_copy = min(int(visual_mask.numel()), k_len)
    vis_cols[:n_copy] = visual_mask[:n_copy].to(device=device)

    if not torch.any(vis_cols) or float(attn_boost) == 0.0:
        return mask

    boost_val = torch.tensor(float(attn_boost), device=device, dtype=dtype)
    if q_len == 1:
        mask[:, :, 0, vis_cols] = mask[:, :, 0, vis_cols] + boost_val
    else:
        text_rows = ~vis_cols[:q_len]
        valid_entries = mask[0, 0] > (torch.finfo(dtype).min * 0.5)
        target_entries = valid_entries & text_rows.unsqueeze(1) & vis_cols.unsqueeze(0)
        mask[0, 0] = torch.where(target_entries, mask[0, 0] + boost_val, mask[0, 0])
    return mask


@contextmanager
def pai_visual_attention_boost(
    model,
    *,
    visual_mask: torch.Tensor,
    attn_boost: float = 0.5,
    start_layer: int = 2,
    end_layer: int | None = None,
):
    """Context manager installing temporary PAI attention-bias hooks on target decoder layers."""
    if float(attn_boost) == 0.0 or not torch.any(visual_mask):
        yield {"layers_hooked": 0}
        return

    layers = find_llm_decoder_layers(model)
    n_layers = len(layers)
    lo = max(0, int(start_layer))
    hi = n_layers if end_layer is None else min(n_layers, int(end_layer))
    handles = []

    def _make_pre_hook():
        def _pre_hook(module, args, kwargs):
            hidden_states = args[0] if len(args) > 0 else kwargs.get("hidden_states")
            if hidden_states is None:
                return args, kwargs
            q_len = int(hidden_states.shape[1])
            existing = kwargs.get("attention_mask")
            if existing is not None and existing.ndim == 4:
                k_len = int(existing.shape[-1])
            else:
                past_kv = kwargs.get("past_key_value") or kwargs.get("past_key_values")
                past_len = 0
                if past_kv is not None and hasattr(past_kv, "get_seq_length"):
                    try:
                        past_len = int(past_kv.get_seq_length())
                    except Exception:
                        past_len = 0
                k_len = past_len + q_len

            new_mask = build_pai_4d_attention_bias(
                visual_mask=visual_mask,
                q_len=q_len,
                k_len=k_len,
                attn_boost=attn_boost,
                device=hidden_states.device,
                dtype=hidden_states.dtype,
                existing_mask=existing,
            )
            new_kwargs = dict(kwargs)
            new_kwargs["attention_mask"] = new_mask
            return args, new_kwargs

        return _pre_hook

    try:
        for idx in range(lo, hi):
            h = layers[idx].register_forward_pre_hook(_make_pre_hook(), with_kwargs=True)
            handles.append(h)
        yield {"layers_hooked": len(handles), "layer_range": [lo, hi]}
    finally:
        for h in handles:
            h.remove()


@torch.inference_mode()
def predict_record_pai(
    *,
    model,
    processor,
    rec: DataRecord,
    run_id: str,
    model_id: str,
    attn_boost: float = 0.6,
    start_layer: int = 2,
    end_layer: int | None = None,
    text_refine_alpha: float = 0.5,
    apply_on_k0: bool = False,
    rendering_version: str | None = None,
    max_new_tokens_j: int = 24,
) -> tuple[PredictionRecord, dict[str, Any]]:
    """Run PAI (Attention Visual Boosting + optional Logits Refinement) on a DataRecord."""
    t0 = time.perf_counter()
    model_inp = rec.to_model_input_dict(allow_oracle=False)
    assert_no_forbidden_keys(model_inp)

    if "mask" in Path(rec.image_path).name.lower():
        raise ValueError(f"Forbidden mask image path: {rec.image_path}")

    rver = rendering_version or rec.rendering_version
    device = next(model.parameters()).device
    raw_k = str(model_inp.get("context_text") or "").strip()

    prompt_kk, _ = render_prompt(model_inp, mode="B-R", rendering_version=rver)
    inputs_kk = prepare_single_input(
        processor,
        prompt_text=prompt_kk,
        image_path=rec.image_path,
        uses_image=True,
        device=device,
    )

    image_token_id = int(getattr(getattr(model, "config", None), "image_token_id", 151655))
    vis_mask = get_visual_token_mask(inputs_kk["input_ids"], image_token_id=image_token_id)
    n_vis_tokens = int(vis_mask.sum().item())
    active_boost = float(attn_boost) if (raw_k or apply_on_k0) else 0.0

    if rec.task_type == "V":
        tok_a, tok_b = get_binary_choice_token_ids(processor)
        with pai_visual_attention_boost(
            model,
            visual_mask=vis_mask,
            attn_boost=active_boost,
            start_layer=start_layer,
            end_layer=end_layer,
        ) as hook_info:
            out_pai = model(**inputs_kk)
            z_pai = out_pai.logits[0, -1, [tok_a, tok_b]].float()

        if raw_k and float(text_refine_alpha) != 0.0:
            inputs_txt_kk = prepare_single_input(
                processor,
                prompt_text=prompt_kk,
                image_path=None,
                uses_image=False,
                device=device,
            )
            prompt_k0, _ = render_prompt(model_inp, mode="B-N", rendering_version=rver)
            inputs_txt_k0 = prepare_single_input(
                processor,
                prompt_text=prompt_k0,
                image_path=None,
                uses_image=False,
                device=device,
            )
            z_txt_kk = model(**inputs_txt_kk).logits[0, -1, [tok_a, tok_b]].float()
            z_txt_k0 = model(**inputs_txt_k0).logits[0, -1, [tok_a, tok_b]].float()
            z_final = compute_contrastive_logits(z_pai, z_txt_kk, z_txt_k0, alpha=text_refine_alpha)
        else:
            z_final = z_pai

        probs = F.softmax(z_final, dim=-1)
        p_yes, p_no = float(probs[0].item()), float(probs[1].item())
        raw_out = "A" if p_yes >= p_no else "B"
        norm_ans, abstained, valid = normalize_answer(raw_out, task_type="V")
        scores = {"yes": p_yes, "no": p_no}
    else:
        with pai_visual_attention_boost(
            model,
            visual_mask=vis_mask,
            attn_boost=active_boost,
            start_layer=start_layer,
            end_layer=end_layer,
        ) as hook_info:
            prompt_len = inputs_kk["input_ids"].shape[1]
            gen_ids = model.generate(
                **inputs_kk,
                max_new_tokens=max_new_tokens_j,
                do_sample=False,
            )
            raw_out = processor.tokenizer.decode(gen_ids[0, prompt_len:], skip_special_tokens=True).strip()
        norm_ans, abstained, valid = normalize_answer(
            raw_out,
            task_type=rec.task_type,
            allowed_vocab=rec.answer_choices or None,
        )
        scores = None

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    audit = {
        "sample_id": rec.sample_id,
        "method": "PAI",
        "task_type": rec.task_type,
        "condition": rec.condition,
        "n_visual_tokens": n_vis_tokens,
        "active_boost": active_boost,
        "text_refine_alpha": float(text_refine_alpha) if (rec.task_type == "V" and raw_k) else 0.0,
        "hook_info": hook_info,
    }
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
