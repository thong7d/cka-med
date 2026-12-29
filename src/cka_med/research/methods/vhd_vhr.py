"""Method 6: Vision-aware Head Divergence & Reinforcement — VHR (from #38 VHD, ACL 2025).

Source paper:
  Jinghan He, Kuan Zhu, Haiyun Guo, et al.,
  "Cracking the Code of Hallucination in LVLMs with Vision-aware Head Divergence",
  ACL 2025 (https://aclanthology.org/2025.acl-long.175/).

Core mechanism (training-free, white-box GQA/MHA hook):
  1. At t = 0, run one multimodal prefill (I, q) and one text-only prefill (q) while capturing
     each attention head's output before o_proj on target deep decoder layers (l >= start_layer).
  2. Compute per-head Vision-aware Head Divergence: VHD(l, h) = ||o_img(l, h) - o_txt(l, h)||_2.
  3. Filter outliers (> mean + std) and select the top 50% visual-sensitive heads (VHD > median).
  4. Register temporary forward pre-hooks on o_proj scaling selected heads by alpha > 1.0 during
     inference, always cleaning up hooks in a `finally` block.
"""

from __future__ import annotations

from contextlib import contextmanager
import time
from typing import Any

import torch

from cka_med.inference.methods.pai import find_llm_decoder_layers
from cka_med.inference.prompts import render_prompt
from cka_med.inference.qwen_runner import prepare_single_input
from cka_med.research.common import (
    check_safe_record,
    get_model_device,
    infer_auto_branch,
    make_prediction_record,
    score_binary_or_mcq_record,
)
from cka_med.schema import DataRecord, PredictionRecord


def _get_o_proj(layer: torch.nn.Module) -> torch.nn.Module | None:
    attn = getattr(layer, "self_attn", None)
    if attn is None:
        return None
    return getattr(attn, "o_proj", None)


def _get_num_heads(layer: torch.nn.Module, hidden_dim: int) -> int:
    attn = getattr(layer, "self_attn", None)
    for attr in ("num_heads", "num_attention_heads"):
        v = getattr(attn, attr, None)
        if isinstance(v, int) and v > 0:
            return v
    cfg = getattr(attn, "config", None)
    if cfg is not None:
        v = getattr(cfg, "num_attention_heads", None)
        if isinstance(v, int) and v > 0:
            return v
    # Fallback safe divisor
    for cand in (16, 12, 8, 4, 2, 1):
        if hidden_dim % cand == 0:
            return cand
    return 1


def compute_vhd_head_masks(
    img_acts: dict[int, torch.Tensor],
    txt_acts: dict[int, torch.Tensor],
    num_heads_by_layer: dict[int, int],
) -> dict[int, torch.Tensor]:
    """Compute per-layer boolean mask [num_heads] selecting top-50% non-outlier visual heads."""
    all_scores: list[tuple[int, int, float]] = []
    for l_idx, a_img in img_acts.items():
        a_txt = txt_acts.get(l_idx)
        if a_txt is None:
            continue
        nh = num_heads_by_layer[l_idx]
        d = a_img.shape[-1]
        if d % nh != 0:
            continue
        hd = d // nh
        v_img = a_img.float().reshape(nh, hd)
        v_txt = a_txt.float().reshape(nh, hd)
        divs = torch.norm(v_img - v_txt, dim=-1)  # [nh]
        for h in range(nh):
            all_scores.append((l_idx, h, float(divs[h].item())))

    if not all_scores:
        return {}

    vals = torch.tensor([s for _, _, s in all_scores], dtype=torch.float32)
    mu = float(vals.mean().item())
    sd = float(vals.std(unbiased=False).item())
    non_outliers = [x for x in all_scores if x[2] <= mu + sd]
    if not non_outliers:
        non_outliers = all_scores
    med = float(torch.median(torch.tensor([x[2] for x in non_outliers])).item())

    masks: dict[int, torch.Tensor] = {}
    for l_idx, nh in num_heads_by_layer.items():
        masks[l_idx] = torch.zeros(nh, dtype=torch.bool)
    for l_idx, h, sc in non_outliers:
        if sc >= med:
            masks[l_idx][h] = True
    return masks


@contextmanager
def vhr_head_reinforcement(model, head_masks: dict[int, torch.Tensor], alpha: float = 1.5):
    """Temporarily scale selected visual-sensitive attention heads before o_proj."""
    if not head_masks or float(alpha) == 1.0:
        yield
        return

    layers = find_llm_decoder_layers(model)
    handles = []
    try:
        for l_idx, mask in head_masks.items():
            if not torch.any(mask) or l_idx >= len(layers):
                continue
            o_proj = _get_o_proj(layers[l_idx])
            if o_proj is None:
                continue
            nh = int(mask.numel())

            def _make_hook(m: torch.Tensor, n_h: int, scale: float):
                def _pre_hook(module, args):
                    x = args[0]
                    bsz, seqlen, dim = x.shape
                    if dim % n_h != 0:
                        return args
                    hd = dim // n_h
                    view = x.reshape(bsz, seqlen, n_h, hd)
                    mult = torch.ones((1, 1, n_h, 1), device=x.device, dtype=x.dtype)
                    mult[0, 0, m.to(x.device), 0] = float(scale)
                    out = (view * mult).reshape(bsz, seqlen, dim)
                    return (out,) + args[1:]
                return _pre_hook

            handles.append(o_proj.register_forward_pre_hook(_make_hook(mask, nh, alpha)))
        yield
    finally:
        for h in handles:
            h.remove()


@torch.inference_mode()
def _capture_last_token_o_proj_inputs(model, inputs: dict[str, torch.Tensor], target_indices: list[int]) -> tuple[dict[int, torch.Tensor], dict[int, int]]:
    layers = find_llm_decoder_layers(model)
    captured: dict[int, torch.Tensor] = {}
    num_heads_map: dict[int, int] = {}
    handles = []
    try:
        for l_idx in target_indices:
            if l_idx >= len(layers):
                continue
            o_proj = _get_o_proj(layers[l_idx])
            if o_proj is None:
                continue

            def _make_cap(idx: int, layer_ref: torch.nn.Module):
                def _pre_hook(module, args):
                    x = args[0]
                    captured[idx] = x[0, -1, :].detach().cpu()
                    num_heads_map[idx] = _get_num_heads(layer_ref, int(x.shape[-1]))
                return _pre_hook

            handles.append(o_proj.register_forward_pre_hook(_make_cap(l_idx, layers[l_idx])))
        model(**inputs)
    finally:
        for h in handles:
            h.remove()
    return captured, num_heads_map


def predict_vhd_vhr(
    *,
    model,
    processor,
    scorer=None,
    rec: DataRecord,
    run_id: str,
    model_id: str,
    alpha: float = 1.5,
    deep_layer_ratio: float = 0.5,
    retriever=None,
) -> tuple[PredictionRecord, dict[str, Any]]:
    t0 = time.perf_counter()
    model_inp = check_safe_record(rec)
    branch, route_meta = infer_auto_branch(model_inp)
    raw_k = str(model_inp.get("context_text") or "").strip()

    if branch == "J" and raw_k and retriever is not None:
        rag_txt, _ = retriever.retrieve_context_text(
            model_inp["question"], top_k=3, image_path=rec.image_path, visual_scorer=scorer
        )
        raw_k = "\n".join(x for x in [raw_k, rag_txt] if x.strip())

    device = get_model_device(model)
    layers = find_llm_decoder_layers(model)
    start_l = max(1, int(len(layers) * (1.0 - float(deep_layer_ratio))))
    target_indices = list(range(start_l, len(layers)))

    # Step 1: Compute VHD on t=0 prefill (multimodal vs text-only)
    probe_inp = dict(model_inp)
    probe_inp["context_text"] = raw_k
    probe_prompt, _ = render_prompt(probe_inp, mode="B-R" if raw_k else "B-N", rendering_version=rec.rendering_version)
    in_img = prepare_single_input(processor, prompt_text=probe_prompt, image_path=rec.image_path, uses_image=True, device=device)
    in_txt = prepare_single_input(processor, prompt_text=probe_prompt, image_path=None, uses_image=False, device=device)
    img_acts, nh_map = _capture_last_token_o_proj_inputs(model, in_img, target_indices)
    txt_acts, _ = _capture_last_token_o_proj_inputs(model, in_txt, target_indices)
    head_masks = compute_vhd_head_masks(img_acts, txt_acts, nh_map)

    n_selected = int(sum(int(m.sum().item()) for m in head_masks.values()))
    n_total = int(sum(int(m.numel()) for m in head_masks.values()))

    # Step 2: Run inference with VHR head reinforcement active
    with vhr_head_reinforcement(model, head_masks, alpha=alpha):
        raw_out, scores, _ = score_binary_or_mcq_record(
            model=model,
            processor=processor,
            model_inp=model_inp,
            rec=rec,
            routed_branch=branch,
            context_text=raw_k,
            prompt_mode="B-R" if raw_k else "B-N",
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
        "method": "vhd_vhr",
        "routed_branch": branch,
        "router_reason": route_meta["router_reason"],
        "n_layers_hooked": len(target_indices),
        "heads_reinforced": n_selected,
        "heads_total": n_total,
        "alpha": alpha,
    }
    return pred, audit
