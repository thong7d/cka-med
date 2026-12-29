"""Method 7: ClearSight Visual Attention Focusing — VAF (from #37 ClearSight, CVPR 2025).

Source paper:
  Hao Yin, Guangzong Si, Zilei Wang,
  "ClearSight: Visual Signal Enhancement for Object Hallucination Mitigation in Multimodal
  Large Language Models", CVPR 2025 (arXiv:2503.13107).

Adaptation for Qwen2.5-VL (compatible with SDPA/Eager without breaking Flash kernels):
  Unlike PAI (which blindly adds +0.6 across 34/36 layers on all visual tokens, hurting medical
  black-background CXR/CT scans), ClearSight VAF intervenes ONLY in middle perception layers
  ([round(0.25*L), round(0.50*L)]) with conservative visual enhancement (+alpha_vaf) and mild
  suppression (-beta_vaf) on system/external-knowledge text tokens when context K is present.
"""

from __future__ import annotations

from contextlib import contextmanager
import time
from typing import Any

import torch

from cka_med.inference.methods.pai import find_llm_decoder_layers, get_visual_token_mask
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


def build_vaf_4d_attention_bias(
    *,
    visual_mask: torch.Tensor,
    q_len: int,
    k_len: int,
    alpha_vaf: float,
    beta_vaf: float,
    device: torch.device,
    dtype: torch.dtype,
    existing_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Create 4D additive bias boosting visual keys (+alpha_vaf) & damping non-visual prefix (-beta_vaf)."""
    if existing_mask is not None and existing_mask.ndim == 4:
        mask = existing_mask.clone().to(device=device, dtype=dtype)
    else:
        mask = torch.zeros((1, 1, q_len, k_len), device=device, dtype=dtype)
        if q_len > 1:
            neg_inf = torch.finfo(dtype).min
            mask[0, 0] = torch.triu(
                torch.full((q_len, k_len), neg_inf, device=device, dtype=dtype),
                diagonal=k_len - q_len + 1,
            )

    vis = visual_mask[:k_len].to(device=device)
    if vis.numel() < k_len:
        pad = torch.zeros(k_len - vis.numel(), dtype=torch.bool, device=device)
        vis = torch.cat([vis, pad], dim=0)

    # Non-visual query tokens attend more strongly to visual keys and slightly less to early text keys
    q_offset = k_len - q_len
    q_is_vis = vis[q_offset : q_offset + q_len]
    q_non_vis = ~q_is_vis

    if torch.any(q_non_vis) and torch.any(vis):
        vis_cols = vis.nonzero(as_tuple=False).squeeze(-1)
        q_rows = q_non_vis.nonzero(as_tuple=False).squeeze(-1)
        for r in q_rows:
            valid_v = vis_cols[vis_cols <= (q_offset + int(r.item()))]
            if valid_v.numel() > 0:
                mask[0, 0, r, valid_v] = mask[0, 0, r, valid_v] + float(alpha_vaf)
        if float(beta_vaf) > 0.0:
            txt_cols = (~vis).nonzero(as_tuple=False).squeeze(-1)
            for r in q_rows:
                # Damp only earlier text tokens (not self token)
                valid_t = txt_cols[txt_cols < (q_offset + int(r.item()))]
                if valid_t.numel() > 0:
                    mask[0, 0, r, valid_t] = mask[0, 0, r, valid_t] - float(beta_vaf)
    return mask


@contextmanager
def clearsight_vaf_hook(
    model,
    *,
    visual_mask: torch.Tensor,
    alpha_vaf: float = 0.15,
    beta_vaf: float = 0.08,
    start_ratio: float = 0.25,
    end_ratio: float = 0.50,
):
    layers = find_llm_decoder_layers(model)
    n_l = len(layers)
    s_l = max(1, int(round(n_l * float(start_ratio))))
    e_l = max(s_l + 1, int(round(n_l * float(end_ratio))))
    handles = []
    try:
        for idx in range(s_l, min(e_l, n_l)):
            def _pre_hook(module, args, kwargs):
                hs = args[0] if args else kwargs.get("hidden_states")
                if hs is None:
                    return args, kwargs
                q_len = int(hs.shape[1])
                existing = kwargs.get("attention_mask")
                k_len = int(existing.shape[-1]) if (existing is not None and existing.ndim == 4) else q_len
                new_mask = build_vaf_4d_attention_bias(
                    visual_mask=visual_mask,
                    q_len=q_len,
                    k_len=k_len,
                    alpha_vaf=alpha_vaf,
                    beta_vaf=beta_vaf,
                    device=hs.device,
                    dtype=hs.dtype,
                    existing_mask=existing,
                )
                new_kw = dict(kwargs)
                new_kw["attention_mask"] = new_mask
                return args, new_kw

            handles.append(layers[idx].register_forward_pre_hook(_pre_hook, with_kwargs=True))
        yield (s_l, min(e_l, n_l))
    finally:
        for h in handles:
            h.remove()


def predict_clearsight_vaf(
    *,
    model,
    processor,
    scorer=None,
    rec: DataRecord,
    run_id: str,
    model_id: str,
    alpha_vaf: float = 0.15,
    beta_vaf: float = 0.08,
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
    probe_inp = dict(model_inp)
    probe_inp["context_text"] = raw_k
    probe_prompt, _ = render_prompt(probe_inp, mode="B-R" if raw_k else "B-N", rendering_version=rec.rendering_version)
    in_probe = prepare_single_input(processor, prompt_text=probe_prompt, image_path=rec.image_path, uses_image=True, device=device)
    img_tok_id = int(getattr(getattr(model, "config", None), "image_token_id", 151655))
    vis_mask = get_visual_token_mask(in_probe["input_ids"], img_tok_id)

    with clearsight_vaf_hook(
        model,
        visual_mask=vis_mask,
        alpha_vaf=alpha_vaf,
        beta_vaf=beta_vaf if raw_k else 0.0,
    ) as layer_span:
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
        "method": "clearsight_vaf",
        "routed_branch": branch,
        "router_reason": route_meta["router_reason"],
        "layer_span": list(layer_span),
        "n_vis_tokens": int(vis_mask.sum().item()),
        "alpha_vaf": alpha_vaf,
        "beta_vaf": beta_vaf if raw_k else 0.0,
    }
    return pred, audit
