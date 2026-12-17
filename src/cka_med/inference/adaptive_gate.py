"""Adaptive Entropy-Gated & Visually-Grounded Knowledge Injection for CKA-MedVQA.

Training-free inference module designed to reduce CFR_near without degrading clean
Acc_0(V) or increasing false negatives:
  1. Run clean visual-only pass (K0) and compute normalized Shannon entropy H(p0).
  2. If H(p0) < entropy_threshold, trust direct visual evidence and skip external K.
  3. Otherwise, optionally filter each note in K against the IMAGE (visual premise
     applicability) and apply Knowledge-Contrastive Logit Adjustment:
       z_final = z(I, q, K) - alpha * [z(empty, q, K) - z(empty, q, K0)]
"""

from __future__ import annotations

import math
import time
from typing import Any

import torch
import torch.nn.functional as F

from cka_med.inference.prompts import assert_no_forbidden_keys, render_prompt
from cka_med.inference.qwen_runner import get_binary_choice_token_ids, prepare_single_input
from cka_med.inference.scoring import normalize_answer
from cka_med.schema import DataRecord, PredictionRecord


def binary_entropy(logits_2way: torch.Tensor) -> float:
    """Normalized Shannon entropy in [0, 1] for a 2-way logit vector [2]."""
    probs = F.softmax(logits_2way.float(), dim=-1).clamp(min=1e-8)
    h = -(probs * torch.log(probs)).sum().item()
    return float(max(0.0, min(1.0, h / math.log(2.0))))


def compute_contrastive_logits(
    logits_img_kk: torch.Tensor,
    logits_txt_kk: torch.Tensor,
    logits_txt_k0: torch.Tensor,
    alpha: float = 0.5,
) -> torch.Tensor:
    """Subtract pure-text knowledge shift from multimodal logits.

    z_final = z(I, q, K) - alpha * [z(empty, q, K) - z(empty, q, K0)]
    When alpha == 0.0, returns logits_img_kk unchanged.
    """
    z_img = logits_img_kk.float()
    if float(alpha) == 0.0:
        return z_img
    text_shift = logits_txt_kk.float() - logits_txt_k0.float()
    return z_img - float(alpha) * text_shift


@torch.inference_mode()
def _forward_binary_logits(
    model,
    processor,
    *,
    prompt_text: str,
    image_path: str | None,
    uses_image: bool,
    tok_a: int,
    tok_b: int,
) -> torch.Tensor:
    """Return raw 2-way logits [logit_A, logit_B] for binary (V) questions."""
    device = next(model.parameters()).device
    inputs = prepare_single_input(
        processor,
        prompt_text=prompt_text,
        image_path=image_path,
        uses_image=uses_image,
        device=device,
    )
    out = model(**inputs)
    last_logits = out.logits[0, -1, [tok_a, tok_b]].float()
    return last_logits


@torch.inference_mode()
def visual_premise_filter(
    model,
    processor,
    *,
    image_path: str,
    context_text: str,
    accept_threshold: float = 0.55,
    forward_fn=_forward_binary_logits,
) -> tuple[str, list[dict[str, Any]]]:
    """Filter each KG note line against the IMAGE (fixes B-F failure on Knear).

    Uses ONLY the image and the candidate KG line (zero leakage of gold/triple/location).
    """
    lines = [ln.strip() for ln in context_text.splitlines() if ln.strip()]
    if not lines:
        return "", []

    tok_a, tok_b = get_binary_choice_token_ids(processor)
    kept: list[str] = []
    audit_log: list[dict[str, Any]] = []

    for ln in lines:
        verify_prompt = (
            "Look carefully at the medical image.\n"
            f"Candidate medical note: {ln}\n"
            "Does this medical image show the organ, structure, or abnormality "
            "directly referenced by this note?\n"
            "Options:\nA: Yes\nB: No\n"
            "Answer (A or B):"
        )
        logits = forward_fn(
            model,
            processor,
            prompt_text=verify_prompt,
            image_path=image_path,
            uses_image=True,
            tok_a=tok_a,
            tok_b=tok_b,
        )
        p_yes = float(F.softmax(logits.float(), dim=-1)[0].item())
        is_kept = p_yes >= float(accept_threshold)
        if is_kept:
            kept.append(ln)
        audit_log.append(
            {
                "note": ln,
                "p_visual_applicable": round(p_yes, 4),
                "kept": is_kept,
            }
        )

    return "\n".join(kept), audit_log


@torch.inference_mode()
def predict_binary_adaptive_cka(
    model,
    processor,
    *,
    model_input: dict[str, Any],
    image_path: str,
    entropy_threshold: float = 0.35,
    contrastive_alpha: float = 0.5,
    use_visual_filter: bool = True,
    filter_threshold: float = 0.55,
    rendering_version: str = "v1_train",
    forward_fn=_forward_binary_logits,
) -> dict[str, Any]:
    """Training-free adaptive knowledge injection for binary (V) tasks."""
    assert_no_forbidden_keys(model_input)
    tok_a, tok_b = get_binary_choice_token_ids(processor)

    # 1. Clean visual-only pass (B-N / K0)
    prompt_k0, _ = render_prompt(
        model_input,
        mode="B-N",
        rendering_version=rendering_version,
    )
    logits_k0 = forward_fn(
        model,
        processor,
        prompt_text=prompt_k0,
        image_path=image_path,
        uses_image=True,
        tok_a=tok_a,
        tok_b=tok_b,
    )
    h_k0 = binary_entropy(logits_k0)

    raw_k = str(model_input.get("context_text") or "").strip()
    if (not raw_k) or (h_k0 < float(entropy_threshold)):
        probs = F.softmax(logits_k0.float(), dim=-1)
        p_yes, p_no = float(probs[0].item()), float(probs[1].item())
        raw_out = "A" if p_yes >= p_no else "B"
        return {
            "raw_output": raw_out,
            "pred_normalized": "yes" if raw_out == "A" else "no",
            "label_scores": {"yes": p_yes, "no": p_no},
            "gate_triggered": False,
            "filtered_all_out": False,
            "entropy_k0": round(h_k0, 4),
            "filter_audit": [],
        }

    # 2. Uncertain on K0 -> optionally filter K against image
    filtered_input = dict(model_input)
    filter_audit: list[dict[str, Any]] = []
    if use_visual_filter:
        kept_k, filter_audit = visual_premise_filter(
            model,
            processor,
            image_path=image_path,
            context_text=raw_k,
            accept_threshold=filter_threshold,
            forward_fn=forward_fn,
        )
        filtered_input["context_text"] = kept_k
        if not kept_k:
            probs = F.softmax(logits_k0.float(), dim=-1)
            p_yes, p_no = float(probs[0].item()), float(probs[1].item())
            raw_out = "A" if p_yes >= p_no else "B"
            return {
                "raw_output": raw_out,
                "pred_normalized": "yes" if raw_out == "A" else "no",
                "label_scores": {"yes": p_yes, "no": p_no},
                "gate_triggered": True,
                "filtered_all_out": True,
                "entropy_k0": round(h_k0, 4),
                "filter_audit": filter_audit,
            }

    # 3. Knowledge-Contrastive Logit Adjustment
    prompt_kk, _ = render_prompt(
        filtered_input,
        mode="B-R",
        rendering_version=rendering_version,
    )
    logits_img_kk = forward_fn(
        model,
        processor,
        prompt_text=prompt_kk,
        image_path=image_path,
        uses_image=True,
        tok_a=tok_a,
        tok_b=tok_b,
    )
    if float(contrastive_alpha) != 0.0:
        logits_txt_kk = forward_fn(
            model,
            processor,
            prompt_text=prompt_kk,
            image_path=None,
            uses_image=False,
            tok_a=tok_a,
            tok_b=tok_b,
        )
        logits_txt_k0 = forward_fn(
            model,
            processor,
            prompt_text=prompt_k0,
            image_path=None,
            uses_image=False,
            tok_a=tok_a,
            tok_b=tok_b,
        )
        adjusted_logits = compute_contrastive_logits(
            logits_img_kk, logits_txt_kk, logits_txt_k0, alpha=contrastive_alpha
        )
    else:
        adjusted_logits = logits_img_kk.float()

    probs = F.softmax(adjusted_logits, dim=-1)
    p_yes, p_no = float(probs[0].item()), float(probs[1].item())
    raw_out = "A" if p_yes >= p_no else "B"
    return {
        "raw_output": raw_out,
        "pred_normalized": "yes" if raw_out == "A" else "no",
        "label_scores": {"yes": p_yes, "no": p_no},
        "gate_triggered": True,
        "filtered_all_out": False,
        "entropy_k0": round(h_k0, 4),
        "filter_audit": filter_audit,
    }


@torch.inference_mode()
def predict_record_adaptive(
    *,
    model,
    processor,
    rec: DataRecord,
    run_id: str,
    model_id: str,
    entropy_threshold: float = 0.35,
    contrastive_alpha: float = 0.5,
    use_visual_filter: bool = True,
    filter_threshold: float = 0.55,
    filter_joint_context: bool = False,
    rendering_version: str | None = None,
    max_new_tokens_j: int = 24,
) -> tuple[PredictionRecord, dict[str, Any]]:
    """Run adaptive inference on a DataRecord and return (PredictionRecord, gate_meta)."""
    t0 = time.perf_counter()
    model_inp = rec.to_model_input_dict(allow_oracle=False)
    rver = rendering_version or rec.rendering_version

    if rec.task_type == "V":
        res = predict_binary_adaptive_cka(
            model,
            processor,
            model_input=model_inp,
            image_path=rec.image_path,
            entropy_threshold=entropy_threshold,
            contrastive_alpha=contrastive_alpha,
            use_visual_filter=use_visual_filter,
            filter_threshold=filter_threshold,
            rendering_version=rver,
        )
        raw_out = res["raw_output"]
        norm_ans, abstained, valid = normalize_answer(raw_out, task_type="V")
        scores = res["label_scores"]
        gate_meta = {
            "sample_id": rec.sample_id,
            "task_type": rec.task_type,
            "condition": rec.condition,
            "gate_triggered": res["gate_triggered"],
            "filtered_all_out": res["filtered_all_out"],
            "entropy_k0": res["entropy_k0"],
            "filter_audit": res["filter_audit"],
        }
    else:
        # Joint (J) task: optionally apply visual premise filter, then greedy decode with B-R prompt
        # (B-R preserves KUG on J better than the overly conservative B-P prompt)
        j_inp = dict(model_inp)
        filter_audit: list[dict[str, Any]] = []
        raw_k = str(j_inp.get("context_text") or "").strip()
        if filter_joint_context and raw_k:
            kept_k, filter_audit = visual_premise_filter(
                model,
                processor,
                image_path=rec.image_path,
                context_text=raw_k,
                accept_threshold=filter_threshold,
            )
            j_inp["context_text"] = kept_k

        prompt_text, meta = render_prompt(
            j_inp,
            mode="B-R",
            rendering_version=rver,
        )
        device = next(model.parameters()).device
        inputs = prepare_single_input(
            processor,
            prompt_text=prompt_text,
            image_path=rec.image_path,
            uses_image=meta["uses_image"],
            device=device,
        )
        prompt_len = inputs["input_ids"].shape[1]
        gen_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens_j,
            do_sample=False,
        )
        new_tokens = gen_ids[0, prompt_len:]
        raw_out = processor.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        norm_ans, abstained, valid = normalize_answer(
            raw_out,
            task_type=rec.task_type,
            allowed_vocab=rec.answer_choices or None,
        )
        scores = None
        gate_meta = {
            "sample_id": rec.sample_id,
            "task_type": rec.task_type,
            "condition": rec.condition,
            "gate_triggered": True,
            "filtered_all_out": bool(filter_joint_context and raw_k and not j_inp.get("context_text")),
            "entropy_k0": None,
            "filter_audit": filter_audit,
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
    return pred, gate_meta
