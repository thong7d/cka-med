"""Shared model-scoring, MCQ/binary logit extraction, and anti-leakage helpers for research methods."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from PIL import Image
import torch
import torch.nn.functional as F

from cka_med.inference.methods.unified_hybrid import route_question_type
from cka_med.inference.prompts import assert_no_forbidden_keys, render_prompt
from cka_med.inference.qwen_runner import get_binary_choice_token_ids, prepare_single_input
from cka_med.inference.scoring import normalize_answer
from cka_med.schema import DataRecord, PredictionRecord


def check_safe_record(rec: DataRecord) -> dict[str, Any]:
    """Extract leakage-safe model input dict and validate image path."""
    model_inp = rec.to_model_input_dict(allow_oracle=False)
    assert_no_forbidden_keys(model_inp)
    if rec.image_path and "mask" in Path(rec.image_path).name.lower():
        raise ValueError(f"Forbidden mask image path: {rec.image_path}")
    return model_inp


def infer_auto_branch(model_inp: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Route V vs J strictly from observable question + answer_choices (never rec.task_type)."""
    return route_question_type(
        model_inp["question"],
        model_inp.get("answer_choices"),
        router_mode="auto",
        task_type_hint=None,
    )


def get_mcq_choice_token_ids(processor, choices: list[str]) -> tuple[list[str], list[int]]:
    """Return (choice_labels, token_ids) for single-letter MCQ labels (e.g. A..E)."""
    labels: list[str] = []
    tok_ids: list[int] = []
    for c in choices:
        c_clean = str(c).strip().upper()
        if len(c_clean) == 1 and c_clean.isalpha():
            enc = processor.tokenizer.encode(c_clean, add_special_tokens=False)
            if len(enc) == 1:
                labels.append(c_clean)
                tok_ids.append(int(enc[0]))
    return labels, tok_ids


def is_single_letter_mcq(choices: list[str] | None) -> bool:
    if not choices or len(choices) < 3:
        return False
    return all(len(str(c).strip()) == 1 and str(c).strip().isalpha() for c in choices)


def normalized_entropy(logits: torch.Tensor) -> float:
    """Normalized Shannon entropy in [0, 1] for any K-way logit vector."""
    k = int(logits.numel())
    if k <= 1:
        return 0.0
    probs = F.softmax(logits.float(), dim=-1).clamp(min=1e-8)
    h = -(probs * torch.log(probs)).sum().item()
    return float(h / math.log(float(k)))


def get_model_device(model) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


@torch.inference_mode()
def forward_choice_logits(
    model,
    processor,
    *,
    prompt_text: str,
    image_path: str | Path | None,
    uses_image: bool,
    choice_token_ids: list[int],
    pil_image_override: Image.Image | None = None,
) -> torch.Tensor:
    """Run one forward pass and return float logits [K] for choice_token_ids."""
    device = get_model_device(model)
    if pil_image_override is not None and uses_image:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_image_override},
                    {"type": "text", "text": prompt_text},
                ],
            }
        ]
        chat_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[chat_text], images=[pil_image_override], padding=True, return_tensors="pt")
        inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
    else:
        inputs = prepare_single_input(
            processor,
            prompt_text=prompt_text,
            image_path=image_path,
            uses_image=uses_image,
            device=device,
        )
    out = model(**inputs)
    last_logits = out.logits[0, -1, :].float()
    idx_tensor = torch.tensor(choice_token_ids, device=last_logits.device, dtype=torch.long)
    return last_logits.index_select(0, idx_tensor).detach().cpu()


@torch.inference_mode()
def generate_short_text(
    model,
    processor,
    *,
    prompt_text: str,
    image_path: str | Path | None,
    uses_image: bool = True,
    max_new_tokens: int = 32,
) -> str:
    """Deterministic greedy short generation helper."""
    device = get_model_device(model)
    inputs = prepare_single_input(
        processor,
        prompt_text=prompt_text,
        image_path=image_path,
        uses_image=uses_image,
        device=device,
    )
    prompt_len = int(inputs["input_ids"].shape[1])
    gen_ids = model.generate(**inputs, max_new_tokens=int(max_new_tokens), do_sample=False)
    return processor.tokenizer.decode(gen_ids[0, prompt_len:], skip_special_tokens=True).strip()


def build_mcq_prompt(
    model_inp: dict[str, Any],
    *,
    context_text: str = "",
    instruction: str | None = None,
) -> str:
    """Render concise single-letter MCQ prompt compatible with MedXpertQA-MM."""
    q = str(model_inp["question"]).strip()
    choices = list(model_inp.get("answer_choices") or [])
    header = instruction or (
        "Answer the medical multiple-choice question carefully using the medical image and "
        "relevant clinical evidence. Respond with ONLY the single capital letter of the correct option."
    )
    parts = [header]
    if context_text.strip():
        parts.append(f"Retrieved clinical knowledge:\n{context_text.strip()}")
    parts.append(f"Question:\n{q}")
    if choices:
        parts.append(f"Valid option letters: {', '.join(choices)}")
    parts.append("Answer (single letter):")
    return "\n\n".join(parts)


def make_prediction_record(
    *,
    rec: DataRecord,
    run_id: str,
    model_id: str,
    raw_output: str,
    routed_branch: str,
    label_scores: dict[str, float] | None,
    elapsed_ms: float,
) -> PredictionRecord:
    """Build normalized PredictionRecord without reading gold labels."""
    allowed = rec.answer_choices or None
    norm_ans, abstained, valid = normalize_answer(
        raw_output,
        task_type=routed_branch,
        allowed_vocab=allowed if routed_branch != "V" else None,
    )
    return PredictionRecord(
        run_id=run_id,
        model_id=model_id,
        group_id=rec.group_id,
        sample_id=rec.sample_id,
        image_id=rec.image_id,
        condition=rec.condition,
        task_type=rec.task_type,
        context_pack_id=rec.context_pack_id,
        oracle_context=rec.oracle_context,
        raw_output=raw_output,
        normalized_answer=norm_ans,
        label_scores=label_scores,
        abstained=abstained,
        valid_output=valid,
        error=None,
        latency_ms=elapsed_ms,
    )


def score_binary_or_mcq_record(
    *,
    model,
    processor,
    model_inp: dict[str, Any],
    rec: DataRecord,
    routed_branch: str,
    context_text: str,
    prompt_mode: str = "B-R",
    pil_image_override: Image.Image | None = None,
) -> tuple[str, dict[str, float] | None, torch.Tensor | None]:
    """Unified scoring for V (A/B logits), MCQ J (letter logits), or open J (greedy gen)."""
    rver = rec.rendering_version
    inp = dict(model_inp)
    inp["context_text"] = context_text
    if routed_branch == "V":
        tok_a, tok_b = get_binary_choice_token_ids(processor)
        prompt_text, _ = render_prompt(inp, mode=prompt_mode, rendering_version=rver)
        z = forward_choice_logits(
            model,
            processor,
            prompt_text=prompt_text,
            image_path=rec.image_path,
            uses_image=True,
            choice_token_ids=[tok_a, tok_b],
            pil_image_override=pil_image_override,
        )
        probs = F.softmax(z, dim=-1)
        p_yes, p_no = float(probs[0].item()), float(probs[1].item())
        raw_out = "A" if p_yes >= p_no else "B"
        return raw_out, {"yes": p_yes, "no": p_no}, z

    choices = list(model_inp.get("answer_choices") or [])
    if is_single_letter_mcq(choices):
        labels, tok_ids = get_mcq_choice_token_ids(processor, choices)
        if len(labels) == len(choices):
            prompt_text = build_mcq_prompt(inp, context_text=context_text)
            z = forward_choice_logits(
                model,
                processor,
                prompt_text=prompt_text,
                image_path=rec.image_path,
                uses_image=True,
                choice_token_ids=tok_ids,
                pil_image_override=pil_image_override,
            )
            probs = F.softmax(z, dim=-1)
            best_i = int(torch.argmax(probs).item())
            score_dict = {lbl.lower(): float(probs[i].item()) for i, lbl in enumerate(labels)}
            return labels[best_i], score_dict, z

    prompt_text, _ = render_prompt(inp, mode=prompt_mode, rendering_version=rver)
    raw_out = generate_short_text(
        model,
        processor,
        prompt_text=prompt_text,
        image_path=rec.image_path,
        uses_image=True,
        max_new_tokens=24,
    )
    return raw_out, None, None
