"""CCoT (CVPR 2024) — Compositional Chain-of-Thought Visual-First Grounding for CKA-MedVQA.

Reference:
  Chancharik Mitra, Brandon Huang, Trevor Darrell, Roei Herzig (UC Berkeley),
  "Compositional Chain-of-Thought Prompting for Large Multimodal Models",
  CVPR 2024 (arXiv:2311.17076, github.com/chancharikmitra/CCoT).

Two-step zero-shot pipeline adapted to Medical VQA:
  Step 1 (Visual-Only Medical Scene Graph): Given ONLY the medical image I and question q
         (STRICTLY WITHOUT external context K!), prompt the VLM to extract a compact
         structured anatomy/scene graph describing visible modality, organs, and findings.
         Cached per (image_path, question) so K0/Kirrel/Knear/Khelp variants reuse the
         exact same visual observation and stay strictly uncontaminated by K.
  Step 2 (Knowledge-Grounded Reasoning): Present the image I, the extracted visual scene
         graph S_img, and external notes K; instruct the model to cross-check K against
         S_img before producing the final answer.
"""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any

import torch
import torch.nn.functional as F

from cka_med.inference.prompts import assert_no_forbidden_keys
from cka_med.inference.qwen_runner import get_binary_choice_token_ids, prepare_single_input
from cka_med.inference.scoring import normalize_answer
from cka_med.schema import DataRecord, PredictionRecord


def build_ccot_step1_prompt(question: str) -> str:
    """Build Step 1 prompt strictly from the question (ZERO external context K)."""
    return (
        "Inspect the medical image carefully and generate a concise structured visual scene graph "
        "relevant to the clinical question below. Do not speculate beyond what is visibly shown.\n"
        "Format strictly as 3 short lines:\n"
        "- Modality & Body Region: ...\n"
        "- Clearly Visible Organs/Structures: ...\n"
        "- Notable Visual Findings/Locations: ...\n\n"
        f"Question: {question.strip()}\n"
        "Visual Scene Graph:"
    )


def build_ccot_step2_prompt(
    model_input: dict[str, Any],
    *,
    scene_graph: str,
) -> str:
    """Build Step 2 grounded reasoning prompt combining S_img + optional K + question."""
    assert_no_forbidden_keys(model_input)
    task_type = model_input["task_type"]
    question = str(model_input["question"]).strip()
    raw_k = str(model_input.get("context_text") or "").strip()
    choices = list(model_input.get("answer_choices") or [])

    parts: list[str] = []
    if task_type == "V":
        parts.append(
            "Use the medical image and your verified Visual Scene Graph below as primary evidence. "
            "Check any external medical notes strictly against what is visible in the image and scene graph; "
            "ignore notes about organs or conditions not present in this image. "
            "Respond strictly with 'A' for Yes or 'B' for No."
        )
    else:
        parts.append(
            "Use the medical image and your verified Visual Scene Graph below to identify the relevant "
            "visible organ or structure, then combine it with applicable external medical knowledge to answer concisely. "
            "Provide only the short answer phrase."
        )

    parts.append(f"Visual Scene Graph (observed from image):\n{scene_graph.strip()}")
    if raw_k:
        parts.append(f"External medical knowledge:\n{raw_k}")
    parts.append(f"Question: {question}")

    if task_type == "V":
        parts.append("Options:\nA: Yes\nB: No")
        parts.append("Answer (A or B):")
    else:
        if choices:
            parts.append(f"Candidate answers: {', '.join(choices)}")
        parts.append("Answer:")
    return "\n\n".join(parts)


@torch.inference_mode()
def generate_visual_scene_graph(
    model,
    processor,
    *,
    image_path: str,
    question: str,
    max_new_tokens: int = 64,
    cache: dict[tuple[str, str], str] | None = None,
) -> tuple[str, bool]:
    """Generate (or retrieve cached) visual-only scene graph for (image_path, question)."""
    key = (str(image_path), question.strip())
    if cache is not None and key in cache:
        return cache[key], True

    device = next(model.parameters()).device
    step1_prompt = build_ccot_step1_prompt(question)
    inputs = prepare_single_input(
        processor,
        prompt_text=step1_prompt,
        image_path=image_path,
        uses_image=True,
        device=device,
    )
    prompt_len = inputs["input_ids"].shape[1]
    gen_ids = model.generate(
        **inputs,
        max_new_tokens=int(max_new_tokens),
        do_sample=False,
    )
    sg_text = processor.tokenizer.decode(gen_ids[0, prompt_len:], skip_special_tokens=True).strip()
    if cache is not None:
        cache[key] = sg_text
    return sg_text, False


@torch.inference_mode()
def predict_record_ccot(
    *,
    model,
    processor,
    rec: DataRecord,
    run_id: str,
    model_id: str,
    max_sg_tokens: int = 64,
    max_new_tokens_j: int = 24,
    sg_cache: dict[tuple[str, str], str] | None = None,
) -> tuple[PredictionRecord, dict[str, Any]]:
    """Run 2-step Compositional CoT (Visual Scene Graph -> Grounded Answer)."""
    t0 = time.perf_counter()
    model_inp = rec.to_model_input_dict(allow_oracle=False)
    assert_no_forbidden_keys(model_inp)

    if "mask" in Path(rec.image_path).name.lower():
        raise ValueError(f"Forbidden mask image path: {rec.image_path}")

    # Step 1: Strictly visual-only scene graph (NEVER receives context_text K!)
    scene_graph, from_cache = generate_visual_scene_graph(
        model,
        processor,
        image_path=rec.image_path,
        question=model_inp["question"],
        max_new_tokens=max_sg_tokens,
        cache=sg_cache,
    )

    # Step 2: Cross-check K against S_img and answer
    step2_prompt = build_ccot_step2_prompt(model_inp, scene_graph=scene_graph)
    device = next(model.parameters()).device
    inputs = prepare_single_input(
        processor,
        prompt_text=step2_prompt,
        image_path=rec.image_path,
        uses_image=True,
        device=device,
    )

    if rec.task_type == "V":
        tok_a, tok_b = get_binary_choice_token_ids(processor)
        out = model(**inputs)
        last_logits = out.logits[0, -1, [tok_a, tok_b]].float()
        probs = F.softmax(last_logits, dim=-1)
        p_yes, p_no = float(probs[0].item()), float(probs[1].item())
        raw_out = "A" if p_yes >= p_no else "B"
        norm_ans, abstained, valid = normalize_answer(raw_out, task_type="V")
        scores = {"yes": p_yes, "no": p_no}
    else:
        prompt_len = inputs["input_ids"].shape[1]
        gen_ids = model.generate(
            **inputs,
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
        "method": "CCoT",
        "task_type": rec.task_type,
        "condition": rec.condition,
        "sg_from_cache": from_cache,
        "scene_graph": scene_graph,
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
