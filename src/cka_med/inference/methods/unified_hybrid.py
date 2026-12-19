"""Unified Hybrid — Task-Agnostic Router combining BiomedCLIP-CRAG (V) and CCoT (J).

Routes each incoming MedVQA query using ONLY observable model inputs (question + answer_choices):
  - Binary visual verification queries -> BiomedCLIP-CRAG (fast image-knowledge grounding, low CFR & FN)
  - Knowledge / multi-choice / open clinical reasoning queries -> CCoT (2-step visual scene graph -> K)

Also supports `router_mode="oracle_task_type"` strictly for ablation against `router_mode="auto"`.
"""

from __future__ import annotations

import re
from typing import Any

from cka_med.inference.methods.biomedclip_crag import (
    CrossModalScorer,
    predict_record_biomedclip_crag,
)
from cka_med.inference.methods.ccot import predict_record_ccot
from cka_med.inference.prompts import assert_no_forbidden_keys
from cka_med.schema import DataRecord, PredictionRecord


_BINARY_PREFIX_RE = re.compile(
    r"^(?:is|are|does|do|can|could|was|were|has|have|did)\b",
    flags=re.IGNORECASE,
)
_OPEN_OR_KNOWLEDGE_RE = re.compile(
    r"^(?:what|which|how|why|where|when|who|describe|explain|name|identify|list)\b"
    r"|\b(?:function|purpose|mechanism|treatment|prognosis|differential|most likely diagnosis)\b",
    flags=re.IGNORECASE,
)


def route_question_type(
    question: str,
    answer_choices: list[str] | None = None,
    *,
    router_mode: str = "auto",
    task_type_hint: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """Classify a query into 'V' (visual binary) or 'J' (joint/knowledge) without reading gold labels."""
    if router_mode == "oracle_task_type":
        branch = "V" if task_type_hint == "V" else "J"
        return branch, {"router_mode": "oracle_task_type", "router_reason": "oracle_task_type_ablation"}

    if router_mode != "auto":
        raise ValueError(f"Unsupported router_mode: {router_mode}")

    choices = [str(c).strip() for c in (answer_choices or []) if str(c).strip()]
    if len(choices) > 2:
        return "J", {"router_mode": "auto", "router_reason": f"multi_choice_gt2(n={len(choices)})"}

    q_clean = str(question or "").strip()
    if _OPEN_OR_KNOWLEDGE_RE.search(q_clean):
        return "J", {"router_mode": "auto", "router_reason": "open_or_knowledge_pattern"}

    if _BINARY_PREFIX_RE.match(q_clean):
        return "V", {"router_mode": "auto", "router_reason": "binary_visual_prefix"}

    return "J", {"router_mode": "auto", "router_reason": "default_knowledge_branch"}


def predict_record_unified_hybrid(
    *,
    model,
    processor,
    scorer: CrossModalScorer,
    rec: DataRecord,
    run_id: str,
    model_id: str,
    router_mode: str = "auto",
    tau_low: float = 0.28,
    tau_high: float = 0.38,
    entropy_threshold: float = 0.35,
    contrastive_alpha: float = 0.5,
    max_sg_tokens: int = 64,
    max_new_tokens_j: int = 24,
    sg_cache: dict[tuple[str, str], str] | None = None,
    rendering_version: str | None = None,
) -> tuple[PredictionRecord, dict[str, Any]]:
    """Run Unified Hybrid: Task-Agnostic Router -> BiomedCLIP-CRAG (V) or CCoT (J)."""
    model_inp = rec.to_model_input_dict(allow_oracle=False)
    assert_no_forbidden_keys(model_inp)

    routed_branch, route_meta = route_question_type(
        model_inp["question"],
        model_inp.get("answer_choices"),
        router_mode=router_mode,
        task_type_hint=rec.task_type if router_mode == "oracle_task_type" else None,
    )

    if routed_branch == "V":
        pred, sub_audit = predict_record_biomedclip_crag(
            model=model,
            processor=processor,
            scorer=scorer,
            rec=rec,
            run_id=run_id,
            model_id=model_id,
            tau_low=tau_low,
            tau_high=tau_high,
            entropy_threshold=entropy_threshold,
            contrastive_alpha=contrastive_alpha,
            filter_joint_context=False,
            rendering_version=rendering_version,
            max_new_tokens_j=max_new_tokens_j,
        )
        sub_method = "BiomedCLIP-CRAG"
    else:
        pred, sub_audit = predict_record_ccot(
            model=model,
            processor=processor,
            rec=rec,
            run_id=run_id,
            model_id=model_id,
            max_sg_tokens=max_sg_tokens,
            max_new_tokens_j=max_new_tokens_j,
            sg_cache=sg_cache,
        )
        sub_method = "CCoT"

    audit = {
        "sample_id": rec.sample_id,
        "method": "Unified-Hybrid",
        "task_type": rec.task_type,
        "condition": rec.condition,
        "routed_branch": routed_branch,
        "routed_method": sub_method,
        "router_mode": route_meta["router_mode"],
        "router_reason": route_meta["router_reason"],
        "router_matches_task_type": (routed_branch == rec.task_type),
        "sub_audit": sub_audit,
    }
    return pred, audit
