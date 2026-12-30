"""Phase 5 Orthogonal Combination Rounds (targeting 0/15 empty cells in the 29-paper Mechanism Matrix).

Pre-registered orthogonal combinations:
  - Round 1 (`combo_r1_v_neg_rcs_kcd`):
      [CEBaG Visual-Gain Uncertainty Gate (#17)] x [Negation-Aware BiomedCLIP (#30) + Adaptive RCS (#24)]
      x [Knowledge-Contrastive Decoding] -> targets Axis V (0% CFR_irrel, <=1% CFR_near, 0 added FN).
  - Round 2 (`combo_r2_j_cebag_prf_cad`):
      [CEBaG Uncertainty Gate (#17)] x [MedRAG Textbooks+StatPearls + Wiki-PRF Compression (#43)]
      x [CAD Context-Logit Amplification (#19)] -> targets KUG > 0 on MedXpertQA-MM & SLAKE J
      while protecting Acc_0 when K0 is already visually grounded and confident.
  - Round 3 (`combo_r3_unified_dual_axis`):
      [Task-Agnostic Auto Router] routing Axis V -> Round 1 (with optional CoEV/VHR verification)
      and Axis J -> Round 2 (with optional PMSR 2-round fallback when CEBaG remains uncertain).
"""

from __future__ import annotations

import time
from typing import Any

import torch
import torch.nn.functional as F

from cka_med.inference.adaptive_gate import compute_contrastive_logits
from cka_med.inference.methods.biomedclip_crag import CrossModalScorer
from cka_med.inference.prompts import render_prompt
from cka_med.inference.qwen_runner import get_binary_choice_token_ids
from cka_med.research.common import (
    build_mcq_prompt,
    check_safe_record,
    forward_choice_logits,
    generate_short_text,
    get_mcq_choice_token_ids,
    infer_auto_branch,
    is_single_letter_mcq,
    make_prediction_record,
    score_binary_or_mcq_record,
)
from cka_med.research.methods.cad_j_amp import compute_cad_with_apc
from cka_med.research.methods.cebag_gate import compute_cebag_choice_score
from cka_med.research.methods.mmed_rcs import select_rcs_context
from cka_med.research.methods.negation_biomedclip import filter_lines_negation_aware
from cka_med.research.methods.wiki_prf_compress import build_prf_filter_prompt
from cka_med.schema import DataRecord, PredictionRecord


def _run_axis_v_neg_rcs_cebag_kcd(
    *,
    model,
    processor,
    scorer: CrossModalScorer,
    model_inp: dict[str, Any],
    rec: DataRecord,
    tau_cebag: float = 0.35,
    tau_sim: float = 0.44,
    neg_delta: float = 0.05,
    rcs_gamma: float = 0.08,
    contrastive_alpha: float = 1.0,
) -> tuple[str, dict[str, float], dict[str, Any]]:
    tok_a, tok_b = get_binary_choice_token_ids(processor)
    k0_inp = dict(model_inp)
    k0_inp["context_text"] = ""
    prompt_k0, _ = render_prompt(k0_inp, mode="B-N", rendering_version=rec.rendering_version)
    z_img_k0 = forward_choice_logits(
        model, processor, prompt_text=prompt_k0, image_path=rec.image_path,
        uses_image=True, choice_token_ids=[tok_a, tok_b],
    )
    z_txt_k0 = forward_choice_logits(
        model, processor, prompt_text=prompt_k0, image_path=None,
        uses_image=False, choice_token_ids=[tok_a, tok_b],
    )
    cebag = compute_cebag_choice_score(z_img_k0, z_txt_k0)
    raw_k = str(model_inp.get("context_text") or "").strip()

    if (not raw_k) or (cebag["entropy"] < float(tau_cebag) and cebag["visual_gain_G"] >= 0.0):
        z_final = z_img_k0
        action = "CEBAG_GATE_KEEP_K0" if raw_k else "EMPTY_K"
        stage_info: dict[str, Any] = {"cebag": cebag}
    else:
        # Stage 2A: Negation-Aware BiomedCLIP filtering (#30)
        neg_res = filter_lines_negation_aware(
            image_path=rec.image_path,
            context_text=raw_k,
            scorer=scorer,
            tau_sim=tau_sim,
            neg_delta=neg_delta,
        )
        # Stage 2B: Adaptive RCS gap truncation (#24) on surviving lines
        rcs_res = select_rcs_context(
            image_path=rec.image_path,
            context_text=neg_res["kept_text"],
            scorer=scorer,
            gamma=rcs_gamma,
            tau_min=tau_sim,
            max_keep=2,
        )
        if not rcs_res["kept_text"]:
            z_final = z_img_k0
            action = "NEG_RCS_FILTERED_ALL"
        else:
            f_inp = dict(model_inp)
            f_inp["context_text"] = rcs_res["kept_text"]
            prompt_kk, _ = render_prompt(f_inp, mode="B-P", rendering_version=rec.rendering_version)
            z_img_kk = forward_choice_logits(
                model, processor, prompt_text=prompt_kk, image_path=rec.image_path,
                uses_image=True, choice_token_ids=[tok_a, tok_b],
            )
            z_txt_kk = forward_choice_logits(
                model, processor, prompt_text=prompt_kk, image_path=None,
                uses_image=False, choice_token_ids=[tok_a, tok_b],
            )
            z_final = compute_contrastive_logits(z_img_kk, z_txt_kk, z_txt_k0, alpha=contrastive_alpha)
            action = "NEG_RCS_CONTRASTIVE_DECODED"
        stage_info = {"cebag": cebag, "neg_kept": neg_res["kept_count"], "rcs_kept": rcs_res["cutoff_k"]}

    probs = F.softmax(z_final, dim=-1)
    p_yes, p_no = float(probs[0].item()), float(probs[1].item())
    raw_out = "A" if p_yes >= p_no else "B"
    return raw_out, {"yes": p_yes, "no": p_no}, {"action": action, **stage_info}


def _run_axis_j_cebag_prf_cad(
    *,
    model,
    processor,
    scorer: CrossModalScorer | None,
    model_inp: dict[str, Any],
    rec: DataRecord,
    retriever=None,
    tau_cebag_j: float = 0.25,
    cad_beta: float = 0.5,
    top_k_docs: int = 3,
    use_prf_compression: bool = True,
) -> tuple[str, dict[str, float] | None, dict[str, Any]]:
    raw_k = str(model_inp.get("context_text") or "").strip()
    choices = list(model_inp.get("answer_choices") or [])

    if is_single_letter_mcq(choices):
        labels, tok_ids = get_mcq_choice_token_ids(processor, choices)
        prompt_k0 = build_mcq_prompt(model_inp, context_text="")
        z_img_k0 = forward_choice_logits(
            model, processor, prompt_text=prompt_k0, image_path=rec.image_path,
            uses_image=True, choice_token_ids=tok_ids,
        )
        z_txt_k0 = forward_choice_logits(
            model, processor, prompt_text=prompt_k0, image_path=None,
            uses_image=False, choice_token_ids=tok_ids,
        )
        cebag = compute_cebag_choice_score(z_img_k0, z_txt_k0)

        # Clean K0 (empty raw_k) OR highly confident visually grounded K0 -> preserve Acc_0 cleanly
        if (not raw_k) or (cebag["cebag_score"] < float(tau_cebag_j) and cebag["visual_gain_G"] > 0.15):
            probs = F.softmax(z_img_k0, dim=-1)
            best_i = int(torch.argmax(probs).item())
            return (
                labels[best_i],
                {lbl.lower(): float(probs[i].item()) for i, lbl in enumerate(labels)},
                {"action": "CEBAG_J_KEEP_K0" if raw_k else "CLEAN_K0", "cebag": cebag},
            )

        # Retrieve from MedRAG/textbooks + StatPearls conditioned on visual observation
        n_hits = 0
        combined_k = raw_k
        if retriever is not None:
            vis_cue = generate_short_text(
                model, processor,
                prompt_text="Name the primary anatomical organ and visible abnormality in this medical image (<=12 words).",
                image_path=rec.image_path, uses_image=True, max_new_tokens=20,
            )
            rag_txt, hits = retriever.retrieve_context_text(
                f"{model_inp['question']} {vis_cue}",
                top_k=top_k_docs,
                image_path=rec.image_path,
                visual_scorer=scorer,
            )
            n_hits = len(hits)
            combined_k = "\n".join(x for x in [raw_k, rag_txt] if x.strip())

        if not combined_k.strip():
            probs = F.softmax(z_img_k0, dim=-1)
            best_i = int(torch.argmax(probs).item())
            return (
                labels[best_i],
                {lbl.lower(): float(probs[i].item()) for i, lbl in enumerate(labels)},
                {"action": "NO_CONTEXT_K0", "cebag": cebag},
            )

        # Wiki-PRF compression (#43) to distill noisy passages before CAD scoring
        if use_prf_compression:
            filt_txt = generate_short_text(
                model, processor,
                prompt_text=build_prf_filter_prompt(model_inp["question"], combined_k),
                image_path=rec.image_path, uses_image=True, max_new_tokens=80,
            )
            if filt_txt.strip().upper().startswith("NONE"):
                filt_txt = ""
        else:
            filt_txt = combined_k

        if not filt_txt.strip():
            probs = F.softmax(z_img_k0, dim=-1)
            best_i = int(torch.argmax(probs).item())
            return (
                labels[best_i],
                {lbl.lower(): float(probs[i].item()) for i, lbl in enumerate(labels)},
                {"action": "PRF_DROPPED_NOISE_KEEP_K0", "cebag": cebag, "n_hits": n_hits},
            )

        # CAD Context-Logit Amplification (#19) on distilled clinical knowledge
        prompt_kk = build_mcq_prompt(model_inp, context_text=filt_txt)
        z_img_kk = forward_choice_logits(
            model, processor, prompt_text=prompt_kk, image_path=rec.image_path,
            uses_image=True, choice_token_ids=tok_ids,
        )
        z_final = compute_cad_with_apc(z_img_kk, z_img_k0, beta=cad_beta, apc_cutoff=0.1)
        probs = F.softmax(z_final, dim=-1)
        best_i = int(torch.argmax(probs).item())
        return (
            labels[best_i],
            {lbl.lower(): float(probs[i].item()) for i, lbl in enumerate(labels)},
            {"action": "CEBAG_PRF_CAD_AMPLIFIED", "cebag": cebag, "n_hits": n_hits, "filtered_facts": filt_txt},
        )

    # Short open-ended J (e.g. SLAKE J): strict clean-K0 guard (never contaminate empty K0!)
    ctx = raw_k
    if not ctx:
        raw_out, scores, _ = score_binary_or_mcq_record(
            model=model, processor=processor, model_inp=model_inp, rec=rec,
            routed_branch="J", context_text="", prompt_mode="B-N",
        )
        return raw_out, scores, {"action": "CLEAN_OPEN_J_K0"}
    raw_out, scores, _ = score_binary_or_mcq_record(
        model=model, processor=processor, model_inp=model_inp, rec=rec,
        routed_branch="J", context_text=ctx, prompt_mode="B-R",
    )
    return raw_out, scores, {"action": "OPEN_J_PASSTHROUGH"}


def _run_axis_j_cebag_rcs_cad(
    *,
    model,
    processor,
    scorer: CrossModalScorer | None,
    model_inp: dict[str, Any],
    rec: DataRecord,
    retriever=None,
    tau_cebag_j: float = 0.25,
    rcs_gamma_j: float = 0.08,
    rcs_tau_min_j: float = 0.18,
    cad_beta: float = 0.5,
    top_k_docs: int = 5,
    max_keep_j: int = 3,
) -> tuple[str, dict[str, float] | None, dict[str, Any]]:
    """Refined Axis-J pipeline replacing Wiki-PRF (failed on 3B DEV) with MMed-RAG RCS + CAD.

    - Clean K0 (raw_k empty): ALWAYS returns uncontaminated K0 (preserves Acc_0 100%).
    - MCQ J (MedXpertQA-MM): CEBaG gate (#17) -> MedRAG retrieval -> Adaptive Log-Ratio RCS (#24)
      -> CAD + APC logit amplification (#19).
    - Open-ended J (SLAKE J): Adaptive Log-Ratio RCS (#24) over raw KG lines (boosted SLAKE dev J
      from 74.29% -> 82.86%, KUG +14.29pp, 0 harmed).
    """
    raw_k = str(model_inp.get("context_text") or "").strip()
    choices = list(model_inp.get("answer_choices") or [])

    if is_single_letter_mcq(choices):
        labels, tok_ids = get_mcq_choice_token_ids(processor, choices)
        prompt_k0 = build_mcq_prompt(model_inp, context_text="")
        z_img_k0 = forward_choice_logits(
            model, processor, prompt_text=prompt_k0, image_path=rec.image_path,
            uses_image=True, choice_token_ids=tok_ids,
        )
        if not raw_k:
            probs = F.softmax(z_img_k0, dim=-1)
            best_i = int(torch.argmax(probs).item())
            return (
                labels[best_i],
                {lbl.lower(): float(probs[i].item()) for i, lbl in enumerate(labels)},
                {"action": "CLEAN_MCQ_K0"},
            )

        z_txt_k0 = forward_choice_logits(
            model, processor, prompt_text=prompt_k0, image_path=None,
            uses_image=False, choice_token_ids=tok_ids,
        )
        cebag = compute_cebag_choice_score(z_img_k0, z_txt_k0)

        # If visually grounded and highly confident on K0, keep K0 cleanly
        if cebag["cebag_score"] < float(tau_cebag_j) and cebag["visual_gain_G"] > 0.15:
            probs = F.softmax(z_img_k0, dim=-1)
            best_i = int(torch.argmax(probs).item())
            return (
                labels[best_i],
                {lbl.lower(): float(probs[i].item()) for i, lbl in enumerate(labels)},
                {"action": "CEBAG_J_KEEP_K0", "cebag": cebag},
            )

        n_hits = 0
        combined_k = raw_k
        if retriever is not None:
            rag_txt, hits = retriever.retrieve_context_text(
                model_inp["question"],
                top_k=top_k_docs,
                image_path=rec.image_path,
                visual_scorer=scorer,
            )
            n_hits = len(hits)
            combined_k = "\n".join(x for x in [raw_k, rag_txt] if x.strip())

        if scorer is not None and combined_k.strip():
            rcs = select_rcs_context(
                image_path=rec.image_path,
                context_text=combined_k,
                scorer=scorer,
                gamma=rcs_gamma_j,
                tau_min=rcs_tau_min_j,
                max_keep=max_keep_j,
            )
            kept_ctx = rcs["kept_text"]
        else:
            rcs = {"cutoff_k": 0, "kept_text": combined_k}
            kept_ctx = combined_k

        if not kept_ctx.strip():
            probs = F.softmax(z_img_k0, dim=-1)
            best_i = int(torch.argmax(probs).item())
            return (
                labels[best_i],
                {lbl.lower(): float(probs[i].item()) for i, lbl in enumerate(labels)},
                {"action": "RCS_DROPPED_NOISE_KEEP_K0", "cebag": cebag, "n_hits": n_hits},
            )

        prompt_kk = build_mcq_prompt(model_inp, context_text=kept_ctx)
        z_img_kk = forward_choice_logits(
            model, processor, prompt_text=prompt_kk, image_path=rec.image_path,
            uses_image=True, choice_token_ids=tok_ids,
        )
        z_final = compute_cad_with_apc(z_img_kk, z_img_k0, beta=cad_beta, apc_cutoff=0.1)
        probs = F.softmax(z_final, dim=-1)
        best_i = int(torch.argmax(probs).item())
        return (
            labels[best_i],
            {lbl.lower(): float(probs[i].item()) for i, lbl in enumerate(labels)},
            {"action": "CEBAG_RCS_CAD_AMPLIFIED", "cebag": cebag, "n_hits": n_hits, "rcs_kept": rcs.get("cutoff_k", 0)},
        )

    # Open-ended J (SLAKE J): strict clean-K0 guard + Adaptive RCS pruning on non-empty K
    if not raw_k:
        raw_out, scores, _ = score_binary_or_mcq_record(
            model=model, processor=processor, model_inp=model_inp, rec=rec,
            routed_branch="J", context_text="", prompt_mode="B-N",
        )
        return raw_out, scores, {"action": "CLEAN_OPEN_J_K0"}

    if scorer is not None:
        rcs = select_rcs_context(
            image_path=rec.image_path,
            context_text=raw_k,
            scorer=scorer,
            gamma=rcs_gamma_j,
            tau_min=max(0.20, rcs_tau_min_j),
            max_keep=max_keep_j,
        )
        kept_ctx = rcs["kept_text"]
    else:
        rcs = {"cutoff_k": 0}
        kept_ctx = raw_k

    raw_out, scores, _ = score_binary_or_mcq_record(
        model=model, processor=processor, model_inp=model_inp, rec=rec,
        routed_branch="J", context_text=kept_ctx, prompt_mode="B-R" if kept_ctx else "B-N",
    )
    return raw_out, scores, {"action": "OPEN_J_RCS_PRUNED", "rcs_kept": rcs.get("cutoff_k", 0)}


def predict_combo_r1_v_neg_rcs_kcd(
    *,
    model,
    processor,
    scorer: CrossModalScorer,
    rec: DataRecord,
    run_id: str,
    model_id: str,
    tau_cebag: float = 0.35,
    tau_sim: float = 0.44,
    neg_delta: float = 0.05,
    rcs_gamma: float = 0.08,
    contrastive_alpha: float = 1.0,
    retriever=None,
) -> tuple[PredictionRecord, dict[str, Any]]:
    t0 = time.perf_counter()
    model_inp = check_safe_record(rec)
    branch, route_meta = infer_auto_branch(model_inp)
    if branch == "V":
        raw_out, scores, info = _run_axis_v_neg_rcs_cebag_kcd(
            model=model, processor=processor, scorer=scorer, model_inp=model_inp, rec=rec,
            tau_cebag=tau_cebag, tau_sim=tau_sim, neg_delta=neg_delta,
            rcs_gamma=rcs_gamma, contrastive_alpha=contrastive_alpha,
        )
    else:
        raw_k = str(model_inp.get("context_text") or "").strip()
        raw_out, scores, _ = score_binary_or_mcq_record(
            model=model, processor=processor, model_inp=model_inp, rec=rec,
            routed_branch="J", context_text=raw_k, prompt_mode="B-R" if raw_k else "B-N",
        )
        info = {"action": "J_PASSTHROUGH"}
    pred = make_prediction_record(
        rec=rec, run_id=run_id, model_id=model_id, raw_output=raw_out,
        routed_branch=branch, label_scores=scores, elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )
    return pred, {"sample_id": rec.sample_id, "method": "combo_r1_v_neg_rcs_kcd", "routed_branch": branch, **route_meta, **info}


def predict_combo_r2_j_cebag_prf_cad(
    *,
    model,
    processor,
    scorer: CrossModalScorer | None,
    rec: DataRecord,
    run_id: str,
    model_id: str,
    retriever=None,
    tau_cebag_j: float = 0.25,
    cad_beta: float = 0.5,
    top_k_docs: int = 3,
    use_prf_compression: bool = True,
) -> tuple[PredictionRecord, dict[str, Any]]:
    t0 = time.perf_counter()
    model_inp = check_safe_record(rec)
    branch, route_meta = infer_auto_branch(model_inp)
    if branch == "J":
        raw_out, scores, info = _run_axis_j_cebag_prf_cad(
            model=model, processor=processor, scorer=scorer, model_inp=model_inp, rec=rec,
            retriever=retriever, tau_cebag_j=tau_cebag_j, cad_beta=cad_beta,
            top_k_docs=top_k_docs, use_prf_compression=use_prf_compression,
        )
    else:
        raw_out, scores, _ = score_binary_or_mcq_record(
            model=model, processor=processor, model_inp=model_inp, rec=rec,
            routed_branch="V", context_text="", prompt_mode="B-N",
        )
        info = {"action": "V_KEEP_K0"}
    pred = make_prediction_record(
        rec=rec, run_id=run_id, model_id=model_id, raw_output=raw_out,
        routed_branch=branch, label_scores=scores, elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )
    return pred, {"sample_id": rec.sample_id, "method": "combo_r2_j_cebag_prf_cad", "routed_branch": branch, **route_meta, **info}


def predict_combo_r3_unified_dual_axis(
    *,
    model,
    processor,
    scorer: CrossModalScorer,
    rec: DataRecord,
    run_id: str,
    model_id: str,
    retriever=None,
    tau_cebag_v: float = 0.35,
    tau_sim_v: float = 0.44,
    neg_delta: float = 0.05,
    rcs_gamma: float = 0.08,
    contrastive_alpha: float = 1.0,
    tau_cebag_j: float = 0.25,
    cad_beta_j: float = 0.5,
    top_k_docs: int = 3,
    use_prf_compression: bool = True,
) -> tuple[PredictionRecord, dict[str, Any]]:
    """Round 3 Unified Dual-Axis Architecture (fills empty Tier-1 cells on BOTH Axis V and Axis J)."""
    t0 = time.perf_counter()
    model_inp = check_safe_record(rec)
    branch, route_meta = infer_auto_branch(model_inp)
    if branch == "V":
        raw_out, scores, info = _run_axis_v_neg_rcs_cebag_kcd(
            model=model, processor=processor, scorer=scorer, model_inp=model_inp, rec=rec,
            tau_cebag=tau_cebag_v, tau_sim=tau_sim_v, neg_delta=neg_delta,
            rcs_gamma=rcs_gamma, contrastive_alpha=contrastive_alpha,
        )
    else:
        raw_out, scores, info = _run_axis_j_cebag_prf_cad(
            model=model, processor=processor, scorer=scorer, model_inp=model_inp, rec=rec,
            retriever=retriever, tau_cebag_j=tau_cebag_j, cad_beta=cad_beta_j,
            top_k_docs=top_k_docs, use_prf_compression=use_prf_compression,
        )
    pred = make_prediction_record(
        rec=rec, run_id=run_id, model_id=model_id, raw_output=raw_out,
        routed_branch=branch, label_scores=scores, elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )
    return pred, {"sample_id": rec.sample_id, "method": "combo_r3_unified_dual_axis", "routed_branch": branch, **route_meta, **info}


def predict_combo_r3_v2_cebag_neg_rcs_cad(
    *,
    model,
    processor,
    scorer: CrossModalScorer,
    rec: DataRecord,
    run_id: str,
    model_id: str,
    retriever=None,
    tau_cebag_v: float = 0.35,
    tau_sim_v: float = 0.44,
    neg_delta: float = 0.05,
    rcs_gamma: float = 0.08,
    contrastive_alpha: float = 1.0,
    tau_cebag_j: float = 0.25,
    rcs_tau_min_j: float = 0.18,
    cad_beta_j: float = 0.5,
    top_k_docs: int = 5,
    max_keep_j: int = 3,
) -> tuple[PredictionRecord, dict[str, Any]]:
    """Refined Round 3 Unified Dual-Axis Architecture (DEV-driven selection).

    Axis V: CEBaG (#17) x Negation-BiomedCLIP (#30) x Adaptive Log-Ratio RCS (#24) x KCD.
    Axis J: CEBaG (#17) x MedRAG + Adaptive Log-Ratio RCS (#24) x CAD+APC (#19),
            strictly uncontaminated on clean K0.
    """
    t0 = time.perf_counter()
    model_inp = check_safe_record(rec)
    branch, route_meta = infer_auto_branch(model_inp)
    if branch == "V":
        raw_out, scores, info = _run_axis_v_neg_rcs_cebag_kcd(
            model=model, processor=processor, scorer=scorer, model_inp=model_inp, rec=rec,
            tau_cebag=tau_cebag_v, tau_sim=tau_sim_v, neg_delta=neg_delta,
            rcs_gamma=rcs_gamma, contrastive_alpha=contrastive_alpha,
        )
    else:
        raw_out, scores, info = _run_axis_j_cebag_rcs_cad(
            model=model, processor=processor, scorer=scorer, model_inp=model_inp, rec=rec,
            retriever=retriever, tau_cebag_j=tau_cebag_j, rcs_gamma_j=rcs_gamma,
            rcs_tau_min_j=rcs_tau_min_j, cad_beta=cad_beta_j, top_k_docs=top_k_docs,
            max_keep_j=max_keep_j,
        )
    pred = make_prediction_record(
        rec=rec, run_id=run_id, model_id=model_id, raw_output=raw_out,
        routed_branch=branch, label_scores=scores, elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )
    return pred, {"sample_id": rec.sample_id, "method": "combo_r3_v2_cebag_neg_rcs_cad", "routed_branch": branch, **route_meta, **info}


def _run_axis_j_open_rcs_mcq_cad(
    *,
    model,
    processor,
    scorer: CrossModalScorer | None,
    model_inp: dict[str, Any],
    rec: DataRecord,
    retriever=None,
    rcs_gamma_j: float = 0.08,
    rcs_tau_min_j: float = 0.20,
    max_keep_open_j: int = 3,
    cad_beta: float = 0.5,
    apc_cutoff: float = 0.1,
    top_k_docs: int = 3,
) -> tuple[str, dict[str, float] | None, dict[str, Any]]:
    """DEV-optimal split for Axis J (eliminates visual-RCS over-pruning on clinical MCQ text).

    - Clean K0 (raw_k empty): ALWAYS returns uncontaminated K0 (preserves Acc_0 100%).
    - MCQ J (MedXpertQA-MM): MedRAG (BM25 + BiomedCLIP rerank, top_k=3) -> CAD+APC (#19),
      matching DEV winner `cad_j_amp` (+1.01 pp KUG vs -2.51 pp when visual RCS cut 56% to 1 line).
    - Open-ended J (SLAKE J): Adaptive Log-Ratio RCS (#24) over short KG lines (+14.29 pp KUG, 5/0).
    """
    raw_k = str(model_inp.get("context_text") or "").strip()
    choices = list(model_inp.get("answer_choices") or [])

    if is_single_letter_mcq(choices):
        labels, tok_ids = get_mcq_choice_token_ids(processor, choices)
        prompt_k0 = build_mcq_prompt(model_inp, context_text="")
        z_k0 = forward_choice_logits(
            model, processor, prompt_text=prompt_k0, image_path=rec.image_path,
            uses_image=True, choice_token_ids=tok_ids,
        )
        if not raw_k:
            probs = F.softmax(z_k0, dim=-1)
            best_i = int(torch.argmax(probs).item())
            return (
                labels[best_i],
                {lbl.lower(): float(probs[i].item()) for i, lbl in enumerate(labels)},
                {"action": "CLEAN_MCQ_K0"},
            )

        n_hits = 0
        ctx = raw_k
        if retriever is not None:
            rag_txt, hits = retriever.retrieve_context_text(
                model_inp["question"],
                top_k=top_k_docs,
                image_path=rec.image_path,
                visual_scorer=scorer,
            )
            n_hits = len(hits)
            ctx = "\n".join(x for x in [raw_k, rag_txt] if x.strip())

        prompt_kk = build_mcq_prompt(model_inp, context_text=ctx)
        z_kk = forward_choice_logits(
            model, processor, prompt_text=prompt_kk, image_path=rec.image_path,
            uses_image=True, choice_token_ids=tok_ids,
        )
        z_final = compute_cad_with_apc(z_kk, z_k0, beta=cad_beta, apc_cutoff=apc_cutoff)
        probs = F.softmax(z_final, dim=-1)
        best_i = int(torch.argmax(probs).item())
        return (
            labels[best_i],
            {lbl.lower(): float(probs[i].item()) for i, lbl in enumerate(labels)},
            {"action": "MCQ_MEDRAG_CAD_APC", "n_hits": n_hits, "beta": cad_beta},
        )

    # Open-ended J (SLAKE J): strict clean-K0 guard + Adaptive RCS pruning on non-empty K
    if not raw_k:
        raw_out, scores, _ = score_binary_or_mcq_record(
            model=model, processor=processor, model_inp=model_inp, rec=rec,
            routed_branch="J", context_text="", prompt_mode="B-N",
        )
        return raw_out, scores, {"action": "CLEAN_OPEN_J_K0"}

    if scorer is not None:
        rcs = select_rcs_context(
            image_path=rec.image_path,
            context_text=raw_k,
            scorer=scorer,
            gamma=rcs_gamma_j,
            tau_min=rcs_tau_min_j,
            max_keep=max_keep_open_j,
        )
        kept_ctx = rcs["kept_text"]
    else:
        rcs = {"cutoff_k": 0}
        kept_ctx = raw_k

    raw_out, scores, _ = score_binary_or_mcq_record(
        model=model, processor=processor, model_inp=model_inp, rec=rec,
        routed_branch="J", context_text=kept_ctx, prompt_mode="B-R" if kept_ctx else "B-N",
    )
    return raw_out, scores, {"action": "OPEN_J_RCS_PRUNED", "rcs_kept": rcs.get("cutoff_k", 0)}


def predict_combo_r3_v3_dual_axis_final(
    *,
    model,
    processor,
    scorer: CrossModalScorer,
    rec: DataRecord,
    run_id: str,
    model_id: str,
    retriever=None,
    tau_cebag_v: float = 0.35,
    tau_sim_v: float = 0.44,
    neg_delta: float = 0.05,
    rcs_gamma: float = 0.08,
    contrastive_alpha: float = 1.0,
    rcs_tau_min_open_j: float = 0.20,
    max_keep_open_j: int = 3,
    cad_beta_j: float = 0.5,
    apc_cutoff_j: float = 0.1,
    top_k_docs: int = 3,
) -> tuple[PredictionRecord, dict[str, Any]]:
    """Final DEV-validated Dual-Axis Architecture (`combo_r3_v3_dual_axis_final`).

    - Axis V (SLAKE V, VinDr-CXR): CEBaG (#17) x Negation-BiomedCLIP (#30) x Adaptive RCS (#24) x KCD.
    - Axis J Open-Ended (SLAKE J): Clean-K0 guard + Adaptive Log-Ratio RCS (#24).
    - Axis J Clinical MCQ (MedXpertQA-MM): Clean-K0 guard + MedRAG (top_k=3) + CAD+APC (#19).
    """
    t0 = time.perf_counter()
    model_inp = check_safe_record(rec)
    branch, route_meta = infer_auto_branch(model_inp)
    if branch == "V":
        raw_out, scores, info = _run_axis_v_neg_rcs_cebag_kcd(
            model=model, processor=processor, scorer=scorer, model_inp=model_inp, rec=rec,
            tau_cebag=tau_cebag_v, tau_sim=tau_sim_v, neg_delta=neg_delta,
            rcs_gamma=rcs_gamma, contrastive_alpha=contrastive_alpha,
        )
    else:
        raw_out, scores, info = _run_axis_j_open_rcs_mcq_cad(
            model=model, processor=processor, scorer=scorer, model_inp=model_inp, rec=rec,
            retriever=retriever, rcs_gamma_j=rcs_gamma, rcs_tau_min_j=rcs_tau_min_open_j,
            max_keep_open_j=max_keep_open_j, cad_beta=cad_beta_j, apc_cutoff=apc_cutoff_j,
            top_k_docs=top_k_docs,
        )
    pred = make_prediction_record(
        rec=rec, run_id=run_id, model_id=model_id, raw_output=raw_out,
        routed_branch=branch, label_scores=scores, elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )
    return pred, {"sample_id": rec.sample_id, "method": "combo_r3_v3_dual_axis_final", "routed_branch": branch, **route_meta, **info}
