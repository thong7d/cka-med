"""Method 1: Negation-Aware BiomedCLIP Filtering (from #30 Rethinking-MedRAG, MICCAI 2026).

Source paper:
  Yujoong Kim, Soopil Kim, Sion An, Sang Hyun Park,
  "Rethinking RAG: Mitigating Text-Driven Hallucinations via Feature-Level Retrieval Integration
  in Medical LVLMs", MICCAI 2026 (DOI: 10.1007/978-3-032-38062-3_50).

Adaptation for CKA-MedVQA (training-free inference-time module):
  Standard CLIP/BiomedCLIP assigns high similarity to both affirmed ("pleural effusion present")
  and negated ("no pleural effusion") medical statements. Following Sec. 2.1 of Rethinking-MedRAG:
    - Detect negated clinical statements via explicit medical negation patterns (NegEx-style).
    - Compute both raw similarity s(I, k_i) and polarity-adjusted affirmative counterpart score
      s(I, k_aff); flip/penalize negated notes whose affirmative form strongly matches the image
      (contradiction drop delta) or retain only notes passing visual polarity consistency >= tau.
"""

from __future__ import annotations

import re
import time
from typing import Any

from cka_med.inference.adaptive_gate import binary_entropy, compute_contrastive_logits
from cka_med.inference.methods.biomedclip_crag import CrossModalScorer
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
import torch.nn.functional as F


_NEGATION_RE = re.compile(
    r"\b(?:no|not|without|absent|absence of|negative for|free of|ruled? out|denies|no evidence of|unremarkable|normal)\b",
    flags=re.IGNORECASE,
)
_STRIP_NEG_RE = re.compile(
    r"\b(?:no evidence of|absence of|negative for|free of|without|absent|not|no)\s+",
    flags=re.IGNORECASE,
)


def is_negated_clinical_line(line: str) -> bool:
    return bool(_NEGATION_RE.search(str(line or "")))


def to_affirmative_counterpart(line: str) -> str:
    cleaned = _STRIP_NEG_RE.sub("", str(line or "")).strip(" -:;.,")
    return cleaned if cleaned else str(line or "").strip()


def filter_lines_negation_aware(
    *,
    image_path: str,
    context_text: str,
    scorer: CrossModalScorer,
    tau_sim: float = 0.44,
    neg_delta: float = 0.05,
) -> dict[str, Any]:
    """Negation-aware cross-modal filter inspired by Rethinking-MedRAG (MICCAI 2026)."""
    lines = [ln.strip() for ln in str(context_text or "").splitlines() if ln.strip()]
    if not lines:
        return {"kept_text": "", "kept_count": 0, "details": []}

    raw_sims = scorer.score_lines(image_path, lines)
    aff_lines = [to_affirmative_counterpart(ln) for ln in lines]
    aff_sims = scorer.score_lines(image_path, aff_lines)

    kept: list[str] = []
    details: list[dict[str, Any]] = []
    for ln, s_raw, s_aff in zip(lines, raw_sims, aff_sims):
        neg = is_negated_clinical_line(ln)
        if neg:
            # Flip polarity sign for negated finding when image supports affirmative pathology:
            # effective score penalizes negated note if affirmative pathology matches image better.
            eff_score = float(s_raw) - max(0.0, float(s_aff) - float(s_raw) + float(neg_delta))
            # If affirmative pathology clearly present (s_aff >= tau_sim), drop contradictory negation.
            keep = (eff_score >= float(tau_sim)) and (float(s_aff) < float(tau_sim))
        else:
            # Affirmative note: must pass tau_sim AND not be weaker than a negated framing by neg_delta.
            eff_score = float(s_raw)
            keep = eff_score >= float(tau_sim)

        if keep:
            kept.append(ln)
        details.append(
            {
                "note": ln,
                "is_negated": neg,
                "raw_sim": round(float(s_raw), 4),
                "aff_sim": round(float(s_aff), 4),
                "eff_score": round(float(eff_score), 4),
                "kept": keep,
            }
        )

    return {"kept_text": "\n".join(kept), "kept_count": len(kept), "details": details}


def predict_negation_biomedclip(
    *,
    model,
    processor,
    scorer: CrossModalScorer,
    rec: DataRecord,
    run_id: str,
    model_id: str,
    tau_sim: float = 0.44,
    neg_delta: float = 0.05,
    entropy_threshold: float = 0.35,
    contrastive_alpha: float = 1.0,
    retriever=None,
) -> tuple[PredictionRecord, dict[str, Any]]:
    t0 = time.perf_counter()
    model_inp = check_safe_record(rec)
    branch, route_meta = infer_auto_branch(model_inp)
    raw_k = str(model_inp.get("context_text") or "").strip()

    if branch == "V":
        tok_a, tok_b = get_binary_choice_token_ids(processor)
        prompt_k0, _ = render_prompt(model_inp, mode="B-N", rendering_version=rec.rendering_version)
        z_k0 = forward_choice_logits(
            model, processor, prompt_text=prompt_k0, image_path=rec.image_path,
            uses_image=True, choice_token_ids=[tok_a, tok_b],
        )
        h_k0 = binary_entropy(z_k0)

        if (not raw_k) or (entropy_threshold > 0.0 and h_k0 < float(entropy_threshold)):
            filt = {"kept_text": "", "kept_count": 0, "details": []}
            z_final = z_k0
            action = "SKIPPED_CONFIDENT_K0" if raw_k else "EMPTY"
        else:
            filt = filter_lines_negation_aware(
                image_path=rec.image_path,
                context_text=raw_k,
                scorer=scorer,
                tau_sim=tau_sim,
                neg_delta=neg_delta,
            )
            if not filt["kept_text"]:
                z_final = z_k0
                action = "FILTERED_ALL_NEG_AWARE"
            else:
                f_inp = dict(model_inp)
                f_inp["context_text"] = filt["kept_text"]
                prompt_kk, _ = render_prompt(f_inp, mode="B-P", rendering_version=rec.rendering_version)
                z_kk = forward_choice_logits(
                    model, processor, prompt_text=prompt_kk, image_path=rec.image_path,
                    uses_image=True, choice_token_ids=[tok_a, tok_b],
                )
                if contrastive_alpha != 0.0:
                    z_txt_kk = forward_choice_logits(
                        model, processor, prompt_text=prompt_kk, image_path=None,
                        uses_image=False, choice_token_ids=[tok_a, tok_b],
                    )
                    z_txt_k0 = forward_choice_logits(
                        model, processor, prompt_text=prompt_k0, image_path=None,
                        uses_image=False, choice_token_ids=[tok_a, tok_b],
                    )
                    z_final = compute_contrastive_logits(z_kk, z_txt_kk, z_txt_k0, alpha=contrastive_alpha)
                else:
                    z_final = z_kk
                action = "KEPT_NEG_AWARE"

        probs = F.softmax(z_final, dim=-1)
        p_yes, p_no = float(probs[0].item()), float(probs[1].item())
        raw_out = "A" if p_yes >= p_no else "B"
        scores: dict[str, float] | None = {"yes": p_yes, "no": p_no}
        audit = {
            "sample_id": rec.sample_id,
            "method": "negation_biomedclip",
            "routed_branch": branch,
            "router_reason": route_meta["router_reason"],
            "entropy_k0": round(h_k0, 4),
            "action": action,
            "filter": filt,
        }
    else:
        ctx = raw_k
        if raw_k and retriever is not None:
            rag_txt, _ = retriever.retrieve_context_text(model_inp["question"], top_k=3, image_path=rec.image_path, visual_scorer=scorer)
            ctx = "\n".join(x for x in [raw_k, rag_txt] if x.strip())
        raw_out, scores, _ = score_binary_or_mcq_record(
            model=model, processor=processor, model_inp=model_inp, rec=rec,
            routed_branch=branch, context_text=ctx, prompt_mode="B-R",
        )
        audit = {
            "sample_id": rec.sample_id,
            "method": "negation_biomedclip",
            "routed_branch": branch,
            "router_reason": route_meta["router_reason"],
            "action": "JOINT_PASSTHROUGH",
        }

    pred = make_prediction_record(
        rec=rec, run_id=run_id, model_id=model_id, raw_output=raw_out,
        routed_branch=branch, label_scores=scores, elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )
    return pred, audit
