"""Method 8: Context-Aware Logit Amplification for Axis J — CAD-J (from #19 CAD, NAACL 2024).

Source paper:
  Weijia Shi, Xiaochuang Han, Mike Lewis, Yulia Tsvetkov, Luke Zettlemoyer, Wen-tau Yih,
  "Trusting Your Evidence: Hallucinate Less with Context-Aware Decoding", NAACL 2024
  (https://aclanthology.org/2024.naacl-short.69/).

Motivation in CKA-MedVQA:
  In prior experiments, CAD was implemented in vcd_cad.py with `cad_beta_j=0.0` (never enabled!).
  On Axis J (MedXpertQA-MM + MedRAG/textbooks & StatPearls), small 3B VLMs often ignore helpful
  retrieved pathology knowledge and fall back to parametric guessing (~21%).
  CAD-J applies contrastive logit amplification strictly on Axis J:
      z_cad = (1 + beta) * z(I, q, K_rag) - beta * z(I, q, K0)
  with Adaptive Plausibility Constraint (APC) so implausible distractors are not boosted,
  while leaving Axis V protected (never amplifying unverified context on V!).
"""

from __future__ import annotations

import time
from typing import Any

import torch
import torch.nn.functional as F

from cka_med.inference.methods.vcd_cad import compute_cad_logits
from cka_med.research.common import (
    build_mcq_prompt,
    check_safe_record,
    forward_choice_logits,
    get_mcq_choice_token_ids,
    infer_auto_branch,
    is_single_letter_mcq,
    make_prediction_record,
    score_binary_or_mcq_record,
)
from cka_med.schema import DataRecord, PredictionRecord


def compute_cad_with_apc(
    z_with_ctx: torch.Tensor,
    z_no_ctx: torch.Tensor,
    *,
    beta: float = 0.5,
    apc_cutoff: float = 0.1,
) -> torch.Tensor:
    z_cad = compute_cad_logits(z_with_ctx, z_no_ctx, beta=beta)
    if float(apc_cutoff) > 0.0:
        probs_ctx = F.softmax(z_with_ctx.float(), dim=-1)
        thresh = float(apc_cutoff) * probs_ctx.max()
        keep = probs_ctx >= thresh
        if torch.any(keep):
            z_cad = torch.where(keep, z_cad, torch.full_like(z_cad, float("-inf")))
    return z_cad


def predict_cad_j_amp(
    *,
    model,
    processor,
    scorer=None,
    rec: DataRecord,
    run_id: str,
    model_id: str,
    beta: float = 0.5,
    apc_cutoff: float = 0.1,
    retriever=None,
    top_k_docs: int = 3,
) -> tuple[PredictionRecord, dict[str, Any]]:
    t0 = time.perf_counter()
    model_inp = check_safe_record(rec)
    branch, route_meta = infer_auto_branch(model_inp)
    raw_k = str(model_inp.get("context_text") or "").strip()

    if branch == "V":
        # Never amplify external text on visual-only V (preserves clean Acc_0!)
        raw_out, scores, _ = score_binary_or_mcq_record(
            model=model, processor=processor, model_inp=model_inp, rec=rec,
            routed_branch="V", context_text="", prompt_mode="B-N",
        )
        audit = {
            "sample_id": rec.sample_id,
            "method": "cad_j_amp",
            "routed_branch": "V",
            "router_reason": route_meta["router_reason"],
            "action": "SKIP_V_KEEP_K0",
        }
    else:
        rag_hits: list[dict[str, Any]] = []
        ctx = raw_k
        if raw_k and retriever is not None:
            rag_txt, rag_hits = retriever.retrieve_context_text(
                model_inp["question"], top_k=top_k_docs, image_path=rec.image_path, visual_scorer=scorer
            )
            ctx = "\n".join(x for x in [raw_k, rag_txt] if x.strip())

        choices = list(model_inp.get("answer_choices") or [])
        if is_single_letter_mcq(choices) and ctx:
            labels, tok_ids = get_mcq_choice_token_ids(processor, choices)
            prompt_k0 = build_mcq_prompt(model_inp, context_text="")
            prompt_kk = build_mcq_prompt(model_inp, context_text=ctx)
            z_k0 = forward_choice_logits(
                model, processor, prompt_text=prompt_k0, image_path=rec.image_path,
                uses_image=True, choice_token_ids=tok_ids,
            )
            z_kk = forward_choice_logits(
                model, processor, prompt_text=prompt_kk, image_path=rec.image_path,
                uses_image=True, choice_token_ids=tok_ids,
            )
            z_final = compute_cad_with_apc(z_kk, z_k0, beta=beta, apc_cutoff=apc_cutoff)
            probs = F.softmax(z_final, dim=-1)
            best_i = int(torch.argmax(probs).item())
            raw_out = labels[best_i]
            scores = {lbl.lower(): float(probs[i].item()) for i, lbl in enumerate(labels)}
            action = "CAD_MCQ_AMPLIFIED"
        else:
            raw_out, scores, _ = score_binary_or_mcq_record(
                model=model, processor=processor, model_inp=model_inp, rec=rec,
                routed_branch=branch, context_text=ctx, prompt_mode="B-R" if ctx else "B-N",
            )
            action = "STANDARD_J_GEN"

        audit = {
            "sample_id": rec.sample_id,
            "method": "cad_j_amp",
            "routed_branch": branch,
            "router_reason": route_meta["router_reason"],
            "action": action,
            "beta": beta,
            "n_rag_hits": len(rag_hits),
        }

    pred = make_prediction_record(
        rec=rec, run_id=run_id, model_id=model_id, raw_output=raw_out,
        routed_branch=branch, label_scores=scores, elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )
    return pred, audit
