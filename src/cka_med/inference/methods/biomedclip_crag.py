"""BiomedCLIP-CRAG — Corrective RAG (2024) with Fast BiomedCLIP Cross-Modal Evaluator.

References:
  - CRAG: Yan et al., "Corrective Retrieval Augmented Generation", 2024
    (arXiv:2401.15884, github.com/HuskyInSalt/CRAG).
  - BiomedCLIP: Zhang et al., "BiomedCLIP: a multimodal biomedical foundation model
    pretrained from fifteen million scientific image-text pairs", NEJM AI / arXiv:2303.00915
    (hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224).

Three-way Corrective RAG routing using dense image-knowledge cosine similarity (<20 ms):
  - CORRECT   (max_sim >= tau_high): Keep verified strips (sim >= tau_low) with standard B-R prompt.
  - AMBIGUOUS (tau_low <= max_sim < tau_high): Keep verified strips with Evidence-Priority B-P prompt.
  - INCORRECT (max_sim < tau_low): Drop all external K and fall back strictly to visual-only K0 (B-N).
"""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any, Protocol

from PIL import Image
import torch
import torch.nn.functional as F

from cka_med.inference.adaptive_gate import binary_entropy, compute_contrastive_logits
from cka_med.inference.prompts import assert_no_forbidden_keys, render_prompt
from cka_med.inference.qwen_runner import get_binary_choice_token_ids, prepare_single_input
from cka_med.inference.scoring import normalize_answer
from cka_med.schema import DataRecord, PredictionRecord


DEFAULT_BIOMEDCLIP_ID = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"


class CrossModalScorer(Protocol):
    def score_lines(self, image_path: str, lines: list[str]) -> list[float]:
        """Return cosine similarity score for each candidate knowledge line against the image."""
        ...


class BiomedCLIPScorer:
    """Fast GPU/CPU BiomedCLIP scorer with per-image embedding cache."""

    def __init__(
        self,
        model_id: str = DEFAULT_BIOMEDCLIP_ID,
        device: str | torch.device | None = None,
    ) -> None:
        from open_clip import create_model_from_pretrained, get_tokenizer

        self.model_id = model_id
        self.device = torch.device(device) if device is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.model, self.preprocess = create_model_from_pretrained(model_id)
        self.model.to(self.device)
        self.model.eval()
        self.tokenizer = get_tokenizer(model_id)
        self._img_cache: dict[str, torch.Tensor] = {}

    @torch.inference_mode()
    def _encode_image(self, image_path: str) -> torch.Tensor:
        key = str(image_path)
        if key in self._img_cache:
            return self._img_cache[key]
        img_p = Path(image_path)
        if "mask" in img_p.name.lower():
            raise ValueError(f"Forbidden mask image path: {img_p}")
        with Image.open(img_p) as im:
            tensor = self.preprocess(im.convert("RGB")).unsqueeze(0).to(self.device)
        feat = self.model.encode_image(tensor).float()
        feat = F.normalize(feat, dim=-1)
        self._img_cache[key] = feat
        return feat

    @torch.inference_mode()
    def score_lines(self, image_path: str, lines: list[str]) -> list[float]:
        if not lines:
            return []
        img_feat = self._encode_image(image_path)  # [1, D]
        prompts = [f"Medical image showing {ln.lstrip('- ').strip()}" for ln in lines]
        tokens = self.tokenizer(prompts).to(self.device)
        txt_feat = self.model.encode_text(tokens).float()
        txt_feat = F.normalize(txt_feat, dim=-1)  # [M, D]
        sims = (img_feat @ txt_feat.T).squeeze(0).detach().cpu().tolist()
        if isinstance(sims, float):
            return [sims]
        return [float(s) for s in sims]


def evaluate_crag_strips(
    *,
    image_path: str,
    context_text: str,
    scorer: CrossModalScorer,
    tau_low: float = 0.28,
    tau_high: float = 0.38,
    top_k: int | None = None,
) -> dict[str, Any]:
    """Run 3-way CRAG evaluation (CORRECT / AMBIGUOUS / INCORRECT) and strip filtering."""
    if "mask" in Path(image_path).name.lower():
        raise ValueError(f"Forbidden mask image path: {image_path}")

    lines = [ln.strip() for ln in context_text.splitlines() if ln.strip()]
    if not lines:
        return {
            "action": "EMPTY",
            "prompt_mode": "B-N",
            "kept_text": "",
            "max_sim": None,
            "strip_scores": [],
        }

    sims = scorer.score_lines(image_path, lines)
    paired = list(zip(lines, sims))
    max_sim = max(sims)

    if max_sim < float(tau_low):
        action = "INCORRECT"
        prompt_mode = "B-N"
        kept_pairs: list[tuple[str, float]] = []
    elif max_sim < float(tau_high):
        action = "AMBIGUOUS"
        prompt_mode = "B-P"
        kept_pairs = [(ln, sc) for ln, sc in paired if sc >= float(tau_low)]
    else:
        action = "CORRECT"
        prompt_mode = "B-R"
        kept_pairs = [(ln, sc) for ln, sc in paired if sc >= float(tau_low)]

    if top_k is not None and len(kept_pairs) > int(top_k):
        top_set = {id(x) for x in sorted(kept_pairs, key=lambda p: p[1], reverse=True)[: int(top_k)]}
        kept_pairs = [p for p in kept_pairs if id(p) in top_set]

    kept_lines = [ln for ln, _ in kept_pairs]
    kept_set = set(kept_lines)
    strip_scores = [
        {"note": ln, "biomedclip_sim": round(float(sc), 4), "kept": ln in kept_set}
        for ln, sc in paired
    ]
    return {
        "action": action,
        "prompt_mode": prompt_mode,
        "kept_text": "\n".join(kept_lines),
        "max_sim": round(float(max_sim), 4),
        "strip_scores": strip_scores,
    }


@torch.inference_mode()
def predict_record_biomedclip_crag(
    *,
    model,
    processor,
    scorer: CrossModalScorer,
    rec: DataRecord,
    run_id: str,
    model_id: str,
    tau_low: float = 0.28,
    tau_high: float = 0.38,
    entropy_threshold: float = 0.35,
    contrastive_alpha: float = 0.5,
    filter_joint_context: bool = False,
    top_k_j: int | None = None,
    rendering_version: str | None = None,
    max_new_tokens_j: int = 24,
) -> tuple[PredictionRecord, dict[str, Any]]:
    """Run fast BiomedCLIP-CRAG (3-way evaluator + optional entropy gate & contrastive decoding)."""
    t0 = time.perf_counter()
    model_inp = rec.to_model_input_dict(allow_oracle=False)
    assert_no_forbidden_keys(model_inp)

    if "mask" in Path(rec.image_path).name.lower():
        raise ValueError(f"Forbidden mask image path: {rec.image_path}")

    rver = rendering_version or rec.rendering_version
    device = next(model.parameters()).device
    raw_k = str(model_inp.get("context_text") or "").strip()

    if rec.task_type == "V":
        tok_a, tok_b = get_binary_choice_token_ids(processor)
        prompt_k0, _ = render_prompt(model_inp, mode="B-N", rendering_version=rver)
        inputs_k0 = prepare_single_input(
            processor, prompt_text=prompt_k0, image_path=rec.image_path, uses_image=True, device=device
        )
        z_k0 = model(**inputs_k0).logits[0, -1, [tok_a, tok_b]].float()
        h_k0 = binary_entropy(z_k0)

        if (not raw_k) or (float(entropy_threshold) > 0.0 and h_k0 < float(entropy_threshold)):
            crag_res = {
                "action": "SKIPPED_CONFIDENT_K0" if raw_k else "EMPTY",
                "prompt_mode": "B-N",
                "kept_text": "",
                "max_sim": None,
                "strip_scores": [],
            }
            z_final = z_k0
        else:
            crag_res = evaluate_crag_strips(
                image_path=rec.image_path,
                context_text=raw_k,
                scorer=scorer,
                tau_low=tau_low,
                tau_high=tau_high,
            )
            if crag_res["action"] == "INCORRECT" or not crag_res["kept_text"]:
                z_final = z_k0
            else:
                filtered_inp = dict(model_inp)
                filtered_inp["context_text"] = crag_res["kept_text"]
                prompt_kk, _ = render_prompt(
                    filtered_inp, mode=crag_res["prompt_mode"], rendering_version=rver
                )
                inputs_kk = prepare_single_input(
                    processor, prompt_text=prompt_kk, image_path=rec.image_path, uses_image=True, device=device
                )
                z_img_kk = model(**inputs_kk).logits[0, -1, [tok_a, tok_b]].float()
                if float(contrastive_alpha) != 0.0:
                    in_txt_kk = prepare_single_input(
                        processor, prompt_text=prompt_kk, image_path=None, uses_image=False, device=device
                    )
                    in_txt_k0 = prepare_single_input(
                        processor, prompt_text=prompt_k0, image_path=None, uses_image=False, device=device
                    )
                    z_txt_kk = model(**in_txt_kk).logits[0, -1, [tok_a, tok_b]].float()
                    z_txt_k0 = model(**in_txt_k0).logits[0, -1, [tok_a, tok_b]].float()
                    z_final = compute_contrastive_logits(z_img_kk, z_txt_kk, z_txt_k0, alpha=contrastive_alpha)
                else:
                    z_final = z_img_kk

        probs = F.softmax(z_final, dim=-1)
        p_yes, p_no = float(probs[0].item()), float(probs[1].item())
        raw_out = "A" if p_yes >= p_no else "B"
        norm_ans, abstained, valid = normalize_answer(raw_out, task_type="V")
        scores = {"yes": p_yes, "no": p_no}
        audit = {
            "sample_id": rec.sample_id,
            "method": "BiomedCLIP-CRAG",
            "task_type": rec.task_type,
            "condition": rec.condition,
            "entropy_k0": round(h_k0, 4),
            "crag_action": crag_res["action"],
            "prompt_mode": crag_res["prompt_mode"],
            "max_sim": crag_res["max_sim"],
            "strip_scores": crag_res["strip_scores"],
        }
    else:
        j_inp = dict(model_inp)
        if filter_joint_context and raw_k:
            crag_res = evaluate_crag_strips(
                image_path=rec.image_path,
                context_text=raw_k,
                scorer=scorer,
                tau_low=tau_low,
                tau_high=tau_high,
                top_k=top_k_j,
            )
            j_inp["context_text"] = crag_res["kept_text"]
            p_mode = crag_res["prompt_mode"]
        else:
            crag_res = {
                "action": "BYPASS_JOINT",
                "prompt_mode": "B-R",
                "kept_text": raw_k,
                "max_sim": None,
                "strip_scores": [],
            }
            p_mode = "B-R"

        prompt_text, _ = render_prompt(j_inp, mode=p_mode, rendering_version=rver)
        inputs = prepare_single_input(
            processor, prompt_text=prompt_text, image_path=rec.image_path, uses_image=True, device=device
        )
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
        audit = {
            "sample_id": rec.sample_id,
            "method": "BiomedCLIP-CRAG",
            "task_type": rec.task_type,
            "condition": rec.condition,
            "crag_action": crag_res["action"],
            "prompt_mode": p_mode,
            "max_sim": crag_res["max_sim"],
            "strip_scores": crag_res["strip_scores"],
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
    return pred, audit
