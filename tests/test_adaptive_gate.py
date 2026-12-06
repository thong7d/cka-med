"""CPU unit tests for Adaptive Entropy-Gated & Visually-Grounded Knowledge Injection."""

from __future__ import annotations

import pytest
import torch

from cka_med.inference.adaptive_gate import (
    binary_entropy,
    compute_contrastive_logits,
    predict_binary_adaptive_cka,
    visual_premise_filter,
)
from cka_med.schema import InputLeakageError


class _DummyTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return {"A": [10], "B": [20]}[text]


class _DummyProcessor:
    def __init__(self) -> None:
        self.tokenizer = _DummyTokenizer()


def _base_v_input(context_text: str = "Kidney disease: affects renal function.") -> dict:
    return {
        "task_type": "V",
        "question": "Does the picture contain kidney?",
        "context_text": context_text,
        "answer_choices": ["yes", "no"],
    }


def test_binary_entropy_bounds():
    certain = torch.tensor([20.0, -20.0])
    uniform = torch.tensor([0.0, 0.0])
    assert binary_entropy(certain) < 1e-4
    assert abs(binary_entropy(uniform) - 1.0) < 1e-5


def test_contrastive_logits_alpha_zero_and_suppression():
    z_img_kk = torch.tensor([1.0, 0.5])  # Knear slightly pushes toward Yes (A)
    z_txt_kk = torch.tensor([3.0, 0.0])  # Pure text with Knear strongly pushes Yes
    z_txt_k0 = torch.tensor([0.0, 0.0])  # Pure text without K is neutral

    # alpha = 0 returns z_img_kk unchanged
    assert torch.allclose(
        compute_contrastive_logits(z_img_kk, z_txt_kk, z_txt_k0, alpha=0.0),
        z_img_kk,
    )

    # alpha = 0.5 suppresses pure-text Yes bias and restores No (B)
    z_adj = compute_contrastive_logits(z_img_kk, z_txt_kk, z_txt_k0, alpha=0.5)
    assert z_adj[1] > z_adj[0]


def test_entropy_gate_skips_context_when_confident():
    calls: list[dict] = []

    def fake_forward(model, processor, *, prompt_text, image_path, uses_image, tok_a, tok_b):
        calls.append({"uses_image": uses_image, "prompt_text": prompt_text})
        # Confident "No" (B) on K0 -> low entropy (< 0.35)
        return torch.tensor([-5.0, 5.0])

    res = predict_binary_adaptive_cka(
        model=None,
        processor=_DummyProcessor(),
        model_input=_base_v_input(),
        image_path="dummy.jpg",
        entropy_threshold=0.35,
        contrastive_alpha=0.5,
        use_visual_filter=True,
        forward_fn=fake_forward,
    )
    assert res["gate_triggered"] is False
    assert res["pred_normalized"] == "no"
    assert len(calls) == 1  # Only K0 was evaluated; Knear never entered


def test_visual_premise_filter_drops_inapplicable_notes():
    def fake_forward(model, processor, *, prompt_text, image_path, uses_image, tok_a, tok_b):
        if "Lung" in prompt_text:
            return torch.tensor([3.0, -1.0])  # p_yes ~ 0.98 -> keep
        return torch.tensor([-2.0, 2.0])  # p_yes ~ 0.02 -> drop

    kept, audit = visual_premise_filter(
        model=None,
        processor=_DummyProcessor(),
        image_path="cxr.jpg",
        context_text="Lung: respiratory organ.\nKidney: renal disease note.",
        accept_threshold=0.55,
        forward_fn=fake_forward,
    )
    assert kept == "Lung: respiratory organ."
    assert len(audit) == 2
    assert audit[0]["kept"] is True
    assert audit[1]["kept"] is False


def test_uncertain_k0_falls_back_when_all_notes_filtered():
    def fake_forward(model, processor, *, prompt_text, image_path, uses_image, tok_a, tok_b):
        if "Candidate medical note:" in prompt_text:
            return torch.tensor([-3.0, 3.0])  # reject every note
        # Slightly uncertain K0 leaning No (entropy ~ 0.91 >= 0.35)
        return torch.tensor([-0.3, 0.3])

    res = predict_binary_adaptive_cka(
        model=None,
        processor=_DummyProcessor(),
        model_input=_base_v_input("Irrelevant note line 1\nIrrelevant note line 2"),
        image_path="cxr.jpg",
        entropy_threshold=0.35,
        use_visual_filter=True,
        filter_threshold=0.55,
        forward_fn=fake_forward,
    )
    assert res["gate_triggered"] is True
    assert res["filtered_all_out"] is True
    assert res["pred_normalized"] == "no"


def test_adaptive_gate_rejects_forbidden_leakage_keys():
    leaky = _base_v_input()
    leaky["answer"] = "no"
    with pytest.raises(InputLeakageError):
        predict_binary_adaptive_cka(
            model=None,
            processor=_DummyProcessor(),
            model_input=leaky,
            image_path="cxr.jpg",
        )
