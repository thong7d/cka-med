"""CPU unit tests for published training-free methods (VCD/CAD, PAI, CCoT, BiomedCLIP-CRAG)."""

from __future__ import annotations

import numpy as np
from PIL import Image
import torch
import torch.nn as nn

from cka_med.inference.methods.biomedclip_crag import evaluate_crag_strips
from cka_med.inference.methods.ccot import build_ccot_step1_prompt, build_ccot_step2_prompt
from cka_med.inference.methods.pai import (
    build_pai_4d_attention_bias,
    get_visual_token_mask,
    pai_visual_attention_boost,
)
from cka_med.inference.methods.vcd_cad import (
    add_vcd_diffusion_noise,
    compute_cad_logits,
    compute_vcd_logits,
)
from cka_med.schema import InputLeakageError


# ---------------------------------------------------------------------------
# 1. VCD / CAD tests
# ---------------------------------------------------------------------------

def test_vcd_diffusion_noise_deterministic_and_seeded():
    img = Image.fromarray(np.full((32, 32, 3), 120, dtype=np.uint8), mode="RGB")
    noisy_a1 = add_vcd_diffusion_noise(img, noise_step=500, seed=42)
    noisy_a2 = add_vcd_diffusion_noise(img, noise_step=500, seed=42)
    noisy_b = add_vcd_diffusion_noise(img, noise_step=500, seed=43)

    arr_a1 = np.asarray(noisy_a1)
    arr_a2 = np.asarray(noisy_a2)
    arr_b = np.asarray(noisy_b)

    assert arr_a1.shape == (32, 32, 3)
    assert np.array_equal(arr_a1, arr_a2)
    assert not np.array_equal(arr_a1, arr_b)


def test_vcd_and_cad_logits_math_and_apc():
    z_clean = torch.tensor([2.0, 1.8])
    z_noisy = torch.tensor([3.5, 0.2])  # noisy image + Knear biases strongly toward A (index 0)

    # alpha = 0 returns z_clean unchanged
    assert torch.allclose(compute_vcd_logits(z_clean, z_noisy, alpha=0.0), z_clean)

    # alpha = 1.0 flips preference back to B (index 1)
    z_vcd = compute_vcd_logits(z_clean, z_noisy, alpha=1.0, beta_apc=0.1)
    assert z_vcd[1] > z_vcd[0]

    # APC masks implausible tokens while never masking all tokens
    z_peaked = torch.tensor([10.0, 0.0, -5.0])
    z_other = torch.tensor([1.0, 1.0, 1.0])
    z_apc = compute_vcd_logits(z_peaked, z_other, alpha=1.0, beta_apc=0.1)
    assert torch.isfinite(z_apc[0])
    assert torch.isinf(z_apc[1]) and z_apc[1] < 0
    assert torch.isinf(z_apc[2]) and z_apc[2] < 0

    # CAD math
    assert torch.allclose(compute_cad_logits(z_clean, z_noisy, beta=0.0), z_clean)
    expected_cad = 1.5 * z_clean - 0.5 * z_noisy
    assert torch.allclose(compute_cad_logits(z_clean, z_noisy, beta=0.5), expected_cad)


# ---------------------------------------------------------------------------
# 2. PAI tests
# ---------------------------------------------------------------------------

def test_pai_4d_attention_bias_prefill_and_decode():
    # Sequence of 5 tokens: [text, img, img, text, text]
    input_ids = torch.tensor([[1, 151655, 151655, 2, 3]])
    vis_mask = get_visual_token_mask(input_ids, image_token_id=151655)
    assert vis_mask.tolist() == [False, True, True, False, False]

    # Prefill (q_len == k_len == 5)
    mask_prefill = build_pai_4d_attention_bias(
        visual_mask=vis_mask,
        q_len=5,
        k_len=5,
        attn_boost=0.6,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    assert mask_prefill.shape == (1, 1, 5, 5)
    # Row 0 (text before image) cannot attend to future image tokens (causal masked)
    assert mask_prefill[0, 0, 0, 1].item() < -1e10
    # Row 1 (image token) does not get boosted even when attending to image tokens
    assert abs(mask_prefill[0, 0, 1, 1].item()) < 1e-6
    # Row 3 (text after image) gets +0.6 on visual columns (1, 2) and 0.0 on text column 0
    assert abs(mask_prefill[0, 0, 3, 1].item() - 0.6) < 1e-5
    assert abs(mask_prefill[0, 0, 3, 2].item() - 0.6) < 1e-5
    assert abs(mask_prefill[0, 0, 3, 0].item()) < 1e-6

    # Decode step (q_len == 1, k_len == 6)
    mask_decode = build_pai_4d_attention_bias(
        visual_mask=vis_mask,
        q_len=1,
        k_len=6,
        attn_boost=0.6,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    assert mask_decode.shape == (1, 1, 1, 6)
    assert abs(mask_decode[0, 0, 0, 1].item() - 0.6) < 1e-5
    assert abs(mask_decode[0, 0, 0, 5].item()) < 1e-6


class _DummyDecoderLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.last_mask = None

    def forward(self, hidden_states, attention_mask=None, **kwargs):
        self.last_mask = attention_mask
        return hidden_states


class _DummyPAIModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_DummyDecoderLayer() for _ in range(4)])

    def forward(self, hidden_states):
        for layer in self.layers:
            hidden_states = layer(hidden_states=hidden_states)
        return hidden_states


def test_pai_hooks_install_and_cleanup_even_on_error():
    m = _DummyPAIModel()
    vis_mask = torch.tensor([False, True, True, False])
    x = torch.zeros((1, 4, 8), dtype=torch.float32)

    with pai_visual_attention_boost(m, visual_mask=vis_mask, attn_boost=0.5, start_layer=1, end_layer=3) as info:
        assert info["layers_hooked"] == 2
        m(x)
        assert m.layers[0].last_mask is None
        assert m.layers[1].last_mask is not None
        assert m.layers[2].last_mask is not None
        assert m.layers[3].last_mask is None

    # Hooks must be cleanly removed after context exit
    for layer in m.layers:
        assert len(layer._forward_pre_hooks) == 0

    # Hooks must also be removed if an exception occurs inside the context
    try:
        with pai_visual_attention_boost(m, visual_mask=vis_mask, attn_boost=0.5, start_layer=0, end_layer=4):
            raise RuntimeError("simulated error")
    except RuntimeError:
        pass
    for layer in m.layers:
        assert len(layer._forward_pre_hooks) == 0


# ---------------------------------------------------------------------------
# 3. CCoT tests
# ---------------------------------------------------------------------------

def test_ccot_prompts_isolation_and_anti_leakage():
    s1 = build_ccot_step1_prompt("Does the picture contain liver?")
    assert "Visual Scene Graph:" in s1
    assert "External medical knowledge" not in s1

    inp = {
        "task_type": "V",
        "question": "Does the picture contain liver?",
        "context_text": "- Lobar Pneumonia: acute lung inflammation.",
        "answer_choices": ["yes", "no"],
    }
    s2 = build_ccot_step2_prompt(inp, scene_graph="- Modality & Body Region: Chest X-ray")
    assert "Visual Scene Graph (observed from image):" in s2
    assert "External medical knowledge:" in s2
    assert "Lobar Pneumonia" in s2

    for bad_key in ("answer", "triple", "location", "oracle_context"):
        leaky = dict(inp)
        leaky[bad_key] = True if bad_key == "oracle_context" else "leak"
        raised = False
        try:
            build_ccot_step2_prompt(leaky, scene_graph="Chest X-ray")
        except InputLeakageError:
            raised = True
        assert raised, f"Expected InputLeakageError for key {bad_key}"


# ---------------------------------------------------------------------------
# 4. BiomedCLIP-CRAG tests
# ---------------------------------------------------------------------------

class _FakeScorer:
    def __init__(self, score_map: dict[str, float]) -> None:
        self.score_map = score_map

    def score_lines(self, image_path: str, lines: list[str]) -> list[float]:
        return [self.score_map[ln] for ln in lines]


def test_crag_three_way_routing_and_top_k():
    ctx = "Note A (lung)\nNote B (kidney)\nNote C (heart)"

    # 1. INCORRECT -> drops all K, falls back to B-N
    res_inc = evaluate_crag_strips(
        image_path="cxr.jpg",
        context_text=ctx,
        scorer=_FakeScorer({"Note A (lung)": 0.15, "Note B (kidney)": 0.12, "Note C (heart)": 0.20}),
        tau_low=0.28,
        tau_high=0.38,
    )
    assert res_inc["action"] == "INCORRECT"
    assert res_inc["prompt_mode"] == "B-N"
    assert res_inc["kept_text"] == ""

    # 2. AMBIGUOUS -> routes to B-P, keeps lines >= tau_low
    res_amb = evaluate_crag_strips(
        image_path="cxr.jpg",
        context_text=ctx,
        scorer=_FakeScorer({"Note A (lung)": 0.34, "Note B (kidney)": 0.18, "Note C (heart)": 0.31}),
        tau_low=0.28,
        tau_high=0.38,
    )
    assert res_amb["action"] == "AMBIGUOUS"
    assert res_amb["prompt_mode"] == "B-P"
    assert res_amb["kept_text"] == "Note A (lung)\nNote C (heart)"

    # 3. CORRECT + top_k=1 -> routes to B-R, keeps highest-scoring line
    res_cor = evaluate_crag_strips(
        image_path="cxr.jpg",
        context_text=ctx,
        scorer=_FakeScorer({"Note A (lung)": 0.42, "Note B (kidney)": 0.18, "Note C (heart)": 0.48}),
        tau_low=0.28,
        tau_high=0.38,
        top_k=1,
    )
    assert res_cor["action"] == "CORRECT"
    assert res_cor["prompt_mode"] == "B-R"
    assert res_cor["kept_text"] == "Note C (heart)"
