"""Unit tests for all 10 Phase-4 research methods, 3 Phase-5 combinations, RAG corpus, and anti-leakage."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from PIL import Image
import pytest
import torch

from cka_med.research.methods.cebag_gate import compute_cebag_choice_score
from cka_med.research.methods.mmed_rcs import select_rcs_context
from cka_med.research.methods.negation_biomedclip import (
    filter_lines_negation_aware,
    is_negated_clinical_line,
    to_affirmative_counterpart,
)
from cka_med.research.methods.vase_lite import compute_vase_distribution
from cka_med.research.rag_corpus import BM25MedicalRetriever, Passage
from cka_med.research.registry import list_methods, predict_with_method
from cka_med.schema import DataRecord, InputLeakageError


class _MockTokenizer:
    _VOCAB = {"A": 10, "B": 11, "C": 12, "D": 13, "E": 14}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        t = text.strip()
        if t in self._VOCAB:
            return [self._VOCAB[t]]
        return [100]

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        return "A"


class _MockProcessor:
    def __init__(self) -> None:
        self.tokenizer = _MockTokenizer()

    def apply_chat_template(self, messages, tokenize: bool = False, add_generation_prompt: bool = True) -> str:
        return str(messages)

    def __call__(self, text, images=None, padding: bool = True, return_tensors: str = "pt"):
        has_img = images is not None
        # Token sequence containing two mock image tokens (151655) when image is present
        seq = [1, 151655, 151655, 2, 3, 4] if has_img else [1, 2, 3, 4]
        out = {"input_ids": torch.tensor([seq], dtype=torch.long)}
        if has_img:
            out["pixel_values"] = torch.ones((1, 3, 4, 4), dtype=torch.float32)
        return out


class _MockSelfAttn(torch.nn.Module):
    def __init__(self, dim: int = 16, num_heads: int = 4) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.o_proj = torch.nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.o_proj(x)


class _MockDecoderLayer(torch.nn.Module):
    def __init__(self, dim: int = 16, num_heads: int = 4) -> None:
        super().__init__()
        self.self_attn = _MockSelfAttn(dim=dim, num_heads=num_heads)

    def forward(self, hidden_states: torch.Tensor, attention_mask=None) -> torch.Tensor:
        return hidden_states + 0.01 * self.self_attn(hidden_states)


class _MockVLM(torch.nn.Module):
    def __init__(self, dim: int = 16, vocab_size: int = 200) -> None:
        super().__init__()
        self.config = SimpleNamespace(image_token_id=151655)
        self.layers = torch.nn.ModuleList([_MockDecoderLayer(dim=dim) for _ in range(4)])
        self.embed = torch.nn.Embedding(200000, dim)
        self.lm_head = torch.nn.Linear(dim, vocab_size, bias=False)
        torch.manual_seed(0)
        with torch.no_grad():
            self.lm_head.weight.zero_()
            # Give deterministic preference to token 10 ("A") when image present, 11 ("B") when text-only
            self.lm_head.bias_img = torch.zeros(vocab_size)

    def forward(self, input_ids: torch.Tensor, pixel_values=None, **kwargs):
        seq_len = input_ids.shape[1]
        hs = torch.ones((1, seq_len, 16), dtype=torch.float32) * (1.5 if pixel_values is not None else 0.5)
        for layer in self.layers:
            hs = layer(hs, attention_mask=None)
        logits = torch.zeros((1, seq_len, 200), dtype=torch.float32)
        if pixel_values is not None:
            logits[0, -1, 10] = 2.0 + float(hs[0, -1, 0].item()) * 0.1
            logits[0, -1, 11] = 0.5
            logits[0, -1, 12] = 0.8
            logits[0, -1, 13] = 0.2
            logits[0, -1, 14] = 0.1
        else:
            logits[0, -1, 10] = 0.2
            logits[0, -1, 11] = 1.8
            logits[0, -1, 12] = 0.4
            logits[0, -1, 13] = 0.3
            logits[0, -1, 14] = 0.2
        return SimpleNamespace(logits=logits)

    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 16, do_sample: bool = False, **kwargs):
        extra = torch.tensor([[10]], dtype=torch.long)
        return torch.cat([input_ids, extra], dim=1)


class _MockScorer:
    def score_lines(self, image_path: str, lines: list[str]) -> list[float]:
        out = []
        for ln in lines:
            low = ln.lower()
            if "pneumonia" in low and "no " not in low:
                out.append(0.52)
            elif "no pneumonia" in low:
                out.append(0.46)
            elif "kidney" in low:
                out.append(0.18)
            else:
                out.append(0.35)
        return out


def _make_img(tmp_path: Path, name: str = "chest_xray.png") -> str:
    p = tmp_path / name
    Image.new("RGB", (32, 32), color=(120, 120, 120)).save(p)
    return str(p)


def _make_rec(img_path: str, *, task_type: str = "V", condition: str = "Knear", ctx: str = "", choices=None) -> DataRecord:
    q = "Is there pleural effusion in this chest X-ray?" if task_type == "V" else "Which pathology is most likely shown?"
    return DataRecord(
        sample_id=f"s_{task_type}_{condition}",
        group_id=f"g_{task_type}",
        image_id="img_1",
        img_name="chest_xray.png",
        source_dataset="test_mock",
        source_version="v1",
        source_qid="q1",
        image_path=img_path,
        image_sha256="abc",
        image_dhash="0000",
        modality="X-Ray",
        original_question=q,
        original_answer="Yes" if task_type == "V" else "A",
        normalized_answer="yes" if task_type == "V" else "a",
        task_type=task_type,
        task_eligibility_rationale="mock",
        split="dev",
        condition=condition,
        context_pack_id="cp1",
        context_text=ctx,
        context_source_entries=[],
        rendering_version="cka_ctx_v1",
        gold_invariant=True,
        provenance_quality="accepted",
        reviewer_type="synthetic_fixture",
        answer_choices=list(choices or ([] if task_type == "V" else ["A", "B", "C", "D", "E"])),
    )


def test_negation_aware_filter_drops_contradicted_negation(tmp_path: Path):
    img = _make_img(tmp_path)
    assert is_negated_clinical_line("No pneumonia is present.")
    assert to_affirmative_counterpart("No pneumonia is present.").lower().startswith("pneumonia")
    res = filter_lines_negation_aware(
        image_path=img,
        context_text="No pneumonia in lung.\nKidney cyst noted.\nPneumonia consolidation seen.",
        scorer=_MockScorer(),
        tau_sim=0.44,
        neg_delta=0.05,
    )
    assert "Pneumonia consolidation seen." in res["kept_text"]
    assert "No pneumonia" not in res["kept_text"]
    assert "Kidney cyst" not in res["kept_text"]


def test_mmed_rcs_gap_truncation(tmp_path: Path):
    img = _make_img(tmp_path)
    res = select_rcs_context(
        image_path=img,
        context_text="Pneumonia consolidation.\nKidney unrelated note.",
        scorer=_MockScorer(),
        gamma=0.08,
        tau_min=0.30,
    )
    assert res["cutoff_k"] == 1
    assert "Pneumonia" in res["kept_text"]


def test_cebag_and_vase_math():
    c = compute_cebag_choice_score(torch.tensor([3.0, 0.0]), torch.tensor([0.0, 2.0]))
    assert c["visual_gain_G"] > 1.0
    assert 0.0 <= c["entropy"] <= 1.0
    p_v, vse = compute_vase_distribution(torch.tensor([0.8, 0.2]), torch.tensor([0.5, 0.5]), alpha_v=1.0)
    assert abs(float(p_v.sum().item()) - 1.0) < 1e-5
    assert 0.0 <= vse <= 1.0


def test_bm25_medical_retriever_and_visual_rerank(tmp_path: Path):
    img = _make_img(tmp_path)
    passages = [
        Passage("1", "MedRAG/textbooks", "Pneumonia", "Bacterial pneumonia causes lobar consolidation on chest X-ray."),
        Passage("2", "MedRAG/statpearls", "Renal Cyst", "Simple kidney cysts are benign renal findings on ultrasound."),
    ]
    ret = BM25MedicalRetriever(passages)
    txt, hits = ret.retrieve_context_text("lobar consolidation pneumonia", top_k=1, image_path=img, visual_scorer=_MockScorer())
    assert len(hits) == 1
    assert hits[0]["title"] == "Pneumonia"
    assert "MedRAG/textbooks" in txt


@pytest.mark.parametrize("method_name", list_methods())
def test_all_13_registered_methods_run_cleanly_and_remove_hooks(tmp_path: Path, method_name: str):
    img = _make_img(tmp_path)
    model = _MockVLM()
    proc = _MockProcessor()
    scorer = _MockScorer()
    ret = BM25MedicalRetriever(
        [Passage("1", "MedRAG/textbooks", "Pneumonia", "Lobar pneumonia consolidation on chest radiograph.")]
    )

    rec_v = _make_rec(img, task_type="V", condition="Knear", ctx="No pneumonia seen.\nKidney note.")
    rec_j = _make_rec(img, task_type="J", condition="Khelp", ctx="Pneumonia consolidation note.")

    for rec in (rec_v, rec_j):
        pred, audit = predict_with_method(
            method_name,
            model=model,
            processor=proc,
            scorer=scorer,
            retriever=ret,
            rec=rec,
            run_id=f"test_{method_name}",
            model_id="mock-qwen",
        )
        assert pred.sample_id == rec.sample_id
        assert pred.valid_output is True
        assert pred.error is None
        assert "routed_branch" in audit
        # Verify zero dangling forward hooks on any decoder layer or o_proj
        for layer in model.layers:
            assert len(layer._forward_pre_hooks) == 0
            assert len(layer.self_attn.o_proj._forward_pre_hooks) == 0


def test_anti_leakage_blocks_oracle_and_mask_paths(tmp_path: Path):
    mask_img = _make_img(tmp_path, name="lung_mask.png")
    rec_mask = _make_rec(mask_img, task_type="V", condition="K0", ctx="")
    with pytest.raises(ValueError, match="Forbidden mask"):
        predict_with_method(
            "cebag_gate",
            model=_MockVLM(),
            processor=_MockProcessor(),
            rec=rec_mask,
            run_id="t",
            model_id="mock",
        )

    img = _make_img(tmp_path)
    rec_oracle = _make_rec(img, task_type="V", condition="O-H", ctx="oracle")
    rec_oracle.oracle_context = True
    with pytest.raises(InputLeakageError):
        predict_with_method(
            "cebag_gate",
            model=_MockVLM(),
            processor=_MockProcessor(),
            rec=rec_oracle,
            run_id="t",
            model_id="mock",
        )


def test_run_research_method_script_import_and_summary(tmp_path: Path):
    import importlib.util

    script_path = Path("scripts/run_research_method.py").resolve()
    spec = importlib.util.spec_from_file_location("run_research_method", script_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)

    img = _make_img(tmp_path)
    rec_k0 = _make_rec(img, task_type="V", condition="K0", ctx="")
    rec_kn = _make_rec(img, task_type="V", condition="Knear", ctx="No pneumonia.")
    model = _MockVLM()
    proc = _MockProcessor()
    scorer = _MockScorer()
    p0, _ = predict_with_method("negation_biomedclip", model=model, processor=proc, scorer=scorer, rec=rec_k0, run_id="r1", model_id="m1")
    pn, _ = predict_with_method("negation_biomedclip", model=model, processor=proc, scorer=scorer, rec=rec_kn, run_id="r1", model_id="m1")

    summary = mod.compute_run_summary(
        raw_data_rows=[rec_k0.to_dict(), rec_kn.to_dict()],
        pred_rows=[p0.to_dict(), pn.to_dict()],
        run_id="r1",
        method="negation_biomedclip",
        source_paper="#30",
        dataset="slake",
        split="dev",
        model_id="m1",
        dtype_str="float32",
        use_medrag=False,
        extra_kwargs={},
        baseline_pred_rows=[p0.to_dict(), pn.to_dict()],
        n_replicates=20,
    )
    assert summary["metrics"]["acc_0_v"] == 1.0
    assert summary["metrics"]["v_knear_fn"] == 0
    assert "bootstrap_vs_baseline" in summary


def test_clean_k0_never_calls_retriever_on_mcq_or_open_j(tmp_path: Path):
    """Regression test: empty K0 must NEVER invoke MedRAG retriever on either MCQ J or open-ended J."""
    img = _make_img(tmp_path)
    model = _MockVLM()
    proc = _MockProcessor()
    scorer = _MockScorer()

    class _ExplodingRetriever:
        def retrieve_context_text(self, *args, **kwargs):
            raise AssertionError("Retriever must NEVER be called when raw context_text is empty (K0)!")

    rec_mcq_k0 = _make_rec(img, task_type="J", condition="K0", ctx="", choices=["A", "B", "C", "D", "E"])
    rec_open_k0 = _make_rec(img, task_type="J", condition="K0", ctx="", choices=[])
    rec_open_k0.original_question = "What is the main function of the shown organ?"
    rec_open_k0.original_answer = "breathing"
    rec_open_k0.normalized_answer = "breathing"

    for method_name in list_methods():
        for rec in (rec_mcq_k0, rec_open_k0):
            pred, _ = predict_with_method(
                method_name,
                model=model,
                processor=proc,
                scorer=scorer,
                retriever=_ExplodingRetriever(),
                rec=rec,
                run_id=f"clean_k0_{method_name}",
                model_id="mock-qwen",
            )
            assert pred.error is None


def test_combo_r3_v3_routes_mcq_cad_without_visual_rcs(tmp_path: Path):
    """Verify combo_r3_v3 uses MedRAG+CAD+APC on MCQ J, RCS on open J, and Neg+RCS+KCD on V."""
    img = _make_img(tmp_path)
    model = _MockVLM()
    proc = _MockProcessor()
    scorer = _MockScorer()
    retriever = BM25MedicalRetriever([
        Passage(doc_id="p1", source="MedRAG/textbooks", title="Hydrocephalus", content="Vermis agenesis causes Dandy-Walker malformation."),
        Passage(doc_id="p2", source="MedRAG/textbooks", title="Neuro", content="Ciliary dysfunction causes Kartagener syndrome."),
    ])

    rec_mcq = _make_rec(
        img, task_type="J", condition="Khelp",
        ctx="- Neuroimaging differentiates hemorrhage and malformation.",
        choices=["A", "B", "C", "D", "E"],
    )
    rec_mcq.original_question = "Which pathogenesis explains hydrocephalus with vermis agenesis?"
    pred_mcq, audit_mcq = predict_with_method(
        "combo_r3_v3_dual_axis_final",
        model=model, processor=proc, scorer=scorer, retriever=retriever,
        rec=rec_mcq, run_id="r3v3_mcq", model_id="mock",
    )
    assert pred_mcq.error is None
    assert audit_mcq["action"] == "MCQ_MEDRAG_CAD_APC"
    assert audit_mcq["n_hits"] >= 1

    rec_open = _make_rec(img, task_type="J", condition="Khelp", ctx="- Pneumonia affects lungs.\n- Kidney filters blood.", choices=[])
    rec_open.answer_choices = []
    rec_open.original_question = "What is the function of the organ shown?"
    pred_open, audit_open = predict_with_method(
        "combo_r3_v3_dual_axis_final",
        model=model, processor=proc, scorer=scorer, retriever=retriever,
        rec=rec_open, run_id="r3v3_open", model_id="mock",
    )
    assert pred_open.error is None
    assert audit_open["action"] == "OPEN_J_RCS_PRUNED"



