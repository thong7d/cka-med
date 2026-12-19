"""Unit tests for Unified Hybrid router/method, MCQ scoring, and expanded dataset adapters."""

from __future__ import annotations

from pathlib import Path

from cka_med.inference.methods.unified_hybrid import (
    predict_record_unified_hybrid,
    route_question_type,
)
from cka_med.inference.scoring import normalize_answer
from cka_med.schema import DataRecord, read_jsonl


def test_unified_router_auto_routes_v_and_j_accurately() -> None:
    # VinDr-CXR / SLAKE V binary visual questions
    b1, m1 = route_question_type("Is cardiomegaly present in this chest X-ray?", [], router_mode="auto")
    assert b1 == "V"
    assert m1["router_reason"] == "binary_visual_prefix"

    b2, _ = route_question_type("Are signs of interstitial lung disease (ILD) present in this chest X-ray?", [])
    assert b2 == "V"

    # MedXpertQA-MM multi-choice J questions
    b3, m3 = route_question_type(
        "A 62-year-old woman presents with fever...\nOptions:\nA: ...\nB: ...\nC: ...\nD: ...\nE: ...",
        ["A", "B", "C", "D", "E"],
        router_mode="auto",
    )
    assert b3 == "J"
    assert "multi_choice_gt2" in m3["router_reason"]

    # SLAKE J open/knowledge questions
    b4, m4 = route_question_type("What is the main function of the organ shown in this image?", [])
    assert b4 == "J"
    assert m4["router_reason"] == "open_or_knowledge_pattern"

    # Oracle ablation mode
    b5, m5 = route_question_type("Anything", [], router_mode="oracle_task_type", task_type_hint="V")
    assert b5 == "V"
    assert m5["router_mode"] == "oracle_task_type"


def test_normalize_answer_supports_medxpertqa_mcq_letters() -> None:
    choices = ["A", "B", "C", "D", "E"]
    for raw, expected in [
        ("C", "c"),
        ("(C)", "c"),
        ("C: Radial head replacement", "c"),
        ("The answer is D.", "d"),
        ("Answer: B)", "b"),
    ]:
        ans, abstained, valid = normalize_answer(raw, task_type="J", allowed_vocab=choices)
        assert ans == expected
        assert abstained is False
        assert valid is True


def test_prepared_vindr_and_medxpert_manifests_are_leakage_free() -> None:
    vindr_dev = Path("data/processed/vindr_cxr/dev.jsonl")
    medx_dev = Path("data/processed/medxpertqa_mm/dev.jsonl")
    if vindr_dev.exists():
        rows = read_jsonl(vindr_dev)[:6]
        for row in rows:
            rec = DataRecord.from_dict(row)
            inp = rec.to_model_input_dict(allow_oracle=False)
            assert "premise_label" not in inp
            assert "normalized_answer" not in inp
            if rec.condition == "Knear":
                assert rec.premise_label == "absent_on_image"
    if medx_dev.exists():
        rows = read_jsonl(medx_dev)[:6]
        for row in rows:
            rec = DataRecord.from_dict(row)
            inp = rec.to_model_input_dict(allow_oracle=False)
            assert len(inp["answer_choices"]) >= 4
            assert rec.task_type == "J"
            routed, _ = route_question_type(inp["question"], inp["answer_choices"], router_mode="auto")
            assert routed == "J"


def test_unified_hybrid_dispatches_to_crag_and_ccot(monkeypatch, tmp_path: Path) -> None:
    dummy_img = tmp_path / "img.png"
    dummy_img.write_bytes(b"fake")

    called: list[str] = []

    def fake_crag(**kwargs):
        called.append("crag")
        return ("PRED_CRAG", {"action": "INCORRECT"})

    def fake_ccot(**kwargs):
        called.append("ccot")
        return ("PRED_CCOT", {"scene_graph": "mock"})

    monkeypatch.setattr("cka_med.inference.methods.unified_hybrid.predict_record_biomedclip_crag", fake_crag)
    monkeypatch.setattr("cka_med.inference.methods.unified_hybrid.predict_record_ccot", fake_ccot)

    rec_v = DataRecord(
        sample_id="s_v",
        group_id="g_v",
        image_id="img1",
        img_name="img.png",
        source_dataset="VinDr-CXR",
        source_version="v1",
        source_qid="q1",
        image_path=dummy_img.as_posix(),
        image_sha256="a" * 64,
        image_dhash="0" * 16,
        modality="X-Ray",
        original_question="Is cardiomegaly present in this chest X-ray?",
        original_answer="yes",
        normalized_answer="yes",
        task_type="V",
        task_eligibility_rationale="test",
        split="test",
        condition="Knear",
        context_pack_id="p1",
        context_text="- Pneumothorax note",
        context_source_entries=[],
        rendering_version="v1_train",
        gold_invariant=True,
        provenance_quality="accepted",
        reviewer_type="human_audited",
        premise_label="absent_on_image",
    )
    rec_j = DataRecord(
        sample_id="s_j",
        group_id="g_j",
        image_id="img2",
        img_name="img.png",
        source_dataset="MedXpertQA",
        source_version="v1",
        source_qid="q2",
        image_path=dummy_img.as_posix(),
        image_sha256="b" * 64,
        image_dhash="0" * 16,
        modality="Respiratory",
        original_question="A 50-year-old man presents with dyspnea... Select the best option.",
        original_answer="B",
        normalized_answer="b",
        task_type="J",
        task_eligibility_rationale="test",
        split="test",
        condition="Khelp",
        context_pack_id="p2",
        context_text="- Thoracic guide",
        context_source_entries=[],
        rendering_version="v1_train",
        gold_invariant=True,
        provenance_quality="accepted",
        reviewer_type="human_audited",
        answer_choices=["A", "B", "C", "D", "E"],
    )

    pred_v, aud_v = predict_record_unified_hybrid(
        model=None, processor=None, scorer=None, rec=rec_v, run_id="r1", model_id="UH"
    )
    pred_j, aud_j = predict_record_unified_hybrid(
        model=None, processor=None, scorer=None, rec=rec_j, run_id="r1", model_id="UH"
    )
    assert pred_v == "PRED_CRAG" and aud_v["routed_branch"] == "V" and aud_v["router_matches_task_type"] is True
    assert pred_j == "PRED_CCOT" and aud_j["routed_branch"] == "J" and aud_j["router_matches_task_type"] is True
    assert called == ["crag", "ccot"]
