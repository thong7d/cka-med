"""Unified Registry for all 10 Phase-4 research methods and 3 Phase-5 combinations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from cka_med.research.methods import (
    predict_baseline_br,
    predict_cad_j_amp,
    predict_cebag_gate,
    predict_clearsight_vaf,
    predict_coev_verify,
    predict_combo_r1_v_neg_rcs_kcd,
    predict_combo_r2_j_cebag_prf_cad,
    predict_combo_r3_unified_dual_axis,
    predict_combo_r3_v2_cebag_neg_rcs_cad,
    predict_combo_r3_v3_dual_axis_final,
    predict_mmed_rcs,
    predict_negation_biomedclip,
    predict_pmsr_iter_rag,
    predict_vase_lite,
    predict_vhd_vhr,
    predict_wiki_prf_compress,
)
from cka_med.schema import DataRecord, PredictionRecord


@dataclass(frozen=True)
class ResearchMethodSpec:
    name: str
    phase: str  # "phase4_single" | "phase5_combo"
    source_paper: str
    target_axis: str  # "V" | "J" | "V+J"
    needs_scorer: bool
    fn: Callable[..., tuple[PredictionRecord, dict[str, Any]]]


METHOD_REGISTRY: dict[str, ResearchMethodSpec] = {
    "baseline_br": ResearchMethodSpec(
        name="baseline_br",
        phase="baseline",
        source_paper="CKA-MedVQA Baseline B-R (raw context prompt)",
        target_axis="V+J",
        needs_scorer=False,
        fn=predict_baseline_br,
    ),
    "negation_biomedclip": ResearchMethodSpec(
        name="negation_biomedclip",
        phase="phase4_single",
        source_paper="#30 Rethinking-MedRAG (MICCAI 2026)",
        target_axis="V",
        needs_scorer=True,
        fn=predict_negation_biomedclip,
    ),
    "mmed_rcs": ResearchMethodSpec(
        name="mmed_rcs",
        phase="phase4_single",
        source_paper="#24 MMed-RAG (ICLR 2025)",
        target_axis="V+J",
        needs_scorer=True,
        fn=predict_mmed_rcs,
    ),
    "wiki_prf_compress": ResearchMethodSpec(
        name="wiki_prf_compress",
        phase="phase4_single",
        source_paper="#43 Wiki-PRF (NeurIPS 2025)",
        target_axis="J",
        needs_scorer=False,
        fn=predict_wiki_prf_compress,
    ),
    "cebag_gate": ResearchMethodSpec(
        name="cebag_gate",
        phase="phase4_single",
        source_paper="#17 CEBaG (MICCAI 2026)",
        target_axis="V+J",
        needs_scorer=False,
        fn=predict_cebag_gate,
    ),
    "vase_lite": ResearchMethodSpec(
        name="vase_lite",
        phase="phase4_single",
        source_paper="#27 VASE (MICCAI 2025)",
        target_axis="V",
        needs_scorer=False,
        fn=predict_vase_lite,
    ),
    "vhd_vhr": ResearchMethodSpec(
        name="vhd_vhr",
        phase="phase4_single",
        source_paper="#38 VHD (ACL 2025)",
        target_axis="V+J",
        needs_scorer=False,
        fn=predict_vhd_vhr,
    ),
    "clearsight_vaf": ResearchMethodSpec(
        name="clearsight_vaf",
        phase="phase4_single",
        source_paper="#37 ClearSight (CVPR 2025)",
        target_axis="V",
        needs_scorer=False,
        fn=predict_clearsight_vaf,
    ),
    "cad_j_amp": ResearchMethodSpec(
        name="cad_j_amp",
        phase="phase4_single",
        source_paper="#19 CAD (NAACL 2024)",
        target_axis="J",
        needs_scorer=False,
        fn=predict_cad_j_amp,
    ),
    "coev_verify": ResearchMethodSpec(
        name="coev_verify",
        phase="phase4_single",
        source_paper="#31 CoEV (MICCAI 2026)",
        target_axis="V",
        needs_scorer=False,
        fn=predict_coev_verify,
    ),
    "pmsr_iter_rag": ResearchMethodSpec(
        name="pmsr_iter_rag",
        phase="phase4_single",
        source_paper="#44 PMSR (ACL 2026) + #33 MA-RAG (ICML 2026)",
        target_axis="J",
        needs_scorer=False,
        fn=predict_pmsr_iter_rag,
    ),
    "combo_r1_v_neg_rcs_kcd": ResearchMethodSpec(
        name="combo_r1_v_neg_rcs_kcd",
        phase="phase5_combo",
        source_paper="Combo R1: CEBaG(#17) x Negation(#30) x RCS(#24) x KCD",
        target_axis="V",
        needs_scorer=True,
        fn=predict_combo_r1_v_neg_rcs_kcd,
    ),
    "combo_r2_j_cebag_prf_cad": ResearchMethodSpec(
        name="combo_r2_j_cebag_prf_cad",
        phase="phase5_combo",
        source_paper="Combo R2: CEBaG(#17) x MedRAG+Wiki-PRF(#43) x CAD(#19)",
        target_axis="J",
        needs_scorer=False,
        fn=predict_combo_r2_j_cebag_prf_cad,
    ),
    "combo_r3_unified_dual_axis": ResearchMethodSpec(
        name="combo_r3_unified_dual_axis",
        phase="phase5_combo",
        source_paper="Combo R3: Unified Dual-Axis (R1 on V + R2 on J)",
        target_axis="V+J",
        needs_scorer=True,
        fn=predict_combo_r3_unified_dual_axis,
    ),
    "combo_r3_v2_cebag_neg_rcs_cad": ResearchMethodSpec(
        name="combo_r3_v2_cebag_neg_rcs_cad",
        phase="phase5_combo",
        source_paper="Combo R3v2: CEBaG(#17) x Negation(#30) x Adaptive RCS(#24) x KCD/CAD(#19)",
        target_axis="V+J",
        needs_scorer=True,
        fn=predict_combo_r3_v2_cebag_neg_rcs_cad,
    ),
    "combo_r3_v3_dual_axis_final": ResearchMethodSpec(
        name="combo_r3_v3_dual_axis_final",
        phase="phase5_combo",
        source_paper="Combo R3v3 (Final): V=CEBaG(#17)xNeg(#30)xRCS(#24)xKCD | J_open=RCS(#24) | J_mcq=MedRAG+CAD(#19)",
        target_axis="V+J",
        needs_scorer=True,
        fn=predict_combo_r3_v3_dual_axis_final,
    ),
}


def list_methods(phase: str | None = None) -> list[str]:
    if phase is None:
        return list(METHOD_REGISTRY.keys())
    return [k for k, v in METHOD_REGISTRY.items() if v.phase == phase]


def get_method(name: str) -> ResearchMethodSpec:
    if name not in METHOD_REGISTRY:
        raise KeyError(f"Unknown research method '{name}'. Available: {sorted(METHOD_REGISTRY)}")
    return METHOD_REGISTRY[name]


def predict_with_method(
    name: str,
    *,
    model,
    processor,
    rec: DataRecord,
    run_id: str,
    model_id: str,
    scorer=None,
    retriever=None,
    **kwargs: Any,
) -> tuple[PredictionRecord, dict[str, Any]]:
    spec = get_method(name)
    if spec.needs_scorer and scorer is None:
        raise ValueError(f"Method '{name}' requires a CrossModalScorer (BiomedCLIP).")
    return spec.fn(
        model=model,
        processor=processor,
        scorer=scorer,
        rec=rec,
        run_id=run_id,
        model_id=model_id,
        retriever=retriever,
        **kwargs,
    )
