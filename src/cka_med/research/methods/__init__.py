"""10 peer-reviewed 2024-2026 inference methods and 3 orthogonal combination modules."""

from cka_med.research.methods.baseline_br import predict_baseline_br
from cka_med.research.methods.cad_j_amp import predict_cad_j_amp
from cka_med.research.methods.cebag_gate import predict_cebag_gate
from cka_med.research.methods.clearsight_vaf import predict_clearsight_vaf
from cka_med.research.methods.coev_verify import predict_coev_verify
from cka_med.research.methods.combinations import (
    predict_combo_r1_v_neg_rcs_kcd,
    predict_combo_r2_j_cebag_prf_cad,
    predict_combo_r3_unified_dual_axis,
    predict_combo_r3_v2_cebag_neg_rcs_cad,
    predict_combo_r3_v3_dual_axis_final,
)
from cka_med.research.methods.mmed_rcs import predict_mmed_rcs
from cka_med.research.methods.negation_biomedclip import predict_negation_biomedclip
from cka_med.research.methods.pmsr_iter_rag import predict_pmsr_iter_rag
from cka_med.research.methods.vase_lite import predict_vase_lite
from cka_med.research.methods.vhd_vhr import predict_vhd_vhr
from cka_med.research.methods.wiki_prf_compress import predict_wiki_prf_compress

__all__ = [
    "predict_baseline_br",
    "predict_negation_biomedclip",
    "predict_mmed_rcs",
    "predict_wiki_prf_compress",
    "predict_cebag_gate",
    "predict_vase_lite",
    "predict_vhd_vhr",
    "predict_clearsight_vaf",
    "predict_cad_j_amp",
    "predict_coev_verify",
    "predict_pmsr_iter_rag",
    "predict_combo_r1_v_neg_rcs_kcd",
    "predict_combo_r2_j_cebag_prf_cad",
    "predict_combo_r3_unified_dual_axis",
    "predict_combo_r3_v2_cebag_neg_rcs_cad",
    "predict_combo_r3_v3_dual_axis_final",
]
