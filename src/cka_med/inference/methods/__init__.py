"""Published training-free knowledge integration methods for CKA-MedVQA.

Includes:
  - VCD / CAD (CVPR 2024 / NAACL 2024)
  - PAI (ECCV 2024)
  - CCoT (CVPR 2024)
  - BiomedCLIP-CRAG (CRAG 2024 + Microsoft BiomedCLIP)
"""

from cka_med.inference.methods.biomedclip_crag import (
    BiomedCLIPScorer,
    evaluate_crag_strips,
    predict_record_biomedclip_crag,
)
from cka_med.inference.methods.ccot import (
    build_ccot_step1_prompt,
    build_ccot_step2_prompt,
    generate_visual_scene_graph,
    predict_record_ccot,
)
from cka_med.inference.methods.pai import (
    build_pai_4d_attention_bias,
    find_llm_decoder_layers,
    get_visual_token_mask,
    pai_visual_attention_boost,
    predict_record_pai,
)
from cka_med.inference.methods.unified_hybrid import (
    predict_record_unified_hybrid,
    route_question_type,
)
from cka_med.inference.methods.vcd_cad import (
    add_vcd_diffusion_noise,
    compute_cad_logits,
    compute_vcd_logits,
    predict_record_vcd_cad,
)

__all__ = [
    "BiomedCLIPScorer",
    "evaluate_crag_strips",
    "predict_record_biomedclip_crag",
    "build_ccot_step1_prompt",
    "build_ccot_step2_prompt",
    "generate_visual_scene_graph",
    "predict_record_ccot",
    "build_pai_4d_attention_bias",
    "find_llm_decoder_layers",
    "get_visual_token_mask",
    "pai_visual_attention_boost",
    "predict_record_pai",
    "route_question_type",
    "predict_record_unified_hybrid",
    "add_vcd_diffusion_noise",
    "compute_cad_logits",
    "compute_vcd_logits",
    "predict_record_vcd_cad",
]
