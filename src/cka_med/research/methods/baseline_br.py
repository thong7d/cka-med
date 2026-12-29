"""Standard B-R baseline under the exact same research runner, prompt renderer, and dtype.

Provides a strictly matched comparator (`baseline_br`) for paired 2,000x Image-Cluster
Bootstrap and McNemar significance testing against Phase 4/5 research methods.
"""

from __future__ import annotations

import time
from typing import Any

from cka_med.research.common import (
    check_safe_record,
    infer_auto_branch,
    make_prediction_record,
    score_binary_or_mcq_record,
)
from cka_med.schema import DataRecord, PredictionRecord


def predict_baseline_br(
    *,
    model,
    processor,
    scorer=None,
    rec: DataRecord,
    run_id: str,
    model_id: str,
    retriever=None,
) -> tuple[PredictionRecord, dict[str, Any]]:
    t0 = time.perf_counter()
    model_inp = check_safe_record(rec)
    branch, route_meta = infer_auto_branch(model_inp)
    raw_k = str(model_inp.get("context_text") or "").strip()
    prompt_mode = "B-R" if raw_k else "B-N"
    raw_out, scores, _ = score_binary_or_mcq_record(
        model=model,
        processor=processor,
        model_inp=model_inp,
        rec=rec,
        routed_branch=branch,
        context_text=raw_k,
        prompt_mode=prompt_mode,
    )
    pred = make_prediction_record(
        rec=rec,
        run_id=run_id,
        model_id=model_id,
        raw_output=raw_out,
        routed_branch=branch,
        label_scores=scores,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )
    audit = {
        "sample_id": rec.sample_id,
        "method": "baseline_br",
        "routed_branch": branch,
        "router_reason": route_meta["router_reason"],
        "prompt_mode": prompt_mode,
    }
    return pred, audit
