"""CLI Runner for Phase 4 & Phase 5 Research-Gap Experiments (Colab T4/A100 & Local).

Evaluates any registered method in `cka_med.research.registry` on SLAKE, VinDr-CXR, or
MedXpertQA-MM (`dev` or `test`), with optional fixed `MedRAG/textbooks` + `StatPearls` RAG
corpus, auto-resume, exact CKA-MedVQA metrics, and 2,000x Image-Cluster Bootstrap.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

from cka_med.evaluation.bootstrap import paired_cluster_bootstrap
from cka_med.evaluation.metrics import evaluate_rows, join_predictions_with_gold
from cka_med.inference.methods.biomedclip_crag import BiomedCLIPScorer
from cka_med.inference.qwen_runner import (
    DEFAULT_MODEL_ID,
    DEFAULT_MODEL_REVISION,
    load_qwen_model_and_processor,
)
from cka_med.research.rag_corpus import load_medrag_hf_corpus
from cka_med.research.registry import get_method, list_methods, predict_with_method
from cka_med.schema import DataRecord, PredictionWriter, read_jsonl


DATASET_PATHS = {
    ("slake", "dev"): Path("data/processed/dev.jsonl"),
    ("slake", "test"): Path("data/processed/test.jsonl"),
    ("vindr_cxr", "dev"): Path("data/processed/vindr_cxr/dev.jsonl"),
    ("vindr_cxr", "test"): Path("data/processed/vindr_cxr/test.jsonl"),
    ("medxpertqa_mm", "dev"): Path("data/processed/medxpertqa_mm/dev.jsonl"),
    ("medxpertqa_mm", "test"): Path("data/processed/medxpertqa_mm/test.jsonl"),
}


def compute_run_summary(
    *,
    raw_data_rows: list[dict[str, Any]],
    pred_rows: list[dict[str, Any]],
    run_id: str,
    method: str,
    source_paper: str,
    dataset: str,
    split: str,
    model_id: str,
    dtype_str: str,
    use_medrag: bool,
    extra_kwargs: dict[str, Any],
    baseline_pred_rows: list[dict[str, Any]] | None = None,
    n_replicates: int = 2000,
) -> dict[str, Any]:
    joined = join_predictions_with_gold(raw_data_rows, pred_rows)
    ev = evaluate_rows(joined)
    summ = dict(ev["summary"])
    v_knear = ev.get("condition_metrics", {}).get("V:Knear", {})
    summ["v_knear_fn"] = v_knear.get("binary_stats", {}).get("fn_yes")
    summ["v_knear_tp"] = v_knear.get("binary_stats", {}).get("tp_yes")
    latencies = [float(r["latency_ms"]) for r in pred_rows if r.get("latency_ms") is not None]
    summ["mean_latency_ms"] = round(sum(latencies) / len(latencies), 2) if latencies else None

    out: dict[str, Any] = {
        "run_id": run_id,
        "method": method,
        "source_paper": source_paper,
        "dataset": dataset,
        "split": split,
        "model_id": model_id,
        "dtype": dtype_str,
        "use_medrag": bool(use_medrag),
        "method_kwargs": extra_kwargs,
        "metrics": summ,
        "condition_metrics": ev.get("condition_metrics", {}),
    }

    if baseline_pred_rows:
        base_joined = join_predictions_with_gold(raw_data_rows, baseline_pred_rows)
        boot = paired_cluster_bootstrap(
            {run_id: joined, "baseline": base_joined},
            comparator_model="baseline",
            n_replicates=n_replicates,
            seed=20261121,
        )
        out["bootstrap_vs_baseline"] = boot
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run CKA-MedVQA research-gap method benchmark.")
    parser.add_argument("--method", required=True, choices=list_methods())
    parser.add_argument("--dataset", required=True, choices=["slake", "vindr_cxr", "medxpertqa_mm"])
    parser.add_argument("--split", default="dev", choices=["dev", "test"])
    parser.add_argument("--data-file", type=Path, default=None)
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--model-revision", default=None)
    parser.add_argument("--use-4bit", action="store_true")
    parser.add_argument("--use-medrag", action="store_true", help="Attach fixed MedRAG/textbooks+StatPearls retriever")
    parser.add_argument("--max-statpearls", type=int, default=30000)
    parser.add_argument("--max-groups", type=int, default=None, help="Optional dev cap by group count (never for main 3B final test)")
    parser.add_argument("--allow-7b-test-slice", action="store_true", help="Allow --max-groups strictly for 7B backbone cross-check slices")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("results/research_gap"))
    parser.add_argument("--baseline-preds", type=Path, default=None, help="Optional B-R predictions.jsonl for paired bootstrap")
    parser.add_argument("--method-kwargs", default="{}", help="JSON dict of extra kwargs for method")
    args = parser.parse_args(argv)

    data_path = args.data_file or DATASET_PATHS[(args.dataset, args.split)]
    raw_rows = read_jsonl(data_path)
    records = [DataRecord.from_dict(r) for r in raw_rows]
    if args.max_groups is not None:
        if args.split == "test" and not args.allow_7b_test_slice:
            raise ValueError("--max-groups is forbidden on final test split (protocol rule).")
        keep_g = []
        seen = set()
        for r in records:
            if r.group_id not in seen:
                seen.add(r.group_id)
                keep_g.append(r.group_id)
            if len(keep_g) >= args.max_groups:
                break
        keep_set = set(keep_g)
        records = [r for r in records if r.group_id in keep_set]
        raw_rows = [r for r in raw_rows if str(r["group_id"]) in keep_set]

    spec = get_method(args.method)
    run_id = args.run_id or f"{args.method}_{args.dataset}_{args.split}"
    run_dir = args.output_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    pred_path = run_dir / "predictions.jsonl"
    audit_path = run_dir / "method_audit.jsonl"

    extra_kwargs: dict[str, Any] = json.loads(args.method_kwargs)
    model_rev = args.model_revision
    if model_rev is None and args.model_id == DEFAULT_MODEL_ID:
        model_rev = DEFAULT_MODEL_REVISION
    print(f"[{run_id}] Loading backbone {args.model_id} (rev={model_rev}, n_records={len(records)})...")
    model, processor, dtype = load_qwen_model_and_processor(
        model_id=args.model_id,
        model_revision=model_rev,
        use_4bit=args.use_4bit,
    )
    scorer = BiomedCLIPScorer() if (spec.needs_scorer or args.use_medrag) else None
    retriever = (
        load_medrag_hf_corpus(include_textbooks=True, include_statpearls=True, max_statpearls=args.max_statpearls)
        if args.use_medrag
        else None
    )

    done_ids: set[str] = set()
    if pred_path.exists():
        for row in read_jsonl(pred_path):
            done_ids.add(str(row["sample_id"]))
        print(f"[{run_id}] Resuming: {len(done_ids)}/{len(records)} already done.")

    t_start = time.perf_counter()
    writer = PredictionWriter(pred_path)
    with audit_path.open("a", encoding="utf-8") as audit_fh:
        for i, rec in enumerate(records, start=1):
            if rec.sample_id in done_ids:
                continue
            pred, audit = predict_with_method(
                args.method,
                model=model,
                processor=processor,
                scorer=scorer,
                retriever=retriever,
                rec=rec,
                run_id=run_id,
                model_id=args.model_id,
                **extra_kwargs,
            )
            writer.write(pred)
            audit_fh.write(json.dumps(audit, ensure_ascii=False) + "\n")
            if i % 50 == 0 or i == len(records):
                print(f"[{run_id}] {i}/{len(records)} ({time.perf_counter() - t_start:.1f}s)")

    pred_rows = read_jsonl(pred_path)
    base_rows = read_jsonl(args.baseline_preds) if (args.baseline_preds and args.baseline_preds.exists()) else None
    summary = compute_run_summary(
        raw_data_rows=raw_rows,
        pred_rows=pred_rows,
        run_id=run_id,
        method=args.method,
        source_paper=spec.source_paper,
        dataset=args.dataset,
        split=args.split,
        model_id=args.model_id,
        dtype_str=str(dtype),
        use_medrag=bool(args.use_medrag),
        extra_kwargs=extra_kwargs,
        baseline_pred_rows=base_rows,
    )

    out_summary = run_dir / "summary.json"
    out_summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{run_id}] DONE -> {out_summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
