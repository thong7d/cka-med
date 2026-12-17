"""CLI runner for Adaptive Entropy-Gated & Visually-Grounded Knowledge Injection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import yaml

from cka_med.inference.adaptive_gate import predict_record_adaptive
from cka_med.inference.qwen_runner import (
    DEFAULT_MODEL_ID,
    DEFAULT_MODEL_REVISION,
    load_qwen_model_and_processor,
)
from cka_med.manifest import build_run_manifest, save_json
from cka_med.schema import DataRecord, PredictionWriter, read_jsonl


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Adaptive Gate CKA-MedVQA inference.")
    parser.add_argument(
        "--config",
        default="configs/experiments/adaptive_gate.yaml",
        help="Adaptive gate YAML config path.",
    )
    parser.add_argument("--split", required=True, choices=("train", "dev", "test"))
    parser.add_argument("--limit", type=int, default=0, help="Optional limit on records (0 = all).")
    parser.add_argument(
        "--run-id",
        default=None,
        help="Optional single run_id from config to execute (default: all runs in config).",
    )
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    data_path = Path(cfg["data_files"][args.split])
    if not data_path.exists():
        print(f"Data file not found: {data_path}", file=sys.stderr)
        return 2

    records = [DataRecord.from_dict(r) for r in read_jsonl(data_path)]
    if args.limit > 0:
        records = records[: args.limit]

    runs = cfg.get("runs", [])
    if args.run_id is not None:
        runs = [r for r in runs if r["run_id"] == args.run_id]
    if not runs:
        print("No matching runs found in config.", file=sys.stderr)
        return 2

    model_id = cfg.get("base_model_id", DEFAULT_MODEL_ID)
    model_rev = cfg.get("base_model_revision", DEFAULT_MODEL_REVISION)
    adapter_path = cfg.get("adapter_path")
    if adapter_path and not Path(adapter_path).exists():
        print(f"Adapter checkpoint not found: {adapter_path}", file=sys.stderr)
        return 2

    model, processor, dtype = load_qwen_model_and_processor(
        model_id=model_id,
        model_revision=model_rev,
        adapter_path=adapter_path,
        min_pixels=int(cfg.get("min_pixels", 256 * 28 * 28)),
        max_pixels=int(cfg.get("max_pixels", 512 * 28 * 28)),
        use_4bit=bool(cfg.get("use_4bit", False)),
    )
    model.eval()

    out_root = Path(cfg.get("output_dir", "artifacts/runs"))
    for run_spec in runs:
        run_id = f"{run_spec['run_id']}_{args.split}"
        run_dir = out_root / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        pred_path = run_dir / "predictions.jsonl"
        audit_path = run_dir / "gate_audit.jsonl"

        writer = PredictionWriter(pred_path, overwrite=False)
        existing_sids = {sid for _, sid in writer.seen_keys}

        n_triggered = 0
        with audit_path.open("a", encoding="utf-8") as audit_fh:
            for rec in records:
                if rec.sample_id in existing_sids:
                    continue
                pred, gate_meta = predict_record_adaptive(
                    model=model,
                    processor=processor,
                    rec=rec,
                    run_id=run_id,
                    model_id=run_spec.get("model_label", run_spec["run_id"]),
                    entropy_threshold=float(run_spec.get("entropy_threshold", 0.35)),
                    contrastive_alpha=float(run_spec.get("contrastive_alpha", 0.5)),
                    use_visual_filter=bool(run_spec.get("use_visual_filter", True)),
                    filter_threshold=float(run_spec.get("filter_threshold", 0.55)),
                    filter_joint_context=bool(run_spec.get("filter_joint_context", False)),
                )
                writer.write(pred)
                audit_fh.write(json.dumps(gate_meta, ensure_ascii=False) + "\n")
                if gate_meta.get("gate_triggered"):
                    n_triggered += 1

        manifest = build_run_manifest(
            run_id=run_id,
            model_id=run_spec.get("model_label", run_spec["run_id"]),
            model_revision=model_rev,
            split=args.split,
            seed=int(cfg.get("seed", 42)),
            config=run_spec,
            data_manifest_path=cfg.get("data_manifest_path"),
            extra={
                "dtype": str(dtype),
                "n_selected": len(records),
                "n_gate_triggered_new": n_triggered,
                "predictions_path": pred_path.as_posix(),
                "gate_audit_path": audit_path.as_posix(),
            },
        )
        save_json(run_dir / "run_manifest.json", manifest)
        print(
            json.dumps(
                {
                    "run_id": run_id,
                    "n_records": len(records),
                    "n_gate_triggered_new": n_triggered,
                    "predictions": pred_path.as_posix(),
                }
            )
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
