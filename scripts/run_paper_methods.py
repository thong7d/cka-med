"""Unified CLI runner for published training-free methods (VCD/CAD, PAI, CCoT, BiomedCLIP-CRAG)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import yaml

from cka_med.inference.methods import (
    BiomedCLIPScorer,
    predict_record_biomedclip_crag,
    predict_record_ccot,
    predict_record_pai,
    predict_record_unified_hybrid,
    predict_record_vcd_cad,
)
from cka_med.inference.qwen_runner import (
    DEFAULT_MODEL_ID,
    DEFAULT_MODEL_REVISION,
    load_qwen_model_and_processor,
)
from cka_med.manifest import build_run_manifest, save_json
from cka_med.schema import DataRecord, PredictionWriter, read_jsonl


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run published training-free MedVQA methods.")
    parser.add_argument(
        "--config",
        default="configs/experiments/paper_methods.yaml",
        help="Experiment YAML config path.",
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

    # Lazy-load BiomedCLIPScorer only if any selected run requires it
    scorer_cache: dict[str, BiomedCLIPScorer] = {}
    out_root = Path(cfg.get("output_dir", "artifacts/runs_t4_fp16"))
    seed = int(cfg.get("seed", 42))

    for run_spec in runs:
        method = str(run_spec["method"])
        run_id = f"{run_spec['run_id']}_{args.split}"
        model_label = run_spec.get("model_label", run_spec["run_id"])

        run_dir = out_root / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        pred_path = run_dir / "predictions.jsonl"
        audit_path = run_dir / "method_audit.jsonl"

        writer = PredictionWriter(pred_path, overwrite=False)
        existing_sids = {sid for _, sid in writer.seen_keys}

        scorer: BiomedCLIPScorer | None = None
        if method in ("biomedclip_crag", "unified_hybrid"):
            bclip_id = str(
                run_spec.get(
                    "biomedclip_model_id",
                    "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
                )
            )
            if bclip_id not in scorer_cache:
                scorer_cache[bclip_id] = BiomedCLIPScorer(model_id=bclip_id)
            scorer = scorer_cache[bclip_id]

        sg_cache: dict[tuple[str, str], str] = {}
        n_new = 0
        with audit_path.open("a", encoding="utf-8") as audit_fh:
            for rec in records:
                if rec.sample_id in existing_sids:
                    continue
                if method == "vcd_cad":
                    pred, audit = predict_record_vcd_cad(
                        model=model,
                        processor=processor,
                        rec=rec,
                        run_id=run_id,
                        model_id=model_label,
                        vcd_alpha=float(run_spec.get("vcd_alpha", 1.0)),
                        vcd_beta_apc=float(run_spec.get("vcd_beta_apc", 0.1)),
                        noise_step=int(run_spec.get("noise_step", 500)),
                        apply_vcd_on_k0=bool(run_spec.get("apply_vcd_on_k0", False)),
                        cad_beta_j=float(run_spec.get("cad_beta_j", 0.0)),
                        seed=seed,
                    )
                elif method == "pai":
                    pred, audit = predict_record_pai(
                        model=model,
                        processor=processor,
                        rec=rec,
                        run_id=run_id,
                        model_id=model_label,
                        attn_boost=float(run_spec.get("attn_boost", 0.6)),
                        start_layer=int(run_spec.get("start_layer", 2)),
                        end_layer=run_spec.get("end_layer"),
                        text_refine_alpha=float(run_spec.get("text_refine_alpha", 0.5)),
                        apply_on_k0=bool(run_spec.get("apply_on_k0", False)),
                    )
                elif method == "ccot":
                    pred, audit = predict_record_ccot(
                        model=model,
                        processor=processor,
                        rec=rec,
                        run_id=run_id,
                        model_id=model_label,
                        max_sg_tokens=int(run_spec.get("max_sg_tokens", 64)),
                        sg_cache=sg_cache,
                    )
                elif method == "biomedclip_crag":
                    assert scorer is not None
                    pred, audit = predict_record_biomedclip_crag(
                        model=model,
                        processor=processor,
                        scorer=scorer,
                        rec=rec,
                        run_id=run_id,
                        model_id=model_label,
                        tau_low=float(run_spec.get("tau_low", 0.28)),
                        tau_high=float(run_spec.get("tau_high", 0.38)),
                        entropy_threshold=float(run_spec.get("entropy_threshold", 0.35)),
                        contrastive_alpha=float(run_spec.get("contrastive_alpha", 0.5)),
                        filter_joint_context=bool(run_spec.get("filter_joint_context", False)),
                        top_k_j=run_spec.get("top_k_j"),
                    )
                elif method == "unified_hybrid":
                    assert scorer is not None
                    pred, audit = predict_record_unified_hybrid(
                        model=model,
                        processor=processor,
                        scorer=scorer,
                        rec=rec,
                        run_id=run_id,
                        model_id=model_label,
                        router_mode=str(run_spec.get("router_mode", "auto")),
                        tau_low=float(run_spec.get("tau_low", 0.28)),
                        tau_high=float(run_spec.get("tau_high", 0.38)),
                        entropy_threshold=float(run_spec.get("entropy_threshold", 0.35)),
                        contrastive_alpha=float(run_spec.get("contrastive_alpha", 0.5)),
                        max_sg_tokens=int(run_spec.get("max_sg_tokens", 64)),
                        max_new_tokens_j=int(run_spec.get("max_new_tokens_j", 24)),
                        sg_cache=sg_cache,
                    )
                else:
                    raise ValueError(f"Unsupported method '{method}' in {run_id}")

                writer.write(pred)
                audit_fh.write(json.dumps(audit, ensure_ascii=False) + "\n")
                n_new += 1

        manifest = build_run_manifest(
            run_id=run_id,
            model_id=model_label,
            model_revision=model_rev,
            split=args.split,
            seed=seed,
            config=run_spec,
            data_manifest_path=cfg.get("data_manifest_path"),
            extra={
                "dtype": str(dtype),
                "n_selected": len(records),
                "n_new_written": n_new,
                "predictions_path": pred_path.as_posix(),
                "method_audit_path": audit_path.as_posix(),
            },
        )
        save_json(run_dir / "run_manifest.json", manifest)
        print(
            json.dumps(
                {
                    "run_id": run_id,
                    "method": method,
                    "n_records": len(records),
                    "n_new_written": n_new,
                    "predictions": pred_path.as_posix(),
                }
            )
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
