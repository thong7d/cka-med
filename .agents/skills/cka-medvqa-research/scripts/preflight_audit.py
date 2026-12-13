"""Zero-dependency preflight audit script for CKA-MedVQA.

Uses only Python 3.10+ standard library so it runs anywhere (local Windows,
Colab, Kaggle, or CI) without requiring the project virtualenv.

Subcommands:
  manifest     Verify dataset manifest SHA-256 checksums, schema, and anti-leakage.
  predictions  Verify prediction JSONL files have zero duplicates and 100% coverage.
  claims       Scan Markdown reports/scripts for unsupported clinical or license claims.
  all          Run manifest (poc_v1.json) and claims audit on core docs/reports.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any


ORGAN_LEAK_TERMS = (
    "lung", "lungs", "heart", "liver", "kidney", "kidneys", "brain", "spleen",
    "stomach", "esophagus", "colon", "rectum", "small bowel", "small intestine",
    "large intestine", "bladder", "spinal cord", "spine", "trachea", "larynx",
    "pharynx", "tooth", "teeth", "tongue", "thyroid", "pancreas", "gallbladder",
    "eye", "eyes", "ear", "ears",
)

REQUIRED_DATA_RECORD_KEYS = (
    "sample_id", "group_id", "image_id", "img_name", "source_dataset",
    "source_version", "source_qid", "image_path", "image_sha256", "image_dhash",
    "modality", "original_question", "original_answer", "normalized_answer",
    "task_type", "task_eligibility_rationale", "split", "condition",
    "context_pack_id", "context_text", "context_source_entries",
    "rendering_version", "gold_invariant", "provenance_quality", "reviewer_type",
)

ALLOWED_SPLITS = {"train", "dev", "validation", "test"}
ALLOWED_TASKS = {"V", "J", "C"}
ALLOWED_CONDITIONS = {"K0", "Khelp", "Kirrel", "Knear", "Kfalse", "O-H"}

NEGATION_HINTS = (
    "không", "chưa", "cấm", "tránh", "tuyệt đối không", "never", "not ",
    "no ", "without", "prohibit", "forbidden", "do not", "don't", "cannot",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON at {path}:{idx}: {exc}") from exc
    return rows


def audit_manifest_cmd(manifest_path: Path, *, require_images: bool = False) -> dict[str, Any]:
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    errors: list[str] = []
    warnings: list[str] = []
    split_images: dict[str, set[str]] = {}
    split_hashes: dict[str, set[str]] = {}
    sample_ids: set[str] = set()
    total_records = 0
    missing_image_files = 0

    for sp in ("train", "dev", "test"):
        rel_file = manifest.get("files", {}).get(sp)
        if not rel_file:
            errors.append(f"Missing files.{sp} entry in manifest.")
            continue
        fpath = Path(rel_file)
        if not fpath.exists():
            errors.append(f"Missing split file for {sp}: {fpath}")
            continue

        expected_sha = manifest.get("splits", {}).get(sp, {}).get("file_sha256")
        actual_sha = _sha256_file(fpath)
        if expected_sha and actual_sha != expected_sha:
            errors.append(f"SHA-256 mismatch for {sp}: expected {expected_sha}, got {actual_sha}")

        rows = _read_jsonl(fpath)
        imgs: set[str] = set()
        hashes: set[str] = set()

        for row in rows:
            total_records += 1
            sid = str(row.get("sample_id") or "")
            if not sid:
                errors.append(f"Empty sample_id in {sp}")
                continue
            if sid in sample_ids:
                errors.append(f"Duplicate sample_id across splits: {sid}")
            sample_ids.add(sid)

            missing_keys = [k for k in REQUIRED_DATA_RECORD_KEYS if k not in row]
            if missing_keys:
                errors.append(f"{sid} missing required keys: {missing_keys}")
                continue

            if row["split"] not in ALLOWED_SPLITS:
                errors.append(f"{sid} invalid split: {row['split']}")
            if row["task_type"] not in ALLOWED_TASKS:
                errors.append(f"{sid} invalid task_type: {row['task_type']}")
            if row["condition"] not in ALLOWED_CONDITIONS:
                errors.append(f"{sid} invalid condition: {row['condition']}")

            if row["condition"] == "K0" and str(row["context_text"]).strip():
                errors.append(f"{sid} has K0 condition with non-empty context_text")
            if bool(row.get("oracle_context", False)) and row["condition"] != "O-H":
                errors.append(f"{sid} has oracle_context=True outside O-H condition")

            img_path = Path(str(row["image_path"]))
            if "mask" in img_path.name.lower():
                errors.append(f"{sid} references a mask image: {img_path}")
            if not img_path.exists():
                missing_image_files += 1
                if require_images:
                    errors.append(f"{sid} missing local image file: {img_path}")

            if row["task_type"] == "J" and row["condition"] == "Khelp":
                q_low = f" {str(row['original_question']).lower()} "
                for term in ORGAN_LEAK_TERMS:
                    if re.search(rf"\b{re.escape(term)}\b", q_low):
                        errors.append(f"Organ '{term}' leaked in J:Khelp question {sid}")

            imgs.add(str(row["img_name"]))
            hashes.add(str(row["image_sha256"]))

        split_images[sp] = imgs
        split_hashes[sp] = hashes

    for a, b in (("train", "dev"), ("train", "test"), ("dev", "test")):
        img_overlap = split_images.get(a, set()) & split_images.get(b, set())
        sha_overlap = split_hashes.get(a, set()) & split_hashes.get(b, set())
        if img_overlap:
            errors.append(f"Cross-split img_name overlap ({a} vs {b}): {sorted(img_overlap)}")
        if sha_overlap:
            errors.append(f"Cross-split image_sha256 overlap ({a} vs {b}): {sorted(sha_overlap)}")

    if missing_image_files > 0 and not require_images:
        warnings.append(
            f"{missing_image_files} record image_path(s) not present locally (expected when data/raw/ is gitignored; pass --require-images on GPU runner)."
        )

    return {
        "manifest_path": manifest_path.as_posix(),
        "total_records_checked": total_records,
        "unique_sample_ids": len(sample_ids),
        "warnings": warnings,
        "errors": errors,
        "status": "PASS" if not errors else "FAIL",
    }


def audit_predictions_cmd(data_path: Path, prediction_paths: list[Path]) -> dict[str, Any]:
    data_rows = _read_jsonl(data_path)
    eligible_sids = {
        str(r["sample_id"]) for r in data_rows if r.get("exclusion_reason") is None
    }

    results: list[dict[str, Any]] = []
    any_fail = False

    for p in prediction_paths:
        if not p.exists():
            results.append({"path": p.as_posix(), "status": "FAIL", "error": "File not found"})
            any_fail = True
            continue

        preds = _read_jsonl(p)
        seen_keys: set[tuple[str, str]] = set()
        duplicates: list[tuple[str, str]] = []
        pred_sids: set[str] = set()
        valid_cnt = abstained_cnt = invalid_cnt = error_cnt = 0

        for row in preds:
            key = (str(row.get("run_id")), str(row.get("sample_id")))
            if key in seen_keys:
                duplicates.append(key)
            seen_keys.add(key)
            pred_sids.add(str(row.get("sample_id")))
            if row.get("error"):
                error_cnt += 1
            if bool(row.get("abstained", False)):
                abstained_cnt += 1
            elif bool(row.get("valid_output", False)):
                valid_cnt += 1
            else:
                invalid_cnt += 1

        missing_sids = sorted(eligible_sids - pred_sids)
        extra_sids = sorted(pred_sids - eligible_sids)
        status = "PASS" if (not duplicates and not missing_sids) else "FAIL"
        if status == "FAIL":
            any_fail = True

        results.append(
            {
                "path": p.as_posix(),
                "n_eligible": len(eligible_sids),
                "n_predictions": len(preds),
                "missing_count": len(missing_sids),
                "extra_count": len(extra_sids),
                "duplicate_keys": len(duplicates),
                "valid_output": valid_cnt,
                "abstained": abstained_cnt,
                "invalid_output": invalid_cnt,
                "error_records": error_cnt,
                "status": status,
            }
        )

    return {
        "data_path": data_path.as_posix(),
        "files": results,
        "status": "FAIL" if any_fail else "PASS",
    }


def audit_claims_cmd(paths: list[Path]) -> dict[str, Any]:
    patterns = [
        ("CLINICAL_OVERCLAIM", re.compile(r"\b(clinically validated|clinical safety|clinically safe|safe for patients)\b", re.IGNORECASE)),
        ("PATIENT_DISJOINT_CLAIM", re.compile(r"\bpatient[- ]disjoint\b", re.IGNORECASE)),
        ("SOTA_CLAIM", re.compile(r"\b(state[- ]of[- ]the[- ]art|sota)\b", re.IGNORECASE)),
        ("APACHE_QWEN_MISMATCH", re.compile(r"apache\s*2\.0", re.IGNORECASE)),
    ]

    findings: list[dict[str, Any]] = []
    checked_files: list[str] = []

    for p in paths:
        if not p.exists():
            findings.append({"file": p.as_posix(), "line": 0, "rule": "MISSING_FILE", "snippet": "File does not exist"})
            continue
        checked_files.append(p.as_posix())
        lines = p.read_text(encoding="utf-8").splitlines()
        for idx, line in enumerate(lines, start=1):
            low = line.lower()
            # Skip explicit disclaimers/negations or code/rule tables documenting prohibitions
            if any(hint in low for hint in NEGATION_HINTS):
                continue
            for rule_name, pat in patterns:
                if pat.search(line):
                    if rule_name == "APACHE_QWEN_MISMATCH" and "qwen" not in low:
                        continue
                    findings.append(
                        {
                            "file": p.as_posix(),
                            "line": idx,
                            "rule": rule_name,
                            "snippet": line.strip()[:140],
                        }
                    )

    return {
        "checked_files": checked_files,
        "advisory_findings": findings,
        "finding_count": len(findings),
        "status": "PASS",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CKA-MedVQA zero-dependency preflight audit.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_man = sub.add_parser("manifest", help="Audit dataset manifest and JSONL splits.")
    p_man.add_argument("--manifest", required=True, help="Path to manifest JSON (e.g., data/manifests/poc_v1.json)")
    p_man.add_argument("--require-images", action="store_true", help="Fail if local image files are missing.")

    p_pred = sub.add_parser("predictions", help="Audit prediction JSONL coverage and duplicates.")
    p_pred.add_argument("--data", required=True, help="Reference split JSONL (e.g., data/processed/test.jsonl)")
    p_pred.add_argument("--predictions", nargs="+", required=True, help="One or more predictions.jsonl files.")

    p_clm = sub.add_parser("claims", help="Scan Markdown files for risky overclaims or license mismatches.")
    p_clm.add_argument("--paths", nargs="+", required=True, help="Markdown file paths to scan.")

    sub.add_parser("all", help="Run default manifest + core report claim hygiene checks.")

    args = parser.parse_args(argv)

    if args.cmd == "manifest":
        res = audit_manifest_cmd(Path(args.manifest), require_images=args.require_images)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res["status"] == "PASS" else 1

    if args.cmd == "predictions":
        res = audit_predictions_cmd(Path(args.data), [Path(p) for p in args.predictions])
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res["status"] == "PASS" else 1

    if args.cmd == "claims":
        res = audit_claims_cmd([Path(p) for p in args.paths])
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "all":
        man_res = audit_manifest_cmd(Path("data/manifests/poc_v1.json"), require_images=False)
        clm_res = audit_claims_cmd(
            [
                Path("README.md"),
                Path("reports/phase_7/POC_REPORT.md"),
                Path("docs/ADAPTIVE_GATE_FINAL_RESULTS.md"),
                Path("docs/THESIS_PROPOSAL_ROADMAP.md"),
            ]
        )
        out = {"manifest": man_res, "claims": clm_res}
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0 if man_res["status"] == "PASS" else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
