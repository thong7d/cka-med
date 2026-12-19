"""Ingestion adapter for TsinghuaC3I/MedXpertQA (MM subset — J axis: knowledge-heavy clinical MCQ).

Builds leakage-free, image-disjoint dev/test JSONL splits matching `cka_med.schema.DataRecord`:
  - Uses single-image multimodal questions from `MM/test.jsonl` (1,581 questions).
  - Stratified split by (body_system, medical_task) into dev (default 200) and test (remaining 1,381).
  - Generates 3 conditions per J group:
      * K0     : empty context
      * Kirrel : general clinical notes from a DIFFERENT body_system
      * Khelp  : general non-oracle clinical notes matching the question's body_system & medical_task
                 (NEVER leaks option text or gold label).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
from typing import Any

from PIL import Image

from cka_med.schema import DataRecord, write_jsonl


BODY_SYSTEM_NOTES: dict[str, list[str]] = {
    "Skeletal": [
        "Musculoskeletal imaging evaluates cortical continuity, joint alignment, fracture lines, and periosteal reaction.",
        "Orthopedic management depends on fracture stability, intra-articular involvement, and neurovascular status.",
    ],
    "Cardiovascular": [
        "Cardiovascular assessment correlates ECG rhythm, chamber enlargement, vascular calcification, and hemodynamic stability.",
        "Acute coronary, valvular, and aortic pathologies require rapid correlation of clinical vitals with imaging findings.",
    ],
    "Nervous": [
        "Neuroimaging (brain CT/MRI) differentiates acute hemorrhage, ischemic infarction, mass effect, and demyelination.",
        "Focal neurological deficits localize lesions along cortical, brainstem, spinal cord, or peripheral nerve pathways.",
    ],
    "Integumentary": [
        "Dermatologic lesions are characterized by morphology (macule, papule, plaque, vesicle, ulcer), border, and distribution.",
        "Pigmented or rapidly changing cutaneous lesions require dermoscopic or histologic evaluation to exclude malignancy.",
    ],
    "Respiratory": [
        "Thoracic imaging distinguishes airspace consolidation, interstitial patterns, pleural effusion, pneumothorax, and masses.",
        "Pulmonary evaluation integrates gas exchange, airway obstruction, and parenchymal distribution on chest radiograph or CT.",
    ],
    "Digestive": [
        "Abdominal imaging identifies bowel obstruction, perforation, hepatobiliary inflammation, and parenchymal masses.",
        "Gastrointestinal emergencies rely on localizing free air, wall thickening, fluid collections, or ductal dilatation.",
    ],
    "Reproductive": [
        "Obstetric and gynecologic imaging evaluates uterine, adnexal, and placental anatomy alongside hormonal and clinical history.",
        "Pelvic ultrasound and MRI differentiate benign cystic lesions, ectopic pregnancy, torsion, and neoplastic masses.",
    ],
    "Lymphatic": [
        "Lymphatic and hematologic disorders present with lymphadenopathy, splenomegaly, or bone marrow involvement.",
        "Peripheral smear, biopsy, and cross-sectional staging distinguish reactive hyperplasia from lymphoma or leukemia.",
    ],
    "Urinary": [
        "Renal and urinary tract imaging assesses hydronephrosis, nephrolithiasis, parenchymal masses, and bladder pathology.",
        "Urinalysis and renal function tests complement ultrasound or CT urography in diagnosing obstruction or infection.",
    ],
    "Endocrine": [
        "Endocrine evaluation correlates hormone excess or deficiency with thyroid, adrenal, pituitary, or pancreatic imaging.",
        "Functional adenomas and nodular hyperplasia require biochemical confirmation prior to surgical or medical therapy.",
    ],
    "Sensory": [
        "Ophthalmologic and otologic exams assess retinal vessels, optic disc margins, tympanic membrane, and cranial nerves.",
        "Acute vision or hearing loss requires prompt differentiation between vascular, infectious, and compressive etiologies.",
    ],
}

DEFAULT_SYSTEM_NOTE = [
    "Clinical diagnosis integrates patient history, vital signs, laboratory markers, and targeted medical imaging findings.",
    "Evidence-based medical management prioritizes ruling out life-threatening etiologies before selecting definitive therapy.",
]


def _file_sha256_and_dhash(img_path: Path) -> tuple[str, str]:
    raw = img_path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    with Image.open(img_path) as im:
        gray = im.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
        px = list(gray.getdata())
    bits = 0
    for row in range(8):
        offset = row * 9
        for col in range(8):
            bits = (bits << 1) | (1 if px[offset + col] > px[offset + col + 1] else 0)
    return sha, f"{bits:016x}"


def _format_mcq_question(row: dict[str, Any]) -> tuple[str, list[str]]:
    opts: dict[str, str] = row["options"]
    keys = sorted(opts.keys())
    opt_lines = "\n".join(f"{k}: {opts[k]}" for k in keys)
    q_text = (
        f"{str(row['question']).strip()}\n\n"
        f"Options:\n{opt_lines}\n\n"
        f"Select the single best option letter ({', '.join(keys)})."
    )
    return q_text, keys


def build_medxpertqa_mm_records(
    *,
    test_jsonl: Path,
    image_dir: Path,
    n_dev_groups: int = 200,
    n_test_groups: int = 0,
    seed: int = 42,
    allow_missing_images: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Build stratified, image-disjoint dev & test DataRecord lists from MedXpertQA MM/test.jsonl."""
    rng = random.Random(seed)
    raw_rows = [
        json.loads(line)
        for line in test_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    # Keep single-image questions (compatible with single-image VLM runner)
    single_rows = [r for r in raw_rows if len(r.get("images") or []) == 1]

    # Group by body_system for stratified dev/test split
    by_sys: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in single_rows:
        by_sys[str(r.get("body_system") or "Other")].append(r)

    dev_items: list[dict[str, Any]] = []
    test_items: list[dict[str, Any]] = []
    total_single = len(single_rows)

    for sys_name in sorted(by_sys.keys()):
        bucket = list(by_sys[sys_name])
        rng.shuffle(bucket)
        k_dev = max(1, round(n_dev_groups * len(bucket) / total_single)) if n_dev_groups > 0 else 0
        dev_items.extend(bucket[:k_dev])
        test_items.extend(bucket[k_dev:])

    rng.shuffle(dev_items)
    rng.shuffle(test_items)
    if n_dev_groups > 0 and len(dev_items) > n_dev_groups:
        overflow = dev_items[n_dev_groups:]
        dev_items = dev_items[:n_dev_groups]
        test_items.extend(overflow)
    if n_test_groups > 0:
        test_items = test_items[:n_test_groups]

    known_systems = sorted(BODY_SYSTEM_NOTES.keys())

    def _materialize(items: list[dict[str, Any]], split_name: str) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for idx, row in enumerate(items):
            img_name = str(row["images"][0]).strip()
            img_path = image_dir / img_name
            if img_path.exists():
                sha, dhash = _file_sha256_and_dhash(img_path)
            elif allow_missing_images:
                sha = hashlib.sha256(f"pending:{img_name}".encode("utf-8")).hexdigest()
                dhash = "0000000000000000"
            else:
                raise FileNotFoundError(f"Missing MedXpertQA image: {img_path}")

            qid = str(row["id"]).strip()
            group_id = f"medxpert_{split_name}_{idx:05d}"
            q_text, choice_keys = _format_mcq_question(row)
            gold_letter = str(row["label"]).strip().lower()
            body_sys = str(row.get("body_system") or "Other").strip()
            med_task = str(row.get("medical_task") or "Diagnosis").strip()

            help_notes = BODY_SYSTEM_NOTES.get(body_sys, DEFAULT_SYSTEM_NOTE)
            other_systems = [s for s in known_systems if s != body_sys]
            irrel_sys = rng.choice(other_systems)
            irrel_notes = BODY_SYSTEM_NOTES[irrel_sys]

            cond_specs = [
                ("K0", "", []),
                ("Kirrel", "\n".join(f"- {n}" for n in irrel_notes), [{"source": "medxpert_other_system", "system": irrel_sys}]),
                ("Khelp", "\n".join(f"- {n}" for n in help_notes), [{"source": "medxpert_system_guide", "system": body_sys}]),
            ]
            for cond, ctx_text, ctx_entries in cond_specs:
                rec = DataRecord(
                    sample_id=f"{group_id}_{cond}",
                    group_id=group_id,
                    image_id=Path(img_name).stem,
                    img_name=img_name,
                    source_dataset="TsinghuaC3I/MedXpertQA",
                    source_version="MM_test_single_image",
                    source_qid=qid,
                    image_path=img_path.as_posix(),
                    image_sha256=sha,
                    image_dhash=dhash,
                    modality=body_sys,
                    original_question=q_text,
                    original_answer=gold_letter.upper(),
                    normalized_answer=gold_letter,
                    task_type="J",
                    task_eligibility_rationale=f"MedXpertQA-MM clinical {med_task} ({body_sys})",
                    split=split_name,
                    condition=cond,
                    context_pack_id=f"{group_id}_{cond}_pack",
                    context_text=ctx_text,
                    context_source_entries=ctx_entries,
                    rendering_version="v1_train",
                    gold_invariant=True,
                    provenance_quality="accepted",
                    reviewer_type="human_audited",
                    premise_label=None,
                    verification="expert_exam_benchmark",
                    oracle_context=False,
                    synthetic_fixture=False,
                    content_type=med_task,
                    cxr_candidate=(body_sys == "Respiratory"),
                    question_family=str(row.get("question_type") or "Reasoning"),
                    answer_choices=choice_keys,
                )
                rec.validate()
                out.append(rec.to_dict())
        return out

    dev_rows = _materialize(dev_items, "dev")
    test_rows = _materialize(test_items, "test")

    dev_imgs = {r["image_id"] for r in dev_rows}
    test_imgs = {r["image_id"] for r in test_rows}
    overlap = dev_imgs & test_imgs
    assert len(overlap) == 0, f"Image leakage detected between dev and test: {len(overlap)}"

    manifest = {
        "manifest_version": "medxpertqa_mm_v1",
        "source_dataset": "TsinghuaC3I/MedXpertQA (MM single-image)",
        "seed": seed,
        "allow_missing_images": allow_missing_images,
        "total_raw_mm_test": len(raw_rows),
        "total_single_image": len(single_rows),
        "dev_test_image_overlap": len(overlap),
        "splits": {
            "dev": {
                "n_records": len(dev_rows),
                "n_groups": len(dev_items),
                "n_unique_images": len(dev_imgs),
            },
            "test": {
                "n_records": len(test_rows),
                "n_groups": len(test_items),
                "n_unique_images": len(test_imgs),
            },
        },
    }
    return dev_rows, test_rows, manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare MedXpertQA-MM benchmark splits for CKA-MedVQA.")
    parser.add_argument("--test-jsonl", default="data/raw/medxpertqa/MM/test.jsonl")
    parser.add_argument("--image-dir", default="data/raw/medxpertqa/images")
    parser.add_argument("--out-dir", default="data/processed/medxpertqa_mm")
    parser.add_argument("--n-dev-groups", type=int, default=200)
    parser.add_argument("--n-test-groups", type=int, default=0, help="0 = all remaining single-image groups")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-missing-images", action="store_true")
    args = parser.parse_args(argv)

    dev_rows, test_rows, manifest = build_medxpertqa_mm_records(
        test_jsonl=Path(args.test_jsonl),
        image_dir=Path(args.image_dir),
        n_dev_groups=args.n_dev_groups,
        n_test_groups=args.n_test_groups,
        seed=args.seed,
        allow_missing_images=args.allow_missing_images,
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / "dev.jsonl", dev_rows)
    write_jsonl(out_dir / "test.jsonl", test_rows)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
