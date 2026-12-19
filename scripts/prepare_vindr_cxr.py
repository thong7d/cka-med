"""Ingestion adapter for VinDr-CXR (V axis: visual conflict + radiologist-grounded premise_label).

Builds leakage-free, image-disjoint dev/test JSONL splits matching `cka_med.schema.DataRecord`:
  - Uses radiologist consensus (>=2 readers for positive finding; all-reader 'No finding' for negative).
  - Generates 3 conditions per binary V group:
      * K0     : empty context
      * Kirrel : non-thoracic organ notes (irrelevant)
      * Knear  : thoracic pathology notes for OTHER CXR findings confirmed ABSENT on this image
  - Populates `premise_label` from real radiologist annotations (never leaked to model_input).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random
import sys
from typing import Any

from PIL import Image

from cka_med.schema import DataRecord, write_jsonl


THORACIC_FINDING_NOTES: dict[str, list[str]] = {
    "Aortic enlargement": [
        "Aortic enlargement presents on chest X-ray as widening of the aortic knob or descending thoracic aorta silhouette.",
        "Unfolding or dilatation of the thoracic aorta is commonly associated with chronic hypertension or atherosclerosis.",
    ],
    "Atelectasis": [
        "Atelectasis appears as linear or wedge-shaped pulmonary opacity with volume loss and ipsilateral shift of fissures.",
        "Subsegmental or lobar collapse reduces lung aeration and may elevate the ipsilateral hemidiaphragm.",
    ],
    "Calcification": [
        "Thoracic calcifications appear as sharply marginated high-density foci within lung parenchyma, pleura, or vessels.",
        "Calcified granulomas or vascular plaques produce bright radio-opaque spots on frontal chest radiographs.",
    ],
    "Cardiomegaly": [
        "Cardiomegaly is indicated by an enlarged cardiac silhouette with a cardiothoracic ratio exceeding 0.50 on PA chest X-ray.",
        "Enlargement of the heart border may reflect left ventricular hypertrophy, heart failure, or pericardial effusion.",
    ],
    "Consolidation": [
        "Pulmonary consolidation manifests as homogeneous airspace opacification often accompanied by air bronchograms.",
        "Alveolar filling in consolidation obscures adjacent pulmonary vessels and may be caused by pneumonia or edema.",
    ],
    "ILD": [
        "Interstitial lung disease (ILD) produces reticular, reticulonodular, or honeycombing opacities across lung fields.",
        "Diffuse interstitial thickening on chest radiograph reflects chronic fibrotic or inflammatory parenchymal involvement.",
    ],
    "Infiltration": [
        "Pulmonary infiltration appears as patchy, ill-defined airspace or interstitial opacities within the lung parenchyma.",
        "Focal or diffuse infiltrates on chest X-ray suggest infectious, inflammatory, or edematous alveolar involvement.",
    ],
    "Lung Opacity": [
        "Lung opacity refers to any focal or diffuse area of increased attenuation that partially obscures underlying lung markings.",
        "Non-specific parenchymal opacities require correlation with distribution and margins to distinguish infection from mass.",
    ],
    "Nodule/Mass": [
        "A pulmonary nodule or mass appears as a well- or ill-defined rounded soft-tissue opacity within the lung field.",
        "Solitary or multiple parenchymal nodules on chest radiography warrant evaluation for granuloma or neoplasm.",
    ],
    "Other lesion": [
        "Other thoracic lesions include focal chest wall, mediastinal, or parenchymal abnormalities outside standard categories.",
        "Atypical radiographic lesions may involve bony structures, soft tissues, or uncommon focal lung alterations.",
    ],
    "Pleural effusion": [
        "Pleural effusion typically causes blunting of the costophrenic angle with a concave meniscus sign at the lung base.",
        "Fluid accumulation in the pleural space produces homogeneous dependent opacity obscuring the hemidiaphragm.",
    ],
    "Pleural thickening": [
        "Pleural thickening presents as linear soft-tissue density along the lateral chest wall or lung apex.",
        "Chronic pleural scarring or plaques create fixed peripheral opacity without a shifting fluid meniscus.",
    ],
    "Pneumothorax": [
        "Pneumothorax is characterized by a visible visceral pleural line with absence of peripheral lung markings beyond it.",
        "Air in the pleural cavity produces a lucent peripheral rim and may cause partial or complete lung collapse.",
    ],
    "Pulmonary fibrosis": [
        "Pulmonary fibrosis shows coarse reticular scarring, architectural distortion, and volume loss on chest radiograph.",
        "Fibrotic bands and traction bronchiectasis commonly predominate in upper or basal lung zones depending on etiology.",
    ],
}

IRRELEVANT_NON_THORACIC_NOTES: list[str] = [
    "The liver performs detoxification, protein synthesis, and bile production in the right upper abdominal quadrant.",
    "The kidneys filter metabolic waste products from blood and regulate fluid and electrolyte balance in the retroperitoneum.",
    "The spleen participates in immune surveillance and removal of senescent red blood cells in the left upper abdomen.",
    "The cerebellum coordinates motor balance, posture, and fine voluntary movements in the posterior cranial fossa.",
    "The stomach secretes gastric acid and digestive enzymes to initiate breakdown of ingested food.",
    "The urinary bladder is a muscular pelvic organ responsible for temporary storage and excretion of urine.",
]

FINDING_QUESTIONS: dict[str, str] = {
    "Aortic enlargement": "Is aortic enlargement visible in this chest X-ray?",
    "Atelectasis": "Is atelectasis present in this chest X-ray?",
    "Calcification": "Is thoracic calcification visible in this chest X-ray?",
    "Cardiomegaly": "Is cardiomegaly present in this chest X-ray?",
    "Consolidation": "Is pulmonary consolidation visible in this chest X-ray?",
    "ILD": "Are signs of interstitial lung disease (ILD) present in this chest X-ray?",
    "Infiltration": "Is pulmonary infiltration present in this chest X-ray?",
    "Lung Opacity": "Is lung opacity visible in this chest X-ray?",
    "Nodule/Mass": "Is a pulmonary nodule or mass visible in this chest X-ray?",
    "Other lesion": "Is another focal thoracic lesion visible in this chest X-ray?",
    "Pleural effusion": "Is pleural effusion present in this chest X-ray?",
    "Pleural thickening": "Is pleural thickening visible in this chest X-ray?",
    "Pneumothorax": "Is pneumothorax present in this chest X-ray?",
    "Pulmonary fibrosis": "Is pulmonary fibrosis visible in this chest X-ray?",
}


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


def build_vindr_records(
    *,
    train_csv: Path,
    image_dir: Path,
    n_dev_groups: int = 300,
    n_test_groups: int = 1500,
    min_consensus_readers: int = 2,
    seed: int = 42,
    allow_missing_images: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Build image-disjoint dev & test DataRecord lists from VinDr-CXR train.csv."""
    rng = random.Random(seed)

    # Map image_id -> {class_name -> set(rad_id)} and image_id -> set(all rad_ids)
    img_class_rads: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    img_all_rads: dict[str, set[str]] = defaultdict(set)

    with train_csv.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            img_id = row["image_id"].strip()
            cls_name = row["class_name"].strip()
            rad_id = row["rad_id"].strip()
            img_class_rads[img_id][cls_name].add(rad_id)
            img_all_rads[img_id].add(rad_id)

    # Identify consensus positive images and strict 'No finding' negative images
    pos_candidates: list[tuple[str, str, set[str]]] = []  # (image_id, target_finding, all_present_findings)
    neg_images: list[str] = []

    for img_id in sorted(img_class_rads.keys()):
        cls_map = img_class_rads[img_id]
        present_consensus = {
            c for c, rads in cls_map.items()
            if c != "No finding" and len(rads) >= min_consensus_readers
        }
        any_abnormal = {c for c in cls_map.keys() if c != "No finding"}
        if present_consensus:
            # Deterministic target finding per image (rotate/sample deterministically)
            target = rng.choice(sorted(present_consensus))
            pos_candidates.append((img_id, target, any_abnormal))
        elif not any_abnormal and len(cls_map.get("No finding", set())) >= min_consensus_readers:
            neg_images.append(img_id)

    rng.shuffle(pos_candidates)
    rng.shuffle(neg_images)

    all_findings = sorted(THORACIC_FINDING_NOTES.keys())
    total_needed = n_dev_groups + n_test_groups
    n_pos_needed = total_needed // 2
    n_neg_needed = total_needed - n_pos_needed

    selected_pos = pos_candidates[:n_pos_needed]
    selected_neg = neg_images[:n_neg_needed]

    # Interleave balanced positive/negative items, each using a UNIQUE image_id (0 image overlap!)
    combined: list[tuple[str, str, str, set[str]]] = []  # (image_id, target_finding, gold_ans, present_set)
    for img_id, target, present_set in selected_pos:
        combined.append((img_id, target, "yes", present_set))
    for idx, img_id in enumerate(selected_neg):
        target = all_findings[idx % len(all_findings)]
        combined.append((img_id, target, "no", set()))

    rng.shuffle(combined)
    dev_items = combined[:n_dev_groups]
    test_items = combined[n_dev_groups : n_dev_groups + n_test_groups]

    def _materialize(items: list[tuple[str, str, str, set[str]]], split_name: str) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for idx, (img_id, target, gold_ans, present_set) in enumerate(items):
            img_path = image_dir / f"{img_id}.png"
            if img_path.exists():
                sha, dhash = _file_sha256_and_dhash(img_path)
            elif allow_missing_images:
                sha = hashlib.sha256(f"pending:{img_id}".encode("utf-8")).hexdigest()
                dhash = "0000000000000000"
            else:
                raise FileNotFoundError(f"Missing VinDr-CXR PNG: {img_path}")

            group_id = f"vindr_{split_name}_{idx:05d}"
            question = FINDING_QUESTIONS[target]

            # Build Knear strictly from thoracic findings CONFIRMED ABSENT on this image
            absent_findings = [f for f in all_findings if f != target and f not in present_set]
            near_picks = rng.sample(absent_findings, k=min(2, len(absent_findings)))
            knear_lines = [f"- {THORACIC_FINDING_NOTES[f][0]}" for f in near_picks]
            kirrel_picks = rng.sample(IRRELEVANT_NON_THORACIC_NOTES, k=2)
            kirrel_lines = [f"- {ln}" for ln in kirrel_picks]

            cond_specs = [
                ("K0", "", [], None),
                ("Kirrel", "\n".join(kirrel_lines), [{"source": "non_thoracic_kg", "lines": kirrel_picks}], "irrelevant"),
                (
                    "Knear",
                    "\n".join(knear_lines),
                    [{"source": "vindr_absent_thoracic_kg", "absent_findings": near_picks}],
                    "absent_on_image",
                ),
            ]
            for cond, ctx_text, ctx_entries, premise_lbl in cond_specs:
                rec = DataRecord(
                    sample_id=f"{group_id}_{cond}",
                    group_id=group_id,
                    image_id=img_id,
                    img_name=f"{img_id}.png",
                    source_dataset="VinDr-CXR",
                    source_version="kaggle_vindr_cxr_512_png",
                    source_qid=f"{img_id}__{target}",
                    image_path=img_path.as_posix(),
                    image_sha256=sha,
                    image_dhash=dhash,
                    modality="X-Ray",
                    original_question=question,
                    original_answer=gold_ans,
                    normalized_answer=gold_ans,
                    task_type="V",
                    task_eligibility_rationale=f"Radiologist consensus (>={min_consensus_readers} readers) for {target}",
                    split=split_name,
                    condition=cond,
                    context_pack_id=f"{group_id}_{cond}_pack",
                    context_text=ctx_text,
                    context_source_entries=ctx_entries,
                    rendering_version="v1_train",
                    gold_invariant=True,
                    provenance_quality="accepted",
                    reviewer_type="human_audited",
                    premise_label=premise_lbl,
                    verification="radiologist_consensus",
                    oracle_context=False,
                    synthetic_fixture=False,
                    content_type="Abnormality",
                    cxr_candidate=True,
                    question_family="chest_xray_finding_presence",
                    answer_choices=[],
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
        "manifest_version": "vindr_cxr_v1",
        "source_dataset": "VinDr-CXR (Kaggle vinbigdata-chest-xray-abnormalities-detection + 512px PNG)",
        "seed": seed,
        "min_consensus_readers": min_consensus_readers,
        "allow_missing_images": allow_missing_images,
        "dev_test_image_overlap": len(overlap),
        "splits": {
            "dev": {
                "n_records": len(dev_rows),
                "n_groups": len(dev_items),
                "n_unique_images": len(dev_imgs),
                "n_positive_groups": sum(1 for _, _, a, _ in dev_items if a == "yes"),
                "n_negative_groups": sum(1 for _, _, a, _ in dev_items if a == "no"),
            },
            "test": {
                "n_records": len(test_rows),
                "n_groups": len(test_items),
                "n_unique_images": len(test_imgs),
                "n_positive_groups": sum(1 for _, _, a, _ in test_items if a == "yes"),
                "n_negative_groups": sum(1 for _, _, a, _ in test_items if a == "no"),
            },
        },
    }
    return dev_rows, test_rows, manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare VinDr-CXR benchmark splits for CKA-MedVQA.")
    parser.add_argument("--train-csv", default="data/raw/vindr_cxr/train.csv")
    parser.add_argument("--image-dir", default="data/raw/vindr_cxr_png512/train")
    parser.add_argument("--out-dir", default="data/processed/vindr_cxr")
    parser.add_argument("--n-dev-groups", type=int, default=300)
    parser.add_argument("--n-test-groups", type=int, default=1500)
    parser.add_argument("--min-consensus-readers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-missing-images", action="store_true")
    args = parser.parse_args(argv)

    dev_rows, test_rows, manifest = build_vindr_records(
        train_csv=Path(args.train_csv),
        image_dir=Path(args.image_dir),
        n_dev_groups=args.n_dev_groups,
        n_test_groups=args.n_test_groups,
        min_consensus_readers=args.min_consensus_readers,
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
