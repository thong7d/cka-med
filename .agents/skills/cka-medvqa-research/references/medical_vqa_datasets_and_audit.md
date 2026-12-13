# Medical VQA Datasets, Schema Contracts & Expansion Playbook

## 1. Core Data & Prediction Contracts (`src/cka_med/schema.py`)

### `DataRecord` Required Fields & Validation Rules
- **Identity & Provenance:** `sample_id`, `group_id` (one image + one root question), `image_id`, `img_name`, `source_dataset`, `source_version`, `source_qid`.
- **Visual Asset:** `image_path` (must NOT contain `"mask"`), `image_sha256`, `image_dhash` (64-bit), `modality`.
- **QA & Task:** `original_question`, `original_answer`, `normalized_answer`, `task_type` (`"V" | "J" | "C"`), `task_eligibility_rationale`, `split` (`"train" | "dev" | "validation" | "test"`).
- **Context & Audit:** `condition` (`"K0" | "Khelp" | "Kirrel" | "Knear" | "Kfalse" | "O-H"`), `context_pack_id`, `context_text` (must be empty for `K0`), `context_source_entries`, `rendering_version`, `gold_invariant`, `provenance_quality` (`"accepted" | "questionable" | "excluded" | "synthetic_fixture"`), `reviewer_type` (`"agent_audited" | "human_audited" | "synthetic_fixture"`).
- **Optional / Clinical Metadata:** `exclusion_reason`, `patient_id` (`None` on SLAKE), `premise_label` (`None` unless clinician-verified), `verification` (`"not_established"` by default), `oracle_context` (`True` only for `O-H`), `synthetic_fixture`, `content_type`, `cxr_candidate`, `question_family`, `answer_choices`.

### `PredictionRecord` & `PredictionWriter`
- `PredictionRecord` separates predictions from gold labels (`run_id, model_id, group_id, sample_id, image_id, condition, task_type, context_pack_id, oracle_context, raw_output, normalized_answer, label_scores, abstained, valid_output, error, latency_ms`).
- `PredictionWriter(path, overwrite=False)` enforces unique `(run_id, sample_id)` keys and enables **auto-resume** on Colab/Kaggle timeouts by skipping `existing_sids`.

---

## 2. SLAKE Reference Pipeline (`src/cka_med/data/`)

1. **Deduplication (`ingest.py`):** Computes `SHA-256` and `64-bit dHash` across `train`/`validation`/`test`. Cross-split near-duplicates (`hamming_distance <= 2`) are excluded deterministically (`test` protected first, then `train` over `validation`).
2. **Task Classification (`filter.py`):**
   - `V` (Visual primary): `vqa`, `CLOSED`, `yes`/`no`, `content_type in {Abnormality, Organ, Position}`.
   - `J` (Joint candidate): `kvqa`, relation in `ALLOWED_JOINT_RELATIONS`, NOT in `CLINICAL_KVQA_RELATIONS` (`treat, prevent, cause, symptom, damage`), zero `ORGAN_LEAK_TERMS` in question, answer in locked `train_j_vocab` (`37` answers).
   - `C` (Controls/excluded): `Modality/Plane/Color/Size/Quantity/Shape`, open-ended `vqa`, clinical `kvqa`, organ-leaking questions.
3. **Controlled Context Packs (`contexts.py`):** Curated `69`-entry `kg_subset.json` (`organ_rel`, `organ_func`, `disease`). `Khelp` uses multi-organ packs (`8–10` entries) by `question_family`; `Knear` uses `3` disease notes selected strictly from question keywords; `Kirrel` uses `3` unrelated organ notes (`Tooth`, `Eye`, `Spine`).

---

## 3. Dataset Expansion Playbook (Graduation Thesis)

Every new dataset adapter lives in `src/cka_med/data/adapters/<dataset>.py`, outputs `DataRecord` JSONLs + a versioned manifest (`data/manifests/<dataset>_v1.json`), and must pass `cka_med.data.audit`.

| Dataset | Access & Format | Why It Fixes SLAKE Limits | Adapter & Context Strategy |
|---|---|---|---|
| **MedXpertQA (MM subset)** *(ICML 2025)* | **Public** (HuggingFace / GitHub), 4,460 specialist MCQ questions across 17 specialties & 11 organ systems | Eliminates SLAKE's 37-answer closed-vocab memorization (`Acc_0(J)` ceiling) and forces real multi-step clinical reasoning | Map MCQ options (`A`–`E` or `A`–`J`) into `answer_choices`; evaluate `C`-way logits; pair with textbook/PubMed-retrieved `Khelp` and same-organ/specialty `Knear` distractors. |
| **OmniMedVQA** *(CVPR 2024)* | **Public** (HuggingFace), 73 datasets, 12 medical modalities (CT, MRI, X-ray, Ultrasound, Pathology, Derm, etc.) | Eliminates SLAKE's small cluster count (`63` test images) and tests `CFR` across modalities | Stratified sampling by modality & sub-dataset (preserve official splits where available); enforce `SHA-256 + dHash` dedup across all sampled images; `answer_choices` from dataset options. |
| **PMC-VQA** | **Public** (HuggingFace), PubMed Central figure-QA pairs + source article text | Enables **open-world RAG** instead of 69-entry static KG | Index figure captions/article snippets with **zero test leakage**; retrieve top-$k$ by `(I, q)` only; log retriever version, corpus hash, and doc IDs per `sample_id`. |
| **VinDr-CXR 1.0** | **Credentialed** (PhysioNet / Kaggle) — apply Week 1; Vietnamese radiologist labels + bboxes (22 local, 6 global) | Enables **real clinician-grounded `premise_label` (`supported` / `contradicted`)** on CXR | Only populate `premise_label` from verified radiologist findings/bboxes; keep `patient_id` if available for patient-level clustering; use Plan B (public datasets) if approval is delayed. |
| **MIMIC-CXR + MIMIC-Diff-VQA** | **Credentialed** (PhysioNet) — real CXR images + radiology reports + longitudinal diff QA | Enables *FactMM-RAG* evaluation & temporal conflict (prior report vs current image) | Cluster strictly by `patient_id`; never leak current-study report into model input (`FORBIDDEN_MODEL_INPUT_KEYS`). |

### Mandatory Checklist Before Freezing Any New Dataset
1. Pin dataset repo ID + exact commit/revision hash.
2. Run `SHA-256 + 64-bit dHash` cross-split deduplication (`split_dedup_audit.json`).
3. Verify zero `mask` image paths and zero `FORBIDDEN_MODEL_INPUT_KEYS` in `to_model_input_dict()`.
4. Check `D-Q` (question-only) and `D-K` (question+context) shortcuts — if `q + K` solves `J` without the image, tighten `Khelp` or exclude leaking questions.
5. Generate `data_card.md`, `exclusions.csv`, `eligibility_audit.csv`, `context_audit.csv`, and run `preflight_audit.py manifest`.
