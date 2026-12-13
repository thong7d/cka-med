---
name: cka-medvqa-research
description: >-
  Comprehensive research and engineering runbook for the CKA-MedVQA graduation
  thesis project (Visually-Grounded and Adaptive Knowledge Integration for
  Medical VQA). Use this skill whenever working on this repository: extending
  knowledge-injection methods (B-N/B-R/B-P/B-F/B-S/M-C/AG/Fast-AG/RAG-DPO/FactMM-RAG),
  integrating medical VQA datasets (SLAKE, MedXpertQA-MM, OmniMedVQA, PMC-VQA,
  VinDr-CXR, MIMIC-CXR), running anti-leakage audits, executing paired
  image-cluster bootstrap evaluations, or writing phase submissions, thesis
  chapters, and defense slides (hỗ trợ cả tiếng Việt và tiếng Anh cho đồ án tốt nghiệp MedVQA).
---

# CKA-MedVQA Graduation Thesis Research Skill

Master runbook for executing rigorous, reproducible, and academically honest research on **CKA-MedVQA** (*Visually-Grounded and Adaptive Knowledge Integration for Medical Visual Question Answering*).

## 1. Project Context & Verified Status

| Stage | Scope & Hardware | Verified Outcome |
|---|---|---|
| **Stage 1: PoC (Phase 0–7)** | `BoKelvin/SLAKE` English + 69-entry KG (`N=480` test, `63` image clusters), `Qwen2.5-VL-3B-Instruct`, Modal L4 `bfloat16` | **`GO — benchmark/analysis`**. Confirmed `Knear` failure (`CFR_near = 15.69%`, `Acc_near(V)` `88.70% → 76.52%`). **`M-C > B-S` `REFUTE`** (`0.0000` paired delta, 95% CI `[0; 0]`). Same-data SFT (`B-S`) cuts `CFR_near` to `1.03%` but drops `Acc_0(V)` by `−4.35 pp` (`88.70% → 84.35%`) and triples false negatives (`FN: 3 → 14`). |
| **Stage 2: Adaptive Knowledge Gate (`AG`)** | Training-free 3-tier gate (`τ=0.35`, VLM Visual Premise Filter `θ=0.65`, Knowledge-Contrastive Decoding `α=1.0`, `J` via `B-R`), Colab Free T4 `float16` (`N=480`, `0` missing) | **`SUPPORTED` (statistically significant)**. `AG − B-R`: `Acc_near(V)` **`+10.43 pp`** (95% CI `[+3.45; +17.17]`), `CFR_near` **`−13.00 pp`** (`15.0% → 2.0%`), `CFR_irrel` **`0.00%`**, preserves **100% `Acc_0(V)` (`86.96%`, `FN=5`)** and **100% `KUG(J)` (`+8.89 pp`)**. Trade-off: latency `2.14×` (`583.3 → 1,248.2 ms/sample`). |
| **Stage 3: Graduation Thesis (12 Weeks)** | `Fast-AG` (`BiomedCLIP` filter + Unified Task-Agnostic Router), `RAG-DPO` (*MMed-RAG*), expansion to `MedXpertQA-MM`, `OmniMedVQA`, `PMC-VQA`, and credentialed `VinDr-CXR` | **Active**. Target: 0 VNĐ paid GPU spend (Colab T4 + Kaggle T4×2 30h/wk + remaining `$5.61` Modal L4 credit). |

## 2. Eight Non-Negotiable Scientific & Engineering Invariants

1. **Zero Input / Label Leakage:** Never pass any key in `FORBIDDEN_MODEL_INPUT_KEYS` (`answer`, `original_answer`, `normalized_answer`, `gold_answer`, `gold_entity`, `gold_finding`, `triple`, `location`, `report`, `patient_report`, `role`, `context_role`, `condition`, `premise_label`, `applicability_label`, `task_eligibility_rationale`, `provenance_quality`, `oracle_context`) into prompts or retrievers. Always call `rec.to_model_input_dict(allow_oracle=False)` and `assert_no_forbidden_keys()`. Never load `mask` images. Deduplicate cross-split images via SHA-256 + 64-bit dHash (`hamming <= 2`), protecting `test` first.
2. **No Tuning on `test`:** Sweep all thresholds, prompts, DPO `beta`, LoRA configs, and selection rules strictly on `dev` (`validation`). Freeze protocol & winning config before running `test` once.
3. **Hardware & `dtype` Parity:** `select_torch_dtype()` selects `bfloat16` on L4/Ampere+ vs `float16` on T4/Turing (`2.86 pp` baseline gap observed on SLAKE `dev`). Always evaluate primary comparators on the **same GPU class and `dtype`**; never mix `T4_fp16` and `L4_bf16` in primary statistical claims.
4. **Same-Data / Same-Exposure Fairness:** When comparing trained methods (`B-S`, `M-C`, `RAG-DPO`), match base revision, splits, context packs, tokenizer/processor, frozen `visual.*` encoder, LoRA targets/rank, seeds (`42`, `43`), and data exposure, and report actual compute/VRAM differences.
5. **Full Denominators & Missingness:** Retain all eligible `sample_id`s in denominators. Never silently drop failed, invalid, abstained, or missing predictions. Separate `wrong`, `abstained`, and `invalid`. Report counts alongside rates and return `null`/`NA` when `CFR` denominator is `0`.
6. **Honest Scientific Claims & Licenses:** Never claim *"clinically validated"*, *"clinical safety"*, *"patient-disjoint"* (without `patient_id`), or *"SOTA"* without verified evidence. Without clinician review, keep `premise_label=null` and `verification="not_established"`. Keep `Qwen/Qwen2.5-VL-3B-Instruct` attributed to **Qwen Research License** (NOT Apache 2.0). Keep `REFUTE` / `INCONCLUSIVE` results intact.
7. **`$0` Paid Compute & Auto-Resume:** Never trigger paid GPU spend. Profile VRAM/latency before large runs. Always write predictions via `PredictionWriter` (enforces unique `(run_id, sample_id)` and auto-resumes across Colab/Kaggle timeouts).
8. **Mandatory CPU Tests & Audit Gate:** Every code or data change must pass `pytest -v`, `cka_med.data.audit`, and `./scripts/preflight_audit.py` before GPU execution or reporting.

## 3. Task Routing Table (Progressive Disclosure)

Read only the reference file(s) required for your current task:

| If your task involves... | Read first |
|---|---|
| Understanding codebase structure, pinned revisions, PoC/AG baselines, or 12-week roadmap | [project_architecture_and_status.md](./references/project_architecture_and_status.md) |
| Checking anti-leakage rules, fairness constraints, `dtype` parity, or forbidden claims | [scientific_rigor_and_anti_leakage.md](./references/scientific_rigor_and_anti_leakage.md) |
| Implementing/upgrading `AG`, `Fast-AG` (`BiomedCLIP` + Unified Router), `RAG-DPO`, or open-world RAG | [knowledge_injection_methods.md](./references/knowledge_injection_methods.md) |
| Auditing SLAKE or building adapters for `MedXpertQA-MM`, `OmniMedVQA`, `PMC-VQA`, `VinDr-CXR`, `MIMIC-CXR` | [medical_vqa_datasets_and_audit.md](./references/medical_vqa_datasets_and_audit.md) |
| Computing `Acc_0`, `Acc_near`, `CFR`, `FN`, `KUG`, or running 2,000-rep image-cluster bootstrap | [evaluation_and_statistics.md](./references/evaluation_and_statistics.md) |
| Writing `SUBMISSION.md`, error casebooks, 5-chapter thesis drafts, or GVHD defense slides | [phase_submission_and_thesis_writing.md](./references/phase_submission_and_thesis_writing.md) |

## 4. Standard 6-Step Research Workflow

1. **Sync & Preflight:** Inspect `README.md`, relevant `docs/`, and run `./scripts/preflight_audit.py` to confirm manifest integrity and clean baseline state.
2. **Lock Design & Contract:** Specify inputs, outputs, `DataRecord` / `PredictionRecord` mapping, baselines, and non-inferiority/superiority criteria before coding.
3. **Implement & Unit-Test (CPU):** Put reusable logic in `src/cka_med/`, experiment configs in `configs/experiments/`, and CLI entrypoints in `scripts/` (notebooks remain thin runners). Add CPU unit tests covering `InputLeakageError`, edge cases, and math invariants.
4. **Dev-Only Tuning & Freeze:** Run baselines and candidate sweeps on `dev` under matched `dtype`/hardware. Select the winning configuration using pre-registered rules and freeze config + protocol hashes.
5. **Single-Shot `test` & Statistical Verification:** Run the frozen configuration once on `test` with `PredictionWriter`, execute `cka_med.evaluation.run` (2,000 image-cluster bootstrap replicates), and generate a stratified error casebook (`wins`, `losses`, `unchanged`, `FN`, questionable references).
6. **Package Reproducible Artifacts:** Save `run_manifest.json`, raw `predictions.jsonl`, `gate_audit.jsonl` (if applicable), `CLAIM_EVIDENCE.csv`, and checksums. Run claim-hygiene checks before presenting results.

## 5. Quick Verification Commands

Run from repository root (`d:\bt_lap_trinh\Khóa luận\Báo cáo POC`):

```powershell
# 1. Zero-dependency preflight audit (works on system Python 3.10+)
python .agents/skills/cka-medvqa-research/scripts/preflight_audit.py manifest --manifest data/manifests/poc_v1.json
python .agents/skills/cka-medvqa-research/scripts/preflight_audit.py predictions --data data/processed/test.jsonl --predictions artifacts/runs/B-R_test/predictions.jsonl
python .agents/skills/cka-medvqa-research/scripts/preflight_audit.py claims --paths reports/phase_7/POC_REPORT.md docs/ADAPTIVE_GATE_FINAL_RESULTS.md

# 2. Full package CPU checks (in project venv with dev dependencies)
python -m pytest -v
python -m cka_med.data.audit --manifest data/manifests/poc_v1.json
python scripts/verify_p7_repro.py
```
