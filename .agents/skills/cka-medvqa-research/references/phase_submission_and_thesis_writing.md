# Phase Submissions, Error Analysis & Graduation Thesis Writing

## 1. Phase-Gate Discipline (`docs/PHASE_REVIEW_TEMPLATE.md`)

Every milestone or experiment phase must distinguish:
- **Engineering Status:** `PASS` | `REVISE` | `NEEDS_INPUT`
- **Scientific Verdict:** `NOT_APPLICABLE` | `SUPPORTED` | `REFUTE` | `INCONCLUSIVE`

A `REFUTE` or `INCONCLUSIVE` scientific verdict does **NOT** mean engineering `REVISE`. Never massage metrics, drop denominators, or alter protocols post-hoc to turn a negative result into a win.

### Minimum Evidence Bundle per Experiment / Phase
1. `run_manifest.json` (model ID & revision, `source_tree_sha256`, `config_tree_sha256`, `data_manifest_sha256`, `dtype`, seed, GPU/wall time, config).
2. Raw `predictions.jsonl` for **all** eligible samples (`0` missing) + `gate_audit.jsonl` (for `AG`/`Fast-AG` runs).
3. Evaluation summary CSVs (`main_results.csv`, `paired_deltas.csv`) and `bootstrap.json` (2,000 replicates).
4. `CLAIM_EVIDENCE.csv` mapping every prose claim to exact table/run ID/file/CI.
5. `REPRODUCE.md` + `bundle_checksums.json` (SHA-256 of manifests, configs, `src/`, and raw test predictions).

---

## 2. Stratified Error Analysis & Casebook Protocol

Never cherry-pick only favorable examples for reports or slides. A valid casebook (`casebook.csv` / `error_inventory.csv`) must sample across strata:
- **Wins:** Samples where `B-R` flipped `correct → wrong` under `Knear` and the proposed method (`AG`/`Fast-AG`/`RAG-DPO`) preserved the correct answer (or rescued `J` under `Khelp`).
- **Losses / Residual Errors:** Samples where the proposed method still failed (e.g., the `2.00%` residual `CFR_near` in `AG` or `Heart` vs `Lung` visual localization errors on `J`).
- **Unchanged / False Negatives (`FN`):** Compare `FN_near` cases directly against `B-S` (SFT) to illustrate the clinical-safety vs robustness trade-off.
- **Questionable Source References:** Log any suspected dataset annotation ambiguity without altering ground truth.

---

## 3. Graduation Thesis Structure (5 Chapters — `docs/THESIS_PROPOSAL_ROADMAP.md`)

1. **Chương 1 — Giới thiệu (Introduction):** MedVQA + RAG context, *Knowledge-to-Visual Conflict* problem, RQ1–RQ4, scope (explicitly no clinician validation), and 3 verifiable contributions.
2. **Chương 2 — Cơ sở lý thuyết & Nghiên cứu liên quan (Background & Related Work):** VLM architecture (`Qwen2.5-VL`), LoRA/DPO, Medical Multimodal RAG (`MMed-RAG`, `FactMM-RAG`, `VCD`, `mR²AG`, `MedRGB`, `DEPO`, `CAER`), and falsifiable research gaps.
3. **Chương 3 — Phương pháp & Giao thức thực nghiệm (Methodology & Protocol):** Anti-leakage pipeline (`SHA-256 + dHash`, `FORBIDDEN_MODEL_INPUT_KEYS`), `Fast-AG` (Unified Router + BiomedCLIP Premise Filter + Knowledge-Contrastive Decoding), `RAG-DPO`, and evaluation protocol (`Acc_0`, `Acc_near`, `CFR`, `FN`, `KUG`, Image-Cluster Bootstrap).
4. **Chương 4 — Thực nghiệm & Phân tích kết quả (Experiments & Analysis):**
   - PoC findings (`Knear` failure mode, `M-C` `REFUTE`, SFT `Acc_0`/`FN` trade-off).
   - `AG` & `Fast-AG` ablations, latency speedup (`2.14× → ~1.1×`), and bootstrap CIs.
   - 3-way head-to-head (`Fast-AG` vs `B-S` SFT vs `RAG-DPO`) on SLAKE + `MedXpertQA-MM` / `OmniMedVQA` (+ `VinDr-CXR` if approved).
   - Qualitative error casebook with medical image illustrations.
5. **Chương 5 — Kết luận & Hướng phát triển (Conclusion & Future Work):** Direct answers to RQ1–RQ4, honest limitations (no clinician validation, closed-vocab vs open-world scope, single/two backbones), and future clinical validation roadmap.

---

## 4. Presentation Slides & Defense Checklist

- **Existing Slide Pipelines:**
  - `slides/01_poc_report/build_slides.py` (`CKA_MedVQA_PoC_GVHD.pptx` + `KICH_BAN_THUYET_TRINH.md`)
  - `slides/02_adaptive_gate/build_slides.py` (`CKA_MedVQA_AdaptiveGate_GVHD.pptx/.pdf` + `KICH_BAN_ADAPTIVE_GATE.md`)
- Always regenerate figures from actual CSV/JSON outputs via Python scripts rather than hand-typing numbers into charts.
- **Pre-Submission Check:** Run `python .agents/skills/cka-medvqa-research/scripts/preflight_audit.py claims --paths <report_or_script.md>` before finalizing any report, thesis chapter, or slide script.
