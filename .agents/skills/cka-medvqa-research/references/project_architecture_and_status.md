# Project Architecture, Verified Status & Thesis Roadmap

## 1. Repository Map

```text
.
├── src/cka_med/
│   ├── schema.py                   # DataRecord, PredictionRecord, PredictionWriter, FORBIDDEN_MODEL_INPUT_KEYS
│   ├── manifest.py                 # SHA-256 directory/file hashing, bangkok_now_iso(), build_run_manifest()
│   ├── data/
│   │   ├── ingest.py               # SLAKE download/extract, SHA-256 + 64-bit dHash cross-split dedup
│   │   ├── filter.py               # V/J/C classification, ORGAN_LEAK_TERMS, CLINICAL_KVQA_RELATIONS, CXR flag
│   │   ├── contexts.py             # Curated 69-entry KG subset & deterministic pack builder (K0/Khelp/Kirrel/Knear)
│   │   ├── prepare.py              # CLI: builds train/dev/test.jsonl, exclusions.csv, split_dedup_audit.json, manifest
│   │   └── audit.py                # CLI: verifies checksums, no mask paths, no leakage, no cross-split overlap
│   ├── inference/
│   │   ├── prompts.py              # Input-isolated prompt renderer (D-Q, D-K, B-N, B-R, B-P, B-F), stress templates
│   │   ├── qwen_runner.py          # Qwen2.5-VL-3B loader, select_torch_dtype(), constrained A/B & J generation
│   │   ├── scoring.py              # Answer normalization, DEFAULT_ANSWER_ALIASES, ABSTAIN_MARKERS
│   │   ├── adaptive_gate.py        # Training-free 3-tier AG (binary_entropy, visual_premise_filter, contrastive logits)
│   │   └── run.py                  # CLI runner for baselines & adapters with PredictionWriter auto-resume
│   ├── training/
│   │   ├── dataset.py              # Paired (K0, Kk) training sampler
│   │   ├── objectives.py           # Conditional mask, JS divergence, answer-only token NLL, compute_cka_loss()
│   │   ├── trainer.py              # Shared LoRA trainer for B-S (sft), M-C (conditional), A-U (unconditional)
│   │   ├── sft.py                  # CLI entrypoint for B-S
│   │   └── conditional.py          # CLI entrypoint for M-C / A-U
│   └── evaluation/
│       ├── metrics.py              # evaluate_rows(), join_predictions_with_gold(), macro-F1, CFR, KUG
│       ├── bootstrap.py            # paired_cluster_bootstrap() (2,000 image-cluster replicates, seed 20261121)
│       └── run.py                  # CLI evaluator
├── configs/
│   ├── data.yaml                   # SLAKE budgets (train 360V/160J, dev 70V/35J, test 115V/45J)
│   └── experiments/                # baselines.yaml, sft.yaml, conditional.yaml, adaptive_gate.yaml
├── scripts/                        # audit_slake_metadata.py, build_p1_p2_artifacts.py, freeze_p4.py,
│                                   # modal_runner.py, run_adaptive_gate.py, summarize_p3/p5/p6.py, verify_p7_repro.py
├── notebooks/                      # Thin runners: colab_adaptive_gate.ipynb, kaggle_runner.ipynb
├── tests/                          # test_p1_fixtures.py, test_p5_objectives.py, test_adaptive_gate.py, fixtures/
├── data/
│   ├── manifests/poc_v1.json       # Frozen PoC manifest (train=1560, dev=315, test=480 records)
│   └── processed/                  # train.jsonl, dev.jsonl, test.jsonl, kg_subset.json, exclusions.csv, split_dedup_audit.json
├── artifacts/runs/                 # Modal L4 PoC raw predictions, train_logs, run_manifests
├── results/t4_fp16/                # Colab T4 fp16 fair comparison CSVs + test_bootstrap_vs_BR.json
├── reports/phase_0..phase_7/       # Phase acceptance artifacts, protocol_v1.yaml, POC_REPORT.md, FINAL_DECISION.md
├── slides/                         # 01_poc_report/ & 02_adaptive_gate/ (build_slides.py, .pptx, .pdf, scripts)
└── docs/                           # POC_PLAN.md, ADAPTIVE_GATE_*.md, KNOWLEDGE_INTEGRATION_EXPANSION.md, THESIS_PROPOSAL_ROADMAP.md
```

> **Note on `.gitignore`:** `data/raw/` (downloaded SLAKE images) and `artifacts/runs/*/adapter/`, `checkpoint_state/`, `*.safetensors`, `*.pt`, `*.bin` are gitignored. Local CPU audits and evaluation scripts work without `data/raw/`, while GPU runners (`colab_adaptive_gate.ipynb`, `modal_runner.py`) re-download `BoKelvin/SLAKE` images via `cka_med.data.ingest.ensure_slake_images()`.

---

## 2. Pinned Models, Datasets & Licenses

| Asset | Identifier | Pinned Revision | License / Terms |
|---|---|---|---|
| **Primary Backbone** | `Qwen/Qwen2.5-VL-3B-Instruct` | `66285546d2b821cf421d4f5eb2576359d3770cd3` | **Qwen Research License** (NOT Apache 2.0) |
| **Primary Pilot Dataset** | `BoKelvin/SLAKE` (English + `KG.zip`) | `a9083ce6c34ac3ffb17671a605962924d8a8f9e9` | **CC BY 4.0** (requires attribution & provenance) |
| **Optional Alternative** | `google/medgemma-4b-it` | Gated (401 without HAI-DEF approval) | HAI-DEF terms; user must accept manually |
| **Fast Filter Candidate** | `BiomedCLIP` (HuggingFace, ~400 MB) | Pin exact commit hash upon integration | Check model card before freezing |

---

## 3. Verified Baseline & Method Results

### 3.1. PoC Results — Modal L4 (`bfloat16`, `test.jsonl`, `N = 480`, `63` image clusters, `0` missing)
- **Frozen LoRA config (`B-S`, `M-C`, `A-U`):** `visual.*` strictly frozen (`0` trainable params), LoRA `r=8, alpha=16, dropout=0.05` on LM linear layers (`q/k/v/o/gate/up/down_proj`), `1,040` pairs (`2,080` exposures), `130` optimizer steps, peak VRAM `9,197.5 MB`.
- **Key numbers (`reports/phase_6/main_results.csv`):**
  - `D-Q` (q only, J): `Acc_0(J) = 28.89%`, `Acc_help(J) = 28.89%`, `KUG = 0.00 pp`.
  - `D-K` (q+K, J): `Acc_0(J) = 28.89%`, `Acc_help(J) = 48.89%`, `KUG = +20.00 pp`.
  - `B-N` (I+q, no-K): `Acc_0(V) = 88.70%`, `Acc_0(J) = 71.11%`, `FN = 3`.
  - `B-R` (I+q+K raw): `Acc_irrel(V) = 73.91%` (`CFR_irrel = 19.61%`), `Acc_near(V) = 76.52%` (`CFR_near = 15.69%`), `Acc_help(J) = 75.56%` (`KUG = +4.44 pp`).
  - `B-P_v1` (priority prompt): `Acc_0(V) = 90.43%`, `Acc_near(V) = 79.13%` (`CFR_near = 13.46%`), `KUG = +6.67 pp`.
  - `B-F` (keyword filter): `Acc_irrel(V) = 88.70%` (`CFR_irrel = 0.00%`), `Acc_near(V) = 76.52%` (`CFR_near = 14.71%`), `KUG = +2.22 pp`.
  - `B-S_seed42` (same-data SFT): `Acc_0(V) = 84.35%` (`−4.35 pp` vs `B-N`, `FN: 3 → 14`), `Acc_near(V) = 83.48%` (`CFR_near = 1.03%`), `Acc_0(J) = 86.67%`, `Acc_help(J) = 86.67%` (`KUG = 0.00 pp`).
  - `M-C_lam05_seed42` (conditional JS, `λ=0.5`): `Acc_0(V) = 84.35%`, `Acc_near(V) = 83.48%` (`CFR_near = 1.03%`), `Acc_0(J) = 88.89%`, `Acc_help(J) = 86.67%` (`KUG = −2.22 pp`). Paired delta vs `B-S_seed42`: **`0.0000`** (`95% CI [0, 0]`) → **`REFUTE`**.
- **PoC Modal Spend:** `$4.48` deducted from free Starter credit (`$0.00` billed; `$5.61` remaining).

### 3.2. Adaptive Knowledge Gate (`AG`) — Colab T4 (`float16`, `test.jsonl`, `N = 480`, `63` clusters, `0` missing)
- **Frozen config (`AG_tau035_a10_vfilt065`):** `entropy_threshold = 0.35`, `use_visual_filter = true`, `filter_threshold = 0.65`, `contrastive_alpha = 1.0`, `J` branch uses `mode="B-R"`.
- **Fair T4 `fp16` comparison (`results/t4_fp16/test_fair_comparison.csv`):**
  - `B-N`: `Acc_0(V) = 86.96%`, `Acc_near(V) = 86.96%`, `CFR_near = 0.00%`, `FN_near = 5`, `Acc_help(J) = 68.89%`, `KUG = 0.00 pp`.
  - `B-R`: `Acc_0(V) = 86.96%`, `Acc_irrel(V) = 73.04%` (`CFR = 18.00%`), `Acc_near(V) = 75.65%` (`CFR = 15.00%`), `FN_near = 8`, `Acc_help(J) = 77.78%`, `KUG = +8.89 pp`.
  - `B-F`: `Acc_0(V) = 86.96%`, `Acc_irrel(V) = 86.96%` (`CFR = 0.00%`), `Acc_near(V) = 76.52%` (`CFR = 13.00%`), `FN_near = 8`, `Acc_help(J) = 71.11%`, `KUG = +2.22 pp`.
  - **`AG` (Proposed, training-free):** `Acc_0(V) = 86.96%`, `Acc_irrel(V) = 86.96%` (`CFR = 0.00%`), `Acc_near(V) = 86.09%` (`CFR = 2.00%`), `FN_near = 5`, `Acc_help(J) = 77.78%`, `KUG = +8.89 pp`.
- **Paired Bootstrap (`AG − B-R`, 2,000 replicates):**
  - `ΔAcc_near(V) = +10.43 pp` (`95% CI [+3.45; +17.17] pp`) — statistically significant.
  - `ΔCFR_near(V) = −13.00 pp` (`95% CI [−21.60; −4.67] pp`) — statistically significant.
  - `ΔAcc_0(V) = 0.00 pp`, `ΔKUG(J) = 0.00 pp` — 100% preserved.
- **Internal mechanism (`gate_audit.jsonl`):** On `V:Knear` (`115` samples), `15` (`13.0%`) skipped by Entropy Gate (`H < 0.35`), `76` (`66.1%`) completely filtered out by Visual Premise Filter (`0.65`), `24` (`20.9%`) entered Contrastive Decoding (`α=1.0`), yielding `CFR_near = 2.00%` and `FN_near = 5`.
- **Latency trade-off:** `583.3 ms/sample` (`B-R`) → `1,248.2 ms/sample` (`AG`, `2.14×`).

---

## 4. 12-Week Graduation Thesis Roadmap (`docs/THESIS_PROPOSAL_ROADMAP.md`)

- **RQ1 (Failure Diagnosis):** How severely do `Kirrel` and `Knear` degrade accuracy and cause `CFR` across diverse MedVQA datasets?
- **RQ2 (Training-Free `Fast-AG`):** Can `AG` be upgraded with a **BiomedCLIP** Visual Premise Filter (cutting latency `2.14× → ~1.1×`) and a **Unified Task-Agnostic Router** (removing `task_type` `V`/`J` label dependence) without losing `CFR` protection or `KUG`?
- **RQ3 (3-Way Head-to-Head):** On identical hardware/protocol, how do **Training-Free (`Fast-AG`)**, **Standard SFT (`B-S`)**, and **Preference Alignment (`RAG-DPO`, *MMed-RAG*)** trade off `Acc_0`, `CFR`, `FN`, `KUG`, latency, and GPU cost?
- **RQ4 (Generalization):** Do findings hold when expanding from closed-vocab **SLAKE** to **MedXpertQA-MM** (clinical reasoning), **OmniMedVQA** (12 modalities), **PMC-VQA** (open-world RAG), and **VinDr-CXR** (clinician-grounded `premise_label`)?

### Compute Allocation Strategy (`$0` Paid Spend)
- **Colab Free (T4 16GB) & Kaggle (T4×2, 30h/week):** All inference sweeps, `AG`/`Fast-AG` evaluations, and dataset audits.
- **Modal L4 (`$5.61` remaining free credit):** Reserve strictly for `RAG-DPO` / `B-S` LoRA training runs (estimated `~$1.50–$2.50` for 2 seeds) and matched `bfloat16` final comparisons.
- **Plan B Fallbacks:** If `VinDr-CXR` or `MedGemma-4B` access is delayed, complete the thesis on public benchmarks (`SLAKE` + `MedXpertQA-MM` + `OmniMedVQA`) and open `Qwen2.5-VL-3B / 7B-4bit` backbones, documenting `VinDr-CXR` as Future Work.
