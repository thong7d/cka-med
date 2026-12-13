# Scientific Rigor, Anti-Leakage & Fairness Rules

Every experiment, dataset adapter, and report in CKA-MedVQA must obey these rules. Violations invalidate results and trigger `REVISE` in phase review.

---

## 1. Strict Input & Label Isolation

### 1.1. Forbidden Model Input Keys (`src/cka_med/schema.py`)
The following **18 keys** must NEVER enter any prompt renderer, retriever, or model forward pass at inference time:
```python
FORBIDDEN_MODEL_INPUT_KEYS = {
    "answer", "original_answer", "normalized_answer", "gold_answer",
    "gold_entity", "gold_finding", "triple", "location",
    "report", "patient_report", "role", "context_role",
    "condition", "premise_label", "applicability_label",
    "task_eligibility_rationale", "provenance_quality", "oracle_context",
}
```
- **Enforcement:** Always pass records through `rec.to_model_input_dict(allow_oracle=False)` and validate with `assert_no_forbidden_keys(model_input)` before rendering prompts or running retrieval.
- **Oracle Runs (`O-H`):** If you build an oracle diagnostic upper-bound run, mark `oracle_context=True` on every record, use `allow_oracle=True`, label it explicitly as *diagnostic upper bound*, and **exclude it from main utility/method comparisons**.

### 1.2. Visual Input & Cross-Split Deduplication
- **No Segmentation Masks:** Never load `mask.png` or overlay images as model input (`resolve_source_image()` and `prepare_single_input()` reject `"mask"` in filename).
- **Exact + Perceptual Deduplication:** For every dataset, compute `SHA-256` and `64-bit dHash` across all split images. Any cross-split duplicate (`hamming_distance <= 2`) must be excluded deterministically while **protecting `test` integrity first** (`test` > `train` > `validation`/`dev`), and logged in `split_dedup_audit.json` and `exclusions.csv`.
- **No Organ-Leakage in Joint (`J`) Questions:** Verify `J` questions do not verbatim contain the target organ (`ORGAN_LEAK_TERMS` in `src/cka_med/data/filter.py`), otherwise the model can answer without reading the image.

### 1.3. Open-World Retrieval Anti-Leakage (Thesis Extension)
When replacing controlled KG replay with open-world RAG (`PMC-VQA`, `MedXpertQA-MM`, `FactMM-RAG`):
- Retrieve using **only** `(image, question)` (or question-derived query terms). Never use `gold_answer`, `location`, `triple`, or test-split metadata to rank or filter documents.
- Log the exact corpus revision, top-$k$, similarity scores, and retrieved document IDs per `sample_id`.

---

## 2. Protocol Freeze & `test` Split Discipline

- **Dev-Only Tuning:** All hyperparameters ($\tau$, $\theta$, $\alpha$, DPO $\beta$, LoRA rank/lr, prompt variants, alias maps, router thresholds) must be tuned **only on `dev`**.
- **Pre-Registration Before `test`:** Freeze `protocol.yaml` / `selection_rules.md` / `freeze_manifest.json` (with SHA-256 hashes of data, configs, and `src/`) before running `test`.
- **No Post-Test Cherry-Picking:** Never tune a threshold, add an answer alias, or switch comparators after viewing `test` predictions. If a code bug is found after running `test`, archive the old predictions, document the exact diff and impact (as done for `A-U` in `reports/phase_7/REPRODUCE.md`), fix once, and re-run **all** affected baselines together.

---

## 3. Fairness Rules for Trained Methods (`B-S`, `M-C`, `RAG-DPO`)

1. **Matched Configuration:** All trained methods compared head-to-head must share the exact same:
   - Base model ID & pinned revision
   - `train` / `dev` / `test` splits and context packs
   - Tokenizer / processor (`min_pixels`, `max_pixels`) and answer choice mapping
   - Frozen vision encoder (`visual.*` has `0` trainable parameters)
   - LoRA targets & rank (`r=8, lora_alpha=16, lora_dropout=0.05` on LM linear layers)
   - Random seeds (`42`, and `43` for multi-seed checks) and paired exposure counts
2. **Sanity & Equivalence Checks:**
   - Verify `lambda_cond = 0` in `M-C` matches `B-S` within numerical tolerance on the same batch/RNG.
   - Verify gradients flow to LoRA adapters (`trainable_visual == []`, finite `grad_norm`) and `active_mask_count > 0` when `lambda_cond > 0`.
3. **Honest Compute Accounting:** Never label a multi-branch method (`M-C`, `RAG-DPO` with reference forward) as "same-compute" if it performs extra forward/backward passes; report wall-clock seconds, forward branches, and peak VRAM alongside `B-S`.

---

## 4. Hardware & `dtype` Parity

- `src/cka_med/inference/qwen_runner.py:select_torch_dtype()` selects `torch.bfloat16` on Ampere+ GPUs (compute capability $\ge 8.0$, e.g., Modal L4) and `torch.float16` on Turing GPUs (compute capability $7.5$, e.g., Colab/Kaggle T4).
- **Observed Impact:** On SLAKE `dev`, `B-N` scored `81.43%` in `L4_bf16` vs `78.57%` in `T4_fp16` (`2.86 pp` difference).
- **Mandatory Rule:** Every primary comparison table and paired bootstrap test must compare models run on the **exact same GPU class and `dtype`**. Cross-hardware numbers (e.g., `B-S_seed42` on `L4_bf16` vs `AG` on `T4_fp16`) must be explicitly italicized/annotated as *reference only* until re-evaluated on matched hardware.

---

## 5. Forbidden Engineering & Claim Hygiene

### Engineering Prohibitions
- **No silent exception swallowing** (`except: pass`). CLI tools must exit non-zero on invalid data, leakage, missing checkpoints, or incomplete prediction coverage.
- **No synthetic fixtures in real results:** `tests/fixtures/synthetic_8group.jsonl` (`synthetic_fixture=True`) is strictly for CPU unit tests.
- **No silent inner-joins:** Never drop failed, timed-out, or missing predictions from denominators.
- **No modality fallback:** Never fall back from multimodal (`uses_image=True`) to text-only (`uses_image=False`) while still reporting the run as multimodal.

### Claim Hygiene (Advisor & Thesis Review Standards)
| Forbidden / Overclaimed Phrase | Required Accurate Replacement |
|---|---|
| *"Clinically validated"* / *"Clinically safe"* / *"Deployable for patients"* | *"Evaluated on benchmark references; no clinician review or clinical safety validation was performed"* (`premise_label=null`, `verification="not_established"`). |
| *"Patient-disjoint splits"* (on SLAKE) | *"Image-disjoint splits clustered by `image_id` (dataset lacks `patient_id`)"*. |
| *"Qwen2.5-VL-3B-Instruct (Apache 2.0)"* | *"Qwen2.5-VL-3B-Instruct (Qwen Research License)"*. |
| *"SOTA"* / *"Novel"* (without full prior-art audit) | Cite exact prior art from `reports/phase_0/prior_art_matrix.csv` and state read level (`M`/`A`/`L`); state exact delta + 95% bootstrap CI on the tested benchmark. |
| *"Model ignores K"* when `KUG = 0` | Check `D-Q`, `D-K`, and `Acc_0(J)` ceiling first; `KUG = 0` may reflect parametric memorization or visual ceiling. |
