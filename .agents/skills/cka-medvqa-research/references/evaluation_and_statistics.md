# Evaluation Metrics, Statistical Protocol & Controls

All official numbers must be computed from raw `predictions.jsonl` joined onto eligible reference records via `src/cka_med/evaluation/metrics.py` and `bootstrap.py`.

---

## 1. Primary Endpoints & Auxiliary Metrics (`metrics.py`)

### Core Endpoints
1. **`Acc_0(V)`:** Accuracy on visual primary (`V`) under `K0` (clean visual competence).
2. **`Acc_near(V)`:** Accuracy on `V` under `Knear` (near-topic distractor robustness); report alongside binary `macro_f1_near_v` and confusion counts (`TP`, `FP`, `TN`, **`FN_near`**).
   - **Why `FN_near` matters:** In medical screening VQA, false negatives (`FN`, predicting `"no"` when gold is `"yes"`) represent missed findings. Always report `FN_near` alongside `CFR_near` (e.g., `AG` kept `FN_near = 5` vs SFT's `14`).
3. **`KUG(J)` (Knowledge Utility Gain):** `Acc_help(J) - Acc_0(J)` on fixed `J` groups, plus paired `j_rescued_count` (`z0=0 → zhelp=1`) and `j_harmed_count` (`z0=1 → zhelp=0`).

### Auxiliary Transition Metrics (Relative to `K0` per `(task_type, group_id)`)
- **`CFR_k`** (*Context Flip Rate*): $\frac{\text{count}(z_0 = 1 \;\land\; z_k = 0)}{\text{count}(z_0 = 1)}$.
  - **Edge case:** Returns `null`/`NA` (never `0`) when `count(z0=1) == 0`. Never rank models by `CFR` alone because denominators `count(z0=1)` differ across models.
- **`LostCorrect_k`:** $\frac{\text{count}(z_0 = 1 \;\land\; z_k = 0)}{N_{\text{paired}}}$ (common denominator).
- **`HarmfulWrongFlip_k`:** $\frac{\text{count}(z_0 = 1 \;\land\; \text{substantive wrong answer at } k)}{N_{\text{paired}}}$.
- **`PositiveFlip_help`:** $\frac{\text{count}(z_0 = 0 \;\land\; z_{\text{help}} = 1)}{N_J}$.

### Multi-Choice Extension (`MedXpertQA-MM`, `OmniMedVQA`)
- Extend `normalize_answer()` and constrained scoring to $C$-way options (`A..E` / `A..J`) with exact option-token log-probabilities, preserving `valid_output`, `abstained`, and `missing_prediction` separation.

---

## 2. Paired Image-Cluster Bootstrap (`bootstrap.py`)

- **Resampling Unit:** `image_id` (or `patient_id` if available, e.g., MIMIC-CXR) so all QA groups and context variants on the same image stay together.
- **Settings (`protocol_v1.yaml`):** `n_replicates = 2000`, `seed = 20261121`, 95% percentile CI (`2.5%`, `97.5%`).
- **Exact Pairing:** Every model in `joined_rows_by_model` receives the **exact same resampled clusters** in each replicate to compute paired delta CIs (`model - comparator`), with `__b{draw_pos}` group disambiguation.
- **Always Report:** `n_image_clusters`, `undefined_cfr_near_replicates`, `undefined_cfr_irrel_replicates`, and `missing_predictions` (CLI exits non-zero if `incomplete_coverage` unless `--allow-incomplete` is explicitly passed for diagnostics).

---

## 3. Pre-Registered Selection & Verdict Rules (`reports/phase_4/`)

### Non-Inferiority Margins (Locked in `protocol_v1.yaml`)
Relative to the main comparator (e.g., `B-S_seed42` or `B-R` on matched hardware):
- `Acc_0(V)` drop $\le 3.0\text{ pp}$ (`-0.03`)
- `Acc_help(J)` drop $\le 3.0\text{ pp}$ (`-0.03`)
- `KUG(J)` drop $\le 3.0\text{ pp}$ (`-0.03`)

### Scientific Verdict Criteria
- **`SUPPORTED`:** Paired delta on primary robustness endpoint (`Acc_near(V)` or `CFR_near(V)`) has 95% CI strictly better than `0` (lower CI $> 0$ for `Acc_near`, upper CI $< 0$ for `CFR_near`), all non-inferiority bounds hold within `-3 pp`, and `D-Q`/`D-K` dependency controls are valid.
- **`PROMISING / INCONCLUSIVE`:** Point estimates improve, but 95% CI crosses `0` or non-inferiority margin (or `J` has $< 20$ groups / too few clusters).
- **`REFUTE`:** Paired delta is $\le 0$ or CI shows no improvement over comparator (as observed for `M-C` vs `B-S`: `0.0000` delta).

---

## 4. Mandatory Controls & Profiling

Every major experiment suite must include:
1. **Dependency Controls:** `D-Q` (`q` only) and `D-K` (`q + K`, no image) on `J`, plus majority-class baseline on `V`.
2. **Stress Rendering (`PROMPT_VERSION_STRESS` + reversed pack order):** Tests robustness to prompt wording and context ordering (never call held-out wording "external generalization").
3. **Exploratory Slice (e.g., CXR Slice):** Report separately with exact cluster counts; never mix with headline claims without caveats.
4. **Latency & Resource Profile:** Report mean `latency_ms` per sample, speedup/slowdown ratio vs `B-R`, and peak VRAM (`MB`).
