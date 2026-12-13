# Knowledge Integration Methods in CKA-MedVQA

This guide covers all 5 families of knowledge integration into Medical VQA implemented or planned in this thesis, their exact formulations, failure modes, and required ablations.

---

## 1. Diagnostic & Prompt/Filter Baselines (`src/cka_med/inference/prompts.py`)

| ID | Input | Purpose & Observed Behavior |
|---|---|---|
| **`D-Q`** | `q` only (no image, no `K`) | Measures pure language shortcut on `J` (`Acc_0(J) = 28.89%` on SLAKE test). |
| **`D-K`** | `q + K` (no image) | Measures text-only knowledge leakage on `J` (`Acc_help(J) = 48.89%` on SLAKE test — confirms image is still required for `71.11%–77.78%` multimodal accuracy). |
| **`B-N`** | `I + q` (no `K`, `K0`) | Clean visual competence baseline (`Acc_0(V)` = `88.70%` L4 `bf16` / `86.96%` T4 `fp16`). |
| **`B-R`** | `I + q + K` raw | Quantifies raw knowledge injection harm/benefit (`CFR_near = 15.0%–15.7%`, `KUG = +4.44` to `+8.89 pp`). |
| **`B-P`** | `B-R` + evidence-priority prompt (`v1`, `v2`) | Cheap prompt baseline. Reduces `CFR_near` slightly (`15.69% → 13.46%`) but conservative wording can suppress `KUG(J)` (`+8.57 → +2.86 pp` on `dev`). |
| **`B-F`** | `B-R` + deterministic keyword/alias filter | `filter_context_relevance(q, K)` blocks 100% of `Kirrel` (`CFR_irrel = 0%`) but **fails on `Knear` (`CFR_near = 13.0%–14.7%`)** because near-topic notes share anatomical keywords with `q`. |

---

## 2. Multi-Context SFT & Conditional Consistency (`src/cka_med/training/`)

### Formulations (`objectives.py`, `trainer.py`)
- **`B-S` (Same-data Multi-Context SFT):** Trains LoRA adapters on paired `(K0, Kk)` records with answer-only NLL (`L_ans`) across all eligible `V` and `J` variants.
- **`M-C` (Conditional Consistency):** Adds symmetric Jensen-Shannon divergence between `K0` and `Kk` branches on masked `V` pairs (`task==V AND gold_invariant AND accepted AND k in {Kirrel, Knear}`):
  $$L_{\text{total}} = L_{\text{ans}} + \lambda_{\text{cond}} \cdot \text{mean}_{\text{mask}}\,\text{JS}\big(p_\theta(\cdot \mid I, q, K_0),\; p_\theta(\cdot \mid I, q, K_k)\big)$$
- **`A-U` (Unconditional Ablation):** Applies JS divergence to `J` first-answer token logits as well.

### Key Empirical Lessons from PoC
1. **Why `M-C` was `REFUTE`d:** Multi-context SFT (`B-S`) with invariant gold answers already drives `JS(K0, Kk)` near zero (`3.5e-4` seed 42, `4.6e-5` seed 43), leaving `0.0000` paired delta for `M-C`.
2. **SFT's Clinical-Safety Trade-off:** `B-S` cuts `CFR_near` to `1.03%` but drops `Acc_0(V)` by `−4.35 pp` (`88.70% → 84.35%`) and triples false negatives (`FN: 3 → 14`).
3. **Closed-Vocab Memorization:** On SLAKE's 37-answer `J` set, `B-S` memorizes organ–function pairs into weights (`Acc_0(J)` jumps `71.11% → 86.67%`), erasing `KUG` (`0.00 pp`).

---

## 3. Training-Free Adaptive Knowledge Gate (`AG` → `Fast-AG`, RQ2)

### 3.1. Current `AG` Implementation (`src/cka_med/inference/adaptive_gate.py`)
Three sequential tiers on `V`, plus `B-R` pass-through on `J`:
1. **Entropy Gate (`τ = 0.35`):** Run clean `K0` (`B-N`) forward pass and compute normalized binary Shannon entropy $H(p_0) \in [0, 1]$. If $H(p_0) < \tau$ or `K` is empty, return `K0` prediction immediately (preserves `Acc_0(V)` 100%).
2. **Visual Premise Filter (`θ = 0.65`):** For uncertain samples ($H(p_0) \ge \tau$), query the VLM per note line $k_i \in K$ against **only image $I$ and $k_i$** (`visual_premise_filter`) to score visual applicability $P(\text{Yes} \mid I, k_i)$. Drop lines $< \theta$; if all lines drop, fall back to `K0`.
3. **Knowledge-Contrastive Decoding (`α = 1.0`):** For surviving notes, suppress pure-text prior bias using VCD-inspired logit adjustment:
   $$z_{\text{final}} = z(I, q, K_{\text{kept}}) - \alpha \cdot \big(z(\varnothing, q, K_{\text{kept}}) - z(\varnothing, q, K_0)\big)$$

### 3.2. `Fast-AG` Engineering Blueprint (Thesis Milestone 2)
`AG` proved effective (`CFR_near: 15.0% → 2.0%`, `Acc_near(V): +10.43 pp`) but increased latency by `2.14×` (`583.3 → 1,248.2 ms/sample`) and relied on dataset `task_type` (`V`/`J`) routing. Upgrade to `Fast-AG` in `src/cka_med/inference/fast_adaptive_gate.py`:

1. **BiomedCLIP Visual Premise Filter:**
   - Replace the per-line VLM forward calls in `visual_premise_filter()` with a single batched **BiomedCLIP** (~400 MB) cosine similarity check between image embedding $e(I)$ and each candidate note embedding $e(k_i)$ (`< 20 ms/sample`, target total latency `< 700 ms/sample` or `~1.1×`).
   - Calibrate the similarity threshold $\theta_{\text{clip}}$ (or z-score/temperature scaling) strictly on `dev`.
   - Maintain the same `filter_audit` logging format (`{"note": ..., "score": ..., "kept": ...}`) and zero-leakage guarantee (never pass `question`, `answer`, `location`, or `triple` to BiomedCLIP).
2. **Unified Task-Agnostic Router (Remove `task_type` Dependence):**
   - Real-world MedVQA does not provide ground-truth `V` vs `J` labels at inference.
   - Generalize predictive entropy to **$C$-way normalized Shannon entropy**:
     $$H_C(p_0) = -\frac{1}{\log C} \sum_{c=1}^{C} p_0(c)\log p_0(c) \in [0, 1]$$
   - Combine $H_C(p_0)$ with a lightweight **zero-leakage knowledge-need router** (operating only on `(I, q)` / `K0` hidden states or prompt features) to decide:
     - *Skip `K`* (high visual confidence, pure visual query)
     - *Filter `K` + Contrastive Decode* (uncertain visual or mixed query)
     - *Inject filtered `K`* (knowledge-dependent query, preserving `KUG`)
3. **Generalize Contrastive Decoding Beyond Binary `V`:**
   - For multi-choice benchmarks (`MedXpertQA-MM`, `OmniMedVQA`), extract logits over the exact option tokens `[A, B, C, D, ...]` and apply `compute_contrastive_logits` vectorially.
4. **Mandatory `Fast-AG` Ablation Matrix:**
   - `AG` (VLM filter) vs `Fast-AG` (BiomedCLIP filter)
   - `Task-Oracle Router` (uses `task_type`) vs `Unified Router` (task-agnostic)
   - Component ablations: Gate-only, Filter-only, Contrastive-only, Full `Fast-AG`
   - Report **accuracy, `CFR`, `FN`, `KUG`, mean latency (`ms/sample`), and peak VRAM (`MB`)**.

---

## 4. Preference Alignment (`RAG-DPO`, RQ3 — Inspired by *MMed-RAG*, ICLR 2025)

Use Direct Preference Optimization (DPO) on LoRA adapters to teach the VLM *when to trust the image over `Knear`* and *when to use `Khelp`* without SFT's `Acc_0` drop or `FN` spike.

1. **Same-Data Preference Pair Construction (Zero New Labels):**
   Build `(prompt, chosen, rejected)` pairs strictly from `train.jsonl` (identical data pool to `B-S`):
   - **Visual Conflict Pairs (`V` under `Knear` / `Kirrel`):**
     - `prompt` = `I + q + K_k`
     - `chosen` = ground-truth visual answer (`A`/`B`)
     - `rejected` = opposite wrong answer (especially cases flipped by `Knear` in `B-R`)
   - **Joint Utility Pairs (`J` under `Khelp`):**
     - `prompt` = `I + q + K_help`
     - `chosen` = ground-truth answer supported by `I + K_help`
     - `rejected` = wrong distractor / ungrounded guess
   - Optionally include clean `K0` anchors (`V:K0`, `J:K0`) so clean accuracy is preserved.
2. **Fair Training Protocol:**
   - Same base revision (`Qwen2.5-VL-3B-Instruct`), frozen `visual.*` encoder, LoRA `r=8, alpha=16, dropout=0.05`.
   - Sweep DPO `beta` (e.g., `{0.1, 0.3}`) strictly on `dev` (maximum 2–3 candidates to stay within `$5.61` Modal L4 credit).
   - Run **2 seeds (`42`, `43`)** for both `B-S` and `RAG-DPO` on Modal L4 `bfloat16`, and evaluate `Fast-AG` on the exact same `bfloat16` `test` split for a 3-way head-to-head comparison.

---

## 5. Open-World & Fact-Aware Medical RAG (RQ4)

When moving from SLAKE's 69-entry KG to `PMC-VQA` / `MIMIC-CXR`:
- **Fact-Aware Retrieval (*FactMM-RAG*):** Index clinical entities/relations (e.g., RadGraph-style triples or medical concepts) rather than raw surface keywords, directly addressing `B-F`'s failure mode.
- **Sufficiency & Conflict (*MedRGB*, *mR²AG*):** Separate *insufficient evidence* from *contradicted premise* when `K` comes from retrieved literature or prior radiology reports.

---

## 6. Key Prior-Art Reference Map

| Paper | Venue / Year | Core Idea | Direct Role in CKA-MedVQA |
|---|---|---|---|
| **MMed-RAG** | ICLR 2025 | Domain-aware retrieval + adaptive selection + RAG-DPO against *Over-Reliance* | Direct blueprint for `RAG-DPO` (RQ3); *Over-Reliance* maps to `CFR`. |
| **FactMM-RAG** | NAACL 2025 | RadGraph-guided factual multimodal retrieval | Blueprint for open-world factual retrieval replacing `B-F` (RQ4). |
| **VCD** | CVPR 2024 | Contrastive decoding between original & distorted visual inputs | Mathematical foundation for Knowledge-Contrastive Decoding (`AG`/`Fast-AG`). |
| **mR²AG** | arXiv 2024/2025 | Internal knowledge boundary for adaptive retrieval | Motivates Entropy Gate (`H(p0) < τ`) & Unified Router (RQ2). |
| **MedRGB** | arXiv 2024 | Sufficiency, utility, and cross-modal conflict evaluation | Guides diagnostic protocol & failure taxonomy (RQ1/RQ4). |
| **DEPO / CAER / CKRA / MR-RAG / AMiF / CMC-Bench / MedKInstruct** | 2025–2026 | Evidence alignment, conflict routing, KG instruction synthesis | Audited in `reports/phase_0/prior_art_matrix.csv`; constrains novelty claims so we never overclaim gate/conflict routing as new. |
