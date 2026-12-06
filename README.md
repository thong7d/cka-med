# CKA-MedVQA — Tích hợp Tri thức Thích ứng & Kiểm chứng Thị giác cho Medical VQA

> **Trạng thái hiện tại (2026-12-07):**
> - **Giai đoạn 1 — PoC (Phase 0–7):** **Hoàn tất** (`GO — benchmark/analysis`; giả thuyết `M-C > B-S` bị bác bỏ trung thực `REFUTE`; phát hiện trade-off giảm Clean Accuracy và tăng âm tính giả của SFT).
> - **Giai đoạn 2 — Adaptive Knowledge Gate (`AG`, Training-Free):** **Hoàn tất & Kiểm chứng có ý nghĩa thống kê trên `test` (`N = 480`, `63` cụm ảnh, `2.000` bootstrap)** trên Google Colab T4 miễn phí (`CFR_near: 15,0% → 2,0%`, `Acc_near(V): +10,43 pp`, bảo toàn 100% Clean Accuracy và `KUG`).
> - **Giai đoạn 3 — Khóa luận Tốt nghiệp (12 tuần):** Đề xuất & lộ trình mở rộng sang `MedXpertQA-MM`, `OmniMedVQA`, `Fast-AG (BiomedCLIP + Unified Router)` và `RAG-DPO`.

---

## 1. Tóm tắt Kết quả chính đến hiện tại

### 1.1. Kết quả PoC (Modal GPU L4, `bfloat16`, `Qwen2.5-VL-3B-Instruct`)
- **Xác nhận failure mode:** Chèn tri thức gần chủ đề (`Knear`) trên `B-R` làm tụt `Acc_near(V)` từ `88,70% → 76,52%` (`CFR_near = 15,69%`).
- **Bác bỏ giả thuyết `M-C > B-S` (`REFUTE`):** Loss nhất quán có điều kiện (`M-C`, JS divergence) cho hiệu số `0,0000` (95% CI `[0 ; 0]`) so với same-data SFT (`B-S`) trên cả 2 seed và stress test.
- **Phát hiện đánh đổi của SFT (`B-S`):** Kéo `CFR_near` xuống `1,03%`, nhưng làm giảm Clean Accuracy `Acc_0(V)` (`88,70% → 84,35%`, `−4,35 pp`) và tăng vọt âm tính giả (`FN: 3 → 14`).
- Chi tiết: [Báo cáo PoC đầy đủ](reports/phase_7/POC_REPORT.md) | [Quyết định cuối P7](reports/phase_7/FINAL_DECISION.md).

### 1.2. Kết quả Adaptive Knowledge Gate (`AG_tau035_a10_vfilt065` — Training-Free, Colab T4 `float16`)
Kiến trúc 3 tầng (**Entropy Gate $\tau=0.35$ → Visual Premise Filter $\theta=0.65$ → Knowledge-Contrastive Decoding $\alpha=1.0$**) trên cùng phần cứng `T4_fp16` (`test.jsonl`, `N = 480`, `0` mẫu thiếu):

| Mô hình (`T4_fp16`) | `Acc_0(V)` | `Acc_irrel(V)` | `Acc_near(V)` | `CFR_irrel(%)` | `CFR_near(%)` | `FN_near` | `Acc_help(J)` | `KUG(pp)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `B-N` (không KG) | 86,96 | 86,96 | 86,96 | 0,00 | 0,00 | 5 | 68,89 | 0,00 |
| `B-R` (chèn KG thô) | 86,96 | 73,04 | 75,65 | 18,00 | 15,00 | 8 | 77,78 | +8,89 |
| `B-F` (lọc từ khóa) | 86,96 | 86,96 | 76,52 | 0,00 | 13,00 | 8 | 71,11 | +2,22 |
| **`AG` (Đề xuất, training-free)** | **86,96** | **86,96** | **86,09** | **0,00** | **2,00** | **5** | **77,78** | **+8,89** |

- **Kiểm định Paired Image-Cluster Bootstrap (2.000 lần, `AG − B-R`):**
  - $\Delta \text{Acc}_{\text{near}}(V) = \mathbf{+10,43\text{ pp}}$ (95% CI `[+3,45 ; +17,17] pp`) — **có ý nghĩa thống kê**.
  - $\Delta \text{CFR}_{\text{near}}(V) = \mathbf{-13,00\text{ pp}}$ (95% CI `[-21,60 ; -4,67] pp`) — **có ý nghĩa thống kê**.
  - Bảo toàn **100% Clean Accuracy** (`86,96%`), **giảm ~3× ca âm tính giả so với SFT** (`FN = 5` vs `14`), và bảo toàn **100% `KUG(J) = +8,89 pp`**.
- Chi tiết: [Báo cáo hoàn chỉnh Adaptive Gate](docs/ADAPTIVE_GATE_FINAL_RESULTS.md) | [Bảng kết quả `results/t4_fp16/`](results/t4_fp16/test_fair_comparison.csv).

---

## 2. Cấu trúc thư mục dự án

```text
.
├── src/cka_med/                  # Gói mã nguồn chính (data, inference, training, evaluation)
│   └── inference/adaptive_gate.py # Module Adaptive Knowledge Gate 3 tầng (training-free)
├── configs/experiments/          # Cấu hình baselines, sft, conditional, adaptive_gate
├── scripts/                      # 9 script kỹ thuật (audit, prepare, modal, run_adaptive_gate, repro)
├── notebooks/                    # Runner Colab Free T4 (colab_adaptive_gate.ipynb) & Kaggle
├── tests/                        # 18 unit tests (12 test PoC + 6 test Adaptive Gate & anti-leakage)
├── data/                         # Manifest poc_v1.json & dữ liệu đã lọc (train/dev/test.jsonl)
├── artifacts/runs/               # Raw predictions & manifests của PoC (Modal L4)
├── results/                      # Kết quả đối chứng Colab T4 (zip + CSV + bootstrap JSON)
├── reports/phase_0..phase_7/     # Hồ sơ nghiệm thu từng phase của PoC
├── slides/
│   ├── 01_poc_report/            # Đợt 1: Slide PoC, kịch bản, ảnh & build_slides.py riêng
│   └── 02_adaptive_gate/         # Đợt 2: Slide Adaptive Gate (.pptx/.pdf), kịch bản, ảnh & build_slides.py
└── docs/
    ├── ADAPTIVE_GATE_FINAL_RESULTS.md    # Báo cáo kết quả Adaptive Gate (dev + test + bootstrap)
    ├── KNOWLEDGE_INTEGRATION_EXPANSION.md # Phân tích paper (MMed-RAG, FactMM-RAG, VCD, mR²AG) & dataset
    ├── THESIS_PROPOSAL_ROADMAP.md        # Đề xuất & Lộ trình Khóa luận Tốt nghiệp 12 tuần
    ├── POC_PLAN.md                       # Đặc tả kế hoạch PoC gốc
    └── references/                       # Tài liệu survey, research report gốc & paper MedKInstruct.pdf
```

---

## 3. Tài liệu & Slide thuyết trình

- **Slide Đợt 1 (Báo cáo PoC):** [CKA_MedVQA_PoC_GVHD.pptx](slides/01_poc_report/CKA_MedVQA_PoC_GVHD.pptx) | [Kịch bản](slides/01_poc_report/KICH_BAN_THUYET_TRINH.md)
- **Slide Đợt 2 (Adaptive Knowledge Gate & Lộ trình Khóa luận):** [CKA_MedVQA_AdaptiveGate_GVHD.pptx](slides/02_adaptive_gate/CKA_MedVQA_AdaptiveGate_GVHD.pptx) | [PDF](slides/02_adaptive_gate/CKA_MedVQA_AdaptiveGate_GVHD.pdf) | [Kịch bản](slides/02_adaptive_gate/KICH_BAN_ADAPTIVE_GATE.md)
- **Đề xuất & Lộ trình Khóa luận 12 tuần:** [THESIS_PROPOSAL_ROADMAP.md](docs/THESIS_PROPOSAL_ROADMAP.md)

---

## 4. Cách chạy lại & Tái lập nhanh

### Chạy kiểm thử đơn vị (CPU)
```bash
pip install -e . --no-deps
pytest -v
```

### Chạy đối chứng Adaptive Gate trên Google Colab Free (T4 GPU)
Mở [notebooks/colab_adaptive_gate.ipynb](notebooks/colab_adaptive_gate.ipynb) trên Google Colab (chọn **Runtime → T4 GPU**) và chạy lần lượt **Cell 1 → Cell 8** để tự động tải ảnh `BoKelvin/SLAKE`, chạy `dev`/`test` vào `artifacts/runs_t4_fp16/`, và tính Paired Image-Cluster Bootstrap.

### Dựng lại Slide báo cáo
```bash
python slides/02_adaptive_gate/build_slides.py
```

---

## 5. Bước tiếp theo (Giai đoạn Khóa luận)
1. Mở rộng benchmark sang **MedXpertQA-MM** & **OmniMedVQA** (khắc phục giới hạn từ vựng đóng 37 đáp án của SLAKE) và xin quyền **VinDr-CXR**.
2. Nâng cấp **`Fast-AG`**: thay VLM filter bằng **BiomedCLIP** (giảm độ trễ từ `2,14×` về `~1,1×`) + **Unified Router** (bỏ phụ thuộc nhãn `V`/`J`).
3. Huấn luyện **`RAG-DPO`** (*MMed-RAG*, ICLR 2025) để so sánh đối đầu công bằng 3 trường phái: `Fast-AG` vs `SFT (B-S)` vs `RAG-DPO`.
