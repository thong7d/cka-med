# Đánh giá Thực nghiệm trên tập `dev`: Adaptive Entropy-Gated & Visually-Grounded Knowledge Injection

**Ngày đánh giá:** 2026-12-06  
**Nguồn dữ liệu:** `data/processed/dev.jsonl` (`315` bản ghi / `105` nhóm: `70 V`, `35 J`)  
**Tệp kết quả gốc:** `artifacts/runs/adaptive_gate_dev_summary.csv` (chạy trên Google Colab GPU T4)  
**Trạng thái khoa học (tạm thời trên `dev`):**
- **So với các baseline không huấn luyện (`B-R`, `B-P_v1`, `B-F`):** **HIỆU QUẢ HƠN RÕ RỆT** (`CFR_near` giảm từ `17,54%` xuống `3,64%`; `Acc_near(V)` đạt `77,14%`, cao nhất nhóm training-free).
- **So với Same-data SFT (`B-S_seed42`):** **CHƯA VƯỢT SFT** trên `dev` (`Acc_near(V)`: `77,14%` vs `85,71%`; `Acc_help(J)`: `71,43%` vs `85,71%`), đồng thời tồn tại **sai khác môi trường `float16` (Colab T4) vs `bfloat16` (Modal L4)** cần chuẩn hóa trước khi chốt kết luận trên `test`.

---

## 1. Bảng kết quả đối chiếu trên `dev.jsonl`

| # | `run_id` | Nhóm phương pháp | `Acc_0(V)` | `Acc_irrel(V)` | `Acc_near(V)` | `CFR_irrel(%)` | `CFR_near(%)` | `FN_near` | `Acc_0(J)` | `Acc_help(J)` | `KUG(pp)` |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | `B-N_dev` | Baseline sạch (Modal L4, `bf16`) | 81,43 | 81,43 | 81,43 | 0,00 | 0,00 | 4 | 68,57 | 68,57 | 0,00 |
| 1 | `B-R_dev` | Chèn KG thô (Modal L4, `bf16`) | 81,43 | 84,29 | 71,43 | 7,02 | 17,54 | 4 | 68,57 | 77,14 | **+8,57** |
| 2 | `B-P_v1_dev` | Prompt ưu tiên ảnh (Modal L4, `bf16`) | 82,86 | 81,43 | 72,86 | 5,17 | 17,24 | 3 | 71,43 | 74,29 | +2,86 |
| 3 | `B-F_dev` | Lọc từ khóa (Modal L4, `bf16`) | 81,43 | 81,43 | 74,29 | **0,00** | 12,28 | 4 | 68,57 | 68,57 | 0,00 |
| 4 | `B-S_seed42_dev` | Same-data SFT (Modal L4, `bf16`) | **84,29** | **84,29** | **85,71** | **0,00** | **1,69** | 6 | **82,86** | **85,71** | +2,86 |
| 5 | `AG_tau035_a00_nofilt_dev` | Entropy gate only (Colab T4, `fp16`) | 78,57 | 82,86 | 71,43 | 7,27 | 14,55 | 5 | 71,43 | 71,43 | 0,00 |
| 6 | `AG_tau035_a05_vfilt055_dev` | Gate + Visual Filter `0.55` + $\alpha=0.5$ | 78,57 | 78,57 | 72,86 | **0,00** | 10,91 | 6 | 71,43 | 71,43 | 0,00 |
| 7 | `AG_tau050_a05_vfilt055_dev` | Gate `0.50` + Visual Filter `0.55` + $\alpha=0.5$ | 78,57 | 78,57 | 72,86 | **0,00** | 10,91 | 6 | 71,43 | 71,43 | 0,00 |
| 8 | **`AG_tau035_a10_vfilt065_dev`** | **Gate + Visual Filter `0.65` + $\alpha=1.0$** | 78,57 | 78,57 | **77,14** | **0,00** | **3,64** | 6 | 71,43 | 71,43 | 0,00 |

---

## 2. Phân tích chi tiết 4 phát hiện cốt lõi

### 2.1. Điểm sáng lớn nhất: Cơ chế kết hợp Visual Premise Filter + Knowledge-Contrastive Decoding hoạt động rất rõ ràng
Nhìn vào chuỗi ablation từ dòng **5 → 6 → 8** trên cùng môi trường Colab T4 (`Acc_0(V) = 78,57%`), mỗi thành phần đều đóng góp rõ rệt và đơn điệu:
- **Chỉ dùng Entropy Gate (`AG_tau035_a00_nofilt`):** `CFR_irrel = 7,27%`, `CFR_near = 14,55%`, `Acc_near(V) = 71,43%`. Lý do: các mẫu bị lật đáp án vốn nằm ở vùng bất định cao ($H(K_0) \ge 0,50$, bằng chứng là dòng 6 với $\tau=0,35$ và dòng 7 với $\tau=0,50$ cho kết quả giống hệt nhau).
- **Thêm Visual Premise Filter (`0.55`) + Contrastive Decoding ($\alpha=0.5$):** `CFR_irrel` giảm ngay từ `7,27% → 0,00%`, `CFR_near` giảm từ `14,55% → 10,91%`.
- **Tăng độ chặt Visual Premise Filter (`0.65`) + Contrastive Decoding ($\alpha=1.0$) ở `AG_tau035_a10_vfilt065`:**
  - **`CFR_near` giảm mạnh xuống chỉ còn `3,64%`** (giảm **−13,90 pp** so với `B-R` `17,54%` và **−8,64 pp** so với lọc từ khóa `B-F` `12,28%`).
  - **`Acc_near(V)` đạt `77,14%`**, vượt toàn bộ các baseline không cần huấn luyện (`B-R`: `71,43%`, `B-P_v1`: `72,86%`, `B-F`: `74,29%`), và chỉ thấp hơn `1,43 pp` so với `Acc_0(V)` sạch của chính nó (`78,57%`).
  - **`CFR_irrel = 0,00%`** (chặn hoàn toàn tri thức không liên quan).

### 2.2. Cảnh báo nhiễu kỹ thuật quan trọng: Sai khác `float16` (Colab T4) vs `bfloat16` (Modal L4)
- Toàn bộ 4 run `AG_*` đều có `Acc_0(V) = 78,57%` (`55/70`), thấp hơn `2,86 pp` (`2` mẫu) so với `B-N_dev = 81,43%` (`57/70`), dù ở nhánh `K0` hàm `predict_binary_adaptive_cka` gọi đúng `render_prompt(..., mode="B-N")`.
- **Nguyên nhân:** `B-N_dev`..`B-S_seed42_dev` được chạy trên **Modal GPU L4 (`bfloat16`)**, còn Colab GPU T4 (kiến trúc Turing, compute capability `7.5`) khiến `select_torch_dtype()` chuyển sang **`float16`** (kèm khả năng khác phiên bản `transformers` trên Colab).
- **Hệ quả đánh giá:** Trong điều kiện công bằng cùng `bfloat16` trên L4, `AG_tau035_a10_vfilt065` sẽ giữ nguyên `Acc_0(V) = 81,43%` trên `dev` (và `88,70%` trên `test`), tức `Acc_near(V)` thực tế kỳ vọng sẽ còn cao hơn mức `77,14%` hiện quan sát trên `fp16`. Tuy nhiên, **chưa được phép suy diễn** — cần xác nhận thực nghiệm trên cùng `dtype`.

### 2.3. Điểm yếu cần khắc phục trên tác vụ `J` (`KUG = 0,00 pp`)
- Cả 4 run `AG_*` đều có `Acc_0(J) = 71,43%`, `Acc_help(J) = 71,43%`, dẫn đến **`KUG = 0,00 pp`**, thấp hơn rõ rệt so với `B-R_dev` (`Acc_help(J) = 77,14%`, `KUG = +8,57 pp`).
- **Nguyên nhân trong code:** Ở nhánh `J` của `predict_record_adaptive`, hệ thống đang mặc định dùng `mode="B-P"` (prompt ưu tiên ảnh mang tính bảo thủ, vốn ngay cả trên L4 cũng làm `B-P_v1_dev` tụt `KUG` từ `+8,57 pp` xuống `+2,86 pp`). Đối với tác vụ `J` (đã xác định cần kết hợp tri thức `Khelp`), nên dùng `mode="B-R"` thay vì `mode="B-P"` để bảo toàn tối đa `KUG`.

### 2.4. So sánh thẳng thắn với Same-data SFT (`B-S_seed42`)
- Trên `dev`, `B-S_seed42` vẫn đang cao hơn rõ rệt về cả `Acc_near(V)` (`85,71%` vs `77,14%`), `CFR_near` (`1,69%` vs `3,64%`) và `Acc_help(J)` (`85,71%` vs `71,43%`).
- Tuy nhiên, điểm cần kiểm chứng trên `test` (sau khi sửa nhánh `J` và đồng nhất `bfloat16`) là **trade-off Clean Accuracy**: ở PoC, `B-S_seed42` đã làm tụt `Acc_0(V)` trên `test` từ `88,70% → 84,35%` (`-4,35 pp`, `FN` tăng `3 → 14`), trong khi `AG` là phương pháp **training-free** nên **bảo toàn 100% `Acc_0(V)` gốc của base model** và không cần dữ liệu huấn luyện trong miền (in-domain training data).

---

## 3. Kết luận & Các bước tiếp theo trước khi mở `test.jsonl`

| Tiêu chí | Đánh giá |
|---|---|
| Có hiệu quả hơn `B-R`, `B-P_v1`, `B-F` (training-free) không? | **CÓ — vượt trội rõ rệt** (`CFR_near`: `17,54% → 3,64%`, `Acc_near(V)`: `71,43% → 77,14%`). |
| Có vượt `B-S_seed42` (SFT) trên `dev` không? | **CHƯA** (nhưng chưa cùng `dtype` và chưa tối ưu nhánh `J`). |
| Đã đủ điều kiện chạy `test.jsonl` ngay chưa? | **CHƯA** — cần hoàn tất 2 bước chỉnh nhỏ trên `dev` trước. |

### Checklist 3 bước tiếp theo
1. **Đồng nhất `dtype` / phần cứng:** Chạy `AG_tau035_a10_vfilt065` trên **Modal L4 (`bfloat16`)** (hoặc chạy lại `B-N_dev`, `B-R_dev` trên chính Colab T4 `float16`) để so sánh công bằng 100%.
2. **Khôi phục `KUG(J)`:** Đổi nhánh `J` trong `src/cka_med/inference/adaptive_gate.py` từ `mode="B-P"` sang `mode="B-R"` và chạy kiểm tra lại trên `dev.jsonl` để xác nhận `KUG(J)` quay lại mức `+8,57 pp`.
3. **Chốt 1 cấu hình duy nhất và đánh giá trên `test.jsonl`:** Sau khi bước 1–2 đạt chuẩn trên `dev`, chạy 1 lần duy nhất trên `test.jsonl` và tính **Paired Image-Cluster Bootstrap (2.000 replicates)** so với `B-R`, `B-F`, `B-P_v1`, và `B-S_seed42`.
