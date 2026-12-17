# Báo cáo Thực nghiệm Hoàn chỉnh: Adaptive Entropy-Gated & Visually-Grounded Knowledge Injection (CKA-MedVQA)

**Ngày hoàn thành:** 2026-12-07  
**Backbone:** `Qwen/Qwen2.5-VL-3B-Instruct` (`revision: 66285546d2b821cf421d4f5eb2576359d3770cd3`, training-free, 0 tham số huấn luyện)  
**Môi trường đối chứng công bằng:** Google Colab GPU T4 (`float16`), toàn bộ artifacts lưu tại `results/cka_t4_fp16_results.zip` (và các bảng tóm tắt tại `results/t4_fp16/`)  
**Benchmark:** SLAKE English đã khóa (`data/manifests/poc_v1.json`) — `dev`: `315` mẫu (`105` nhóm); `test`: `480` mẫu (`160` nhóm / `63` cụm ảnh, `0` mẫu thiếu)  
**Kết luận khoa học:** **`SUPPORTED` (có ý nghĩa thống kê)** — Phương pháp training-free `AG_tau035_a10_vfilt065` vượt trội rõ rệt so với toàn bộ baseline không huấn luyện (`B-R`, `B-F`) trên cùng phần cứng, bảo toàn **100% Clean Accuracy (`Acc_0(V)`)** và **100% Knowledge Utility Gain (`KUG(J)`)**, đồng thời tránh được hiệu ứng suy giảm Clean Accuracy và tăng âm tính giả của SFT.

---

## 1. Tóm tắt kiến trúc phương pháp (`AG_tau035_a10_vfilt065`)

Khác với hướng huấn luyện `M-C` (bị `REFUTE` trong PoC do SFT đa ngữ cảnh đã tự triệt tiêu JS divergence) và lọc từ khóa `B-F` (thất bại trước nhiễu gần chủ đề `Knear`), phương pháp **Adaptive Knowledge Gate** hoạt động hoàn toàn ở thời điểm suy luận (*training-free*, `src/cka_med/inference/adaptive_gate.py`) với 3 tầng bảo vệ trên tác vụ thị giác `V`:

1. **Entropy Gate ($\tau = 0.35$):** Chạy nhánh sạch `K0` trước; nếu normalized Shannon entropy $H(p_0) < 0.35$ thì tin hoàn toàn vào bằng chứng thị giác và bỏ qua tri thức ngoài `K`.
2. **Visual Premise Filter ($\text{threshold} = 0.65$):** Với các mẫu bất định ($H \ge 0.35$), kiểm tra từng dòng tri thức $k_i \in K$ trực tiếp với **ảnh y tế $I$** (không đọc `answer`, `triple`, `location` hay `question`) để loại bỏ các ghi chú không có bằng chứng thị giác trên ảnh. Nếu tất cả dòng bị loại, hệ thống quay về phân phối `K0`.
3. **Knowledge-Contrastive Decoding ($\alpha = 1.0$):** Với các mẫu còn dòng tri thức sau bộ lọc, triệt tiêu độ lệch thuần văn bản bằng hiệu chỉnh logit:
   $$z_{\text{final}} = z(I, q, K) - \alpha \cdot \big(z(\varnothing, q, K) - z(\varnothing, q, K_0)\big)$$

Trên tác vụ kết hợp `J` (cần ảnh + tri thức `Khelp`), hệ thống giữ nguyên prompt `B-R` để bảo toàn tối đa `KUG(J)`.

---

## 2. Kết quả đối chứng trên tập `dev` (`N=315`, cùng T4 `float16`)

Chốt cấu hình thắng `AG_tau035_a10_vfilt065` trên `dev` trước khi đánh giá trên `test` (tuân thủ `protocol_v1`):

| Mô hình | Môi trường | `Acc_0(V)` | `Acc_irrel(V)` | `Acc_near(V)` | `CFR_irrel(%)` | `CFR_near(%)` | `FN_near` | `Acc_0(J)` | `Acc_help(J)` | `KUG(pp)` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B-N_dev` (no-K) | `T4_fp16` | 78,57 | 78,57 | 78,57 | 0,00 | 0,00 | 6 | 68,57 | 68,57 | 0,00 |
| `B-R_dev` (raw K) | `T4_fp16` | 78,57 | 82,86 | 71,43 | 7,27 | 16,36 | 4 | 68,57 | 74,29 | +5,71 |
| `B-F_dev` (keyword filter) | `T4_fp16` | 78,57 | 78,57 | 72,86 | 0,00 | 12,73 | 5 | 68,57 | 65,71 | −2,86 |
| **`AG_tau035_a10_vfilt065_dev`** | `T4_fp16` | **78,57** | **78,57** | **77,14** | **0,00** | **3,64** | 6 | 68,57 | **74,29** | **+5,71** |
| *`B-S_seed42_dev` (SFT ref)* | *`L4_bf16`* | *84,29* | *84,29* | *85,71* | *0,00* | *1,69* | *6* | *82,86* | *85,71* | *+2,86* |

---

## 3. Kết quả chính thức trên tập `test` (`N=480`, `63` cụm ảnh, `0` mẫu thiếu)

### 3.1. Bảng kết quả tổng hợp (`test_fair_comparison.csv`)

| Mô hình | Môi trường | `Acc_0(V)` | `Acc_irrel(V)` | `Acc_near(V)` | `CFR_irrel(%)` | `CFR_near(%)` | `FN_near` | `Acc_0(J)` | `Acc_help(J)` | `KUG(pp)` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B-N_test` (no-K) | `T4_fp16` | 86,96 | 86,96 | 86,96 | 0,00 | 0,00 | 5 | 68,89 | 68,89 | 0,00 |
| `B-R_test` (raw K) | `T4_fp16` | 86,96 | 73,04 | 75,65 | 18,00 | 15,00 | 8 | 68,89 | 77,78 | +8,89 |
| `B-F_test` (keyword filter) | `T4_fp16` | 86,96 | 86,96 | 76,52 | 0,00 | 13,00 | 8 | 68,89 | 71,11 | +2,22 |
| **`AG_tau035_a10_vfilt065_test`** | `T4_fp16` | **86,96** | **86,96** | **86,09** | **0,00** | **2,00** | **5** | 68,89 | **77,78** | **+8,89** |
| *`B-S_seed42_test` (SFT ref)* | *`L4_bf16`* | *84,35* | *84,35* | *83,48* | *0,00* | *1,03* | *14* | *86,67* | *86,67* | *0,00* |

### 3.2. Kiểm định thống kê theo cặp (`test_bootstrap_vs_BR.json`, 2.000 image-cluster replicates)

| Phép so sánh (trên cùng `T4_fp16`) | Chỉ số | Hiệu số điểm (Delta) | 95% Bootstrap CI | Kết luận thống kê |
|---|---|---:|---:|---|
| **`AG` − `B-R`** | `Acc_near(V)` | **+10,43 pp** | **`[+3,45 ; +17,17] pp`** | **Có ý nghĩa thống kê** (CI > 0) |
| **`AG` − `B-R`** | `Acc_irrel(V)` | **+13,91 pp** | **`[+6,72 ; +20,16] pp`** | **Có ý nghĩa thống kê** (CI > 0) |
| **`AG` − `B-R`** | `CFR_near(V)` | **−13,00 pp** | **`[−21,60 ; −4,67] pp`** | **Có ý nghĩa thống kê** (CI < 0) |
| **`AG` − `B-R`** | `CFR_irrel(V)` | **−18,00 pp** | **`[−24,55 ; −11,46] pp`** | **Có ý nghĩa thống kê** (CI < 0) |
| **`AG` − `B-R`** | `Acc_0(V)` | **0,00 pp** | `[0,00 ; 0,00] pp` | Bảo toàn 100% Clean Accuracy |
| **`AG` − `B-R`** | `Acc_help(J)` & `KUG(J)` | **0,00 pp** | `[0,00 ; 0,00] pp` | Bảo toàn 100% `+8,89 pp` KUG |
| `B-F` − `B-R` *(đối chứng)* | `Acc_near(V)` | +0,87 pp | `[−1,82 ; +3,85] pp` | Không có ý nghĩa thống kê |
| `B-F` − `B-R` *(đối chứng)* | `CFR_near(V)` | −2,00 pp | `[−5,06 ; 0,00] pp` | Không đủ mạnh trên `Knear` |
| `B-F` − `B-R` *(đối chứng)* | `KUG(J)` | −6,67 pp | `[−15,38 ; +2,78] pp` | Làm suy giảm lợi ích tri thức `J` |

---

## 4. Giải phẫu cơ chế bên trong (`gate_audit.jsonl` trên `test`)

| Nhóm mẫu (`test`) | Tổng số | Entropy Gate bỏ qua `K` ($H < 0.35$) | Visual Premise Filter loại sạch `K` | Vào Contrastive Decoding ($\alpha=1.0$) | Kết quả thực tế |
|---|---:|---:|---:|---:|---|
| `V:K0` | 115 | 115 (100%) | — | — | `Acc_0(V) = 86,96%` (bảo toàn 100%) |
| `V:Kirrel` | 115 | 15 (13,0%) | 100 (87,0%) | 0 (0,0%) | `CFR_irrel = 0,00%`, `Acc_irrel = 86,96%` |
| `V:Knear` | 115 | 15 (13,0%) | 76 (66,1%) | 24 (20,9%) | `CFR_near = 2,00%`, `Acc_near = 86,09%`, `FN = 5` |
| `J` (`K0`, `Khelp`, `Kirrel`) | 135 | — | — | Dùng `B-R` | `Acc_help(J) = 77,78%`, `KUG = +8,89 pp` |

**Nhận xét kỹ thuật:**
- **Visual Premise Filter (`0.65`)** là nhân tố quyết định giải quyết lỗ hổng của lọc từ khóa `B-F`: chặn sạch `100/100` mẫu `Kirrel` và `76/100` mẫu `Knear` bất định dựa hoàn toàn vào bằng chứng ảnh.
- Trên `24` mẫu `Knear` còn lọt qua bộ lọc, **Knowledge-Contrastive Decoding ($\alpha=1.0$)** triệt tiêu phần lớn thiên lệch ngôn ngữ, giữ tỷ lệ lật sai xuống chỉ còn **`2,00%`** (`2/100` mẫu đúng ở `K0`) và giữ nguyên **`FN_near = 5`** (bằng đúng `B-N`).

---

## 5. So sánh khách quan với Same-data SFT (`B-S_seed42`), Đánh đổi & Giới hạn

1. **Ưu thế của `AG` so với SFT (`B-S_seed42`):**
   - **Không cần huấn luyện (`$0` chi phí GPU train)**, không cần dữ liệu fine-tune trong miền.
   - **Bảo toàn Clean Accuracy & An toàn âm tính giả (FN):** Trên `test`, `AG` đạt `Acc_0(V) = 86,96%`, `Acc_near(V) = 86,09%` và **`FN_near = 5`**, trong khi `B-S_seed42` bị tụt `Acc_0(V)` xuống `84,35%`, `Acc_near(V) = 83,48%` và tăng vọt âm tính giả lên **`FN_near = 14`** (gần gấp 3 lần).
   - **Không bị hiệu ứng học thuộc từ vựng đóng trên `J`:** Giữ nguyên `KUG = +8,89 pp` thay vì tụt về `0,00 pp` như SFT.
2. **Ưu thế còn lại của SFT (`B-S_seed42`):**
   - `Acc_help(J)` cao hơn (`86,67%` vs `77,78%`) do SFT đã nội hóa các mẫu câu và từ vựng đóng 37 đáp án của SLAKE vào trọng số.
   - Độ trễ suy luận nhanh hơn (chỉ 1 lượt forward).
3. **Đánh đổi độ trễ của `AG`:**
   - Độ trễ trung bình trên T4 tăng **2,14 lần**: từ **`583,3 ms/mẫu`** (`B-R`) lên **`1.248,2 ms/mẫu`** (`AG`) do các lượt forward kiểm chứng tiền đề ảnh–tri thức và giải mã đối chiếu.
4. **Giới hạn cần ghi rõ khi bảo vệ khóa luận:**
   - Mốc tham chiếu `B-S_seed42` chạy trên `Modal L4 (bfloat16)` trong khi cụm đối chứng chính `B-N / B-R / B-F / AG` chạy đồng nhất trên `Colab T4 (float16)`.
   - Vẫn thuộc phạm vi benchmark SLAKE (`63` ảnh test, gói tri thức có kiểm soát, chưa có bác sĩ kiểm định `premise_label`). Bước tiếp theo cho khóa luận chính thức là kiểm chứng `AG` trên **MedXpertQA-MM / OmniMedVQA** (RAG mở) và **VinDr-CXR** (có nhãn bác sĩ X-quang).
