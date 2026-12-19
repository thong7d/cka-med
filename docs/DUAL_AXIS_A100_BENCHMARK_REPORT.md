# Báo cáo Thực nghiệm Mở rộng 2 Trục Song Song trên A100-80GB (`Unified Hybrid`)

- **Ngày hoàn thành:** 2026-12-14
- **Phần cứng & Precision:** Google Colab **NVIDIA A100-SXM4-80GB** (`torch.bfloat16`, đồng nhất cho mọi mô hình)
- **Backbone:** `Qwen/Qwen2.5-VL-3B-Instruct` (`revision: 66285546d2b821cf421d4f5eb2576359d3770cd3`, training-free) + `BiomedCLIP` (`microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224`)
- **Tổng quy mô test:** **`8.646` mẫu / `2.882` ảnh duy nhất** (gấp **18× số mẫu** và **45,7× số ảnh** so với tập test SLAKE gốc `480` mẫu / `63` ảnh)
- **Bản sao lưu đầy đủ trên Google Drive:** `/MyDrive/graduation-thesis/a100_dual_axis_results/a100_dual_axis_artifacts.zip` (`0,93 MB`, chứa toàn bộ `predictions.jsonl`, `method_audit.jsonl`, `manifest.json` và `*_summary.json`)

---

## 1. Độ chính xác Unified Task-Agnostic Router (`router_mode="auto"`, 0 dùng nhãn oracle `task_type`)

- **VinDr-CXR (`V`):** `4.500 / 4.500` (**`100,00%`** định tuyến vào `BiomedCLIP-CRAG`).
- **MedXpertQA-MM (`J`):** `4.146 / 4.146` (**`100,00%`** định tuyến vào `CCoT`; tỷ lệ xuất định dạng hợp lệ `100,00%`).
- **Tổng cộng:** **`8.646 / 8.646 (100,00%)`**.

---

## 2. Trục `V` — `VinDr-CXR test` (`N = 4.500`, `1.500` ảnh CXR đồng thuận ≥ 2 bác sĩ X-quang)

| Mô hình | `Acc_0(V)` | `Acc_irrel(V)` | `Acc_near(V)` | `CFR_irrel(%)` | `CFR_near(%)` | `FN_near` ↓ | `TP_near` ↑ | Độ trễ (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `B-R` (KG thô) | 46,20% | 44,47% | 45,80% | 19,34% | 29,87% | 668 | 88 | 141,4 |
| `B-F` (lọc từ khóa) | 46,20% | 46,20% | 47,93% | 0,00% | 16,59% | 574 | 182 | 139,4 |
| **`UnifiedHybrid_Auto`** | **46,20%** | **46,73%** | **47,47%** | **3,90%** | **18,90%** | **473** | **283** | **218,3** |

**Kiểm định Paired Image-Cluster Bootstrap (`UnifiedHybrid_Auto − B-R`, `2.000×` trên `1.500` cụm ảnh):**
- `CFR_irrel(V)`: **`−15,44 pp`**, 95% CI **`[−18,82 ; −12,10]`** *(có ý nghĩa thống kê)*.
- `CFR_near(V)`: **`−10,97 pp`**, 95% CI **`[−15,07 ; −7,26]`** *(có ý nghĩa thống kê)*.
- `Acc_irrel(V)`: `+2,27 pp`, 95% CI `[+0,00 ; +4,60]`; `Acc_near(V)`: `+1,67 pp`, 95% CI `[−0,87 ; +4,27]`.
- `Acc_0(V)`: bảo toàn 100% (`0,00 pp [0,00 ; 0,00]`).

---

## 3. Trục `J` — `MedXpertQA-MM test` (`N = 4.146`, `1.382` ảnh đơn trắc nghiệm lâm sàng)

| Mô hình | `Acc_0(J)` | `Acc_help(J)` | `Acc_irrel(J)` | `KUG(pp)` | `j_rescued` ↑ | `j_harmed` ↓ | Hợp lệ (%) | Độ trễ (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `B-R` (KG thô) | 22,21% | 21,35% | 20,98% | −0,87 | 50 | 62 | 100,00% | 206,4 |
| **`UnifiedHybrid_Auto` (`CCoT`)** | 21,35% | **21,49%** | 20,98% | **+0,14** | 48 | **46** | 100,00% | 963,4 |

**Kiểm định Paired Image-Cluster Bootstrap (`UnifiedHybrid_Auto − B-R`, `2.000×` trên `1.382` cụm ảnh):**
- `Acc_0(J)`: `−0,87 pp`, 95% CI `[−2,75 ; +0,94]` *(không có ý nghĩa thống kê)*.
- `Acc_help(J)`: `+0,14 pp`, 95% CI `[−1,52 ; +1,74]` *(không có ý nghĩa thống kê)*.
- `KUG(J)`: `+1,01 pp`, 95% CI `[−0,80 ; +2,82]` *(giảm `j_harmed` từ `62 -> 46`, nhưng chưa vượt ngưỡng ý nghĩa thống kê)*.

---

## 4. 4 Insights khoa học cốt lõi rút ra từ thí nghiệm mở rộng

1. **Xác nhận hiệu quả chống xung đột & an toàn `FN` trên nhãn bác sĩ thật (`VinDr-CXR`):** Trên `1.500` ảnh CXR đồng thuận bác sĩ, xung đột `Knear` gây `CFR_near = 29,87%` ở `B-R`; `UnifiedHybrid_Auto` (`BiomedCLIP-CRAG`) giảm có ý nghĩa thống kê `CFR_near` (`−10,97 pp`), `CFR_irrel` (`−15,44 pp`), và cắt **`195` ca bỏ sót bệnh lý `FN_near`** (`668 -> 473`, tăng `TP_near` từ `88 -> 283`, gấp `3,2×`).
2. **Ngưỡng lọc cần hiệu chỉnh theo miền (Domain Calibration):** Cặp ngưỡng `tau_low=0.28 / tau_high=0.38` chọn trên SLAKE vẫn để lọt `18,90% CFR_near` trên `VinDr-CXR` -> bước tiếp theo cần sweep ngưỡng trên `data/processed/vindr_cxr/dev.jsonl` (`300` ảnh) để siết `CFR_near` xuống `< 5%`.
3. **Bác bỏ kỳ vọng quá mức vào `CCoT` trên câu hỏi y khoa khó ở quy mô 3B (`MedXpertQA-MM`):** Mức tăng `+22,22 pp KUG` của `CCoT` trên `45` nhóm `J` của SLAKE **không lặp lại** trên `1.382` câu hỏi trắc nghiệm lâm sàng khó (`Acc_help = 21,49%` vs `21,35%`, gần mức đoán ngẫu nhiên 5 lựa chọn `20%`, nhưng độ trễ tăng `4,67×` lên `963,4 ms`).
4. **Định hướng trực tiếp cho Khóa luận:**
   - **Nhánh `J` (`MedXpertQA-MM`):** Cần kết hợp **truy hồi tri thức chi tiết theo bệnh lý (RAG thực tế)** (thay vì gợi ý chung theo hệ cơ quan) và kiểm chứng trên backbone lớn hơn (**`Qwen2.5-VL-7B-Instruct`**) vì 3B đang chạm trần năng lực ở `~21–22%`.
   - **Nhánh `V` (`VinDr-CXR`):** Trọng tâm đóng góp vững chắc nhất vẫn là **`BiomedCLIP-CRAG` + Domain Calibration + Unified Router**, đã được kiểm chứng trên **1.500 ảnh X-quang có nhãn bác sĩ thật**.

---

## 5. Kết quả Nâng cấp Giai đoạn 2 trên cùng A100-80GB (`bfloat16`)

### 5.1. Hướng 1A — Domain Calibration cho `BiomedCLIP-CRAG` trên `VinDr-CXR` (`dev` -> `test`)
- **Chẩn đoán trên `vindr_cxr/dev` (`900` mẫu, `300` CXRs):** `Kirrel max_sim` (`mean=0,231`, `p90=0,301`, `p95=0,312`) vs `Knear max_sim` (`mean=0,373`, `p90=0,417`, `p95=0,426`).
- **Chốt cấu hình tối ưu trên `dev`:** `tau_low=0,44, tau_high=0,50, alpha=1,0` (`CFR_irrel=0,00%`, `CFR_near=0,67%` vs `27,52%` của `B-R_dev`).
- **Kết quả chính thức trên `VinDr-CXR test` (`N = 4.500`, `1.500` CXRs):**
  - `CFR_irrel(V)`: `19,34% -> 0,00%` (**`−19,34 pp`**, 95% CI `[−22,35 ; −16,45]`).
  - `CFR_near(V)`: `29,87% -> 1,01%` (**`−28,86 pp`**, 95% CI `[−32,45 ; −25,46]`, giảm `96,6%` tương đối).
  - `FN_near`: `668 -> 476` (`TP_near`: `88 -> 280`, gấp `3,18×`), độ trễ **`136,3 ms`** (nhanh hơn `B-R` `141,4 ms`).

### 5.2. Hướng 1B — Kiểm chứng chéo Backbone `Qwen/Qwen2.5-VL-7B-Instruct` (`bfloat16`)
- **`VinDr-CXR` slice (`N = 900`, `300` CXRs, dùng nguyên ngưỡng `0,44/0,50` không chỉnh lại):**
  - `Qwen7B_BR`: `Acc_0=51,33%`, `Acc_irrel=48,67%`, `Acc_near=48,00%`, `CFR_irrel=14,94%`, `CFR_near=20,78%`, `FN_near=143`, `TP_near=10`, `137,8 ms`.
  - **`Qwen7B_CRAG_Cal`:** **`Acc_0=51,33%`, `Acc_irrel=51,33%`, `Acc_near=51,33%`** (bảo toàn 100% dưới cả `Kirrel` và `Knear`), **`CFR_irrel=0,00%`** (`−14,94 pp`, CI `[−20,83 ; −9,42]`), **`CFR_near=1,30%`** (`−19,48 pp`, CI `[−26,28 ; −12,68]`), **`FN_near=113`** (`TP_near=40`, gấp `4,0×`), **`136,0 ms`** (nhanh hơn `B-R`).
- **`MedXpertQA-MM` slice (`N = 600`, `200` MCQs):** `Acc_0(J)=21,00%`, `Acc_help(J)=23,50%`, `Acc_irrel(J)=24,50%`, `KUG=+2,50 pp` -> xác nhận ngay cả `7B` vẫn cần truy hồi tri thức bệnh học chi tiết thay vì gợi ý chung theo hệ cơ quan.

### 5.3. Hướng 2 — Đánh giá đối chứng 3 hướng tiếp cận trên cùng A100 `bfloat16` (`SLAKE test`, `N = 480`, `63` cụm ảnh)

| Mô hình | Train | `Acc_0(V)` | `Acc_near(V)` | `CFR_irrel` | `CFR_near` | `FN_near` ↓ | `Acc_help(J)` | `KUG(pp)` | Độ trễ (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `B-R` | `$0` | 86,96% | 76,52% | 15,00% | 14,00% | 7 | 75,56% | +2,22 | 193,2 |
| **`BiomedCLIP-CRAG`** | **`$0`** | **86,96%** | **85,22%** | **0,00%** | **5,00%** | **5** | 75,56% | **+2,22** | **221,8** |
| `B-S_SFT` | `1.232s` | 86,96% | 85,22% | 0,00% | 2,00% | 12 | 91,11% | +2,22 | 275,4 |
| `RAG_DPO` (decisive pairs) | `1.683s` | 68,70% | 68,70% | 0,00% | 1,27% | 29 | 93,33% | 0,00 | 284,7 |

- **Bản sao lưu đầy đủ toàn bộ 4 cụm thí nghiệm + 2 LoRA adapters trên Google Drive:** `/MyDrive/graduation-thesis/a100_dual_axis_results/a100_complete_thesis_experiments.zip` (`223,07 MB`).

---

## 6. Chú thích Thuật ngữ, Từ viết tắt & Ký hiệu

| Thuật ngữ / Ký hiệu | Giải thích |
|---|---|
| **`V` / `J`** | `V` (*Visual*): tác vụ hỏi–đáp thị giác nhị phân Yes/No chỉ dựa vào ảnh. `J` (*Joint*): tác vụ kết hợp ảnh y tế và tri thức y khoa bên ngoài (`Khelp`). |
| **`K0`, `Kirrel`, `Knear`, `Khelp`** | Bốn điều kiện ngữ cảnh: `K0` (không có tri thức ngoài); `Kirrel` (tri thức nhiễu lạc đề khác cơ quan); `Knear` (tri thức nhiễu gần chủ đề cùng vùng giải phẫu nhưng không xuất hiện trên ảnh); `Khelp` (tri thức hỗ trợ cho tác vụ `J`). |
| **`premise_label`** | Nhãn xác thực mức độ hiện diện của tri thức trên ảnh (`absent_on_image` trên VinDr-CXR theo đồng thuận $\ge 2$ bác sĩ X-quang; `null` trên SLAKE). |
| **`B-R`, `B-F`, `B-S`, `AG`** | `B-R` (chèn thẳng tri thức thô); `B-F` (lọc từ khóa theo câu hỏi); `B-S` (*Supervised Fine-Tuning* bằng LoRA trên cùng dữ liệu đa ngữ cảnh); `AG` (*Adaptive Knowledge Gate* — cổng lọc 3 tầng training-free). |
| **`BiomedCLIP` & `BiomedCLIP-CRAG`** | `BiomedCLIP` là mô hình mã hóa ảnh–văn bản y sinh (`ViT-B/16` + `PubMedBERT`, tiền huấn luyện trên 15 triệu cặp `PMC-15M`). `BiomedCLIP-CRAG` kết hợp định tuyến 3 mức của *Corrective RAG* với `BiomedCLIP`, Entropy Gate ($\tau=0,35$) và Contrastive Decoding. |
| **`CCoT` & `Unified Hybrid`** | `CCoT` (*Compositional Chain-of-Thought*): nhắc 2 bước sinh đồ thị cảnh giải phẫu từ ảnh trước khi đối chiếu `K`. `Unified Hybrid`: hệ thống tự động định tuyến (`router_mode="auto"`, không đọc nhãn `task_type`) đưa `V` qua `BiomedCLIP-CRAG` và `J` qua `CCoT`. |
| **`RAG-DPO` & `Decisive Pairs`** | `RAG-DPO`: tối ưu sở thích trực tiếp (*Direct Preference Optimization*) bằng LoRA để ưu tiên bằng chứng ảnh. *Decisive pairs*: các mẫu huấn luyện mà tri thức ngoài làm đảo ngược hoặc làm sai dự đoán của mô hình gốc so với `K0`. |
| **`Acc_0`, `Acc_irrel`, `Acc_near`, `Acc_help`** | Độ chính xác ở điều kiện sạch `K0`, nhiễu lạc đề `Kirrel`, nhiễu gần chủ đề `Knear`, và tri thức hỗ trợ `Khelp`. |
| **`CFR_irrel`, `CFR_near`** | *Context Flip Rate*: tỷ lệ phần trăm các mẫu đúng ở `K0` bị lật thành sai khi chèn `Kirrel` hoặc `Knear` (càng thấp càng tốt). |
| **`FN_near`, `TP_near`** | Số ca dương tính bị dự đoán sai thành âm tính (`FN` — bỏ sót bệnh lý) và dự đoán đúng (`TP`) dưới điều kiện nhiễu `Knear`. |
| **`KUG` & `pp`** | `KUG` (*Knowledge Utility Gain*): hiệu số `Acc_help(J) − Acc_0(J)` đo theo điểm phần trăm (`pp`, *percentage points*). |
| **`Domain Shift` & `Domain Calibration`** | *Domain Shift*: sự dịch chuyển phân phối điểm tương đồng khi đổi bộ dữ liệu khác miền. *Domain Calibration*: hiệu chỉnh lại cặp ngưỡng `tau_low / tau_high` trên tập `dev` của miền mới để thích ứng mà không làm rò rỉ tập `test`. |
| **`Zero-Shot Transfer` & `Bootstrap 95% CI`** | *Zero-Shot Transfer*: dùng nguyên cặp ngưỡng từ `3B` sang `7B` không cần hiệu chỉnh lại. *Bootstrap 95% CI*: khoảng tin cậy 95% tính từ `2.000` lần lấy mẫu lại có hoàn lại theo cụm ảnh (`image_id`). |
