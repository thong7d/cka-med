# Tổng hợp Tri thức & Insights từ `Thesis-notes` phục vụ Hướng đi Tiếp theo của CKA-MedVQA

- **Nguồn dữ liệu:** Google Sheet `Thesis-notes` (`1oKkAcoaD2J7eh0sBZjtsg63ED-PXZ0uEUMZErRN5zPc`) trong thư mục `graduation-thesis` (trích xuất ngày 2026-12-12, gồm đủ 2 tab: `Table 1` — 18 cột bài báo và `Nguồn tài liệu tham khảo` — 3 bài mới nhất tháng 11–12/2026).
- **Mục tiêu:** Chắt lọc các phát hiện, cơ chế và khoảng trống liên quan trực tiếp đến lộ trình Khóa luận 12 tuần (`Fast-AG`, `Unified Router`, `RAG-DPO`, và mở rộng sang `MedXpertQA-MM` / `OmniMedVQA` / `VinDr-CXR`).

---

## 1. Ba bài báo mới nhất (cột 16–18) — Liên hệ trực tiếp nhất với CKA-MedVQA

### [16] `CLINHALLU` (EMNLP 2026) — [PDF](https://aclanthology.org/2026.emnlp-main.247.pdf)
- **Cốt lõi:** Phân rã suy luận MedVQA thành 3 tầng độc lập: *Visual Recognition ($V$)*, *Knowledge Recall ($K$)*, và *Reasoning Integration ($R$)*; dùng giao thức thay thế tầng (`Rep-V`, `Rep-K`, `Rep-VK`) và đo `Fix/Break rate` trên 7.031 mẫu (PathVQA, MedFrameQA, MedXpertQA, VQA-RAD).
- **Insights áp dụng ngay cho CKA-MedVQA:**
  1. **Xác nhận chọn `MedXpertQA` để đo `KUG`:** Kết quả can thiệp tầng (Table 4) chứng minh `VQA-RAD` nghẽn ở thị giác (`Rep-V +15.5%` vs `Rep-K +4.6%`), còn **`MedXpertQA` nghẽn nặng ở tri thức (`Rep-K +33.4%` vs `Rep-V +13.8%`)**. Đây là bằng chứng trực tiếp ủng hộ mở rộng tập `J` sang `MedXpertQA-MM` để khắc phục giới hạn từ vựng đóng 37 đáp án của SLAKE.
  2. **Lý giải hạn chế của Ans-only SFT (`B-S`):** `CLINHALLU` cho thấy SFT chỉ giám sát đáp án (`Ans-only`) cải thiện ít và thậm chí tăng lỗi suy luận (`HR`), trong khi **Trace-SFT (`V+K+R`)** giảm mạnh cả `HV` lẫn `HK`.
  3. **Khoảng trống cho CKA-MedVQA:** `CLINHALLU` chưa xét kịch bản **tri thức ngoài gây nhiễu/xung đột (`Knear`/`Kirrel`)** và chưa dùng cặp đối chứng RAG/KG.

### [17] `CEBaG` (MICCAI 2026) — [HTML](https://papers.miccai.org/miccai-2026/0267-Paper6556.html)
- **Cốt lõi:** Phát hiện ảo giác **training-free, tất định, không siêu tham số** chỉ cần **3 forward pass** (~`1.5×` chi phí sinh), kết hợp độ bất nhất tự tin theo token ($\sigma$) và độ lớn bằng chứng thị giác ($E = |G|/L$, đối chiếu log-prob có ảnh vs text-only) theo công thức $\sigma \cdot (1 + E)$.
- **Insights áp dụng ngay cho CKA-MedVQA:**
  1. **Gợi ý nâng cấp cổng lọc cho câu trả lời dài (`J` / `MedXpertQA`):** `E` giúp tăng mạnh `+4.7 AUC` trên nhóm câu trả lời dài — phù hợp mở rộng `Entropy Gate` (hiện chỉ áp dụng cho binary `V`) sang câu hỏi mở/ngắn nhiều token trong `Unified Router`.
  2. **Cảnh báo độ nhạy trên `Yes/No` & `MedGemma`:** `CEBaG` ghi nhận tín hiệu $E$ yếu trên câu trả lời quá ngắn (`Yes/No`), và trên `MedGemma-1.5 / SLAKE` phân phối xác suất tự tin đồng đều làm nén tín hiệu confidence (~`57.5% AUC`). Cần kiểm tra kỹ ngưỡng $\tau$ của `Entropy Gate` nếu mở rộng sang `MedGemma`.

### [18] `TUNE: Tool Use is Not Enough` (arXiv 11/2026) — [PDF](https://arxiv.org/pdf/2611.25840)
- **Cốt lõi:** Khung agent 3 vai trò trên 1 VLM dùng chung (*Target Planner*, *Evidence Presenter*, *Answer Critic*) kèm huấn luyện đồng tiến hóa trên **decisive pairs** (các cặp có bất đồng giữa nhánh không công cụ $a_0$ và nhánh có bằng chứng $a_1$).
- **Insights áp dụng ngay cho CKA-MedVQA:**
  1. **Khẳng định tính phổ quát của `CFR`:** Ngay cả bằng chứng đúng (`GT-mask`) vẫn gây **harmful flips `5.5%–6.0%`** -> chứng minh đối chứng 2 nhánh (`K0` vs `Kk`) là cần thiết không chỉ với tri thức nhiễu mà cả với bằng chứng đúng.
  2. **Thiết kế `Unified Router` & `RAG-DPO`:** `TUNE` chứng minh **Answer Critic bằng prompt one-shot làm GIẢM độ chính xác ở cả 4 tập**; chỉ hiệu quả khi học trên **decisive pairs** ($a_0 \ne a_1$) và phải **nhìn trực tiếp ảnh** (`+18.5%` so với chỉ đọc chữ). Đây là gợi ý trực tiếp để xây tập cặp ưu tiên `(chosen, rejected)` cho **RAG-DPO** tập trung vào các ca `K0` và `Kk` bất đồng thay vì lấy mẫu dàn trải.
  3. **Khoảng trống cho CKA-MedVQA:** `TUNE` chỉ xử lý bằng chứng dạng **segmentation mask**, chưa xử lý **tri thức văn bản / KG / RAG**.

---

## 2. Tri thức chọn lọc từ 15 bài nền trong `Table 1` theo nhóm ứng dụng

| Nhóm ứng dụng trong CKA-MedVQA | Paper trong `Thesis-notes` | Insight rút ra & Cách áp dụng |
|---|---|---|
| **Tránh overfit SFT & ưu tiên RAG nhẹ** | `[11] MasonNLP at MEDIQA-WV 2025` (ACL 2025) | Fine-tune trên tập y tế nhỏ dễ gây overfitting và lệch phân phối gốc; RAG nhẹ giữ ổn định tốt hơn — giải thích trực tiếp hiện tượng `B-S` tụt `Acc_0(V)` (`-4.35 pp`) và tăng `FN` (`3 -> 14`). |
| **Huấn luyện DPO không cần gán nhãn bác sĩ quy mô lớn** | `[13] STLLaVA-Med` (ACL 2025) | Quy trình 2 giai đoạn kết hợp **DPO** giúp cải thiện căn chỉnh mà không đòi hỏi lượng nhãn chuyên gia lớn; tiền lệ trực tiếp cho nhánh `RAG-DPO` (Tuần 7–8). |
| **Tích hợp KG & hard negatives** | `[4] MedKInstruct`, `[15] MMCAP` (ACL 2024) | `MMCAP` (ablation Table 2) xác nhận tiêm tri thức đồ thị UMLS giúp tăng hiệu năng rõ rệt so với chỉ pre-train ảnh–chữ; `MedKInstruct` dùng MMKG + hard negatives (lưu ý không tự gán nhãn âm tính mới nếu không có nguồn xác nhận). |
| **Kiến trúc lọc thị giác nhẹ (`Fast-AG`)** | `[5] PubMedCLIP` (EMNLP 2022) | Biểu diễn ảnh–chữ thích nghi miền y tế nhận biết cơ quan tốt hơn CLIP gốc — cơ sở trực tiếp cho việc thay VLM filter (tốn 3 lượt forward) bằng **BiomedCLIP** (`< 20 ms/mẫu`) trong `Fast-AG`. |
| **Chiến lược sinh đáp án cho VLM nhỏ (3B)** | `[1] MedThink` (NAACL 2025) | Trên mô hình nhỏ, sinh suy luận trước (`R -> A`) làm giảm accuracy; chiến lược **`A -> R` (chốt đáp án trước rồi giải thích)** giữ accuracy tốt nhất — lưu ý khi mở rộng sang câu hỏi mở/rationale trên `Qwen2.5-VL-3B`. |
| **Chống shortcut & kiểm tra tổng quát hóa** | `[12] Worse than Random / ProbMed` (ACL), `[2] Med-MAT` (NeurIPS 2025) | Không tin accuracy gộp trên benchmark cũ; cần kiểm tra cặp đối kháng (*adversarial pairing*) và kiểm tra tổng quát hóa tổ hợp theo 3 trục `(Modality, Anatomical area, Task)`. |
| **Dữ liệu mở rộng** | `[9] OmniMedVQA` (CVPR 2024), `[8] PathVQA`, `[6] WorldMedQA-V` | `OmniMedVQA` (73 bộ dữ liệu, 12 modality) giúp mở rộng kiểm chứng `CFR` vượt ra ngoài 63 ảnh test của SLAKE. *(Các bài `[3] ViMed-PET` 3D PET/CT và `[14] X-FLoRA` Federated Learning khác phạm vi lõi 2D/conflict, chỉ giữ làm tài liệu tham khảo bối cảnh.)* |

---

## 3. Ánh xạ trực tiếp sang 4 bước thực thi tiếp theo của khóa luận

1. **Mở rộng Dataset (Tuần 1–3):** Ưu tiên **`MedXpertQA-MM`** (được `CLINHALLU` xác nhận nghẽn mạnh ở tri thức `Rep-K +33.4%`) + tập con phân tầng **`OmniMedVQA`** (từ `Table 1` #9) và nộp đơn **`VinDr-CXR`**.
2. **Nâng cấp `Fast-AG` & `Unified Router` (Tuần 4–6):**
   - Dùng **BiomedCLIP** (kế thừa hướng `PubMedCLIP` #5) thay VLM filter để giảm độ trễ từ `2,14×` về `~1,1×`.
   - Tham khảo tín hiệu **`CEBaG`** (#17: $\sigma \cdot (1 + E)$) cho câu hỏi mở/nhiều token, đồng thời kiểm thử cẩn thận trên `Yes/No` và `MedGemma` (nơi confidence dễ bị nén).
3. **Thiết kế `RAG-DPO` (Tuần 7–9):** Kết hợp bài học từ **`TUNE`** (#18: học Answer Critic / preference trên **decisive pairs** nơi `K0` và `Kk` bất đồng, bắt buộc giữ ảnh đầu vào) và **`STLLaVA-Med`** (#13) + **`MMed-RAG`** để so sánh công bằng `Fast-AG` vs `B-S` vs `RAG-DPO` trên cùng phần cứng/`dtype`.
4. **Định vị đóng góp so với các bài 2026 mới nhất:** Nhấn mạnh rõ khoảng trống riêng của `CKA-MedVQA`: `CLINHALLU` phân rã `V/K/R` nhưng chưa xét tri thức ngoài nhiễu/xung đột; `TUNE` kiểm soát `harmful flips` nhưng chỉ cho mask phân vùng; `CKA-MedVQA` giải quyết **xung đột tri thức văn bản/KG–hình ảnh (`CFR` vs `KUG` vs `FN`)** bằng cả nhánh training-free (`Fast-AG`) và đối chiếu với `SFT` / `RAG-DPO`.
