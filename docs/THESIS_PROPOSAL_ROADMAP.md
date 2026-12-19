# Đề xuất & Lộ trình Thực hiện Khóa luận Tốt nghiệp (CKA-MedVQA)

> **Tài liệu dành cho:** Nhóm sinh viên thực hiện khóa luận & Giảng viên hướng dẫn (GVHD)  
> **Tính khả thi:** Thiết kế cho nhóm **1–2 sinh viên**, thời lượng **12 tuần**, **0 VNĐ chi phí GPU trả phí** (tận dụng Google Colab T4 miễn phí, Kaggle 30h/tuần và phần credit miễn phí còn lại trên Modal L4).

---

## 1. Thông tin chung & Tên đề tài đề xuất

- **Tên đề tài (Tiếng Việt):** *Tích hợp Tri thức Ngoài có Điều kiện và Kiểm chứng Thị giác cho Mô hình Ngôn ngữ–Thị giác trong Hỏi–Đáp Ảnh Y tế (MedVQA)*
- **Tên đề tài (Tiếng Anh):** *Visually-Grounded and Adaptive Knowledge Integration for Medical Vision-Language Question Answering*
- **Nền tảng đã hoàn thành (Pre-thesis / PoC):**
  1. Xây dựng trọn bộ pipeline dữ liệu–huấn luyện–đánh giá chuẩn hóa, chống rò rỉ nhãn và trùng lặp ảnh (`SHA-256 + 64-bit dHash`, `18` unit tests, tái lập 100%).
  2. Chứng minh thực nghiệm lỗi xung đột tri thức–hình ảnh trên `Qwen2.5-VL-3B-Instruct` (`CFR_near = 15,0%–15,7%`), đồng thời chứng minh trung thực rằng thêm JS consistency loss vào SFT (`M-C`) **không vượt** same-data SFT (`REFUTE`), còn SFT đơn thuần lại làm suy giảm Clean Accuracy (`−4,35 pp`) và tăng gấp gần 3 lần âm tính giả (`FN: 3 → 14`).
  3. Đề xuất và kiểm chứng thành công giải pháp training-free **Adaptive Knowledge Gate (`AG`)**: giảm `CFR_near` từ `15,0% → 2,0%`, tăng `Acc_near(V)` thêm **`+10,43 pp`** (95% CI `[+3,45 ; +17,17] pp`, 2.000 image-cluster bootstrap), bảo toàn **100% Clean Accuracy** (`86,96%`, `FN = 5`) và **100% `KUG(J)`** (`+8,89 pp`).

---

## 2. Đặt vấn đề & 4 Câu hỏi nghiên cứu (Research Questions)

Trong hệ thống Medical VQA kết hợp RAG/Knowledge Graph, việc nhồi tri thức ngoài một cách tĩnh thường gây ra **xung đột giữa tri thức y khoa tổng quát và bằng chứng hình ảnh của bệnh nhân hiện tại** (*Knowledge-to-Visual Conflict*). Khóa luận tập trung trả lời 4 câu hỏi nghiên cứu có cấu trúc chặt chẽ:

- **RQ1 (Chẩn đoán lỗi):** Tri thức ngoài không liên quan (`Kirrel`) và gần chủ đề (`Knear`) gây suy giảm độ chính xác và lật đáp án đúng thành sai (`CFR`) ở mức độ nào trên các bộ dữ liệu MedVQA đa dạng?
- **RQ2 (Tích hợp tri thức ở tầng suy luận — Training-free):** Kiến trúc **Adaptive Knowledge Gate** (Entropy Gate + Visual Premise Filter + Knowledge-Contrastive Decoding) có thể được nâng cấp thành **bộ định tuyến thống nhất không cần nhãn `V`/`J`** và tăng tốc bằng **BiomedCLIP** để vừa giữ hiệu quả chống `CFR`, vừa giảm độ trễ từ `2,14×` xuống `~1,1×` không?
- **RQ3 (So sánh đối chứng 3 hướng tiếp cận):** Trên cùng một giao thức đánh giá công bằng, đánh đổi giữa **Clean Accuracy – Robustness (`CFR`) – An toàn âm tính giả (`FN`) – Utility (`KUG`)** khác nhau như thế nào giữa 3 hướng:
  1. *Training-free:* Adaptive Knowledge Gate (`AG` / `Fast-AG`)
  2. *Fine-tuning chuẩn:* Same-data Multi-Context SFT (`B-S`)
  3. *Preference Alignment:* RAG-DPO (lấy cảm hứng từ *MMed-RAG*, ICLR 2025)
- **RQ4 (Khả năng tổng quát hóa):** Các kết luận trên có giữ vững khi mở rộng từ benchmark từ vựng đóng (**SLAKE**) sang benchmark suy luận lâm sàng sâu (**MedXpertQA-MM**), đa modality (**OmniMedVQA**), và dữ liệu X-quang có nhãn chuyên gia (**VinDr-CXR**)?

---

## 3. Đóng góp học thuật dự kiến (Expected Contributions)

Khóa luận hướng tới **3 đóng góp thực chất, có thể kiểm chứng và không phóng đại phạm vi lâm sàng**:

1. **Giao thức đánh giá & Phân loại lỗi chuẩn hóa (Diagnostic Benchmark Protocol):** Chuẩn hóa quy trình kiểm định chống rò rỉ dữ liệu, phân tách 4 chỉ số cốt lõi (`Acc_0`, `Acc_near`/`CFR_near`, `FN`, `KUG`) kèm khoảng tin cậy **Image-Cluster Bootstrap**.
2. **Phương pháp tích hợp tri thức hiệu quả không cần huấn luyện (`Fast-AG`):** Nâng cấp `AG` với bộ lọc tiền đề bằng **BiomedCLIP** và **Unified Router** (bỏ phụ thuộc nhãn `task_type`), giải quyết điểm yếu của lọc từ khóa (`B-F`) mà không đánh đổi Clean Accuracy hay tăng âm tính giả như SFT.
3. **Nghiên cứu đối chiếu toàn diện giữa Training-free (`Fast-AG`), SFT (`B-S`) và Preference Alignment (`RAG-DPO`):** Cung cấp bản đồ đánh đổi rõ ràng (Accuracy – Robustness – FN – Latency – Compute Cost) giúp các hệ thống MedVQA chọn đúng chiến lược tích hợp tri thức.

---

## 4. Phạm vi Dữ liệu, Mô hình & Tài nguyên (Khả thi với 0 VNĐ)

| Hạng mục | Lựa chọn chính thức | Ghi chú thực thi cho sinh viên |
|---|---|---|
| **Backbone chính** | `Qwen2.5-VL-3B-Instruct` | Đã chạy ổn định trên Colab T4 (`fp16`) và Modal L4 (`bf16`). |
| **Backbone kiểm chứng chéo** | `Qwen2.5-VL-7B-Instruct` (4-bit) hoặc `MedGemma-4B` (nếu được duyệt quyền) | Chạy 1 lượt đối chứng trên `test` ở Giai đoạn 3 để tăng độ tin cậy khoa học. |
| **Bộ lọc nhẹ (Fast Filter)** | `BiomedCLIP` (HuggingFace, ~400 MB) | Chạy `< 20 ms`/mẫu trên Colab T4. |
| **Dataset 1 (Cơ sở)** | **SLAKE English + KG** *(đã hoàn tất)* | Giữ nguyên làm chuẩn đối chiếu xuyên suốt. |
| **Dataset 2 (Mở rộng Public)** | **MedXpertQA (MM subset)** & **OmniMedVQA** (lấy mẫu phân tầng) | Public trên HuggingFace, khắc phục giới hạn từ vựng đóng 37 đáp án của SLAKE. |
| **Dataset 3 (Lâm sàng — Tùy chọn ưu tiên)** | **VinDr-CXR** *(PhysioNet / Kaggle)* | Nộp đơn xin quyền ngay **Tuần 1**; dùng để gán `premise_label` dựa trên nhãn bác sĩ X-quang. |
| **Tài nguyên tính toán** | **Colab Free (T4 16GB)** + **Kaggle (T4×2, 30h/tuần)** + **$5.61 Modal L4 free credit** | Dành Colab/Kaggle cho toàn bộ inference; chỉ dùng Modal L4 cho 2–3 lượt train LoRA/DPO. |

---

## 5. Lộ trình thực hiện chi tiết 12 tuần (4 Giai đoạn)

### Giai đoạn 1 (Tuần 1–3): Hoàn thiện nền tảng & Mở rộng dữ liệu
- **Tuần 1:**
  - Chốt đề cương với GVHD dựa trên báo cáo PoC và kết quả `AG` (`docs/ADAPTIVE_GATE_FINAL_RESULTS.md`).
  - Nộp đơn xin quyền truy cập **VinDr-CXR** (PhysioNet) và **MedGemma-4B** (HuggingFace) ngay từ đầu để tránh chờ đợi.
  - Tổng hợp tổng quan tài liệu (Literature Review): bổ sung sâu `MMed-RAG`, `FactMM-RAG`, `VCD`, `mR²AG`, `MedRGB`.
- **Tuần 2–3:**
  - Viết bộ chuyển đổi dữ liệu (ingestion adapter) chuẩn hóa **MedXpertQA-MM** và một tập con phân tầng của **OmniMedVQA** sang đúng chuẩn `DataRecord` trong `src/cka_med/schema.py`.
  - Xây dựng bộ tạo ngữ cảnh mở (open-world retrieval / hard negative `Knear`) cho tập mở rộng, kèm kiểm toán chống trùng lặp ảnh (`dHash`).
- **Sản phẩm bàn giao (Milestone 1):** Đề cương đã duyệt + Dataset mở rộng đã kiểm toán (`0` lỗi audit) + Chương 2 (Tổng quan tài liệu) bản nháp.

### Giai đoạn 2 (Tuần 4–6): Nâng cấp phương pháp `Fast-AG` (Training-free)
- **Tuần 4:**
  - Triển khai **BiomedCLIP Visual Premise Filter** thay thế bước gọi VLM 3 lần trong `adaptive_gate.py`; đo tốc độ (mục tiêu giảm độ trễ từ `1.248 ms` xuống `< 700 ms/mẫu`).
  - Thiết kế **Unified Task-Agnostic Router** (tự nhận diện câu hỏi thị giác vs cần tri thức bằng entropy + phân loại câu hỏi nhẹ, bỏ phụ thuộc nhãn `task_type` có sẵn).
- **Tuần 5–6:**
  - Sweep tham số trên `dev` của SLAKE và MedXpertQA-MM (Colab T4 / Kaggle).
  - Đánh giá chính thức trên `test` với **Paired Image-Cluster Bootstrap (2.000 lần)**; lập bảng ablation chứng minh đóng góp của từng tầng (Router, BiomedCLIP Filter, Contrastive Decoding).
- **Sản phẩm bàn giao (Milestone 2):** Module `fast_adaptive_gate.py` + Unit tests + Bảng kết quả `Fast-AG` trên SLAKE và MedXpertQA-MM.

### Giai đoạn 3 (Tuần 7–9): Đối chứng với `RAG-DPO` & Kiểm chứng mở rộng
- **Tuần 7–8:**
  - Tạo tập cặp ưu tiên `(chosen, rejected)` từ `train.jsonl` (cùng dữ liệu với SFT `B-S`, không thêm nhãn mới):
    - Trên `V + Knear`: `chosen` = đáp án đúng theo ảnh, `rejected` = đáp án sai bị `Knear` kéo theo.
    - Trên `J + Khelp`: `chosen` = đáp án đúng khi tận dụng `Khelp`, `rejected` = đáp án sai khi bỏ qua `Khelp`.
  - Huấn luyện **LoRA + DPO** (`RAG-DPO`) trên Modal L4 (dùng phần credit miễn phí còn lại, ước tính tốn `~$1.50–$2.50` cho 2 seed).
- **Tuần 9:**
  - Chạy bảng so sánh tổng hợp 3 hướng tiếp cận (**`Fast-AG`** vs **`B-S` SFT** vs **`RAG-DPO`**) trên cùng `bfloat16`/cùng phần cứng.
  - Phân tích lỗi định tính (Error Taxonomy / Casebook): phân tích chi tiết các ca còn sai trên `V` và `J`, đặc biệt so sánh tỷ lệ âm tính giả (`FN`).
  - *(Nếu đã có VinDr-CXR)*: chạy thử nghiệm kiểm chứng trên lát cắt X-quang ngực có nhãn bác sĩ.
- **Sản phẩm bàn giao (Milestone 3):** Toàn bộ bảng số liệu chính, biểu đồ trade-off, và phân tích lỗi định tính cho Chương 4.

### Giai đoạn 4 (Tuần 10–12): Viết khóa luận, Đóng gói tái lập & Bảo vệ
- **Tuần 10:** Hoàn thiện bản thảo đầy đủ 5 chương khóa luận + đóng gói repo GitHub sạch (`REPRODUCE.md`, checksums, notebook Colab chạy lại được).
- **Tuần 11:** Gửi GVHD phản biện bản thảo, chỉnh sửa câu chữ, bảng biểu, và bổ sung các giới hạn nghiên cứu trung thực.
- **Tuần 12:** Thiết kế slide bảo vệ (15–20 phút), chuẩn bị bộ câu hỏi phản biện hội đồng (Q&A) và diễn tập trình bày.
- **Sản phẩm bàn giao (Milestone 4):** Quyển khóa luận hoàn chỉnh + Repository tái lập + Slide bảo vệ.

---

## 6. Cấu trúc dự kiến của quyển Khóa luận (5 Chương)

1. **Chương 1 — Giới thiệu:** Bối cảnh Medical VQA & RAG, bài toán xung đột tri thức–hình ảnh, 4 câu hỏi nghiên cứu, phạm vi và đóng góp.
2. **Chương 2 — Cơ sở lý thuyết & Nghiên cứu liên quan:** Kiến trúc VLM (Qwen2.5-VL), LoRA/DPO, Multimodal RAG trong y tế (`MMed-RAG`, `FactMM-RAG`, `VCD`, `mR²AG`), khoảng trống nghiên cứu.
3. **Chương 3 — Phương pháp & Giao thức thực nghiệm:** Quy trình chống rò rỉ dữ liệu & kiểm toán (`dHash`, `anti-leakage guard`), thiết kế `Fast-AG` (Unified Router + BiomedCLIP Premise Filter + Knowledge-Contrastive Decoding), thiết kế `RAG-DPO`, và hệ thống chỉ số đánh giá (`Acc_0`, `Acc_near`, `CFR`, `FN`, `KUG`, Image-Cluster Bootstrap).
4. **Chương 4 — Thực nghiệm & Phân tích kết quả:**
   - Kết quả PoC (xác nhận failure mode, bác bỏ `M-C > B-S`, phân tích trade-off `FN` của SFT).
   - Kết quả `AG` / `Fast-AG` (ablation, tốc độ, kiểm định bootstrap).
   - So sánh đối chứng `Fast-AG` vs `SFT` vs `RAG-DPO` trên SLAKE & benchmark mở rộng.
   - Phân tích lỗi định tính (Casebook minh họa trực quan bằng ảnh y tế).
5. **Chương 5 — Kết luận & Hướng phát triển:** Tổng kết câu trả lời cho RQ1–RQ4, giới hạn nghiên cứu (chưa thay thế chẩn đoán lâm sàng khi chưa có bác sĩ kiểm định), và hướng mở rộng.

---

## 7. Quản trị rủi ro & Phương án dự phòng (Plan B cho sinh viên)

| Rủi ro có thể gặp | Mức độ | Phương án dự phòng (Plan B) |
|---|---|---|
| Chưa được duyệt quyền **VinDr-CXR** hoặc **MedGemma** kịp tiến độ | Trung bình | Hoàn toàn dùng bộ Public (**SLAKE + MedXpertQA-MM + OmniMedVQA**) và backbone mở (**Qwen2.5-VL-3B / 7B-4bit**); ghi rõ VinDr-CXR vào mục Hướng phát triển. |
| **RAG-DPO** không vượt rõ rệt `B-S` hoặc bị tràn VRAM | Trung bình | Giữ nguyên kết quả thực nghiệm trung thực; trọng tâm đóng góp chính đặt vào **Giao thức chẩn đoán + `Fast-AG` (training-free vượt trội baseline & an toàn `FN`)**. |
| Hết thời lượng GPU Colab miễn phí | Thấp | Chuyển sang **Kaggle (30h GPU/tuần)** bằng notebook có sẵn `notebooks/kaggle_runner.ipynb`; mọi script đều đã hỗ trợ **auto-resume** qua `PredictionWriter`. |
| Không có bác sĩ tham gia đánh giá lâm sàng | Cao (đã biết trước) | Tuyệt đối không đưa ra tuyên bố "an toàn lâm sàng" (*clinical safety*); định vị rõ khóa luận ở mức **nghiên cứu đánh giá & kỹ thuật tích hợp tri thức trên benchmark y tế**. |

---

## 8. Bảng chú thích Thuật ngữ, Từ viết tắt & Ký hiệu

| Thuật ngữ / Ký hiệu | Giải thích |
|---|---|
| **`V` / `J`** | `V` (*Visual*): câu hỏi thị giác nhị phân Yes/No chỉ cần ảnh. `J` (*Joint*): câu hỏi kết hợp ảnh và tri thức y khoa ngoài (`Khelp`). |
| **`K0`, `Kirrel`, `Knear`, `Khelp`** | `K0`: không chèn tri thức ngoài; `Kirrel`: tri thức nhiễu lạc đề; `Knear`: tri thức nhiễu gần chủ đề (cùng vùng giải phẫu nhưng vắng mặt trên ảnh); `Khelp`: tri thức hỗ trợ cho `J`. |
| **`premise_label`** | Nhãn xác thực sự tồn tại của tri thức trên ảnh (trên SLAKE là `null`; trên VinDr-CXR được gán từ đồng thuận bác sĩ X-quang). |
| **`B-N`, `B-R`, `B-F`, `B-S`, `M-C`** | `B-N`: chỉ ảnh + câu hỏi; `B-R`: chèn tri thức thô; `B-F`: lọc từ khóa; `B-S`: LoRA SFT đa ngữ cảnh; `M-C`: SFT kèm JS consistency loss. |
| **`AG` / `Fast-AG` / `BiomedCLIP`** | `AG`: cổng lọc tri thức 3 tầng training-free. `Fast-AG` (`BiomedCLIP-CRAG`): thay bước lọc VLM chậm bằng bộ mã hóa y sinh `BiomedCLIP` (`< 20 ms/mẫu`) kết hợp định tuyến *Unified Router* không phụ thuộc nhãn `task_type`. |
| **`RAG-DPO` & `LoRA`** | `RAG-DPO`: căn chỉnh sở thích trực tiếp (*Direct Preference Optimization*) dựa trên cặp ưu tiên `(chosen, rejected)` từ xung đột tri thức–ảnh; `LoRA`: tinh chỉnh hạng thấp tiết kiệm VRAM. |
| **`Acc_0`, `Acc_near`, `CFR`, `FN`, `KUG`** | `Acc_0`: độ chính xác sạch; `Acc_near`: độ chính xác dưới `Knear`; `CFR`: tỷ lệ lật đúng $\to$ sai; `FN`: số ca âm tính giả (bỏ sót bệnh lý); `KUG`: mức tăng độ chính xác nhờ `Khelp` (`Acc_help(J) − Acc_0(J)`). |
| **`Domain Shift` & `Domain Calibration`** | Sự thay đổi phân phối đặc trưng/độ tương đồng giữa các miền dữ liệu y tế khác nhau và quy trình hiệu chỉnh ngưỡng trên tập `dev` của miền đích. |
| **`Image-Cluster Bootstrap`** | Kiểm định thống kê lấy mẫu lại có hoàn lại theo từng cụm `image_id` (`2.000` lần) để tính khoảng tin cậy 95% (`95% CI`) cho hiệu số giữa các mô hình. |
| **`dHash` & `SHA-256`** | Hai hàm băm phát hiện trùng lặp ảnh tuyệt đối (`SHA-256`) và gần giống về mặt thị giác (`64-bit dHash`) nhằm ngăn rò rỉ dữ liệu giữa `train/dev/test`. |
