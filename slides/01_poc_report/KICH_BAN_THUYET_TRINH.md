# Kịch bản thuyết trình PoC CKA-MedVQA (10 slide, ~10–12 phút)

File slide: `slides/01_poc_report/CKA_MedVQA_PoC_GVHD.pptx` (script tạo slide: `slides/01_poc_report/build_slides.py`; mở được trên Google Slides: Drive → New → File upload → mở bằng Google Slides). Ghi chú ngắn cũng có trong phần Speaker notes của từng slide.

> **Trước khi trình bày:** thay `[Họ tên thành viên 1]`, `[Họ tên thành viên 2]`, `[Họ tên GVHD]` ở slide 1 (mục này chưa có tên thật trong workspace).

---

## Slide 1 — Tiêu đề (≈30 giây)

“Em chào thầy. Nhóm em xin báo cáo kết quả Proof of Concept (PoC – bản chạy thử nhỏ để kiểm tra hướng đi) của đề tài CKA-MedVQA. Nhóm gồm [thành viên 1] và [thành viên 2].”

## Slide 2 — Bối cảnh (≈1 phút)

“Mô hình ngôn ngữ-thị giác (VLM) nhận ảnh y tế và câu hỏi, rồi trả lời. Ta có thể đưa thêm tri thức ngoài từ Knowledge Graph (KG) để hỗ trợ. Mong đợi là tri thức giúp ích. Rủi ro là tri thức *đúng nói chung* nhưng *không đúng với ảnh này* có thể kéo mô hình đổi đáp án đúng thành sai. PoC này kiểm tra rủi ro đó có thật không.”

**Giải thích:**
- **VLM (Vision-Language Model):** mô hình nhận cả ảnh và văn bản. Ở đây là Qwen2.5-VL-3B.
- **Knowledge Graph:** kho tri thức dạng bộ ba (cơ quan – quan hệ – giá trị), lấy từ bộ SLAKE.

## Slide 3 — 3 câu hỏi của PoC (≈1 phút)

“Nhóm đặt ba câu hỏi: (1) tri thức ngoài có làm hại không; (2) với câu hỏi thật sự cần cả ảnh và tri thức thì tri thức có ích không; (3) loss đề xuất của nhóm (M-C) có hơn cách đơn giản là fine-tune thường (SFT) không. Nhóm chấp nhận kết quả âm, và vì chưa có bác sĩ review nên chỉ kết luận trên benchmark.”

**Giải thích:**
- **SFT (Supervised Fine-Tuning):** huấn luyện tiếp mô hình bằng cặp câu hỏi–đáp án có nhãn.
- **M-C:** SFT cộng thêm một loss “nhất quán có điều kiện”: ép đáp án không đổi khi chèn tri thức nhiễu vào câu hỏi thị giác.

## Slide 4 — Kiến trúc pipeline (≈1,5 phút)

“Pipeline gồm 5 khối: dữ liệu SLAKE tiếng Anh cùng KG; kiểm toán dữ liệu, gồm loại ảnh trùng giữa các tập; tạo 4 loại ngữ cảnh; huấn luyện LoRA trên Qwen2.5-VL-3B với phần mã hóa ảnh đóng băng; và đánh giá bằng bootstrap. Có hai điểm kỹ thuật: nhãn đáp án, triple và vị trí không bao giờ được đưa vào prompt (có guard trong code và unit test), và giao thức được khóa trước khi chạy test, nên không tune mô hình sau khi xem test. Mọi thứ chạy trên Modal GPU L4, không phát sinh tiền.”

**Giải thích:**
- **4 loại ngữ cảnh:** `K0` không tri thức; `Khelp` gói tri thức hữu ích cho câu hỏi cần tri thức; `Kirrel` tri thức không liên quan; `Knear` tri thức gần chủ đề, dễ gây nhầm. Mỗi gói gồm nhiều ứng viên nên mô hình vẫn phải nhìn ảnh để chọn.
- **Dedup SHA-256 + dHash:** SHA-256 bắt ảnh trùng từng byte; dHash (hash theo độ tương đồng thị giác) bắt ảnh gần giống. Ảnh trùng giữa train và test bị loại khỏi train để test không bị rò rỉ.
- **LoRA, đóng băng ViT:** chỉ huấn luyện một phần nhỏ trọng số phụ ở phần ngôn ngữ, giữ nguyên bộ mã hóa ảnh. Cách này rẻ và đủ chạy trên GPU L4 (~9 GB VRAM).
- **Bootstrap theo ảnh:** lấy mẫu lại theo từng ảnh (cả các câu hỏi cùng ảnh đi cùng nhau) 2.000 lần để ước lượng khoảng tin cậy 95%.

## Slide 5 — Dữ liệu (≈1 phút)

“Dữ liệu chia theo split gốc của SLAKE: train 520 nhóm, dev 105, test 160 nhóm trên 63 ảnh. Có hai loại câu hỏi: V là câu hỏi thị giác yes/no, J là câu hỏi cần cả ảnh và tri thức, ví dụ chức năng của cơ quan trong ảnh. Nhóm loại 6.248 bản ghi, gồm ảnh trùng, câu điều trị hoặc nguyên nhân bệnh cần chuyên gia, và câu tự lộ tên cơ quan. Nhóm không tạo nhãn y khoa mới.”

**Giải thích:** một “nhóm” = một ảnh + một câu hỏi gốc, kèm các biến thể ngữ cảnh. Các biến thể giữ nguyên đáp án gốc vì tri thức chèn vào không mang thêm quan sát mới.

## Slide 6 — Phát hiện 1: tri thức gây sai (≈1,5 phút)

“Khi không có tri thức, mô hình đạt 88,7% trên câu hỏi thị giác. Thêm tri thức gần chủ đề thì giảm còn 76,5%, tức giảm 12,2 điểm phần trăm. Có 15,7% đáp án vốn đúng bị đổi thành sai. Prompt yêu cầu ưu tiên ảnh và bộ lọc từ khóa giúp một phần: bộ lọc chặn hết tri thức không liên quan nhưng bỏ lọt tri thức gần chủ đề (CFR 14,7%). Kết luận: failure mode có thật, baseline rẻ chưa đủ.”

**Giải thích:**
- **CFR (Correct-to-wrong Flip Rate):** trong các câu mô hình đang đúng khi không có tri thức, tỉ lệ bị đổi thành sai khi có tri thức.
- **Điểm phần trăm (pp):** hiệu của hai tỉ lệ, ví dụ 88,7% − 76,5% = 12,2 pp.

## Slide 7 — Phát hiện 2: câu hỏi J cần cả ảnh và tri thức (≈1 phút)

“Nếu chỉ có câu hỏi, mô hình đạt 28,9%; thêm tri thức mà không có ảnh đạt 48,9%. Khi có ảnh và tri thức đạt 75,6%, hoặc 80,0% với prompt ưu tiên ảnh. Vậy bộ J hợp lệ: thiếu ảnh hay thiếu tri thức đều không giải được. Tri thức đúng ngữ cảnh có ích, tăng 4 đến 7 điểm phần trăm, nhưng J chỉ có 45 nhóm nên khoảng tin cậy rộng.”

**Giải thích:** `D-Q` và `D-K` là hai đối chứng kiểm tra shortcut, tức mô hình có thể đoán đúng mà không cần ảnh hay không. Kết quả cho thấy không.

## Slide 8 — Phát hiện 3: SFT đã sửa gần hết, M-C không hơn (≈2 phút)

“Đây là kết quả chính của PoC. SFT cùng dữ liệu đưa tỉ lệ đổi đúng thành sai từ 15,7% xuống 1,0%. Loss M-C cho kết quả giống hệt SFT: chênh lệch bằng 0 trên mọi chỉ số chính, khoảng tin cậy 95% là [0; 0], trên cả hai seed và cả bài test stress (đổi template, đảo thứ tự gói tri thức). Giả thuyết M-C hơn SFT bị bác bỏ. Cái giá của SFT là accuracy sạch giảm từ 88,7% xuống 84,3%.”

**Giải thích vì sao M-C không tạo khác biệt:** khi SFT đã huấn luyện trên cả ba loại ngữ cảnh với cùng đáp án, đầu ra của mô hình gần như không đổi giữa có và không có tri thức nhiễu (độ lệch JS sau train rất nhỏ). Do đó loss nhất quán thêm vào không còn gì để cải thiện.
- **JS (Jensen–Shannon divergence):** đo độ khác nhau giữa hai phân phối xác suất; bằng 0 nghĩa là hai phân phối giống nhau.
- **REFUTE:** kết quả khoa học bác bỏ giả thuyết. Phần kỹ thuật vẫn đúng và tái lập được.
- **Seed:** số khởi tạo ngẫu nhiên; nhóm chạy 2 seed (42, 43) cho cả cặp SFT và M-C.

## Slide 9 — Kết luận và hướng tiếp theo (≈1,5 phút)

“Quyết định là GO theo hướng benchmark và phân tích: bỏ claim loss mới hơn SFT; tập trung vào giao thức đánh giá và phân loại lỗi do tri thức; xin dữ liệu CXR có nhãn chuyên gia như VinDr-CXR và bác sĩ review; thử nguồn tri thức hoặc quy tắc chưa thấy trong huấn luyện. Giới hạn: chưa có bác sĩ kiểm định, J nhỏ nên khoảng tin cậy rộng, tri thức là gói có kiểm soát chứ chưa phải RAG thực tế, và mới chạy một backbone. Chi phí 4,48 USD credit miễn phí, không thanh toán phát sinh, và nạp lại adapter cho kết quả khớp 15/15 mẫu.”

**Giải thích:**
- **RAG (Retrieval-Augmented Generation):** tự động truy xuất tri thức rồi đưa vào mô hình. PoC dùng gói tri thức dựng sẵn nên chưa kiểm tra bước truy xuất.
- **CXR:** ảnh X-quang ngực. **VinDr-CXR:** bộ dữ liệu CXR có nhãn bác sĩ, cần xin quyền (credentialed).
- **Backbone:** mô hình nền, ở đây là Qwen2.5-VL-3B.

## Slide 10 — Thank You

“Em xin cảm ơn thầy. Code và báo cáo đầy đủ ở github.com/thong7d/cka-med. Nhóm xin nhận câu hỏi và góp ý của thầy.”

---

## Câu hỏi thầy có thể hỏi (chuẩn bị sẵn)

| Câu hỏi | Gợi ý trả lời |
|---|---|
| Vì sao M-C không hơn SFT? | SFT đã thấy cả ba ngữ cảnh với cùng đáp án, nên đầu ra gần như bất biến; không còn dư địa cho loss nhất quán. Slide 8. |
| Kết quả có đáng tin không, 63 ảnh có ít không? | Ít. Nhóm dùng bootstrap theo ảnh và nói rõ khoảng tin cậy rộng, ở slide 9; kết luận mang tính thăm dò. |
| Sao chọn Qwen2.5-VL-3B? | Public, không cần chờ cấp quyền, chạy vừa GPU L4 miễn phí. MedGemma bị gated. |
| Có rò rỉ nhãn vào mô hình không? | Có guard cấm các trường đáp án, triple, location trong prompt; có unit test. Ảnh trùng đã bị loại khỏi train. Slide 4. |
| Có kết luận lâm sàng được không? | Không. Chưa có bác sĩ review, `premise_label` để null; chỉ kết luận trên benchmark. |
| Bước tiếp theo? | Slide 9: dữ liệu CXR có nhãn chuyên gia, nguồn tri thức mới, bác sĩ review. |

## Số liệu gốc (để đối chiếu)

Mọi con số trong slide lấy từ `reports/phase_6/main_results.csv`, `reports/phase_6/paired_deltas.csv` và `reports/phase_6/stress_results.csv`; chi tiết trong `reports/phase_7/POC_REPORT.md`.
