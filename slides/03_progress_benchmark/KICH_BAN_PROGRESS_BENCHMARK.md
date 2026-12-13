# Kịch bản Thuyết trình Báo cáo Tiến độ Sau PoC: Đối chứng 8 Phương pháp (12 slide, ~12–14 phút)

- **File PowerPoint / Google Slides:** `slides/03_progress_benchmark/CKA_MedVQA_Progress_Benchmark_GVHD.pptx`
- **File PDF trình chiếu:** `slides/03_progress_benchmark/CKA_MedVQA_Progress_Benchmark_GVHD.pdf`
- **Script dựng slide & biểu đồ:** `slides/03_progress_benchmark/build_slides.py`
- **Số liệu gốc đối chiếu:** `results/t4_fp16/paper_methods_test_comparison.csv`, `results/t4_fp16/test_paper_methods_bootstrap_vs_BR.json`, `docs/PAPER_METHODS_BENCHMARK_REPORT.md`

> **Bối cảnh buổi báo cáo:** Thầy/cô đã nghe phần PoC ban đầu (`01_poc_report`). Bộ slide 12 trang này cập nhật toàn bộ tiến độ nghiên cứu mới nhất từ sau PoC: đối chiếu nguồn gốc paper, cách thức so sánh công bằng, và kết quả đấu trường 8 phương pháp trên cùng phần cứng. Nhớ điền tên thật ở Slide 1 và Slide 12.

---

## Slide 1 — Trang bìa (≈30 giây)
“Em chào thầy/cô. Tiếp nối báo cáo PoC lần trước, hôm nay nhóm em xin báo cáo tiến độ nghiên cứu mới nhất: nhóm đã triển khai và đối chứng công bằng **5 phương thức tích hợp tri thức không cần huấn luyện** — gồm giải pháp **Adaptive Knowledge Gate (`AG`)** của nhóm và **4 phương thức từ các paper chuẩn 2024** — so sánh trực tiếp với các baseline PoC ban đầu.”

## Slide 2 — Điểm xuất phát từ PoC & Bài toán còn bỏ ngỏ (≈1 phút)
“Nhắc lại ngắn gọn kết quả PoC lần trước: khi chèn tri thức gần chủ đề (`Knear`), tỷ lệ lật đúng thành sai là `15,7%`. Lọc từ khóa (`B-F`) chặn được nhiễu lạc đề nhưng bỏ lọt `Knear` (`14,7%`) và làm rơi `KUG(J)`. Trong khi đó, hướng loss mới `M-C` không vượt `SFT`, còn bản thân `SFT` lại làm giảm Clean Accuracy `4,35` điểm % và tăng vọt âm tính giả từ `3` lên `14` ca. Vì vậy, sau PoC nhóm chuyển hướng sang kiểm soát trực tiếp ở **tầng suy luận (training-free)**.”

## Slide 3 — Đối chiếu Nguồn gốc Paper & Cơ chế của 5 Phương thức (≈1,5 phút)
“Bảng này tổng hợp nguồn gốc paper và tầng can thiệp của 5 phương thức nhóm đã triển khai:
- **`AG` (nhóm đề xuất):** Kế thừa ý tưởng ranh giới tri thức từ *mR²AG*, kiểm chứng tiền đề từ *FactMM-RAG (NAACL 2025)* và giải mã đối chiếu từ *VCD (CVPR 2024)*.
- **`BiomedCLIP-CRAG`:** Kết hợp *Corrective RAG (Yan et al., 2024)* với bộ mã hóa y sinh *BiomedCLIP (Zhang et al., NEJM AI 2023)* để chấm tương đồng `(Ảnh, K)` dưới `20 ms` và định tuyến 3 mức.
- **`VCD`:** *Visual Contrastive Decoding (Leng et al., CVPR 2024)* — đối chiếu logit ảnh sạch với ảnh nhiễu Gaussian ở tầng decoding.
- **`PAI`:** *Paying More Attention to Image (Liu et al., ECCV 2024)* — cộng bias `+0,6` lên `484` token ảnh ở `34/36` tầng attention.
- **`CCoT`:** *Compositional Chain-of-Thought (Mitra et al., CVPR 2024)* — Prompting 2 bước: Bước 1 chỉ nhìn ảnh sinh đồ thị giải phẫu 3 dòng, Bước 2 mới đối chiếu `K`.”

## Slide 4 — Cách thức so sánh công bằng & Hệ tiêu chí đánh giá (≈1,5 phút)
“Để so sánh Táo-với-Táo tuyệt đối, nhóm tuân thủ 3 nguyên tắc:
1. **Biến cố định:** Dùng chung `Qwen2.5-VL-3B-Instruct` (0 tham số train), chạy lại đồng nhất cả `B-N, B-R, B-F` và 5 phương thức mới trên **cùng Colab T4 `float16`** (riêng mốc `SFT B-S` trên `L4 bf16` được chú thích rõ là tham chiếu). Giữ nguyên `24` unit tests chống rò rỉ nhãn.
2. **Bốn trục đánh giá đồng thời:** Độ sạch `Acc_0(V)`, độ bền vững `Acc_near(V)` & `CFR_near`, an toàn bỏ sót `FN_near` (âm tính giả), và hữu dụng `Acc_help(J)` / `KUG(J)` kèm độ trễ `ms/mẫu`.
3. **Kiểm định thống kê:** Chỉ sweep ngưỡng trên `dev` (`315` mẫu), chạy đúng 1 lần trên `test` (`480` mẫu), và kiểm định **Paired Image-Cluster Bootstrap `2.000` lần** gom cụm theo `63` ảnh.”

## Slide 5 — Đấu trường 8 Phương pháp trên `test` (`N = 480`) (≈1,5 phút)
“Kết quả trên tập `test` phân hóa rất rõ:
- Hai phương pháp kiểm chứng ảnh–tri thức dẫn đầu toàn diện: **`AG` đạt `86,09%` (`CFR_near = 2,0%`)** và **`BiomedCLIP-CRAG` đạt `85,22%` (`CFR_near = 5,0%`)**, giữ nguyên **100% Clean Accuracy (`86,96%`)** và **`KUG(J) = +8,89` điểm %**.
- Ngược lại, `VCD`, `PAI` và `CCoT` đều thất bại trên tác vụ thị giác `V`.”

## Slide 6 — Kiểm định thống kê Bootstrap 95% CI (≈1 phút)
“Biểu đồ forest plot từ `2.000` lần bootstrap khẳng định chỉ có **`AG` (`+10,43 pp`, CI `[+3,45 ; +17,17]`)** và **`BiomedCLIP-CRAG` (`+9,57 pp`, CI `[+2,94 ; +16,22]`)** vượt `B-R` có ý nghĩa thống kê. `PAI` và `CCoT` tụt `Acc_near` có ý nghĩa thống kê, còn `VCD` làm xấu `CFR_irrel` thêm `+13,0 pp`.”

## Slide 7 — Đánh đổi Tốc độ vs Độ bền vững (`AG` và `BiomedCLIP-CRAG`) (≈1 phút)
“Trên đường biên Pareto, `AG` bền vững nhất (`86,09%`, `CFR 2%`) nhưng độ trễ `1.248 ms/mẫu` (`×2,14`) do gọi VLM lọc từng dòng. **`BiomedCLIP-CRAG`** cắt độ trễ xuống chỉ còn **`720 ms/mẫu` (`×1,23` — nhanh gấp `1,73` lần `AG`)** mà vẫn đạt `85,22%`, chặn sạch `98/100` ca `Kirrel`.”

## Slide 8 — Giải phẫu cơ chế: `VCD`, `PAI` thất bại và `CCoT` phân cực (≈1,5 phút)
“Log `method_audit` giải thích rõ nguyên nhân:
- **`VCD` (CVPR 2024):** Nhiễu Gaussian phá chi tiết giải phẫu nhưng giữ nguyên chữ `K`, làm lệch về `Yes` (`CFR_irrel = 31%`).
- **`PAI` (ECCV 2024):** Cộng `+0,6` đồng đều lên `484` token ảnh khiến mô hình 3B phân tán vào nền đen X-quang/CT, hỏng cả `V` (`CFR_near = 34%`) lẫn `J` (`KUG = -2,22 pp`).
- **`CCoT` (CVPR 2024):** Phân cực mạnh — hỏng trên `V` (`53,0%`, `FN = 22`) dù `CFR = 0%` vì bám text 3 dòng tự sinh, nhưng lại **vô địch trên `J` (`82,22%`, `KUG = +22,22 pp`)** nhờ chốt đúng tên cơ quan trước khi tra `Khelp`.”

## Slide 9 — So sánh toàn diện với PoC gốc & SFT (≈1 phút)
“So với mốc `SFT` (`B-S`) từ PoC: cả `AG` và `BiomedCLIP-CRAG` đều giữ Clean Accuracy cao hơn (`86,96%` vs `84,35%`) và **giảm gần 3 lần âm tính giả (`FN = 5–6` vs `14` của SFT)**. Trong khi đó `CCoT` đưa `Acc_help(J)` lên `82,22%`, tiệm cận `86,67%` của SFT.”

## Slide 10 — Đề xuất Kiến trúc Lai (Hybrid) & Lộ trình 12 tuần (≈1,5 phút)
“Từ các bằng chứng trên, nhóm đề xuất kiến trúc lai **Unified Hybrid**: dùng Unified Router đưa câu hỏi thị giác qua **`BiomedCLIP-CRAG`** và câu hỏi suy luận tri thức qua **`CCoT`**. Lộ trình 12 tuần tiếp theo gồm 4 giai đoạn 0 VNĐ GPU trả phí: mở rộng sang `MedXpertQA-MM` & `OmniMedVQA` (xin `VinDr-CXR`), hoàn thiện `Unified Hybrid`, đối đầu với `RAG-DPO` (*MMed-RAG*, ICLR 2025), và hoàn tất khóa luận 5 chương.”

## Slide 11 — Tổng kết Tiến độ & Đóng góp cốt lõi (≈1 phút)
“Tóm lại 4 kết quả chính đến hôm nay: (1) thiết lập đấu trường 8 phương pháp công bằng trên `T4 fp16`; (2) `AG` và `BiomedCLIP-CRAG` thắng có ý nghĩa thống kê, bảo toàn Clean Accuracy và an toàn `FN`; (3) chỉ rõ cơ chế thất bại của `VCD`/`PAI` và thế mạnh `J` của `CCoT`; (4) sẵn sàng kiến trúc lai `Unified Hybrid` và lộ trình 12 tuần cho khóa luận.”

## Slide 12 — Thank You & Q&A (≈15 giây)
“Em xin cảm ơn thầy/cô đã lắng nghe. Nhóm em xin nhận câu hỏi và góp ý của thầy/cô.”

---

## Câu hỏi phản biện dự kiến (Q&A)

| Câu hỏi của GVHD | Gợi ý trả lời chuẩn xác |
|---|---|
| **1. Vì sao không gộp luôn `AG` với `BiomedCLIP-CRAG`?** | Thực chất `BiomedCLIP-CRAG` chính là phiên bản tăng tốc (`Fast-AG`) của `AG`: thay bộ lọc VLM chậm (`×2,14`) bằng BiomedCLIP (`×1,23`) kết hợp định tuyến 3 mức của CRAG và Contrastive Decoding. |
| **2. Tại sao `VCD` và `PAI` rất nổi tiếng ở CVPR/ECCV 2024 mà chạy trên đây lại kém?** | `VCD` và `PAI` được thiết kế cho **ảo giác đối tượng thông thường** (ảnh tự nhiên, không có đoạn text tri thức y khoa gây nhiễu chủ động `Knear`). Khi đối mặt với xung đột ảnh–tri thức y tế trên ảnh nền tối (X-quang/CT), can thiệp đồng đều vào toàn ảnh hoặc làm mờ ảnh không tách được thiên lệch của `Knear`. |
| **3. Tại sao `CCoT` có `CFR = 0%` mà lại bị đánh giá là thất bại trên `V`?** | `CFR` chỉ đo tỷ lệ lật từ `K0` sang `Kk`. `CCoT` làm hỏng ngay từ `K0` (`86,96% → 53,04%`) vì Bước 2 tin vào tóm tắt 3 dòng bị thiếu chi tiết hơn là ảnh gốc, nên `K0` và `Kk` cùng sai giống nhau (`CFR = 0%`). Đây là lý do PoC luôn bắt buộc kiểm tra song song `Acc_0` và `FN`. |
| **4. Nếu dùng `Unified Hybrid` (CRAG cho `V`, CCoT cho `J`), làm sao phân biệt `V` và `J` khi triển khai thực tế?** | Ở Giai đoạn 2 của khóa luận, nhóm sẽ xây dựng **Unified Task Router** phân loại câu hỏi dựa trên mẫu câu hỏi + entropy nhánh `K0` (không đọc nhãn ground-truth của dataset) và kiểm chứng sai số khi router tự động hoạt động. |
