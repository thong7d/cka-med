# Kịch bản Thuyết trình: Báo cáo Adaptive Knowledge Gate & Lộ trình Khóa luận (10 slide, ~10–12 phút)

- **File PowerPoint / Google Slides:** `slides/02_adaptive_gate/CKA_MedVQA_AdaptiveGate_GVHD.pptx`
- **File PDF chiếu trực tiếp:** `slides/02_adaptive_gate/CKA_MedVQA_AdaptiveGate_GVHD.pdf`
- **Script dựng slide & biểu đồ:** `slides/02_adaptive_gate/build_slides.py`
- **Số liệu gốc đối chiếu:** `docs/ADAPTIVE_GATE_FINAL_RESULTS.md` và `results/t4_fp16/` (`results/cka_t4_fp16_results.zip`)

> **Lưu ý trước khi trình bày:** Thay `[Họ tên thành viên 1]`, `[Họ tên thành viên 2]`, `[Họ tên GVHD]` ở Slide 1.

---

## Slide 1 — Trang bìa (≈30 giây)
“Em chào thầy/cô. Tiếp nối báo cáo PoC lần trước, hôm nay nhóm em xin báo cáo phương pháp mới đã triển khai và kiểm chứng thực nghiệm thành công mang tên **Adaptive Knowledge Gate**, cùng lộ trình mở rộng 12 tuần cho Khóa luận Tốt nghiệp.”

## Slide 2 — Động lực từ PoC: Bài toán đánh đổi kép (≈1 phút)
“Ở PoC trước, nhóm đã phát hiện bài toán đánh đổi kép khi đưa tri thức ngoài vào VLM y tế:
1. Chèn tri thức thô (`B-R`) làm `15%` đáp án thị giác đang đúng bị lật thành sai (`CFR_near`).
2. Lọc theo từ khóa câu hỏi (`B-F`) chặn được tri thức lạc đề nhưng **bó tay trước tri thức gần chủ đề (`CFR_near = 13%`)**, đồng thời làm rơi lợi ích tri thức trên câu hỏi `J` từ `+8,9` xuống `+2,2` điểm %.
3. Hướng huấn luyện `M-C` không vượt `SFT`, còn bản thân `SFT` tuy giảm được `CFR` nhưng làm giảm Clean Accuracy `-4,35` điểm % và tăng vọt số ca âm tính giả từ `3` lên `14`.

Từ đó nhóm đặt câu hỏi: *Có thể kiểm soát thích ứng và kiểm chứng tri thức trực tiếp bằng Ảnh ngay ở tầng suy luận, không cần huấn luyện tốn kém hay không?*”

## Slide 3 — Kiến trúc đề xuất: Adaptive Knowledge Gate 3 tầng (≈1,5 phút)
“Nhóm thiết kế kiến trúc **Adaptive Knowledge Gate (`AG`)** hoàn toàn *training-free* trên `Qwen2.5-VL-3B`, dựa trên 3 trụ cột học thuật 2024–2025:
- **Tầng 1 — Entropy Gate ($\tau = 0.35$):** Chạy nhánh sạch `K0` trước. Nếu entropy thấp (mô hình đã rất tự tin từ ảnh), hệ thống bỏ qua tri thức ngoài ngay lập tức.
- **Tầng 2 — Visual Premise Filter ($\theta = 0.65$):** Thay vì so từ khóa với câu hỏi như `B-F`, hệ thống kiểm tra từng dòng tri thức trực tiếp với **Ảnh y tế**. Dòng nào không có cơ quan/tổn thương tương ứng trên ảnh sẽ bị loại bỏ.
- **Tầng 3 — Knowledge-Contrastive Decoding ($\alpha = 1.0$):** Với những dòng còn lại, hệ thống hiệu chỉnh logit bằng cách trừ đi độ dịch chuyển thuần văn bản khi không có ảnh, triệt tiêu thiên lệch ngôn ngữ.

Trên tác vụ kết hợp `J`, hệ thống giữ chế độ `B-R` để bảo toàn tối đa lợi ích tri thức `KUG`, đồng thời duy trì hàng rào chống rò rỉ nhãn nghiêm ngặt.”

## Slide 4 — Thiết kế kiểm chứng công bằng (≈1 phút)
“Trong quá trình thử nghiệm trên Google Colab GPU T4, nhóm phát hiện sai khác số học giữa `float16` trên T4 và `bfloat16` trên Modal L4. Để đảm bảo so sánh Táo-với-Táo công bằng tuyệt đối:
- Nhóm chạy lại đồng nhất toàn bộ `B-N`, `B-R`, `B-F` và `AG` trên cùng phần cứng T4 `float16`, lưu tách biệt để không ghi đè dữ liệu PoC gốc.
- Nhóm tuân thủ đúng khóa giao thức `protocol_v1`: chỉ tìm tham số trên tập `dev` (`315` mẫu), chốt 1 cấu hình duy nhất `AG_tau035_a10_vfilt065`, rồi mới chạy đánh giá đúng 1 lần trên tập `test` (`480` mẫu, `63` cụm ảnh) kèm `2.000` lần Paired Image-Cluster Bootstrap.”

## Slide 5 — Kết quả trên `dev`: Chuỗi Ablation (≈1 phút)
“Trên tập `dev`, chuỗi Ablation chứng minh sự cần thiết của cả 3 tầng: nếu chỉ dùng Entropy Gate thì `CFR_near` vẫn còn `14,55%` do các ca bị lật vốn có độ bất định cao. Khi kết hợp Visual Filter chặt (`0.65`) và Contrastive Decoding ($\alpha = 1.0$), `CFR_near` giảm sâu từ `16,36%` xuống `3,64%`, `Acc_near(V)` đạt `77,14%` — cao nhất nhóm training-free — và giữ nguyên `KUG(J) = +5,71` điểm %.”

## Slide 6 — Kết quả chính thức trên `test` (`N = 480`) (≈1,5 phút)
“Trên tập `test` chính thức, phương pháp đề xuất đạt hiệu quả vượt trội toàn diện:
- `Acc_near(V)` tăng từ `75,65%` (`B-R`) lên **`86,09%`**, tức tăng **`+10,43` điểm %**.
- Tỉ lệ lật đáp án đúng thành sai `CFR_near` giảm từ **`15,0%` xuống chỉ còn `2,0%`**, còn `CFR_irrel` giảm từ **`18,0%` về `0,0%`**.
- Quan trọng nhất là **bảo toàn kép 100%**: Clean Accuracy `Acc_0(V)` giữ nguyên tuyệt đối ở `86,96%`, và lợi ích tri thức `KUG(J)` giữ nguyên ở `+8,89` điểm % (`Acc_help = 77,78%`), khắc phục hoàn toàn nhược điểm làm rơi `KUG` của `B-F`.”

## Slide 7 — Kiểm định Bootstrap 95% CI & Giải phẫu cơ chế (≈1,5 phút)
“Biểu đồ bên trái cho thấy toàn bộ cải thiện chính của `AG` so với `B-R` đều **có ý nghĩa thống kê** qua `2.000` lần bootstrap theo cụm ảnh: khoảng tin cậy 95% của `ΔAcc_near` là `[+3,45 ; +17,17] pp` và `ΔCFR_near` là `[−21,60 ; −4,67] pp`, hoàn toàn không cắt mốc 0.

Biểu đồ bên phải giải phẫu `115` mẫu `V:Knear` từ log `gate_audit`: `13%` mẫu tự tin cao được Entropy Gate bỏ qua ngay; **`66,1%` mẫu nhiễu gần chủ đề bị Visual Premise Filter chặn sạch nhờ đối chiếu với ảnh**; và `20,9%` mẫu còn lại được Contrastive Decoding khử thiên lệch ngôn ngữ.”

## Slide 8 — Đối chiếu với SFT (`B-S`) & Đánh đổi trung thực (≈1,5 phút)
“Khi đối chiếu với mốc SFT `B-S`: dù không tốn bất kỳ chi phí huấn luyện nào, `AG` đạt Clean Accuracy cao hơn (`86,96%` so với `84,35%`) và đặc biệt **giữ số ca âm tính giả `FN_near = 5` thay vì tăng vọt lên `14` như SFT** — giảm gần 3 lần nguy cơ bỏ sót dấu hiệu.

Về mặt hạn chế, nhóm báo cáo trung thực 3 điểm cần giải quyết tiếp trong khóa luận: (1) độ trễ suy luận tăng `2,14` lần (`583 ms → 1.248 ms/mẫu`) do gọi VLM lọc từng dòng; (2) `Acc_help(J)` thấp hơn SFT (`77,8%` so với `86,7%`, nơi SFT học thuộc từ vựng đóng 37 đáp án); và (3) hiện vẫn rẽ nhánh dựa trên nhãn loại câu hỏi `V`/`J`.”

## Slide 9 — Lộ trình mở rộng Khóa luận Tốt nghiệp 12 tuần (≈1,5 phút)
“Ba hạn chế trên dẫn trực tiếp tới lộ trình 12 tuần rất khả thi với 0 VNĐ chi phí GPU trả phí:
- **Giai đoạn 1 (Tuần 1–3):** Mở rộng sang **MedXpertQA-MM** và **OmniMedVQA** để xóa bỏ giới hạn từ vựng đóng 37 đáp án của SLAKE, đồng thời xin quyền truy cập **VinDr-CXR**.
- **Giai đoạn 2 (Tuần 4–6):** Nâng cấp thành **`Fast-AG`**: thay bước lọc VLM chậm bằng **BiomedCLIP** (`< 20 ms`, kéo độ trễ từ `2,14×` về `~1,1×`) và xây dựng **Unified Router** để bỏ hoàn toàn sự phụ thuộc vào nhãn `V`/`J`.
- **Giai đoạn 3 (Tuần 7–9):** Huấn luyện thêm **`RAG-DPO`** theo hướng *MMed-RAG (ICLR 2025)* để so sánh đối đầu công bằng 3 trường phái: *Training-free (`Fast-AG`)* vs *SFT (`B-S`)* vs *Preference Alignment (`RAG-DPO`)*.
- **Giai đoạn 4 (Tuần 10–12):** Phân tích lỗi định tính (Casebook), đóng gói mã nguồn tái lập và hoàn thiện quyển khóa luận 5 chương.”

## Slide 10 — Tổng kết & Q&A (≈30 giây)
“Tóm lại, nhóm đã chuyển hóa kết quả âm của PoC trước thành một giải pháp suy luận có cơ sở lý thuyết vững chắc, được kiểm chứng có ý nghĩa thống kê và sẵn sàng mở rộng thành khóa luận hoàn chỉnh. Nhóm em xin cảm ơn và rất mong nhận được góp ý của thầy/cô.”

---

## Bảng chuẩn bị câu hỏi phản biện của GVHD

| Câu hỏi dự kiến | Gợi ý trả lời ngắn gọn, chuẩn xác |
|---|---|
| **1. Vì sao không lọc bằng câu hỏi mà phải lọc bằng Ảnh?** | Tri thức gần chủ đề (`Knear`) chứa đúng từ khóa của câu hỏi nên lọc từ khóa (`B-F`) bị lọt (`CFR_near = 13%`). Chỉ khi đối chiếu với **Ảnh** mới biết cơ quan/bệnh lý trong ghi chú không xuất hiện trên ca chụp này (`CFR_near` giảm còn `2%`). |
| **2. Visual Premise Filter có bị rò rỉ đáp án không?** | Tuyệt đối không. Hàm lọc chỉ nhận `(image_path, từng dòng context_text)`, hoàn toàn không nhận `answer`, `triple`, `location` hay cả `question`, đã có `assert_no_forbidden_keys` và unit test kiểm chứng. |
| **3. Độ trễ tăng gấp đôi (`1,25s/mẫu`) có chấp nhận được không?** | Ở mức PoC kiểm chứng cơ chế là hoàn toàn chấp nhận được. Trong Giai đoạn 2 của khóa luận, thay VLM filter bằng **BiomedCLIP** batch encoding sẽ đưa thời gian lọc về `< 20 ms` (`~1,1×` so với `B-R`). |
| **4. Trong thực tế làm sao biết câu nào là `V`, câu nào là `J`?** | Đây chính là giới hạn nhóm đã nêu rõ ở Slide 8. Ở Giai đoạn 2, nhóm sẽ thêm **Unified Task-Agnostic Router** phân loại nhu cầu tri thức trực tiếp từ câu hỏi + độ bất định `K0` để chạy hoàn toàn tự động. |
| **5. Tại sao `B-N` ở báo cáo này là `86,96%` còn PoC trước là `88,70%`?** | PoC trước chạy trên Modal L4 (`bfloat16`), còn đợt này chạy trên Google Colab T4 (`float16`) miễn phí — lệch đúng 2/115 mẫu do sai số dấu chấm động. Vì vậy nhóm đã chạy lại cả `B-N`, `B-R`, `B-F`, `AG` trên cùng T4 `float16` để so sánh công bằng tuyệt đối. |
