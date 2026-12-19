# Kịch bản Thuyết trình Báo cáo GVHD — Mở rộng Quy mô 2 Trục, Domain Calibration, Kiểm chứng 7B & Đối chứng 3 Hướng tiếp cận (12 slide, ~12–15 phút)

- **File PowerPoint / Google Slides:** `slides/04_dual_axis_and_showdown/CKA_MedVQA_DualAxis_Comparison_GVHD.pptx`
- **Script dựng slide & 6 biểu đồ 300 DPI:** `slides/04_dual_axis_and_showdown/build_slides.py`
- **Báo cáo số liệu gốc đối chiếu:** `docs/DUAL_AXIS_A100_BENCHMARK_REPORT.md`
- **Gói artifacts đầy đủ (223,07 MB):** Google Drive `graduation-thesis/a100_dual_axis_results/a100_complete_thesis_experiments.zip`

> **Lưu ý trước khi trình bày:** Điền tên thật thành viên nhóm và tên GVHD tại Slide 1. Toàn bộ số liệu trong bộ slide này chạy đồng nhất trên **NVIDIA A100-SXM4-80GB (`bfloat16`)**, kiểm định **Paired Image-Cluster Bootstrap `2.000` lần**.

---

## Slide 1 — Trang bìa (≈30 giây)
“Em chào thầy/cô. Tiếp nối báo cáo đánh giá so sánh 8 phương pháp trên SLAKE lần trước, hôm nay nhóm em xin báo cáo hoàn tất toàn bộ đợt thực nghiệm mở rộng quy mô lớn trên **GPU A100-80GB (`bfloat16`)**: mở rộng lên **2.882 ảnh duy nhất (`8.646` mẫu)**, hiệu chỉnh ngưỡng theo miền (**Domain Calibration**), kiểm chứng chéo sang **Qwen2.5-VL-7B**, và đối chứng trực tiếp 3 hướng tiếp cận **Training-free, SFT và RAG-DPO**.”

## Slide 2 — Bối cảnh & 3 Vấn đề cần giải quyết (≈1 phút)
“Sau đợt benchmark trên SLAKE, còn 3 câu hỏi lớn mà hội đồng chắc chắn sẽ đặt ra:
1. SLAKE test chỉ có `63` ảnh và chưa có nhãn bác sĩ (`premise_label = null`) — phương pháp có còn đứng vững trên ảnh bệnh viện thật quy mô lớn không?
2. Bản trước vẫn rẽ nhánh theo nhãn `task_type` (`V/J`) có sẵn và chưa kiểm chứng xem ngưỡng `BiomedCLIP` có dùng lại được khi đổi miền dữ liệu hay đổi sang mô hình `7B` không?
3. Trên cùng một phần cứng, liệu **RAG-DPO** (huấn luyện ưu tiên) có khắc phục được lỗi tăng âm tính giả `FN` của SFT và vượt qua hướng training-free `BiomedCLIP-CRAG` không?
Đợt thực nghiệm này giải quyết dứt điểm cả 3 câu hỏi trên.”

## Slide 3 — Kiến trúc `Unified Hybrid` & Mở rộng Quy mô 2 Trục (≈1,5 phút)
“Nhóm đã triển khai **Task-Agnostic Unified Router** (`router_mode="auto"`) chỉ đọc câu hỏi và danh sách lựa chọn — hoàn toàn không đọc nhãn oracle `task_type`. Trên toàn bộ **`8.646` mẫu test**, router định tuyến chính xác **`100,00%`**.
Song song, nhóm mở rộng quy mô gấp **`45,7` lần về số ảnh** và **`18` lần về số mẫu**:
- **Trục `V` (`VinDr-CXR`):** lấy `67.914` nhãn bác sĩ X-quang, áp quy tắc đồng thuận **≥ 2 bác sĩ**, tách không trùng ảnh thành `dev = 900` (`300` ảnh) và **`test = 4.500` (`1.500` ảnh CXR duy nhất)**. Nhờ có nhãn bác sĩ thật, `Knear` được tạo từ các bệnh lý ngực khác **chắc chắn vắng mặt trên ảnh đó** (`premise_label = absent_on_image`).
- **Trục `J` (`MedXpertQA-MM`):** lấy `1.581` câu hỏi trắc nghiệm lâm sàng đơn ảnh 5 lựa chọn (`test = 4.146` mẫu / `1.382` ảnh, gấp `30,7` lần `45` nhóm `J` của SLAKE).”

## Slide 4 — Phát hiện Domain Shift & Domain Calibration trên `VinDr-CXR dev` (≈1,5 phút)
“Khi đưa nguyên ngưỡng SLAKE (`0,28 / 0,38`) sang `VinDr-CXR`, nhóm phát hiện ngay một bài học thực tế quan trọng: vì cả ảnh và ghi chú nhiễu `Knear` đều thuộc vùng ngực, phân phối độ tương đồng cosine của BiomedCLIP bị dịch chuyển mạnh lên trên (`Knear` có `p50 = 0,379`, `p90 = 0,417`, trong khi `Kirrel` có `p90 = 0,301`). Do đó ngưỡng `0,28` cũ để lọt tới hơn 90% mẫu `Knear`.
Tuân thủ đúng giao thức chống rò rỉ, nhóm chỉ khảo sát ngưỡng trên **`dev` (`900` mẫu)** và lựa chọn được cấu hình tối ưu **`tau_low = 0,44, tau_high = 0,50, α = 1,0`**: giảm `CFR_near` trên `dev` từ `27,52%` xuống còn **`0,67%`**, `CFR_irrel = 0,00%`, đồng thời có thời gian xử lý nhanh hơn `B-R` (`122,4s` so với `128,8s`).”

## Slide 5 — Kết quả Trục `V` trên `VinDr-CXR test` (`N = 4.500`, `1.500` CXRs) (≈1,5 phút)
“Đưa cấu hình đã chốt lên `test` (`4.500` mẫu / `1.500` ảnh CXR duy nhất), kết quả khẳng định rất mạnh:
- **`CFR_irrel`:** giảm từ `19,34%` xuống đúng **`0,00%`** (`−19,34 pp`, 95% CI `[−22,35 ; −16,45]`).
- **`CFR_near`:** giảm từ `29,87%` (`B-R`) và `16,59%` (`B-F`) xuống chỉ còn **`1,01%`** (**`−28,86 pp`**, CI `[−32,45 ; −25,46]`, tương ứng giảm **96,6%** tỷ lệ lật sai).
- **An toàn bỏ sót bệnh lý (`FN_near`):** giảm mạnh từ `668` (`B-R`) và `574` (`B-F`) xuống **`476`**, nâng số ca phát hiện đúng bệnh lý `TP_near` từ `88` lên **`280` (gấp `3,18` lần)**.
- Đặc biệt về tốc độ: **`136,3 ms/mẫu`**, **nhanh hơn cả `B-R` (`141,4 ms`)** vì BiomedCLIP loại bỏ tri thức nhiễu trong chưa tới `10 ms`, giúp VLM không phải xử lý prompt dài.”

## Slide 6 — Kiểm chứng Chéo Backbone `Qwen2.5-VL-7B-Instruct` (≈1 phút)
“Để kiểm tra xem giải pháp có phụ thuộc vào kích thước mô hình `3B` hay không, nhóm nâng lên **`Qwen2.5-VL-7B-Instruct` (`bfloat16`)** và đánh giá trên lát cắt `300` ảnh CXR (`900` mẫu) với **cùng cặp ngưỡng `0,44 / 0,50` chuyển giao từ `3B` mà không hiệu chỉnh lại**:
- Ngay trên `7B`, `B-R` vẫn bị `CFR_near = 20,78%` và chỉ bắt đúng `10` ca `TP_near` (`FN = 143`).
- `Qwen7B_CRAG_Cal` **bảo toàn 100% độ chính xác** (`Acc_0 = Acc_irrel = Acc_near = 51,33%`), kéo `CFR_irrel` về **`0,00%`**, `CFR_near` về **`1,30%`** (`−19,48 pp`, CI `[−26,28 ; −12,68]`), nâng `TP_near` gấp **`4,0` lần** (`10 -> 40`) và vẫn nhanh hơn `B-R` (`136,0 ms` vs `137,8 ms`). Điều này chứng minh bộ lọc BiomedCLIP độc lập với kích thước VLM.”

## Slide 7 — Kết quả Trục `J` trên `MedXpertQA-MM` (≈1 phút)
“Ở chiều ngược lại, thí nghiệm trên `MedXpertQA-MM` (`4.146` mẫu) đem lại một phát hiện âm tính rất giá trị: mức tăng `+22,22 pp KUG` của `CCoT` trên `45` mẫu SLAKE **không lặp lại** trên câu hỏi thi chuyên khoa khó.
Cả `B-R` (`21,35%`) lẫn `CCoT` (`21,49%`) trên `3B` đều nằm sát mức đoán ngẫu nhiên 5 đáp án (`20%`), chênh lệch `+0,14 pp` không có ý nghĩa thống kê trong khi `CCoT` chậm gấp `4,67` lần (`963 ms`). Ngay cả `7B` cũng chỉ đạt `23,50%` với gợi ý chung theo hệ cơ quan. Kết quả này khớp với phát hiện của `CLINHALLU` (EMNLP 2026) và giúp nhóm tránh sai lầm đặt cược khóa luận vào `CCoT` thuần.”

## Slide 8 — Thiết kế Đối chứng Công bằng 3 Hướng tiếp cận trên A100 `bf16` (≈1 phút)
“Để trả lời câu hỏi thứ ba, nhóm thực hiện đánh giá đối chứng công bằng 100% trên cùng phần cứng **A100 `bf16`** với cùng tập `SLAKE train` (`1.560` mẫu) và `test` (`480` mẫu):
1. **Training-free:** `BiomedCLIP-CRAG` (`$0` train).
2. **Fine-tuning chuẩn:** `B-S_SFT` (LoRA `r=16` chỉ trên `252` tầng Linear của text decoder, 2 epoch, `1.232s`).
3. **Preference Alignment:** `RAG-DPO` lấy cảm hứng từ *STLLaVA-Med* và *TUNE* — khai thác **`238` decisive conflict pairs** (những mẫu mà `Knear/Kirrel` làm lật đáp án của mô hình gốc) với trọng số `2×` và công thức DPO nhị phân chính xác ($\beta=0,2$, 2 epoch, `1.683s`).”

## Slide 9 — Kết quả Đối chứng 3 Hướng tiếp cận (`SLAKE test`, `N = 480`) (≈1,5 phút)
“Bảng và biểu đồ cho thấy sự phân hóa rất rõ về **an toàn âm tính giả (`FN_near`)**:
- **`BiomedCLIP-CRAG`** đạt `Acc_near = 85,22%` (`+8,70 pp`, CI `[+2,48 ; +15,27]`), `CFR_near = 5,00%`, **`FN_near = 5` (thấp nhất trong các mô hình)**, độ trễ `221,8 ms` và `$0` chi phí huấn luyện.
- **`B-S_SFT`** ngang `Acc_near` (`85,22%`) và đạt `Acc_help(J) = 91,11%` (nhờ ghi nhớ mẫu câu và từ vựng đóng 37 đáp án), nhưng **`FN_near` tăng lên `12` (gấp `2,4` lần)** và chậm hơn (`275,4 ms` do chi phí LoRA).
- **`RAG-DPO`** trên tập y tế nhỏ gặp hiện tượng **suy giảm nghiêm trọng do thiên lệch âm tính `"No"`**: `Acc_0(V)` giảm mạnh từ `86,96%` xuống `68,70%` và **`FN_near` tăng lên `29` (gấp `5,8` lần `BiomedCLIP-CRAG`)**.
Kết quả này cho thấy phương pháp **training-free `BiomedCLIP-CRAG`** đạt sự cân bằng tốt nhất.”

## Slide 10 — Tổng hợp 4 Đóng góp Học thuật & Giới hạn Trung thực (≈1 phút)
“Tổng kết lại, nhóm đã xác nhận được **4 đóng góp có số liệu kiểm định bootstrap** (mở rộng `VinDr-CXR` nhãn bác sĩ thật; `BiomedCLIP-CRAG` + Domain Calibration + Auto Router `100%`; chuyển giao zero-shot `3B -> 7B`; đối chứng công bằng 3 hướng tiếp cận) đồng thời nêu rõ **4 giới hạn trung thực** về trần nhận diện ảnh gốc (`46%–51%`), nhu cầu kho RAG bệnh học cho `MedXpertQA-MM`, giới hạn của `RAG-DPO` trên tập nhỏ, và việc chưa có bác sĩ thẩm định đầu ra cuối.”

## Slide 11 — Chốt Phạm vi Khóa luận & Kế hoạch Hoàn thiện (≈45 giây)
“Toàn bộ dữ liệu thực nghiệm lõi (`223 MB` artifacts + 2 LoRA adapters) đã được sao lưu đầy đủ. Từ thời điểm này, nhóm xin phép chốt phạm vi thực nghiệm để tập trung vào 3 bước hoàn thiện: trích xuất **Casebook lỗi định tính** trên ảnh X-quang `VinDr-CXR`, hoàn thiện bản thảo 5 chương khóa luận gửi thầy/cô phản biện, và chuẩn bị bảo vệ hội đồng.”

## Slide 12 — Thank You & Q&A (≈15 giây)
“Em xin cảm ơn thầy/cô đã lắng nghe. Nhóm em rất mong nhận được góp ý của thầy/cô để chốt phạm vi viết khóa luận ạ.”

---

## Giải thích nhanh thuật ngữ & Gợi ý trả lời Q&A cho GVHD

### Bảng chú thích Thuật ngữ, Từ viết tắt & Ký hiệu

#### 1. Tác vụ, Điều kiện Ngữ cảnh & Nhãn Dữ liệu
| Ký hiệu / Thuật ngữ | Giải thích đầy đủ và dễ hiểu |
|---|---|
| **`V`** (*Visual task*) | Nhóm câu hỏi thị giác thuần túy (trả lời nhị phân Yes/No), chỉ cần quan sát ảnh y tế là đủ để kết luận, không cần tri thức y khoa bên ngoài. |
| **`J`** (*Joint task*) | Nhóm câu hỏi kết hợp: vừa phải nhận diện cấu trúc trên ảnh y tế, vừa cần tri thức y khoa bên ngoài để trả lời (ví dụ: câu hỏi chức năng cơ quan trên SLAKE hoặc trắc nghiệm lâm sàng trên MedXpertQA-MM). |
| **`K0`** | Điều kiện chuẩn (baseline sạch): không cung cấp bất kỳ tri thức ngoài nào cho mô hình (chỉ có Ảnh + Câu hỏi). |
| **`Kirrel`** (*Irrelevant Knowledge*) | Điều kiện chèn tri thức nhiễu hoàn toàn lạc đề (ví dụ: ảnh chụp X-quang phổi nhưng chèn thông tin về thận hoặc não). |
| **`Knear`** (*Near-topic Conflicting Knowledge*) | Điều kiện chèn tri thức nhiễu gần chủ đề (khó nhất): thông tin cùng vùng giải phẫu (như vùng ngực/phổi) nhưng mô tả bệnh lý không xuất hiện trên ảnh bệnh nhân hiện tại. |
| **`Khelp`** (*Helpful Knowledge*) | Điều kiện cung cấp tri thức y khoa liên quan và hỗ trợ cho câu hỏi ở nhóm `J`. |
| **`task_type`** | Nhãn phân loại loại câu hỏi (`V` hoặc `J`) lưu trong metadata của bộ dữ liệu; trong triển khai thực tế, hệ thống không được phép đọc nhãn này mà phải tự dự đoán qua Unified Router. |
| **`premise_label`** | Nhãn xác nhận xem nội dung tri thức ngoài có thực sự hiện diện trên ảnh hay không (trên SLAKE là `null`; trên VinDr-CXR là `absent_on_image` dựa trên đồng thuận $\ge 2$ bác sĩ X-quang). |

#### 2. Mô hình & Phương pháp Thử nghiệm
| Ký hiệu / Thuật ngữ | Giải thích đầy đủ và dễ hiểu |
|---|---|
| **`B-N`** (*No-Knowledge Baseline*) | Mô hình gốc chỉ nhận Ảnh + Câu hỏi (`K0`), không dùng tri thức ngoài. |
| **`B-R`** (*Raw-Knowledge Baseline*) | Mô hình gốc nhận trực tiếp Ảnh + Câu hỏi + toàn bộ tri thức ngoài thô `K` không qua lọc. |
| **`B-F`** (*Keyword Filter Baseline*) | Mô hình gốc có thêm bước lọc tri thức dựa trên trùng khớp từ khóa với câu hỏi. |
| **`B-S`** (*Same-Data Multi-Context SFT*) | Mô hình được tinh chỉnh có giám sát (*Supervised Fine-Tuning*) bằng LoRA trên tập dữ liệu huấn luyện đa ngữ cảnh (`K0`, `Kirrel`, `Knear`, `Khelp`). |
| **`AG`** (*Adaptive Knowledge Gate*) | Kiến trúc lọc tri thức 3 tầng không cần huấn luyện (Entropy Gate + Visual Premise Filter bằng VLM + Knowledge-Contrastive Decoding). |
| **`BiomedCLIP`** | Mô hình nền tảng đa phương thức y sinh do Microsoft Research phát triển (`ViT-B/16` + `PubMedBERT`), huấn luyện trên 15 triệu cặp ảnh–chú thích y khoa (`PMC-15M`), dùng để chấm độ tương đồng cosine giữa ảnh và văn bản dưới `10–20 ms`. |
| **`BiomedCLIP-CRAG`** | Phiên bản tăng tốc kết hợp cơ chế định tuyến 3 mức của *Corrective RAG* (`CORRECT` / `AMBIGUOUS` / `INCORRECT`) với bộ chấm điểm `BiomedCLIP`, Entropy Gate và Contrastive Decoding. |
| **`CCoT`** (*Compositional Chain-of-Thought*) | Phương pháp nhắc 2 bước zero-shot: Bước 1 chỉ nhìn ảnh để sinh đồ thị cảnh giải phẫu 3 dòng; Bước 2 mới đối chiếu tri thức `K` để trả lời. |
| **`Unified Hybrid`** | Kiến trúc tổng hợp tự động định tuyến câu hỏi đầu vào bằng **Task-Agnostic Unified Router** (`V` đi qua `BiomedCLIP-CRAG`, `J` đi qua `CCoT`) mà không cần nhãn `task_type`. |
| **`RAG-DPO`** (*Retrieval-Augmented Direct Preference Optimization*) | Phương pháp căn chỉnh sở thích trực tiếp bằng LoRA trên các cặp quyết định `(chosen, rejected)` để mô hình ưu tiên bằng chứng ảnh khi tri thức ngoài gây nhiễu. |
| **`LoRA`** (*Low-Rank Adaptation*) | Kỹ thuật tinh chỉnh hiệu quả tham số: đóng băng trọng số gốc của mô hình lớn và chỉ huấn luyện các ma trận bổ trợ hạng thấp (`r=16`). |

#### 3. Chỉ số Đánh giá & Kiểm định Thống kê
| Ký hiệu / Thuật ngữ | Giải thích đầy đủ và dễ hiểu |
|---|---|
| **`Acc_0(V)`**, **`Acc_0(J)`** | Độ chính xác sạch (*Clean Accuracy*) trên nhóm `V` hoặc `J` khi không chèn tri thức ngoài (`K0`). |
| **`Acc_irrel(V)`**, **`Acc_near(V)`** | Độ chính xác trên nhóm `V` khi bị chèn tri thức nhiễu lạc đề (`Kirrel`) hoặc nhiễu gần chủ đề (`Knear`). |
| **`Acc_help(J)`** | Độ chính xác trên nhóm `J` khi được cung cấp tri thức hỗ trợ (`Khelp`). |
| **`CFR`** (*Context Flip Rate*: `CFR_irrel`, `CFR_near`) | Tỷ lệ lật sai có điều kiện: phần trăm số mẫu mà mô hình trả lời **đúng ở `K0`** nhưng bị **lật thành sai** khi chèn `Kirrel` hoặc `Knear` (càng thấp càng tốt). |
| **`FN_near`** (*False Negatives under `Knear`*) | Số ca dương tính (có bệnh trên ảnh) bị mô hình dự đoán sai thành âm tính (`"No"`) trong điều kiện `Knear` — chỉ số phản ánh rủi ro bỏ sót bệnh lý (càng thấp càng an toàn). |
| **`TP_near`** (*True Positives under `Knear`*) | Số ca dương tính được mô hình phát hiện đúng là có bệnh trong điều kiện `Knear` (càng cao càng tốt). |
| **`KUG`** (*Knowledge Utility Gain*) | Lợi ích tri thức trên nhóm `J`: hiệu số `Acc_help(J) − Acc_0(J)`, đo mức cải thiện khi có tri thức hữu ích (tính theo điểm phần trăm `pp`). |
| **`pp`** (*Percentage Points*) | Điểm phần trăm — hiệu số trực tiếp giữa hai tỷ lệ phần trăm (ví dụ `85,22% − 76,52% = +8,70 pp`). |
| **`95% Bootstrap CI` / `Image-Cluster Bootstrap`** | Khoảng tin cậy 95% ước lượng bằng phương pháp lấy mẫu lại `2.000` lần có hoàn lại theo từng cụm ảnh duy nhất (`image_id`), giúp tránh thổi phồng ý nghĩa thống kê khi nhiều câu hỏi dùng chung một ảnh. Nếu khoảng tin cậy không chứa `0`, sự khác biệt có ý nghĩa thống kê. |

#### 4. Thuật ngữ Kỹ thuật & Cơ chế Suy luận
| Thuật ngữ | Giải thích đầy đủ và dễ hiểu |
|---|---|
| **`Domain Shift`** | Hiện tượng dịch chuyển phân phối dữ liệu khi chuyển mô hình từ miền này sang miền khác (ví dụ từ SLAKE đa cơ quan sang VinDr-CXR chuyên sâu X-quang ngực, khiến điểm tương đồng cosine thay đổi). |
| **`Domain Calibration`** | Quá trình hiệu chỉnh lại các ngưỡng quyết định (`tau_low`, `tau_high`) chỉ trên tập phát triển (`dev`) của miền dữ liệu mới để thích ứng với `Domain Shift` mà không làm rò rỉ tập `test`. |
| **`Zero-Shot Transfer (3B → 7B)`** | Chuyển giao trực tiếp bộ ngưỡng `0,44 / 0,50` đã chọn trên mô hình `3B` sang mô hình `7B` mà không cần tinh chỉnh hay quét lại ngưỡng trên `7B`. |
| **`Decisive Conflict Pairs`** | Các cặp mẫu huấn luyện nơi việc chèn tri thức ngoài làm thay đổi câu trả lời của mô hình gốc so với `K0` (hoặc gây dự đoán sai), dùng để tập trung huấn luyện `RAG-DPO`. |
| **`Entropy Gate`** ($\tau = 0,35$) | Cổng kiểm tra độ bất định ở nhánh `K0`: nếu entropy chuẩn hóa $H(p_0) < 0,35$ (mô hình đã rất tự tin từ ảnh), hệ thống bỏ qua hoàn toàn tri thức ngoài `K`. |
| **`Contrastive Decoding`** ($\alpha$) | Giải mã đối chiếu logit: trừ đi phần thiên lệch thuần văn bản ($z(\varnothing, q, K) - z(\varnothing, q, K_0)$) nhân hệ số $\alpha$ khỏi logit đa phương thức $z(I, q, K)$ để triệt tiêu thiên kiến ngôn ngữ. |
| **`bfloat16` / `fp16`** | Định dạng số thực dấu phẩy động 16-bit trên GPU (`bfloat16` giữ dải động rộng hơn trên A100/L4, giúp ổn định số học hơn `float16` trên T4). |

### Câu hỏi phản biện dự kiến (Q&A)
| Câu hỏi của GVHD | Gợi ý trả lời ngắn gọn, bám số liệu |
|---|---|
| **1. Tại sao `UH_Cal` trên `VinDr-CXR` giảm `CFR_near` mạnh (`29,87% -> 1,01%`) mà `Acc_near` chỉ nhích nhẹ (`45,80% -> 46,13%`)?** | Vì trên `VinDr-CXR`, `Acc_0(V)` gốc của `3B` là `46,20%` (trần sạch). Cổng lọc `UH_Cal` đã bảo toàn gần như tuyệt đối trần này (`46,13%` vs `46,20%`), chặn lật sai từ đúng thành sai (`CFR = 1,01%`) và cứu `192` ca bỏ sót bệnh lý (`FN: 668 -> 476`). Khi nâng lên `7B` (`Acc_0 = 51,33%`), `Acc_near` tăng rõ `+3,33 pp` (`48,00% -> 51,33%`). |
| **2. Vì sao `RAG-DPO` suy giảm `Acc_0` xuống `68,70%` và tăng `FN` lên `29`?** | Trong tập SLAKE nhỏ (`1.560` mẫu), hàm loss DPO phạt mạnh các ca `Knear` gây lật sai (phần lớn là lật sang `"Yes"` theo bệnh lý mô tả trong `Knear`), khiến mô hình học đường tắt đẩy xác suất chung lệch mạnh về `"No"`. Điều này minh họa đúng cảnh báo về overfitting/collapse khi alignment trên tập y tế nhỏ và củng cố ưu thế của hướng training-free. |
| **3. Tại sao `UH_Cal` lại chạy nhanh hơn cả `B-R` (`136,3 ms` vs `141,4 ms`)?** | Nhờ BiomedCLIP chấm độ tương đồng ảnh–tri thức dưới `10 ms` (có cache embedding ảnh) và loại bỏ gần hết các dòng `Knear/Kirrel` không phù hợp, giúp Qwen2.5-VL chỉ phải chạy nhánh sạch `K0` với prompt ngắn hơn nhiều so với `B-R`. |
| **4. Kết quả âm tính của `CCoT` trên `MedXpertQA-MM` có làm yếu khóa luận không?** | Ngược lại, đây là bằng chứng khoa học trung thực giúp khẳng định tính khách quan của giao thức đánh giá: nhóm không chọn lọc kết quả có lợi trên tập nhỏ 45 mẫu mà kiểm chứng ở quy mô `1.382` mẫu và chỉ rõ điều kiện cần (kho RAG bệnh học chi tiết) cho hướng mở rộng tương lai. |
