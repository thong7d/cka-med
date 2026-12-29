# [27] VASE — Vision-Amplified Semantic Entropy for Hallucination Detection in Medical Visual Question Answering

- **Tác giả:** Zehui Liao, Shishuai Hu, Ke Zou, Mengyuan Jin, Yanning Zhang, Huazhu Fu, Liangli Zhen, and Yong Xia
- **Hội nghị / Tạp chí:** MICCAI 2025 (2025)
- **DOI / URL:** 10.48550/arXiv.2503.20504 · https://papers.miccai.org/miccai-2025/paper/0083_paper.pdf
- **Tầng:** Tier 1 · **Trạng thái đọc:** `full` · **Training-free:** `True`
- **Mã nguồn:** Không công bố / không thấy trong bản đã đọc

## 16 trường chuẩn hóa (`Thesis-notes` Table 1)
- **Cách tiếp cận vấn đề:**
- Đề xuất khung **UniVRSE** (*Unified Vision-conditioned Response Semantic Entropy*, bản mở rộng thống nhất của **VASE** [MICCAI 2025, 44] từ VQA câu trả lời ngắn sang cả sinh báo cáo dài VRG) phát hiện ảo giác training-free, model-agnostic cho medical VLM dựa trên độ bất định có điều kiện thị giác (p. 1–3).
- **Ước lượng SPD (Semantic Predictive Distribution)** (Section IV-B, p. 4): Biến đổi nhẹ ảnh gốc $x_v$ bảo toàn ngữ nghĩa lâm sàng (random crop 90–100%, xoay $[-10^\circ, 10^\circ]$, dịch chuyển tối đa 10%, chỉnh sáng/tương phản $[0.8, 1.2]$; p. 6–7), lấy mẫu $M=10$ chuỗi đầu ra ở nhiệt độ $T=1.0$ (p. 6), tính xác suất chuỗi theo tích xác suất token (Eq. 2, p. 4) và gom cụm thành $N_1$ lớp tương đương ngữ nghĩa qua quan hệ kéo theo hai chiều bằng `DeBERTa-Large-MNLI` (Eq. 3, p. 4).
- **Ước lượng VSD (Vision-conditioned Semantic Distribution) & VSE** (Section IV-C–D, p. 4–6): Tạo ảnh biến dạng $x'_v$ bằng nhiễu Gaussian ($\mu=0, \sigma=0.07$) và Poisson (scaling factor = 70) (p. 7), ước lượng SPD thứ hai trên $(x'_v, x_q)$, căn chỉnh hai tập lớp thành không gian $N$ lớp chung bằng `DeBERTa-Large-MNLI`, rồi tính phân phối tương phản $P_{\text{dis}}(c|x_v, x_q) = \sigma((1+\lambda)P(c|x_v, x_q) - \lambda P(c|x'_v, x_q))$ với $\lambda=1.0$ (Eq. 4, p. 5–6). Điểm VSE là entropy của $P_{\text{dis}}$ (Eq. 5, p. 5); gán nhãn ảo giác khi $\text{VSE} > \tau$ ($\tau$ chọn trên tập validation, p. 6).
- **Mở rộng cho VRG** (Section IV-E, p. 6): Dùng LLM ngoài (`DeepSeek-V3`) phân rã báo cáo $r$ thành $J$ phát biểu nguyên tử (atomic claims $\{f_j\}_{j=1}^J$) và sinh câu hỏi kiểm chứng $x_q^{(j)}$ cho từng phát biểu để quy về $J$ bài toán VQA con độc lập.
- **Thước đo ALFA** (Section III-B, p. 3–4): Dùng `DeepSeek-V3` phân rã câu trả lời VLM ở $T=0.1$ ($n_2$ atomic claims) và câu trả lời chuẩn ($n_1$ atomic facts), phân loại từng phát biểu thành khớp ($\alpha_m$), ảo giác ($\alpha_h$) và ngoại lai ($\alpha_e$) (Eq. 1, p. 4), dùng $\alpha_h$ làm nhãn ảo giác chuẩn để benchmark.
- **Input:**
- Với VQA: Cặp ảnh y khoa và câu hỏi văn bản $(x_v, x_q)$ (p. 4).
- Với VRG: Ảnh y khoa $x_v$, chỉ dẫn $x_I$, và báo cáo sinh ra $r$ được phân rã thành các phát biểu nguyên tử và câu hỏi kiểm chứng $(x_v, x_q^{(j)})$ (p. 6).
- Với ALFA: Câu trả lời/báo cáo của VLM ở $T=0.1$ và câu trả lời/báo cáo tham chiếu chuẩn (p. 3–4).
- **Output:**
- Điểm số bất định `VSE` cho cặp $(x_v, x_q)$ (VQA) hoặc cho từng phát biểu nguyên tử $f_j$ (VRG), cùng quyết định nhị phân phát hiện ảo giác khi $\text{VSE} > \tau$ (p. 5–6).
- Với ALFA: Bộ ba tỷ lệ $(\alpha_m, \alpha_h, \alpha_e)$ trong $[0, 1]$ ($\alpha_m+\alpha_h+\alpha_e=1$) định lượng tỷ lệ phát biểu khớp, ảo giác và ngoại lai (Eq. 1, p. 4).
- **Mô hình được sử dụng:**
- 3 Medical VLMs được đánh giá: `MedGemma-4B-it` [26], `LLaVAMed-7B` (`LlavaMed-7B`) [27], `HuaTuoGPT-Vision-7B` [28] (p. 2, 7–9).
- Mô hình NLI phụ trợ: `DeBERTa-Large-MNLI` [54] để phân cụm và căn chỉnh lớp ngữ nghĩa (p. 4–5).
- LLM ngoài: `DeepSeek-V3` [53] để phân rã sự thật nguyên tử & sinh câu hỏi trong VRG (p. 6) và tính nhãn chuẩn ALFA (p. 4).
- Baseline so sánh: `AvgProb`, `MaxProb`, `AvgEnt`, `MaxEnt`, `SE`, `RadFlag`, `Cross-Checking` (p. 7–8).
- **Kết quả đạt được:**
- **Open-ended VQA (Table I, p. 7)** — UniVRSE đạt AUC (%) cao nhất và AUA (%) thấp nhất ở hầu hết cấu hình:
  - *MedGemma-4B-it*: RAD-VQA AUC **76.25%** / AUA **18.22%** (SE: 71.87% / 24.79%, vượt +4.38% AUC và giảm 6.57% AUA); SLAKE AUC **69.56%** / AUA 17.67% (SE: 67.93% / 17.44%, RadFlag AUA: **16.85%**); Path-VQA AUC **59.17%** / AUA **32.98%** (SE: 57.19% / 34.88%); MIMIC-Diff-VQA AUC 52.04% / AUA 40.42% (RadFlag AUC **52.51%**, MaxProb AUA **37.16%**).
  - *LlavaMed-7B*: RAD-VQA AUC **74.31%** / AUA **39.02%** (SE: 72.90% / 40.54%); SLAKE AUC **68.16%** / AUA **42.07%** (SE: 66.75% / 43.79%); Path-VQA AUC **66.18%** / AUA **48.72%** (SE: 63.73% / 50.60%); MIMIC-Diff-VQA AUC **58.13%** / AUA **61.05%** (SE: 56.31% / 62.34%).
  - *HuatuoGPT-Vision-7B*: RAD-VQA AUC **81.17%** / AUA **22.05%** (SE: 79.02% / 23.52%); SLAKE AUC **70.89%** / AUA **29.06%** (SE: 69.60% / 30.42%); Path-VQA AUC **62.89%** / AUA **51.18%** (SE: 60.78% / 52.96%); MIMIC-Diff-VQA AUC **60.71%** / AUA **59.19%** (Cross-Checking: 58.54%, RadFlag AUA: 60.23%).
- **VRG cấp độ phát biểu (Table II, p. 8)**:
  - *MedGemma-4B-it*: CheXpertPlus AUC **58.96%** / AUA 44.71% (SE: 56.79% / 44.61%, RadFlag AUA: **44.53%**); IU-Xray AUC **63.06%** / AUA **12.38%** (SE: 57.78% / 15.07%, vượt +5.28% AUC).
  - *LlavaMed-7B*: CheXpertPlus AUC **62.52%** / AUA **93.08%** (SE: 60.19% / 93.97%); IU-Xray AUC **78.06%** / AUA **89.03%** (SE: 75.70% / 90.14%).
  - *HuatuoGPT-Vision-7B*: CheXpertPlus AUC **61.74%** / AUA **48.00%** (SE: 60.18% / 48.71%); IU-Xray AUC **81.69%** / AUA **17.07%** (SE: 80.39% / 18.14%).
- **Ablation trên RAD-VQA + MedGemma-4B-it (Table III, p. 8)**: Baseline SE (71.87% / 24.79%) -> +Image Transformation (71.94% / 24.16%) -> +Visual Contrasting (74.37% / 19.70%) -> +Cả hai / UniVRSE (**76.25%** / **18.22%**).
- **So sánh thước đo ALFA vs GREEN trên 100 mẫu kiểm tra thủ công (Table V, p. 10)**: Trên RAD-VQA đạt **99%** (GREEN: 93%); trên Path-VQA đạt **93%** (GREEN giảm còn 76%).
- **Insights:**
- Medical VLM thường mắc ảo giác tự tin thái quá do thiên kiến ngôn ngữ mạnh (strong linguistic priors) và bám víu thị giác yếu, khiến Semantic Entropy chuẩn thất bại vì phân phối dự đoán hầu như không đổi ngay cả khi ảnh bị làm nhiễu (p. 1–2, 5).
- Đối chiếu phân phối ngữ nghĩa giữa ảnh gốc (biến đổi nhẹ) và ảnh nhiễu triệt tiêu những câu trả lời chỉ dựa vào tiên nghiệm ngôn ngữ ($P(c|x_v, x_q) \approx P(c|x'_v, x_q)$) và khuếch đại tín hiệu thực sự phụ thuộc bằng chứng thị giác (p. 4–5).
- Ở VRG dài, VLM sinh nhiều thông tin ngoại lai ($\alpha_e > 40\%$ ở nhiều cấu hình; Table IV, p. 9) và gần một nửa câu liên quan vẫn sai sự thật, nên cần kiểm chứng ở mức từng phát biểu nguyên tử (p. 6, 9).
- Các medical VLM đạt độ khớp sự thật $\alpha_m$ cao hơn trên X-quang/CT/MRI (`RAD-VQA`, `SLAKE`) so với giải phẫu bệnh (`Path-VQA`: $\alpha_m$ chỉ 5.63%–9.19%; Table IV, p. 9).
- **Scope của bài toán:**
- Đánh giá trên **6 bộ dữ liệu y khoa** (4 VQA mở + 2 VRG) đa phương thức ảnh (X-quang, CT, MRI, giải phẫu bệnh) với 3 VLM y khoa (4B–7B) (p. 2, 6).
- Chỉ tập trung vào **phát hiện ảo giác (detection)** và **đánh giá tính nhất quán sự thật (ALFA)** sau sinh văn bản; không xử lý câu hỏi Yes/No hoặc view cố định trong VQA (p. 6).
- Lưu ý: văn bản nguồn `2503.20504.txt` là **UniVRSE** (arXiv:2503.20504v2), phiên bản mở rộng thống nhất từ **VASE** (MICCAI 2025 [44], vốn giới hạn ở VQA câu trả lời ngắn) sang cả VQA và VRG (p. 3).
- **Data source:**
- 4 bộ dữ liệu VQA (p. 6): `VQA-RAD` (314 ảnh X-quang/CT/MRI, 2.244 cặp QA), `SLAKE` (9.835 train / 2.099 val / 2.094 test gồm CT, MRI, X-ray), `Path-VQA` (19.654 train / 6.259 val / 6.719 test ảnh giải phẫu bệnh), `MIMIC-Diff-VQA` (700.703 cặp QA từ MIMIC-CXR).
- 2 bộ dữ liệu VRG (p. 6): `CheXpertPlus` (223.228 cặp X-quang ngực–báo cáo từ 64.725 bệnh nhân), `IU-Xray` (2.955 cặp X-quang ngực–báo cáo, chia 2.069/296/590 train/val/test).
- **Dữ liệu được xử lý ra sao:**
- Lọc tập test open-ended (p. 6): `VQA-RAD` giữ 200 câu hỏi mở ở test split; `SLAKE` giữ 645 câu hỏi mở tiếng Anh ở test split; `Path-VQA` giữ 3.357 câu hỏi mở ở test split; `MIMIC-Diff-VQA` dùng split test của MIMIC-CXR [63] (13.121 mẫu) để tránh rò rỉ tiền huấn luyện, rồi loại bỏ câu hỏi `view` cố định và câu hỏi `yes/no` còn 7.908 mẫu; `CheXpertPlus` dùng 234 mẫu validation (do chưa có official test set); `IU-Xray` dùng 590 mẫu official test split.
- Biến đổi ảnh nhẹ cho SPD (p. 6–7): random crop 90–100% diện tích, xoay ngẫu nhiên $[-10^\circ, 10^\circ]$, dịch chuyển tối đa 10% chiều rộng/cao, chỉnh độ sáng/tương phản trong $[0.8, 1.2]$.
- Biến dạng ảnh cho nhánh tương phản (p. 7): nhiễu Gaussian (mean=0, std=0.07) kết hợp nhiễu Poisson (scaling factor=70).
- Sinh câu trả lời kiểm định ở $T=0.1$, phân rã/đối chiếu sự thật bằng `DeepSeek-V3` để lấy nhãn ALFA $\alpha_h$ (p. 3–4) và dùng `DeBERTa-Large-MNLI` để gom cụm/căn chỉnh ngữ nghĩa khi tính VSE (p. 4–5).
- **Đóng góp thực tế:**
- (1) Đề xuất **UniVRSE** (mở rộng từ VASE [44]), khung phát hiện ảo giác thống nhất và model-agnostic cho cả VQA ngắn và VRG dài nhờ tăng cường dẫn hướng thị giác trong ước lượng bất định ngữ nghĩa (p. 2–3).
- (2) Khắc phục thiên kiến phương thức (modality bias) và ảo giác quá tự tin của Semantic Entropy chuẩn bằng cơ chế **Visual Contrasting** giữa ảnh gốc và ảnh nhiễu (p. 2, 4–5).
- (3) Giới thiệu thước đo **ALFA** phân rã theo sự thật nguyên tử, cho phép đánh giá tính nhất quán sự thật khách quan và gán nhãn ảo giác tự động xuyên phương thức (đạt độ chính xác 99% trên RAD-VQA và 93% trên Path-VQA; Table V, p. 10).
- (4) Thực nghiệm trên 6 bộ dữ liệu y khoa đa phương thức (X-quang, CT, MRI, giải phẫu bệnh) và 3 medical VLM khẳng định UniVRSE vượt các baseline hiện có (p. 2, 7–8).
- **Chi phí thực hiện (Inferred):**
- Phần cứng công bố trong bài: Toàn bộ thực nghiệm chạy trên **2 GPU NVIDIA RTX 3090** (Section V-C, p. 7). Thời gian chạy, FLOPs và chi phí API `DeepSeek-V3` không được công bố trong bài.
- (Inferred) Chi phí suy luận ở mỗi truy vấn tăng gấp $2M = 20\times$ lượt forward VLM ($M=10$ mẫu trên ảnh biến đổi nhẹ + $M=10$ mẫu trên ảnh nhiễu ở $T=1.0$), cộng thêm chi phí suy luận NLI `DeBERTa-Large-MNLI` cho $N_1+N_2$ lớp ngữ nghĩa và gọi `DeepSeek-V3` để phân rã phát biểu/sinh câu hỏi trong VRG (cũng như gán nhãn ALFA khi đánh giá).
- **Hạn chế của paper:**
- VSE chỉ đo độ bất định dự đoán của mô hình cho cặp đầu vào $(x_v, x_q)$, không đánh giá trực tiếp tính đúng sai của một câu trả lời cụ thể $r$ (p. 6).
- Trên `MIMIC-Diff-VQA` với `MedGemma-4B-it`, AUC chỉ đạt 52.04% (thấp hơn RadFlag 52.51% và SE 52.42%; Table I, p. 7); trên `CheXpertPlus`, AUC dao động 58.96%–62.52% (Table II, p. 8).
- Nhánh VRG và thước đo ALFA phụ thuộc vào LLM ngoài (`DeepSeek-V3` hoặc `GPT-4o`) để phân rã phát biểu nguyên tử và sinh câu hỏi kiểm chứng (p. 4, 6).
- Chi phí suy luận cao do phải lấy mẫu $M=10$ lần trên hai nhánh (20 lượt forward VLM/câu hỏi hoặc mỗi atomic claim) kèm mô hình NLI `DeBERTa-Large-MNLI`.
- Không công bố thời gian chạy/chi phí API cụ thể và không tích hợp bước giảm thiểu/sửa ảo giác sau khi phát hiện.
- **Lý do chưa tối ưu:**
- UniVRSE/VASE là phương pháp **phát hiện ảo giác hậu kiểm (post-hoc uncertainty detection)** và **đánh giá sự thật (ALFA)**, không tối ưu trực tiếp trọng số VLM (không SFT/DPO/RL) và không can thiệp sửa token logits ngay trong quá trình giải mã.
- Điểm VSE không đóng vai trò cơ chế lọc bằng chứng thị giác hay hàm mục tiêu giúp mô hình cải thiện suy luận nội tại, nên độ chính xác gốc vẫn bị giới hạn bởi năng lực tiền huấn luyện của VLM trên các miền khó như `MIMIC-Diff-VQA` hoặc `CheXpertPlus`.
- **Hội nghị kiểm duyệt:** MICCAI 2025

## Bằng chứng trích dẫn nguyên văn
- (p. 1) UniVRSE strengthens visual guidance during uncertainty estimation by contrasting the semantic predictive distributions derived from an original image–text pair and a visually distorted counterpart.
- (p. 3) Our prior work, VASE [44], addressed this issue for short-form VQA but was limited to single-answer scenarios and lacked extensibility to long-form generation.
- (p. 6) It is important to note that VSE quantifies the model’s predictive uncertainty for the input pair (xv, xq), rather than directly assessing the factual correctness of the specific response r.
- (p. 7) Across datasets and backbones, UniVRSE consistently achieves the highest AUC and lowest AUA. In most cases, UniVRSE yields around a 2% improvement in AUC over the second-best method, SE.
- (p. 10) However, the generalization capability of GREEN proved limited, as its performance dropped substantially from 93% to 76% upon transfer to the pathology domain. In stark contrast, ALFA maintained consistently high accuracy across both datasets (99% and 93%, respectively), thereby demonstrating superior modality generalization.

## Thẻ cơ chế (`Ma trận cơ chế`)
- `adaptive_retrieval_boundary`: `False`
- `attention_head_intervention`: `False`
- `contrastive_decoding`: `False`
- `hallucination_detector_critic`: `True`
- `preference_dpo_rl`: `False`
- `structured_cot_vkr`: `False`
- `tests_knowledge_conflict`: `False`
- `uncertainty_entropy_gate`: `True`
- `visual_evidence_filter`: `False`

## Khả năng chuyển giao sang CKA-MedVQA
- **Cổng bất định có điều kiện thị giác (VSE Gate) cho `Qwen2.5-VL-3B`**: Có thể tích hợp trực tiếp theo kiểu plug-and-play (training-free) làm bộ lọc tin cậy sau hoặc trước bước trả lời: lấy mẫu $M$ đầu ra của `Qwen2.5-VL-3B` ở $T=1.0$ trên ảnh biến đổi nhẹ (crop/xoay/chỉnh sáng nhẹ) và ảnh nhiễu Gaussian+Poisson, tính xác suất chuỗi từ token logits rồi gom cụm/căn chỉnh bằng `DeBERTa-Large-MNLI` để tính điểm `VSE` (Eq. 4–5). Khi $\text{VSE} > \tau$ (hiệu chỉnh $\tau$ trên tập validation), hệ thống phát hiện câu trả lời có nguy cơ bị thiên kiến ngôn ngữ chi phối để kích hoạt truy xuất tri thức y khoa bổ sung hoặc kiểm chứng lại bằng chứng ảnh.
- **Khả năng áp dụng trên 3 benchmark mục tiêu**:
  - *SLAKE*: Bài báo đã chứng minh hiệu quả trực tiếp trên 645 mẫu mở tiếng Anh của SLAKE (AUC 68.16%–70.89%; Table I, p. 7), có thể triển khai nguyên bản trên `Qwen2.5-VL-3B` mà không cần sửa kiến trúc.
  - *VinDr-CXR*: Với bài toán X-quang ngực, `VSE` giúp phát hiện trường hợp `Qwen2.5-VL-3B` đoán bệnh theo tần suất tiền nghiệm thay vì nhìn tổn thương; có thể giữ nguyên nhiễu toàn ảnh hoặc kết hợp che/làm mờ cục bộ vùng nghi ngờ để kiểm tra độ bám víu thị giác.
  - *MedXpertQA-MM*: Với câu hỏi lâm sàng đa phương thức phức tạp hoặc chuỗi lập luận dài, áp dụng nhánh VRG của UniVRSE — phân rã lập luận/giải thích thành từng phát biểu nguyên tử và tính VSE cho từng mệnh đề để phát hiện bước suy luận bị ảo giác; đồng thời dùng **ALFA** làm thước đo kiểm định tính đúng sự thật của lời giải chi tiết.
- **Tối ưu chi phí triển khai**: Do chạy $2M=20$ lần forward làm tăng độ trễ trên mô hình 3B, thực tế có thể giảm $M$ (ví dụ $M=5$) hoặc chỉ kích hoạt nhánh ảnh nhiễu có chọn lọc khi entropy nhánh gốc vượt ngưỡng sơ bộ.
