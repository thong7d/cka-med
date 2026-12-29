# [40] OPA-DPO — Mitigating Hallucinations in Large Vision-Language Models via DPO: On-Policy Data Hold the Key

- **Tác giả:** Zhihe Yang, Xufang Luo, Dongqi Han, Yunjian Xu, Dongsheng Li
- **Hội nghị / Tạp chí:** CVPR 2025 (Oral) (2025)
- **DOI / URL:** 10.48550/arXiv.2501.09695 · https://openaccess.thecvf.com/content/CVPR2025/papers/Yang_Mitigating_Hallucinations_in_Large_Vision-Language_Models_via_DPO_CVPR_2025_paper.pdf
- **Tầng:** Tier 2 · **Trạng thái đọc:** `full` · **Training-free:** `False`
- **Mã nguồn:** https://github.com/zhyang2226/OPA-DPO

## 16 trường chuẩn hóa (`Thesis-notes` Table 1)
- **Cách tiếp cận vấn đề:**
- Phân tích lý thuyết chỉ ra điểm nghẽn cốt lõi của DPO truyền thống: phản hồi ưa thích off-policy (xác suất dưới $\pi_{ref}$ tiệm cận 0) làm phân kỳ reverse KL tiến tới $\infty$ (Fact 1, p. 3) và đẩy trọng số gradient $\sigma(r_w - r_l) \to 0$ (Eq. 6, p. 4), khiến DPO không học được bản sửa của chuyên gia.
- Đề xuất quy trình 4 bước gồm 2 pha huấn luyện (Fig. 3, p. 4; Algorithm 1, p. 12):
  1) Cho chính mô hình gốc $\pi_\theta$ sinh phản hồi $y_{Gen}$ bằng top-k/top-p sampling.
  2) Dùng GPT-4V chấm điểm mức độ ảo giác từng câu $S_{hal} \in \{1..4\}$, phân loại lỗi $S_{img}$ (image recognition vs. language comprehension error), và sửa lỗi tối thiểu thành $y_{Rev}$ (p. 5, 12-13).
  3) Pha 1 — On-Policy Alignment (OPA): chạy LoRA-SFT 2 epoch trên $\{x, m, y_{GT}, y_{Rev}\}$ để đưa dữ liệu sửa lỗi về miền on-policy, thu được $\pi_{OPA}$ làm policy khởi tạo và reference policy mới (p. 5-6).
  4) Pha 2 — OPA-DPO: tối ưu 4 epoch trên module LoRA của $\pi_{OPA}$ với hàm mất mát 3 thành phần $L_{OPA-DPO} = L_{LC} + \gamma_1 L_{IF} + \gamma_2 L_{Anc}$ (Eq. 7-10, p. 5): Language Corrections có trọng số ảo giác $W_{hal}(S_{hal})$, Image Focus ghép ảnh gốc $m$ với ảnh che 30% pixel $m'$ có trọng số $W_{img}(S_{img})$, và Anchored Preference giữ xác suất $y_{GT}, y_{Rev}$ không bị suy giảm.
- **Input:**
- Ảnh gốc $m$, câu hỏi/prompt $x$, đáp án chuẩn $y_{GT}$, phản hồi do chính mô hình gốc sinh $y_{Gen}$, cùng phản hồi đã sửa tối thiểu $y_{Rev}$ và nhãn mức độ ảo giác $S_{hal}$, loại lỗi $S_{img}$ từ GPT-4V (p. 5, 12).
- Khi tính $L_{IF}$ có thêm ảnh bị che 30% pixel $m'$ (p. 5-6, 13).
- **Output:**
- Chính sách LVLM đã căn chỉnh ($\pi_{OPA}^{DPO}$) sinh câu trả lời đa phương thức ít ảo giác đối tượng/thuộc tính hơn và có khả năng nhận diện câu hỏi giả định sai (false-premise queries) tốt hơn khi suy luận bằng greedy sampling (p. 7, 15).
- **Mô hình được sử dụng:**
- Mô hình mục tiêu: LLaVA-v1.5-7B (CLIP ViT-L-336px + Vicuna-7B) và LLaVA-v1.5-13B (CLIP ViT-L-336px + Vicuna-13B) (p. 5).
- Mô hình chuyên gia/critic: GPT-4V phiên bản `2024-02-15` (temperature = 0) (p. 12).
- Giám khảo benchmark MMHal-Bench: GPT-4 (p. 6).
- **Kết quả đạt được:**
- Trên LLaVA-1.5-7B với 4.8K mẫu (Table 2, p. 7, greedy sampling):
  - AMBER (1,004): CHAIR↓ giảm 7.7 → 2.2, HalRate↓ 34.7 → 11.6, Cog↓ 4.2 → 0.9, Cover↑ 51.6 → 47.9 (giảm thêm 13.26% so với RLAIF-V 16K có HalRate 16.2, p. 1).
  - MMHal-Bench (96): Score↑ 2.01 → 2.83, HalRate↓ 0.61 → 0.45.
  - Object Hal (300): CHAIRs↓ 55.67 → 13.00 (giảm thêm 5.39% so với RLAIF-V 16.00, p. 1), CHAIRi↓ 15.96 → 4.25.
  - POPE Adversarial (3,000): Pre.↑ 89.10% → 95.61%, Acc.↑ 84.93% → 82.60%.
  - LLaVA-Bench (Table 8, p. 15): All↑ 83.0 → 83.2 (Detail 74.4 → 79.5).
- Trên LLaVA-1.5-13B với 4.8K mẫu (Table 2, p. 7):
  - AMBER: CHAIR↓ 6.8 → 2.4, HalRate↓ 31.8 → 12.8, Cog↓ 3.3 → 0.9, Cover↑ 51.9 → 48.3.
  - MMHal-Bench: Score↑ 2.48 → 3.07, HalRate↓ 0.52 → 0.39.
  - Object Hal: CHAIRs↓ 51.00 → 16.33, CHAIRi↓ 13.71 → 5.48.
  - POPE Adversarial: Pre.↑ 90.31% → 96.31%, Acc.↑ 85.50% → 82.63%.
  - LLaVA-Bench (Table 8, p. 15): All↑ 82.9 → 85.5 (Conv 79.6 → 87.1).
- Hiệu quả dữ liệu: ngay cả với 600 mẫu, OPA-DPO đã vượt phần lớn baseline dùng >10K mẫu (Fig. 5, p. 6).
- **Insights:**
- Nguyên nhân naive DPO thất bại trên phản hồi sửa bởi chuyên gia là hỗ trợ phân phối không khớp ($Y_\theta \subseteq Y_{ref}$, Fact 1, p. 3-4): dữ liệu off-policy tạo phân kỳ KL cực lớn và làm gradient DPO triệt tiêu; OPA-DPO giải quyết bằng cách kéo phản hồi sửa vào vùng xác suất cao của $\pi_{OPA}$ (Table 1, p. 6: $D_{KL}[\pi_{OPA}^{DPO} \| \pi_{base}] = 0.371$ so với $D_{KL}[\pi_{DPO} \| \pi_{base}] = 0.039$ trên 7B).
- Bỏ OPA làm HalRate trên AMBER (4.8k) tăng gần gấp đôi: từ 11.6 lên 22.6 (7B) và từ 12.8 lên 27.5 (13B) (Table 3, p. 7).
- Thiếu $L_{IF}$ hoặc $L_{Anc}$ khiến mô hình hay lặp câu/cụm từ không sinh token EOS khi greedy decoding (AMBER `repeat` tăng từ 0.6% lên 15.7% khi bỏ IF trên 7B; từ 0.8% lên 17.1% trên 13B, Table 4, p. 7).
- Mô hình sau OPA-DPO có chiến lược bảo thủ hơn: tránh khẳng định không chắc chắn, tăng độ tin cậy (POPE Pre. lên 95.61%/96.31%) nhưng đánh đổi bằng giảm nhẹ độ phủ chi tiết (`Cover` trên AMBER giảm từ 51.6 xuống 47.9 ở 7B và 51.9 xuống 48.3 ở 13B, Table 2, p. 7).
- **Scope của bài toán:**
- Giảm ảo giác (đặc biệt ảo giác đối tượng, mô tả chi tiết sai, và câu hỏi tiền đề sai) cho các mô hình ngôn ngữ-thị giác lớn (LVLMs) ở quy mô 7B–13B bằng học tăng cường ngoại tuyến theo cặp ưu tiên (DPO) kết hợp tiền căn chỉnh có giám sát (LoRA-SFT) với dữ liệu ít (4.8K mẫu) (pp. 1-8, 15).
- **Data source:**
- Huấn luyện: chọn ngẫu nhiên 4.8K mẫu từ bộ dữ liệu RLAIF-V [20], lấy phản hồi được ưu tiên của RLAIF-V làm $y_{GT}$ (p. 5); ngoài ra có thử nghiệm quy mô 600 và 2.4K mẫu (Fig. 5, p. 6; Table 3, p. 7).
- Đánh giá ảo giác (p. 6-7): AMBER (1,004 ảnh sinh mô tả), MMHal-Bench (96 ảnh, 12 nhóm đối tượng, GPT-4 chấm 0-6), Object HalBench (300 mẫu), POPE Adversarial (3,000 câu hỏi yes/no).
- Đánh giá tính hữu ích (Appendix B.1, p. 15): LLaVA-Bench.
- **Dữ liệu được xử lý ra sao:**
- Sinh phản hồi tự sinh $y_{Gen}$ từ mô hình cần huấn luyện với `topk = 30`, `topp = 0.95`, `temperature = 1.0` (p. 12).
- Dùng GPT-4V (2024-02-15, `temperature = 0`) xuất JSON cấu trúc gồm: mô tả ảnh, từng câu gốc, điểm $S_{hal} \in \{1..4\}$ ánh xạ thành $W_{hal} \in \{1.0, 1.5, 2.0, 2.5\}$ (Table 6, p. 12), nhãn lỗi $S_{img}$ ánh xạ thành $W_{img} = 3.0$ cho `image recognition error` và $1.0$ cho `correct`/`language comprehension error` (Table 7, p. 13), cùng câu viết lại tối thiểu $y_{Rev}$ (p. 13-14).
- Tạo ảnh nhiễu $m'$ cho $L_{IF}$ bằng cách che ngẫu nhiên 30% pixel của $m$ và gán giá trị pixel trung bình (p. 6, 13).
- **Đóng góp thực tế:**
- Chứng minh và định lượng sự phụ thuộc nặng nề của DPO vào tính chất on-policy của dữ liệu (Fact 1 & Eq. 6, p. 3-4; Table 1, p. 6).
- Hệ thống hóa các thuật toán DPO giảm ảo giác LVLM thành 3 nhóm: (1) Hallucination Injection (POVID, HALVA), (2) Hallucination Recognition (RLHF-V, HA-DPO, HSA-DPO), (3) Self Evolution (RLAIF-V), chỉ ra khiếm khuyết phân phối của từng nhóm (Fig. 2, p. 2; p. 4; Table 5, p. 8).
- Đề xuất framework OPA-DPO kết hợp phản hồi chuyên gia (GPT-4V), căn chỉnh on-policy qua LoRA-SFT ($\pi_{OPA}$), và hàm mất mát 3 thành phần ($L_{LC}, L_{IF}, L_{Anc}$) đạt SOTA với chỉ 4.8k mẫu thay vì $\ge 10\text{k}$–$16\text{k}$ mẫu (p. 3, 7, 9).
- **Chi phí thực hiện (Inferred):**
- Không công bố trong bài loại GPU, số lượng GPU, VRAM hay tổng thời gian huấn luyện (pp. 1-18).
- Chi phí dữ liệu công bố: sử dụng 4.8K mẫu huấn luyện và gọi API GPT-4V (phiên bản 2024-02-15, temperature = 0) để gán nhãn và sửa lỗi từng câu cho 4.8K phản hồi (p. 5, 12).
- (Inferred) Chi phí huấn luyện ở mức trung bình: LoRA (rank 256, alpha 512 bọc toàn bộ backbone gồm vision encoder và connector) chạy 2 epoch SFT + 4 epoch DPO trên 4.8K mẫu cho LLaVA-1.5-7B/13B ước tính cần GPU VRAM lớn (như A100/H100 80GB) trong vài giờ và chi phí API GPT-4V cho 4.8K ảnh-văn bản.
- **Hạn chế của paper:**
- Phụ thuộc vào GPT-4V làm bộ chấm và sửa lỗi; chính tác giả ghi nhận GPT-4V cũng có thể tự sinh ảo giác làm giảm độ tin cậy của tín hiệu phản hồi (Appendix A.2, p. 13, Fig. 7).
- Đánh đổi bảo thủ (conservative trade-off): giảm ảo giác mạnh nhưng làm giảm độ phủ thông tin (`Cover` trên AMBER thấp hơn base model) và bỏ sót một số chi tiết mơ hồ; trên POPE ít trả lời "yes" hơn nên Precision tăng mạnh nhưng Accuracy giảm nhẹ so với base (p. 6-7, 15).
- Nhạy với hệ số Image Focus $\gamma_1$: đặt $\gamma_1$ quá cao (0.5 hoặc 1.0) làm mô hình quá bảo thủ và tăng mạnh tỷ lệ lặp từ không sinh EOS (tới 20.8% trên 7B khi $\gamma_1 = 1.0$, Table 9, p. 15).
- Chỉ thực nghiệm trên LLaVA-v1.5-7B/13B (miền ảnh tự nhiên/tổng quát), chưa đánh giá trên kiến trúc khác hoặc miền chuyên biệt như ảnh y khoa (p. 5-7).
- **Lý do chưa tối ưu:**
- Khắc phục triệt để vấn đề dữ liệu off-policy bằng bước LoRA-SFT (OPA) trung gian trước DPO, nên không cần triển khai PPO trực tuyến đắt đỏ hay hàng chục nghìn mẫu self-evolution như RLAIF-V (16K mẫu) (pp. 2-4, 7).
- Dù có thể không còn tối ưu hóa hơn nữa về chi phí tiền xử lý vì vẫn cần một mô hình mạnh (GPT-4V) gán nhãn từng câu cho toàn bộ 4.8K mẫu (p. 5, 12) và cần cập nhật cả 2 pha LoRA (SFT rồi DPO) cùng tính loss 3 nhánh với ảnh che $m'$ (p. 5-6, 13); tuy nhiên bài báo cũng lưu ý chiến lược bảo thủ làm giảm nhẹ độ phủ chi tiết (`Cover`) và không mở rộng thử nghiệm ngoài họ LLaVA-1.5 (p. 7).
- **Hội nghị kiểm duyệt:** CVPR 2025 (Oral)

## Bằng chứng trích dẫn nguyên văn


## Thẻ cơ chế (`Ma trận cơ chế`)
- `adaptive_retrieval_boundary`: `False`
- `attention_head_intervention`: `False`
- `contrastive_decoding`: `False`
- `hallucination_detector_critic`: `True`
- `preference_dpo_rl`: `True`
- `structured_cot_vkr`: `False`
- `tests_knowledge_conflict`: `False`
- `uncertainty_entropy_gate`: `False`
- `visual_evidence_filter`: `False`

## Khả năng chuyển giao sang CKA-MedVQA
- Tích hợp 2 pha cho Qwen2.5-VL-3B: (1) Cho Qwen2.5-VL-3B tự sinh câu trả lời $y_{Gen}$ trên tập huấn luyện SLAKE / VinDr-CXR / MedXpertQA-MM để lộ lỗi ảo giác đặc thù của chính mô hình; (2) Dùng LoRA-SFT (OPA) trên $y_{GT}$ và bản sửa tối thiểu $y_{Rev}$ để đưa cặp ưu tiên về on-policy trước khi chạy DPO trên Qwen2.5-VL-3B.
- Điều chỉnh nguồn sửa lỗi y khoa: Thay GPT-4V (vốn có rủi ro ảo giác như chính bài báo lưu ý ở p. 13) bằng ground-truth y khoa sẵn có (bounding box/tổn thương trên VinDr-CXR, knowledge graph/mask trên SLAKE, đáp án & giải thích chuẩn trên MedXpertQA-MM) hoặc bộ kiểm chứng y khoa chuyên biệt để gán trọng số $W_{hal}, W_{img}$ chuẩn xác hơn.
- Áp dụng Image Focus ($L_{IF}$) và Anchor ($L_{Anc}$): Thay che ngẫu nhiên 30% pixel bằng che vùng tổn thương/ROI trên VinDr-CXR và SLAKE để ép Qwen2.5-VL-3B bám bằng chứng X-quang/CT, giảm quán tính ngôn ngữ (linguistic inertia) trước các câu hỏi tiền đề sai hoặc lựa chọn gây nhiễu ở MedXpertQA-MM.
- Kiểm soát độ phủ y khoa: Do OPA-DPO tạo chiến lược bảo thủ (giảm Cover, giảm tỷ lệ trả lời "yes" trên POPE, p. 7), cần tinh chỉnh $\gamma_1$ thận trọng để tránh bỏ sót dấu hiệu dương tính (false negative) trong chẩn đoán VinDr-CXR và SLAKE.
