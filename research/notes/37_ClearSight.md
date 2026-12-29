# [37] ClearSight — ClearSight: Visual Signal Enhancement for Object Hallucination Mitigation in Multimodal Large Language Models

- **Tác giả:** Hao Yin, Gunagzong Si, Zilei Wang
- **Hội nghị / Tạp chí:** CVPR 2025 (2025)
- **DOI / URL:** 10.48550/arXiv.2503.13107 · https://openaccess.thecvf.com/content/CVPR2025/papers/Yin_ClearSight_Visual_Signal_Enhancement_for_Object_Hallucination_Mitigation_in_CVPR_2025_paper.pdf
- **Tầng:** Tier 2 · **Trạng thái đọc:** `full` · **Training-free:** `True`
- **Mã nguồn:** https://github.com/ustc-hyin/ClearSight

## 16 trường chuẩn hóa (`Thesis-notes` Table 1)
- **Cách tiếp cận vấn đề:**
- Phân tích saliency trên bản đồ attention (công thức I_l = |∑_h A_{h,l} ⊙ ∂L(x)/∂A_{h,l}|, Eq. 3, p. 4) cho thấy dòng thông tin visual-textual (S_vt) tập trung mạnh nhất ở các tầng giữa (tầng 8–15 trên LLaVA-v1.5-7B, Fig. 3, p. 4), nhưng tổng trọng số attention cho token ảnh (λ^l_vis) lại thấp hơn rõ rệt so với system prompt (λ^l_sys) và instruction (λ^l_ins) (Sec. 4.2, pp. 4–5).
- Đề xuất **Visual Amplification Fusion (VAF)** (training-free, plug-and-play) tái phân bổ trực tiếp ma trận điểm attention trước softmax Z_{l,h} tại các tầng giữa (8 < l < 15) theo Eq. 8 (p. 5): Ẑ_{l,h} = Z_{l,h} + α · M^enh_{l,h} ◦ Z_{l,h} − β · M^sup_{l,h} ◦ Z_{l,h}, với hệ số khuếch đại thị giác α = 0.15 (trên cặp i ∈ T, j ∈ V) và hệ số ức chế system prompt β = 0.1 (trên cặp i ∈ T, j ∈ S) (Sec. 5.1, pp. 5–6; Sec. 6.1.3, p. 7).
- **Visual Perception Restriction**: tại mỗi tầng giữa, chỉ áp dụng tái phân bổ lên top 50% attention head có phân bổ attention thị giác λ^{l,h}_vis cao nhất (gọi là *visual perception heads*), giữ nguyên các head còn lại để tránh phá vỡ năng lực sinh ngôn ngữ (Sec. 5.2, p. 6).
- **Input:**
- Ảnh đầu vào v (mã hóa thành tập token ảnh V), system prompt (tập token S) và câu hỏi/chỉ dẫn người dùng x (tập token chỉ dẫn T) theo template chuẩn từng tác vụ (Sec. 4.1, p. 4; Sec. 5.1, pp. 5–6; Sec. 10, p. 18).
- Không cần ảnh hoặc văn bản bị làm nhiễu/tương phản bổ sung như VCD hay ICD (p. 2; Sec. 8.3, pp. 13–14).
- **Output:**
- Câu trả lời văn bản sinh tự hồi quy (yes/no trên POPE và MME, chữ cái đáp án trên ScienceQA, caption mô tả ảnh trên NoCaps và LLaVA-Bench) mặc định với greedy search hoặc tương thích với Direct Sampling, Top-P, Top-K (Sec. 6.1.1, pp. 6–7; Sec. 6.1.3, p. 7; Sec. 9.3, p. 18).
- **Mô hình được sử dụng:**
- 3 MLLM kiến trúc linear-projection: LLaVA-v1.5-7B, LLaVA-v1.5-13B, và Qwen-VL-7B (còn ghi là Qwen-VL-Chat-7B trong Table 2) (Sec. 6.1.2, p. 7; Table 2, p. 6; Table 3, p. 7).
- Baseline so sánh: Regular (vanilla greedy decoding), VCD (Visual Contrastive Decoding), và ICD (Instruction Contrastive Decoding) (Sec. 6.1.3, p. 7).
- **Kết quả đạt được:**
- **POPE** (trung bình trên MS-COCO, A-OKVQA, GQA; Table 2, p. 6): VAF đạt cao nhất ở mọi thiết lập (Random / Popular / Adversarial):
  - LLaVA-v1.5-7B: Acc 89.6 / 84.5 / 80.1 (+1.8 / +2.0 / +2.5 so với Regular 87.8 / 82.5 / 77.6); F1 89.3 / 84.9 / 81.0.
  - LLaVA-v1.5-13B: Acc 90.1 / 85.2 / 80.7 (+2.5 / +2.5 / +2.9 so với Regular 87.6 / 82.7 / 77.8); F1 89.9 / 86.4 / 81.7.
  - Qwen-VL-Chat-7B: Acc 90.0 / 84.9 / 80.4 (+1.8 / +2.5 / +3.2 so với Regular 88.2 / 82.4 / 77.2); F1 89.7 / 85.1 / 81.2.
- **MME subset** (Existence, Count, Position, Color; Table 3, p. 7): Tổng điểm VAF đạt **636.67** (+26.67 so với Regular 610.00) trên LLaVA-v1.5-7B, **661.67** (+23.34 so với Regular 638.33) trên LLaVA-v1.5-13B, và **628.33** (+21.67 so với Regular 606.66) trên Qwen-VL-7B, vượt toàn bộ VCD và ICD.
- **ScienceQA & NoCaps** (Table 4, p. 8):
  - LLaVA-v1.5-7B: ScienceQA Acc **68.5** (Regular 68.0, VCD 64.5, ICD 62.4); NoCaps CIDEr **78.8** (Regular 78.7, VCD 65.7, ICD 62.3).
  - LLaVA-v1.5-13B: ScienceQA Acc **71.7** (Regular 71.6, VCD 70.0, ICD 69.2); NoCaps CIDEr **82.3** (Regular 82.6, VCD 68.9, ICD 60.3).
- **Ablation** (Table 5, p. 8; Sec. 6.3, p. 8; Sec. 9.1–9.3, pp. 17–18): Loại bỏ Visual Restriction làm NoCaps CIDEr giảm từ 78.8 xuống 76.4 (7B) và từ 82.3 xuống 81.1 (13B); hiệu quả tối ưu khi 0 < α < 0.25 và 0 < β < 0.15; VAF tăng Accuracy và F1 trên cả Greedy, Direct Sampling, Top-P và Top-K (Table 10, p. 18).
- **Insights:**
- Thiên lệch ngôn ngữ gây ảo giác không xuất phát từ việc mô hình chú ý quá mức vào nội dung ngôn ngữ nói chung, mà do sự thiếu hụt attention vào thông tin thị giác (và tập trung dư thừa vào system prompt) tại các tầng giữa (8 < l < 15) — nơi diễn ra sự hợp nhất đa phương thức (Sec. 1, p. 1; Sec. 4, pp. 4–5).
- Trực tiếp trừ phân phối ngôn ngữ như contrastive decoding (VCD, ICD) phá vỡ tính mạch lạc ở tác vụ sinh văn bản và trắc nghiệm (VCD và ICD làm giảm lần lượt 18% và 27% CIDEr trên NoCaps theo Sec. 6.2.2, p. 7) đồng thời làm chậm suy luận gần gấp đôi (Table 1, p. 3).
- Giới hạn việc khuếch đại attention thị giác vào top 50% visual perception heads giữ được sự cân bằng giữa tín hiệu thị giác và năng lực ngôn ngữ, giảm ảo giác mà không làm suy giảm chất lượng sinh (Sec. 5.2, p. 6; Table 5, p. 8).
- **Scope của bài toán:**
- Giảm object hallucination và attribute hallucination (tồn tại, số lượng, vị trí, màu sắc) cho MLLM kiến trúc linear-projection trong các bài toán VQA (yes/no, trắc nghiệm) và image captioning theo cơ chế training-free khi suy luận (Sec. 6.1, pp. 6–7).
- **Data source:**
- Phân tích saliency và phân bổ attention: 500 mẫu trích từ MS-COCO thuộc benchmark POPE (Sec. 4.1, p. 4).
- Benchmark đánh giá: POPE (gồm 3 bộ MS-COCO, A-OKVQA, GQA với các split Random, Popular, Adversarial), MME (10 tác vụ perception, 4 tác vụ cognition và 4 subset hallucination: Existence, Count, Position, Color), NoCaps, ScienceQA và LLaVA-Bench (case study định tính) (Sec. 6.1.1, pp. 6–7; Sec. 6.2.2, p. 7; Sec. 8.1 & 8.4, pp. 11–17).
- **Dữ liệu được xử lý ra sao:**
- Không huấn luyện lại mô hình và không tạo/biến đổi dữ liệu ảnh nhiễu hay chỉ dẫn nhiễu (Sec. 1, p. 1; Sec. 8.3, pp. 13–14).
- Chuẩn hóa đầu vào theo prompt template từng benchmark (POPE, NoCaps/Flickr30k, Sci-VQA; Sec. 10, p. 18) để phân tách tập chỉ số token hệ thống S, token ảnh V và token chỉ dẫn T, từ đó dựng mask nhị phân M^enh_{l,h}(i,j) = I(i ∈ T, j ∈ V) và M^sup_{l,h}(i,j) = I(i ∈ T, j ∈ S) (Eq. 9, p. 6).
- **Đóng góp thực tế:**
- Chỉ ra hai nhược điểm cốt lõi của các phương pháp contrastive decoding (VCD, ICD): làm suy giảm độ mạch lạc và chính xác ở tác vụ sinh văn bản phức tạp (Table 4, p. 8) và làm chậm tốc độ suy luận gần gấp đôi (Table 1, p. 3; Fig. 7, p. 8).
- Định lượng cơ chế hợp nhất đa phương thức qua các chỉ số saliency S_vv, S_vt (Eq. 4–5, p. 4) và phân bổ attention λ_sys, λ_vis, λ_ins (Eq. 6, p. 5), chứng minh ảo giác xuất phát từ việc thiếu chú ý vào tín hiệu thị giác ở các tầng giữa (Sec. 4, pp. 4–5).
- Đề xuất VAF kết hợp Attention Redistribution (khuếch đại α lên visual tokens, giảm β lên system tokens) và Visual Perception Restriction (giới hạn trên top 50% visual perception heads), hoàn toàn training-free và không tốn thêm lượt forward hay bộ nhớ GPU (Sec. 5, pp. 5–6; Sec. 8.3, pp. 13–14).
- Chứng minh hiệu quả vượt trội và ổn định trên POPE, MME, ScienceQA và NoCaps qua 3 MLLM (LLaVA-v1.5-7B/13B, Qwen-VL-7B) cùng nhiều chiến lược decoding (Sec. 6.2, pp. 7–8; Table 10, p. 18).
- **Chi phí thực hiện (Inferred):**
- Training: Không công bố trong bài (phương pháp training-free, không huấn luyện bổ sung, p. 1).
- Inference: Công bố thực nghiệm trên 1 GPU A800 80G (Sec. 8.3, p. 14): trên POPE (Table 7, p. 13), LLaVA-v1.5-7B dùng VAF mất 0.116s/mẫu và 14.5G VRAM (so với Regular 0.111s, 14.5G và VCD 0.210s, 15.7G); LLaVA-v1.5-13B dùng VAF mất 0.175s/mẫu và 26.7G VRAM (so với Regular 0.173s, 26.7G và VCD 0.392s, 27.8G). Trên Table 8 (p. 14), LLaVA-v1.5-7B mất 0.489s/mẫu (Regular 0.488s, VCD 1.058s) và LLaVA-v1.5-13B mất 0.645s/mẫu (Regular 0.604s, VCD 1.426s).
- (Inferred) Chi phí tính toán tăng thêm gần như không đáng kể (~1–7% độ trễ, 0 MB VRAM tăng thêm) vì chỉ nhân/cộng mask lên ma trận attention score tại một dải tầng giữa trong duy nhất 1 lượt forward; tuy nhiên cần truy cập ma trận attention trước softmax nên không dùng trực tiếp kernel FlashAttention đóng kín ở các tầng giữa.
- **Hạn chế của paper:**
- Phụ thuộc vào các siêu tham số cố định (α = 0.15, β = 0.1) và khoảng tầng giữa cố định (8 < l < 15); nếu α > 0.25 hoặc β > 0.15 hiệu năng suy giảm do phá vỡ cân bằng giữa hai phương thức (Sec. 6.3, p. 8; Sec. 9.2, pp. 17–18).
- Chỉ thực nghiệm trên 3 MLLM kiến trúc linear-projection (LLaVA-v1.5-7B/13B, Qwen-VL-7B), chưa kiểm chứng trên MLLM dùng Q-Former (InstructBLIP, MiniGPT-4) hay các bộ dữ liệu chuyên biệt y khoa/lập luận sâu (Sec. 6.1.2, p. 7).
- Trên NoCaps với LLaVA-v1.5-13B, điểm CIDEr của VAF (82.3) hơi thấp hơn Regular (82.6) dù vượt xa VCD (68.9) và ICD (60.3) (Table 4, p. 8).
- Can thiệp trực tiếp vào ma trận điểm attention Z_{l,h} trước softmax (Eq. 7–8, p. 5) đòi hỏi truy cập attention logits, có thể cản trở việc dùng trực tiếp FlashAttention tối ưu ở các tầng giữa.
- **Lý do chưa tối ưu:**
- Thiết kế cho ảnh tự nhiên và ảo giác đối tượng/thuộc tính thông dụng với ngưỡng α, β và dải tầng 8 < l < 15 tĩnh; chưa tự động thích ứng theo độ khó mẫu hay phát hiện xung đột giữa tri thức tham số y khoa và bằng chứng hình ảnh (knowledge conflict).
- Chưa xử lý đặc thù cho cơ chế visual token độ phân giải động (dynamic resolution / M-RoPE) của Qwen2.5-VL, bài toán định vị tổn thương mịn trên X-quang (VinDr-CXR), hay lập luận chẩn đoán đa bước chuyên sâu (MedXpertQA-MM).
- **Hội nghị kiểm duyệt:** CVPR 2025

## Bằng chứng trích dẫn nguyên văn
- (p. 1) Our saliency analysis of the model’s attention maps reveals that biases toward language in generated content do not arise from an overemphasis on language signals but rather from insufficient attention on visual information during modality fusion.
- (p. 4) Fig. 3 underscores the critical role of the visual-textual information flow within the model’s middle layers, specifically from the 8-th to the 15-th layer.
- (p. 5) In the middle layers, attention to visual features is markedly lower than that given to system prompts and user instructions.
- (p. 6) In each attention layer, we identify the attention heads whose visual attention allocation fall within the top 50% and designate them as visual perception heads, subsequently redistributing their attention.
- (p. 13-14) Furthermore, our method introduces no additional GPU memory requirements, in contrast to VCD, which incurs substantial GPU memory overhead.

## Thẻ cơ chế (`Ma trận cơ chế`)
- `adaptive_retrieval_boundary`: `False`
- `attention_head_intervention`: `True`
- `contrastive_decoding`: `False`
- `hallucination_detector_critic`: `False`
- `preference_dpo_rl`: `False`
- `structured_cot_vkr`: `False`
- `tests_knowledge_conflict`: `False`
- `uncertainty_entropy_gate`: `False`
- `visual_evidence_filter`: `False`

## Khả năng chuyển giao sang CKA-MedVQA
- **Khả năng triển khai trên Qwen2.5-VL-3B (Training-free)**: Kiến trúc decoder-only với linear/MLP projector của Qwen2.5-VL-3B tương đồng với nhóm Qwen-VL-7B/LLaVA-v1.5 được đánh giá trong bài, cho phép gắn VAF dưới dạng forward hook trên các tầng giữa của LLM decoder. Tuy nhiên cần: (1) xác định lại chỉ số tầng giữa tối ưu (thay vì 8 < l < 15 cố định của mô hình 32 tầng, cần đo lại S_vt và λ^l_vis trên 36 tầng của Qwen2.5-VL-3B); (2) tách chỉ số S, V, T theo định dạng token thị giác động `<|vision_start|>...<|vision_end|>`; và (3) tắt FlashAttention-2 (chuyển sang eager/SDPA) tại dải tầng giữa để chỉnh sửa trực tiếp ma trận attention score Z_{l,h} trước softmax (Eq. 7–8).
- **Áp dụng cho SLAKE / VinDr-CXR / MedXpertQA-MM**:
  - *SLAKE*: VAF giảm trực tiếp ảo giác do thiên lệch ngôn ngữ y khoa ở các câu hỏi tồn tại/đếm cơ quan hoặc bất thường (tương tự POPE/MME Existence) mà không tăng độ trễ suy luận.
  - *VinDr-CXR*: Tái phân bổ attention ở top 50% visual perception heads giúp hạn chế hiện tượng system prompt y khoa lấn át các token X-quang ngực; có thể kết hợp với visual evidence filter để tập trung hệ số α vào vùng phổi/tổn thương thay vì toàn bộ ảnh.
  - *MedXpertQA-MM*: Vì VAF bảo toàn độ mạch lạc và suy luận tốt hơn VCD/ICD (tương tự kết quả ScienceQA), có thể kết hợp với CoT hoặc kích hoạt VAF có điều kiện (qua uncertainty/entropy gate) với α ≤ 0.15, β ≤ 0.1 để tăng bám sát hình ảnh lâm sàng mà không làm nhiễu chuỗi lập luận đa bước.
