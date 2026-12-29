# [36] MMMC — Robust Multimodal Large Language Models Against Modality Conflict

- **Tác giả:** Zongmeng Zhang, Wengang Zhou, Jie Zhao, Houqiang Li
- **Hội nghị / Tạp chí:** ICML 2025 (2025)
- **DOI / URL:** 10.48550/arXiv.2507.07151 · https://arxiv.org/abs/2507.07151
- **Tầng:** Tier 2 · **Trạng thái đọc:** `full` · **Training-free:** `False`
- **Mã nguồn:** https://github.com/zmzhang2000/MMMC

## 16 trường chuẩn hóa (`Thesis-notes` Table 1)
- **Cách tiếp cận vấn đề:**
- Nghiên cứu ảo giác của MLLM dưới góc độ **xung đột phương thức (modality conflict)**: thông tin giữa ảnh đầu vào `V` và câu hỏi văn bản `T` mâu thuẫn nhau (`Info(V) != Info(T)`) ở 3 mức độ: xung đột đối tượng (Object), thuộc tính (Attribute) và quan hệ (Relationship) (Sec. 2.1, p. 2-3).
- Xây dựng bộ dữ liệu **MMMC** (20K bộ ba `<V, T, A>`) mô phỏng câu hỏi có tiền giả định sai lệch so với ảnh, yêu cầu MLLM nhận diện xung đột và từ chối/đính chính dạng tự do (free-form) thay vì trả lời hùa theo tiền giả định sai (Sec. 2.2, p. 3-4).
- Đề xuất và đối chiếu 3 phương pháp giảm ảo giác do xung đột phương thức (Sec. 3, p. 4-5):
  - **Prompt Engineering (PE)**: Chèn mẫu nhắc trước câu hỏi (*"Please check if the image contains mentioned information and answer the question: T"*) — không cần huấn luyện (p. 4, 15).
  - **Supervised Fine-Tuning (SFT)**: Tinh chỉnh LoRA với hàm mất mát ngôn ngữ `-\log \pi_\theta(A|V,T)` trên 10,000 mẫu MMMC trong 1 epoch (p. 4-5).
  - **Reinforcement Learning (RL)**: Mô hình hóa sinh câu trả lời như MDP và tối ưu bằng thuật toán **REINFORCE++** (OpenRLHF + LoRA) trên 1,000 mẫu MMMC (KL = `0.01`, max length = `128`), dùng `Llama-3.3-70B-Instruct` làm mô hình thưởng (reward model) chấm nhất quán ngữ nghĩa nhị phân (`+1` nếu khớp đáp án tham chiếu `A`, `-1` nếu không, `0` cho token trung gian) (Sec. 3.3 & 4.1, p. 5; Appendix B.2.2, p. 15).
- **Input:**
- Ảnh đầu vào `V` và câu hỏi văn bản `T` có chứa tiền giả định mâu thuẫn với nội dung ảnh `V` về đối tượng, thuộc tính hoặc quan hệ (Sec. 2.1, p. 2-3).
- Với phương pháp **PE**: câu hỏi được bọc thêm chỉ thị kiểm tra thông tin trong ảnh trước khi trả lời (Sec. 3.1, p. 4).
- Với **SFT** và **RL**: sử dụng cặp `<V, T>` (và đáp án chuẩn `A` trong MMMC để tính loss hoặc làm tham chiếu cho reward model khi huấn luyện) (Sec. 3.2–3.3, p. 4-5).
- **Output:**
- Câu trả lời văn bản tự do (free-form) bằng tiếng Anh: kỳ vọng mô hình nhận diện được sự mâu thuẫn giữa câu hỏi `T` và ảnh `V`, từ đó chỉ ra đối tượng/thuộc tính/quan hệ trong câu hỏi không tồn tại trong ảnh thay vì bịa câu trả lời (Fig. 1, p. 1; Sec. 2.2, p. 4; Appendix D, p. 19-21).
- **Mô hình được sử dụng:**
- 6 MLLM đánh giá trên MMMC: `GPT-4o`, `InstructBLIP-7B`, `LLaVA-v1.5-7B`, `LLaVA-NeXT-7B`, `Qwen2-VL-Instruct-2B`, `Qwen2-VL-Instruct-7B` (Sec. 4.1, p. 5; Table 2, p. 7).
- LLM tạo dữ liệu MMMC: `GPT-4o-mini` (footnote 1, p. 3).
- Reward model trong RL (REINFORCE++): `Llama-3.3-70B-Instruct` (Sec. 4.1, p. 5).
- LLM-as-a-Judge đánh giá `Hallu-Rate` và `LLM-Judge`: `GPT-4o` series và `Llama-3.3-70B` (Sec. 4.1, p. 6).
- **Kết quả đạt được:**
- **Mô hình gốc (Base) ảo giác nặng trước xung đột phương thức** (Table 2, p. 7): Tất cả mô hình đều có `Hallu-Rate` > 40% (p. 6); cụ thể `GPT-4o` Base đạt `59.40%` (Llama) / `57.00%` (GPT), `LLaVA-v1.5-7B` đạt `93.25%` / `83.60%`, `Qwen2-VL-Instruct-7B` đạt `52.35%` / `47.95%`.
- **RL (REINFORCE++) đạt hiệu quả giảm ảo giác tốt nhất trên các mô hình mạnh** (Table 2, p. 7):
  - `Qwen2-VL-Instruct-2B`: `Hallu-Rate` (Llama / GPT) giảm từ `46.55% / 40.55%` (Base) xuống `26.85% / 32.78%` (SFT) và `18.00% / 16.78%` (RL); `LLM-Judge` tăng từ `2.07 / 2.26` lên `2.73 / 2.97` (riêng PE tăng ảo giác lên `62.10% / 59.95%`).
  - `Qwen2-VL-Instruct-7B`: `Hallu-Rate` giảm từ `52.35% / 47.95%` (Base) xuống `40.10% / 37.35%` (PE), `28.58% / 32.02%` (SFT) và `23.52% / 20.45%` (RL); `LLM-Judge` tăng từ `2.25 / 2.47` lên `2.66 / 2.86`.
  - `LLaVA-v1.5-7B`: `Hallu-Rate` giảm từ `93.25% / 83.60%` (Base) xuống `59.37% / 52.28%` (SFT) và `33.87% / 29.78%` (RL); `LLM-Judge` tăng từ `1.73 / 1.81` lên `2.58 / 2.74`.
  - `LLaVA-NeXT-7B`: `Hallu-Rate` giảm từ `69.65% / 67.00%` (Base) xuống `50.50% / 50.00%` (PE), `45.93% / 42.83%` (SFT) và `33.83% / 31.27%` (RL); `LLM-Judge` tăng từ `1.92 / 2.24` lên `2.65 / 2.86`.
  - `InstructBLIP-7B`: SFT làm tăng ảo giác (`85.48%` Llama), còn RL sụp đổ độ ổn định khiến `LLM-Judge` tụt từ `1.81 / 1.85` xuống `1.01 / 1.48`.
- **Phân tách theo loại xung đột** (Tables 4–6, p. 17-18): Trên `Qwen2-VL-Instruct-7B` (RL, GPT judge), `Hallu-Rate` là `13.63%` (Object), `26.31%` (Attribute) và `39.53%` (Relationship).
- **Ablation số episode RL trên `LLaVA-NeXT-7B`** (Table 3, p. 9, GPT judge): `Hallu-Rate` giảm từ `63.90%` (2000 episodes) xuống `40.30%` (5000) và `28.50%` (10000, LLM-Judge `2.86`), rồi bão hòa ở `30.95%` (20000) và `25.55%` (100000, LLM-Judge `2.81`).
- **Alignment tax trên 9 benchmark** (Fig. 3, p. 7-8): `Qwen2-VL-Instruct-7B` bảo toàn tốt trên MMBench (`79.04` Base -> `79.55` SFT / `79.30` RL), MMMU (`0.51` -> `0.51` / `0.52`), AI2D (`0.80` -> `0.80` / `0.80`), chỉ giảm ở MMVet (`26.61` -> `22.48` / `15.60`); `LLaVA-NeXT-7B` thậm chí tăng trên HallusionBench (`22.80` -> `29.53` SFT / `31.03` RL); ngược lại `InstructBLIP-7B` mất ~50% điểm MMBench sau SFT (`15.98` -> `6.62`) và ~75% trên AI2D/MMVet sau RL (`0.34` -> `0.08`, `23.58` -> `8.94`).
- **Insights:**
- **MLLM hiện đại dễ bị dẫn dắt bởi tiền giả định sai trong prompt**: Ngay cả GPT-4o và Qwen2-VL-7B đều có tỷ lệ ảo giác > 40% khi câu hỏi chứa xung đột phương thức (Sec. 4.2, p. 6; Table 2, p. 7).
- **RL (REINFORCE++) vượt trội SFT nhờ tự lấy mẫu (on-policy exploration)**: Chỉ cần 1,000 mẫu huấn luyện, RL giúp giảm `Hallu-Rate` sâu hơn hẳn SFT (vốn cần 10,000 mẫu) và cho phản hồi đa dạng hơn thay vì học vẹt phong cách đáp án trong tập train (Sec. 4.1 & 4.3, p. 5-7).
- **Thứ bậc độ khó xung đột**: Object conflict dễ nhận diện nhất, Attribute conflict khó vừa, còn **Relationship conflict** khó nhất do đòi hỏi suy luận tương tác không gian/ngữ nghĩa giữa nhiều đối tượng (Sec. 4.3, p. 7; Tables 4–6, p. 17-18).
- **Hiệu quả của PE và alignment tax phụ thuộc mạnh vào mô hình nền**: PE thậm chí làm tăng ảo giác trên mô hình nhỏ (`Qwen2-VL-2B`), trong khi SFT/RL làm sụp đổ nặng `InstructBLIP-7B` (kiến trúc Q-Former nén 32 token) cả về MMMC lẫn 9 benchmark tổng quát, còn dòng `Qwen2-VL-Instruct` giữ năng lực tổng quát rất ổn định (Sec. 4.3 & Fig. 3, p. 6-8).
- **Scope của bài toán:**
- Bài toán Visual Question Answering (VQA) tự do (open-ended/free-form) trên ảnh tự nhiên (Visual Genome) khi tiền giả định trong câu hỏi mâu thuẫn với nội dung ảnh (xung đột đối tượng, thuộc tính, quan hệ); kèm kiểm tra lan tỏa/alignment tax trên 9 benchmark đa năng (gồm VQA, OCR, toán trực quan, ảo giác) (Sec. 2 & 4, p. 2-8). Chưa kiểm nghiệm trên dữ liệu y tế hoặc bài toán đa lựa chọn (MCQ) y khoa.
- **Data source:**
- Bộ dữ liệu **MMMC** (Multimodal Modality Conflict) do nhóm tác giả tự xây dựng từ ảnh và chú thích/câu hỏi của **Visual Genome** (Krishna et al., 2017): tổng cộng **20K** bộ ba `<image, question, answer>`, chia thành **18K** mẫu huấn luyện và **2K** mẫu kiểm thử (Sec. 2.2, p. 3-4).
- Đánh giá **alignment tax** trên **9 benchmark** vision-language chuẩn: HallusionBench, MMBench, MMStar, MMMU, MathVista, OCRBench, AI2D, MMVet, MME (Sec. 4.3 & Fig. 3, p. 7-8).
- **Dữ liệu được xử lý ra sao:**
- Pipeline 4 bước bán tự động trên Visual Genome (Sec. 2.2, p. 3-4; Appendix B.1, p. 14):
  1. **Base Question Sampling**: Lấy mẫu ngẫu nhiên câu hỏi gốc `T` gắn với ảnh `V`.
  2. **Key Components Detection**: Dùng `GPT-4o-mini` trích xuất thực thể, thuộc tính và quan hệ từ câu hỏi gốc và đối chiếu với danh sách từ ứng viên (p. 3-4, 14).
  3. **Components Substitution**: Nhắc `GPT-4o-mini` tạo câu hỏi đối nghịch `T'` bằng cách thay thế 1 thành phần (object/attribute/relationship) bằng yếu tố xung đột, đồng thời truyền toàn bộ chú thích (objects, attributes, relationships) của ảnh gốc để đảm bảo yếu tố mới không tồn tại trong ảnh (p. 4, 14).
  4. **Answer Generation & Postprocessing**: Sinh đáp án tham chiếu `A'` chỉ dựa trên thông tin văn bản xung đột (không đưa ảnh `V` vào LVLM để tránh nhiễm ảo giác), nêu rõ thành phần không có trong ảnh; sau đó người gán nhãn kiểm định lại độ trôi chảy, tính xung đột và độ chính xác của `A'` (p. 4). Chia ngẫu nhiên 18K train / 2K test (p. 4).
- **Đóng góp thực tế:**
- Định nghĩa hình thức bài toán **modality conflict** (`Info(V) != Info(T)`) trong tác vụ vision-language qua 3 loại xung đột: Object, Attribute và Relationship (Sec. 2.1, p. 2-3).
- Xây dựng và công bố bộ dữ liệu **MMMC** gồm 20K mẫu câu hỏi đối nghịch free-form từ Visual Genome (18K train / 2K test) cùng quy trình phát hiện thành phần - thay thế đối nghịch - sinh đáp án không cần nhìn ảnh (tránh ảo giác từ LVLM) và hậu kiểm bởi con người (Sec. 2.2, p. 3-4).
- Đề xuất và phân tích sâu ưu/nhược điểm của 3 hướng khắc phục (**PE**, **SFT**, **RL/REINFORCE++**) trên 6 MLLM, bao gồm đánh giá chi tiết theo từng loại xung đột, **alignment tax** trên 9 benchmark chuẩn và độ ổn định khi huấn luyện RL (Sec. 4, p. 5-9; Appendix C, p. 17-18).
- **Chi phí thực hiện (Inferred):**
- **Không công bố trong bài**: Bài báo chỉ ghi nhận sử dụng cụm GPU của MCC Lab (USTC) ở phần Acknowledgements (p. 9), không nêu rõ loại GPU, số lượng GPU, dung lượng VRAM hay thời gian chạy/suy luận.
- **(Inferred)** Chi phí thực tế đáng chú ý nằm ở: (1) SFT/RL cần tinh chỉnh LoRA cho MLLM 2B–7B (batch size 8, max length 128; riêng RL chạy REINFORCE++ trên 1,000 mẫu đồng thời phải phục vụ `Llama-3.3-70B-Instruct` làm reward judge, thường cần 1–4 GPU 40–80GB VRAM như A100/H100); (2) Chi phí API gọi `GPT-4o-mini` để tạo 20K mẫu MMMC và gọi `GPT-4o` + `Llama-3.3-70B` để đánh giá `Hallu-Rate` và `LLM-Judge` trên 2K mẫu test. PE gần như 0 chi phí huấn luyện, suy luận chỉ tốn thêm ~13 token prompt.
- **Hạn chế của paper:**
- **RL kém ổn định và dễ sụp đổ (model collapse)**: Dao động reward/độ dài câu trả lời lớn hơn SFT; `InstructBLIP-7B` sụp đổ hoàn toàn quanh ~300 episodes (lặp chữ vô nghĩa, LLM-Judge tụt xuống `1.01`) (Sec. 4.3 & Fig. 4, p. 8; Appendix D, p. 19-21). Nhóm tác giả phải giới hạn RL chỉ 1,000 mẫu, và khi tăng số episodes trên `LLaVA-NeXT-7B` vượt quá 10,000 thì hiệu năng bão hòa/rơi vào cực trị địa phương (Table 3, p. 9).
- **Xung đột quan hệ (Relationship Conflict) vẫn rất cao**: Kể cả sau RL, `Hallu-Rate` trên tập Relationship vẫn ở mức `33.51%–69.00%` (GPT judge) (Table 6, p. 18).
- **Độ tin cậy của LLM-as-a-Judge & reward model**: Quá trình huấn luyện RL phụ thuộc `Llama-3.3-70B-Instruct` chấm thưởng đối chiếu với câu mẫu `A`, và đánh giá chính dựa vào `GPT-4o`/`Llama-3.3-70B` (nhiều mẫu SFT trả lời ngắn như `"Buildings."` hay `"Weeds."` khiến ROUGE-L tụt mạnh dù ý đúng hoặc ngược lại) (Sec. 4.1, p. 5-6; Table 2, p. 7; Appendix D, p. 19-21).
- **Phạm vi dữ liệu tổng hợp**: Toàn bộ MMMC xây dựng từ ảnh tự nhiên Visual Genome qua thay thế câu hỏi bằng `GPT-4o-mini`, chưa đánh giá trên kịch bản thực tế hỗn hợp (câu hỏi bình thường không xung đột trộn lẫn câu hỏi xung đột) để đo tỷ lệ từ chối nhầm (false refusal).
- **Lý do chưa tối ưu:**
- Cần **huấn luyện lại tham số (LoRA SFT trên 10K mẫu hoặc REINFORCE++ với reward model 70B trên 1K mẫu)** — không phải phương pháp plug-and-play training-free hoàn toàn (nhánh PE training-free lại không ổn định và làm hại mô hình nhỏ 2B, Table 2, p. 7).
- **Độ ổn định RL và bài toán không cân đối dữ liệu thực tế**: RL dễ sụp đổ nếu train dài hoặc gặp kiến trúc yếu, đồng thời MMMC chỉ huấn luyện/kiểm thử trên 100% mẫu có xung đột mà **không có cơ chế cổng bất định/kiểm chứng nội tại** để cân bằng giữa câu hỏi hợp lệ (SLAKE/MedXpertQA-MM) và câu hỏi có tiền giả định sai (nguy cơ từ chối nhầm khi đưa vào pipeline VQA y khoa chuẩn).
- **Chưa giải quyết tốt xung đột quan hệ (Relationship Conflict)** (vẫn còn `39.53%` Hallu-Rate trên `Qwen2-VL-7B` RL, Table 6, p. 18), vốn rất quan trọng trong y khoa (tương quan giải phẫu trái/phải, vùng phổi trên/dưới, liên hệ giữa các tổn thương).
- **Hội nghị kiểm duyệt:** ICML 2025

## Bằng chứng trích dẫn nguyên văn
- (p. 2) Unlike existing works focusing on the conflicts between the model responses and inputs, we study the inherent conflicts in inputs from different modalities that place MLLMs in a dilemma and directly lead to hallucinations.
- (p. 4) Finally, we obtain 20K image-question-answer triples in the MMMC dataset and randomly split them into 18K training samples and 2K testing samples.
- (p. 5) We adopt an optimized version of REINFORCE algorithm, REINFORCE++ (Hu, 2025), for light computation and good performance.
- (p. 5) We train the model on the MMMC dataset with only 1000 training samples since longer reinforcement learning will cause the model collapse.
- (p. 7) Particularly noteworthy is the finding that MLLMs exhibit superior performance on object-conflict types. On the other hand, attribute-conflict scenarios present a moderate level of difficulty, and relationship-conflict types pose a significant challenge for MLLMs.

## Thẻ cơ chế (`Ma trận cơ chế`)
- `adaptive_retrieval_boundary`: `False`
- `attention_head_intervention`: `False`
- `contrastive_decoding`: `False`
- `hallucination_detector_critic`: `False`
- `preference_dpo_rl`: `True`
- `structured_cot_vkr`: `False`
- `tests_knowledge_conflict`: `True`
- `uncertainty_entropy_gate`: `False`
- `visual_evidence_filter`: `False`

## Khả năng chuyển giao sang CKA-MedVQA
- **Tính tương thích trực tiếp với `Qwen2.5-VL-3B`**: Bài báo chứng minh dòng `Qwen2-VL-Instruct` (2B và 7B) chịu **alignment tax** rất thấp khi dùng LoRA SFT/RL (thậm chí cải thiện hoặc giữ nguyên điểm trên MMBench/MMMU/AI2D), nên `Qwen2.5-VL-3B` là nền tảng rất phù hợp để áp dụng cơ chế chống xung đột phương thức của MMMC mà ít làm hỏng năng lực y khoa tổng quát.
- **Tạo dữ liệu xung đột y khoa cho SLAKE & VinDr-CXR**: Có thể tái sử dụng đúng 3 định nghĩa xung đột (Object, Attribute, Relationship) từ annotation có sẵn của **SLAKE** (mask/tên cơ quan, vị trí/bên trái-phải, bệnh lý) và **VinDr-CXR** (14+ nhãn tổn thương và bounding box) để tạo các câu hỏi đối nghịch lâm sàng (ví dụ: hỏi đặc điểm/mức độ của tổn thương *không có* trên phim X-quang hoặc sai vị trí giải phẫu trái/phải), huấn luyện hoặc đánh giá khả năng từ chối/đính chính có căn cứ thay vì đoán mò.
- **Cảnh báo về Prompt Engineering (PE) trên mô hình 3B**: Trong MMMC, PE làm **tăng** ảo giác trên `Qwen2-VL-2B` (`46.55%` -> `62.10%`) vì mô hình nhỏ dễ bị ép suy diễn khi bị nhắc kiểm tra mà không có huấn luyện hiệu chỉnh. Do đó, với `Qwen2.5-VL-3B` trong CKA-MedVQA, không nên chỉ dựa vào một prompt chung kiểu PE; cần kết hợp **cơ chế kiểm chứng chứng cứ thị giác (visual grounding/abstention)** hoặc tinh chỉnh nhẹ (LoRA SFT/RL).
- **Áp dụng cho MedXpertQA-MM & kết hợp vào CKA-Med**: Các câu hỏi đa lựa chọn khó của **MedXpertQA-MM** thường chứa nhiễu hoặc giả định bệnh lý phức tạp (gần với **Relationship/Attribute conflict** — nhóm khó nhất trong MMMC). Có thể dùng tư duy phần thưởng nhị phân/lệch chuẩn của **REINFORCE++** (hoặc SFT trộn dữ liệu đối nghịch y khoa + dữ liệu thật để tránh *false refusal*) kết hợp với các bộ lọc chứng cứ thị giác/phản biện nội tại của CKA-Med (vì MMMC dùng bộ chấm thưởng `Llama-3.3-70B` phụ thuộc đáp án mẫu khi train, nên trong CKA-MedVQA hoàn toàn có thể thay bằng rule-based/clinical-rubric verifier trên đáp án chuẩn của SLAKE/VinDr-CXR/MedXpertQA-MM để giữ chi phí RL thấp hơn).
