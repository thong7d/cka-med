# [39] ActLCD — Active Layer-Contrastive Decoding Reduces Hallucination in Large Language Model Generation

- **Tác giả:** Hongxiang Zhang, Hao Chen, Muhao Chen, Tianyi Zhang
- **Hội nghị / Tạp chí:** EMNLP 2025 (2025)
- **DOI / URL:** 10.48550/arXiv.2505.23657 · https://aclanthology.org/2025.emnlp-main.150/
- **Tầng:** Tier 2 · **Trạng thái đọc:** `full` · **Training-free:** `False`
- **Mã nguồn:** Không công bố / không thấy trong bản đã đọc

## 16 trường chuẩn hóa (`Thesis-notes` Table 1)
- **Cách tiếp cận vấn đề:**
- Đề xuất Active Layer-Contrastive Decoding (ActLCD), chiến lược giải mã chủ động quyết định tại từng bước token xem có kích hoạt tương phản tầng (layer contrasting như DoLa) hay sử dụng greedy decoding thuần túy (Sec. 2.2, p. 3).
- Mô hình hóa quá trình giải mã thành Markov Decision Process (MDP) $M = (S, A, P_a, R)$ với trạng thái $s_t$ chứa embeddings và logits ở các tầng trung gian từ ngữ cảnh $x_{<t}$, không gian hành động nhị phân $a_t \in \{0, 1\}$ (Eq. 4, Sec. 2.3, p. 3).
- Huấn luyện chính sách theo học tăng cường ngoại tuyến (offline RL) bằng Batch-Constrained deep Q-learning (BCQ) gồm 2 giai đoạn: (1) Behavior Cloning ($\pi_\phi$) tối thiểu hóa cross-entropy trên nhãn kích hoạt cấp token; (2) Q-learning ($Q_\theta$) giới hạn trong tập hành động hợp lệ $\mathcal{A}_\phi(s_{t+1}) = \{a \mid \pi_\phi(a \mid s_{t+1}) > \tau\}$ với hàm thưởng cấp chuỗi ($r_{tp}=1.0, r_{tn}=2.0, r_{fp}=-1.0, r_{fn}=-5.0$) để tránh sai số ngoại suy và ngăn hiệu ứng "hallucination snowballing" (Sec. 2.3-2.4, p. 3-4; App. F, p. 14).
- Phân chia các tầng Transformer thành 2 nhóm `{low, high}` để chọn tầng nông ứng viên (Sec. 3.3, p. 5; App. B, p. 12-13) và suy luận trong một lượt duy nhất (single pass) chỉ dùng tín hiệu nội tại mô hình (p. 2).
- **Input:**
- Prompt đầu vào $p$ và chuỗi token đã sinh $x_{<t}$ tại bước $t$, cùng embeddings và logits từ các tầng trung gian (tầng nông và tầng sâu) biểu diễn thành trạng thái $s_t$ (Sec. 2.2-2.3, p. 3).
- Trong giai đoạn huấn luyện offline RL: nhật ký top-5 token ứng viên kèm logits/embeddings theo tầng và nhãn nhị phân cấp token về ảo giác được căn chỉnh từ span ảo giác (App. A, p. 12; Alg. 1, p. 16).
- **Output:**
- Hành động kích hoạt nhị phân $a_t = \arg\max_{a \in \mathcal{A}_\phi(s_t)} Q_\theta(s_t, a) \in \{0, 1\}$ tại mỗi bước (Eq. 8, p. 4) và phân phối xác suất token kế tiếp $\hat{p}(x_t \mid x_{<t}) = \text{softmax}(a_t \cdot F(q_N, q_M) + (1 - a_t) \cdot q_M)$ (Eq. 4, p. 3), tạo ra chuỗi câu trả lời hoặc lập luận có độ chân thực cao hơn.
- **Mô hình được sử dụng:**
- 5 LLM đa dụng: Llama-3.1-8B, glm-4-9b-chat-hf, gemma-2-9b-it, Mistral-7B-Instruct-v0.3, DeepSeek-V2-Lite-Chat (Sec. 3.2, p. 5).
- 4 LLM lập trình (trong Package Hallucination): codegemma-7b-it, DeepSeek-Coder-V2-Lite-Instruct, Qwen2.5-Coder-7B-Instruct (Sec. 3.2, p. 5) và Codestral-22B-v0.1 (Fig. 2, p. 7; Table 11, p. 15).
- Baselines: Greedy decoding, DoLa, SLED (và tái lập SLED trên LLaMA-2-7B/13B Base & Chat ở App. C, Table 7, p. 13).
- Mô hình phụ trợ gán nhãn & chấm điểm: GPT-4o (và đối chứng Llama-3-70B ở App. A.1, Table 6, p. 12-13) để gán nhãn span ảo giác; GPT-4o-mini để đánh giá TruthfulQA và tách/kiểm chứng atomic facts trên LongFact (Sec. 3.1, p. 4).
- **Kết quả đạt được:**
- TruthfulQA (%T*I, Table 1, p. 6): vượt Greedy trên cả 5 LLM, tăng mạnh nhất +19.81% ở Mistral3 (37.87 -> 57.68), +16.75% ở LLaMA3.1 (27.95 -> 44.70), +15.34% ở Gemma2 (28.08 -> 43.42), +8.12% ở DeepSeek2 (42.35 -> 50.47), +1.27% ở GLM4 (56.08 -> 57.35).
- LongFact (F1@128, Table 1, p. 6): vượt Greedy trên 4/5 LLM (LLaMA3.1: 88.39 -> 91.69, +3.30%; DeepSeek2: 81.30 -> 83.00, +1.70%; Gemma2: 91.46 -> 93.14, +1.68%; Mistral3: 81.33 -> 81.50, +0.17%), riêng GLM4 giảm F1@128 (89.60 -> 88.15, -1.45%) dù Precision tăng (84.17 -> 86.37, +2.20%).
- Chain-of-Thought (Table 1, p. 6): StrategyQA tăng đồng loạt trên cả 5 LLM từ +0.35% (Mistral3: 73.49 -> 73.84) đến +7.51% (LLaMA3.1: 67.82 -> 75.33) và +6.86% (DeepSeek2: 69.65 -> 76.51); GSM8K tăng tới +7.21% (LLaMA3.1: 56.02 -> 63.23) và +5.83% (Mistral3: 53.15 -> 58.98).
- Package hallucination (%Hallu ↓, Table 11, p. 15; p. 2): giảm tỷ lệ ảo giác tới 9.23% (DeepSeek2 JS: 17.42 -> 8.19; Gemma2 JS: 14.40 -> 4.71; LLaMA3.1 Python: 22.96 -> 16.22), ngoại trừ GLM4 trên JS tăng từ 9.56 lên 13.08.
- Độ trễ giải mã (Table 5, p. 8): chỉ tăng 3%-5% so với DoLa (LLaMA3.1: 85.02 vs 82.14 ms/token; DeepSeek2: 68.64 vs 65.79 ms/token).
- Phân tích thành phần: BC+RL vượt BC-only trên StrQA và GSM8K (Table 10, p. 14); vượt cơ chế ngưỡng tự tin tĩnh (Table 4, p. 7); gán nhãn GPT-4o nhỉnh hơn Llama-3-70B (Table 6, p. 13).
- **Insights:**
- Áp dụng layer contrasting liên tục cho mọi token (như DoLa) khiến mô hình "overthink" ở các token đơn giản hoặc đoạn lặp lại dữ kiện đề bài, dễ dẫn đến hiểu sai tiền đề ban đầu và gây "hallucination snowballing" trong sinh chuỗi dài (Sec. 1, p. 1; Sec. 3.4, p. 6; Table 2, p. 7).
- Dùng ngưỡng tự tin/bất định nội tại tĩnh (T=0.6, 0.7, 0.85) để bật tương phản tầng không cải thiện mà còn giảm điểm so với Greedy trên nhiều mô hình (Table 4, p. 7), chứng tỏ độ tự tin đơn lẻ không phản ánh đầy đủ bối cảnh gây ảo giác (Sec. 4.1, p. 7).
- Tối ưu tuần tự bằng offline RL (BC + BCQ) với phần thưởng bất đối xứng (phạt nặng $r_{fn}=-5.0$, thưởng $r_{tn}=2.0$) đạt Precision 71.44 và Recall 90.57, giúp bật tương phản đúng lúc cần tri thức tầng sâu mà không làm nhiễu các token đã chính xác (Sec. 2.3, p. 3; App. F, p. 14).
- **Scope của bài toán:**
- Giải mã giảm ảo giác ở thời điểm suy luận (inference-time decoding) cho LLM thuần văn bản trong một lượt (single-pass), không sử dụng RAG ngoài, đa mẫu hay cập nhật trọng số mô hình gốc (Sec. 1, p. 1-2; Sec. 6, p. 8).
- Bao phủ cả tác vụ trả lời ngắn (TruthfulQA), sinh văn bản dài (LongFact), suy luận đa bước CoT & toán học (StrategyQA, GSM8K) và gợi ý tên gói phần mềm trong lập trình Python/JavaScript (Sec. 3.1, p. 4-5).
- **Data source:**
- 5 bộ benchmark đánh giá: TruthfulQA (817 câu hỏi), LongFact (2,280 prompt, đánh giá 120 mẫu để cân bằng chi phí), StrategyQA, GSM8K, và Software Package Hallucination (5,000 tác vụ Python & JavaScript) (Sec. 3.1, p. 4-5).
- Tập dữ liệu huấn luyện offline RL được xây dựng từ nhật ký sinh văn bản của chính mô hình nền kèm nhãn span ảo giác do GPT-4o (hoặc Llama-3-70B trong kiểm tra độ nhạy) gán đối chiếu với nguồn tham chiếu (Sec. 2.3, p. 3; App. A, p. 12).
- **Dữ liệu được xử lý ra sao:**
- Quy trình gán nhãn 3 bước (App. A, p. 12; Alg. 1, p. 16): (1) Runtime logging ghi lại top-5 token ứng viên cùng logits và embeddings ở các tầng Transformer được chọn; (2) Span-level annotation dùng GPT-4o (prompt tại Table 12-14, p. 17-19) đối chiếu câu trả lời với nguồn tài liệu và đáp án chuẩn để đánh dấu chuỗi con ảo giác; (3) Token-level labeling dùng thuật toán khớp xác định xử lý tách sub-token (token-pair encoding) để gán nhãn 1 cho span ảo giác khớp hoàn toàn và 0 cho phần còn lại, bỏ qua span không khớp để tránh dương tính giả.
- Trên LongFact, dùng GPT-4o-mini tách câu thành các atomic facts và kiểm chứng từng fact để tính Precision, Recall@128, F1@128; trên Package hallucination, kiểm tra sự tồn tại của gói bằng `pip-search` và `npm-search` (Sec. 3.1, p. 4-5).
- **Đóng góp thực tế:**
- Đề xuất ActLCD, phương pháp giải mã tương phản tầng thích ứng mô hình hóa việc bật/tắt layer contrasting như bài toán ra quyết định tuần tự (MDP) (Sec. 1, p. 1; Sec. 2.2-2.3, p. 3).
- Thiết kế khung huấn luyện offline RL hai giai đoạn (Behavior Cloning + BCQ Q-learning) kèm hàm thưởng cấp chuỗi bất đối xứng trên bộ dữ liệu gán nhãn ảo giác cấp token tự động (Sec. 2.3-2.4, p. 3-4; App. A, p. 12).
- Chứng minh thực nghiệm trên 5 LLM đa dụng và 4 code LLM qua 5 benchmark (tăng tối đa +19.81% trên TruthfulQA, +7.51% StrategyQA, +7.21% GSM8K, giảm ảo giác gói tới 9.23%) trong khi độ trễ chỉ tăng 3%-5% so với DoLa (Sec. 3.4, p. 5-7; Table 1, p. 6; Table 5, p. 8).
- **Chi phí thực hiện (Inferred):**
- Không công bố trong bài về cấu hình phần cứng GPU, thời gian/chi phí huấn luyện policy BCQ hay chi phí gọi API GPT-4o/GPT-4o-mini (chỉ nêu đánh giá 120/2,280 mẫu trên LongFact để cân bằng chi phí, Sec. 3.1, p. 4).
- Đã công bố độ trễ suy luận thực tế (Table 5, p. 8): trên 5 LLM, ActLCD đạt 68.64-131.47 ms/token, chỉ tăng 3%-5% (khoảng 2.8-4.2 ms/token) so với DoLa.
- (Inferred) Chi phí suy luận thực tế thấp do chỉ chạy single-pass cộng thêm một mạng policy/Q-network nhỏ trên GPU tiêu chuẩn (~16-24 GB VRAM cho các mô hình 7B-9B ở fp16/bf16); tuy nhiên bước chuẩn bị dữ liệu huấn luyện offline phát sinh chi phí gọi GPT-4o (hoặc suy luận Llama-3-70B) để gán nhãn span ảo giác và lưu log top-5 embeddings/logits theo tầng.
- **Hạn chế của paper:**
- Do tác giả nêu (Sec. 7, p. 9): (1) Tuy chi phí tính toán tăng rất ít (3%-5% so với DoLa), vẫn có thể đáng kể trong hệ thống yêu cầu độ trễ cực thấp hoặc tài nguyên cực hạn chế; (2) ActLCD chỉ giảm chứ không loại bỏ hoàn toàn ảo giác, đặc biệt khi mô hình nền thiếu tri thức chuyên ngành cần thiết.
- Hạn chế kỹ thuật bổ sung từ thiết kế phương pháp: không còn hoàn toàn training-free vì đòi hỏi bước gán nhãn dữ liệu bằng LLM mạnh (GPT-4o/Llama-3-70B) và huấn luyện policy BC+BCQ theo từng mô hình (App. A, p. 12); hiệu năng vẫn chịu ảnh hưởng khi chọn nhóm tầng nông `{low, high}` (App. B, Fig. 3, p. 12) và vẫn có trường hợp giảm điểm cục bộ (như GLM4 trên LongFact R@128 giảm 5.76% hay JS package hallucination tăng từ 9.56% lên 13.08%, Table 1, p. 6; Table 11, p. 15).
- **Lý do chưa tối ưu:**
- ActLCD chỉ giải quyết ảo giác ngữ nghĩa thuần văn bản dựa trên tri thức tham số nội tại của LLM; không có cơ chế lọc bằng chứng thị giác hay xử lý xung đột giữa ảnh y khoa (X-quang/CT) và tiền đề ngôn ngữ.
- Không hoàn toàn training-free vì vẫn đòi hỏi tập dữ liệu đối chứng có đáp án/ngữ liệu chuẩn và LLM mạnh (GPT-4o/Llama-3-70B) để gán nhãn token-level hallucination cho từng mô hình nền, đồng thời không khắc phục được trường hợp mô hình nhỏ thiếu tri thức y khoa cốt lõi (Sec. 7, p. 9).
- **Hội nghị kiểm duyệt:** EMNLP 2025

## Bằng chứng trích dẫn nguyên văn
- (p. 1) By casting decoding as a sequential decision-making problem, ActLCD employs a reinforcement learning policy guided by a reward-aware classifier to optimize factuality beyond the token level.
- (p. 1) While layer contrasting can improve factuality by exerting latent knowledge in deep layers, applying it persistently for every single token in the output sequence may cause the model to “overthink” for simple token predictions, especially in longer generations.
- (p. 3) Specifically, we assign rewards based on token-level ground truth labels: true positives (correct layer contrasting activation) receive a reward rtp = 1.0, true negatives (correct non-activation) rtn = 2.0, false positives (unnecessary layer contrasting activation) rfp = −1.0, and false negatives (missed necessary activations) rfn = −5.0.
- (p. 8) As illustrated in Table 5, ActLCD introduces minimal latency overhead, increasing decoding time over DoLa by only 3% to 5%.
- (p. 9) Finally, ActLCD reduces but does not eliminate hallucinations, particularly when the base model lacks the necessary domain knowledge to answer a query correctly, regardless of the decoding strategy.

## Thẻ cơ chế (`Ma trận cơ chế`)
- `adaptive_retrieval_boundary`: `False`
- `attention_head_intervention`: `False`
- `contrastive_decoding`: `True`
- `hallucination_detector_critic`: `True`
- `preference_dpo_rl`: `True`
- `structured_cot_vkr`: `False`
- `tests_knowledge_conflict`: `False`
- `uncertainty_entropy_gate`: `False`
- `visual_evidence_filter`: `False`

## Khả năng chuyển giao sang CKA-MedVQA
- Tương thích kiến trúc với nhánh giải mã ngôn ngữ của Qwen2.5-VL-3B: ActLCD hoạt động trực tiếp trên các tầng Transformer decoder và chạy single-pass với độ trễ tăng rất thấp (~3%-5% so với DoLa, Table 5, p. 8), dễ tích hợp vào pipeline suy luận CKA-MedVQA mà không cần sửa trọng số Qwen2.5-VL-3B.
- Kết hợp trên MedXpertQA-MM và câu hỏi mở của SLAKE: cơ chế quyết định động $a_t \in \{0, 1\}$ giúp tránh hiệu ứng "overthink" và "hallucination snowballing" trong chuỗi lập luận lâm sàng đa bước (CoT), chỉ bật tương phản tầng tại các token chốt về thực thể giải phẫu, dấu hiệu bệnh lý hoặc chẩn đoán thay vì áp đặt lên mọi token ngữ pháp.
- Mở rộng cho VinDr-CXR và tri thức thị giác (SLAKE): có thể thay thế hoặc kết hợp toán tử tương phản tầng thuần văn bản $F(q_N, q_M)$ bằng tương phản đa phương thức (ví dụ tương phản giữa logits khi có ảnh gốc và ảnh bị nhiễu/che vùng nghi ngờ tổn thương) dưới sự điều phối của policy BCQ nhằm chỉ khuếch đại tín hiệu thị giác tại các bước sinh phát hiện X-quang.
- Điều kiện triển khai và giới hạn cần lưu ý: đòi hỏi bước tiền huấn luyện mạng policy/Q-network nhỏ trên tập con SLAKE/VinDr-CXR/MedXpertQA-MM được gán nhãn ảo giác cấp token (theo Alg. 1, p. 16); đồng thời vì ActLCD không bù đắp được việc thiếu tri thức chuyên ngành của mô hình nền (Sec. 7, p. 9), trên mô hình nhỏ 3B cần kết hợp cùng truy xuất/tri thức lâm sàng từ CKA-MedVQA.
