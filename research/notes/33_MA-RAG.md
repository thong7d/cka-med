# [33] MA-RAG — From Conflict to Consensus: Boosting Medical Reasoning via Multi-Round Agentic RAG

- **Tác giả:** Wenhao Wu, Zhentao Tang, Yafu Li, Shixiong Kai, Mingxuan Yuan, Zhenhong Sun, Chunlin Chen, Zhi Wang
- **Hội nghị / Tạp chí:** ICML 2026 (2026)
- **DOI / URL:** 10.48550/arXiv.2603.03292 · https://icml.cc/virtual/2026/poster/63972
- **Tầng:** Tier 1 · **Trạng thái đọc:** `full` · **Training-free:** `False`
- **Mã nguồn:** https://github.com/NJU-RL/MA-RAG

## 16 trường chuẩn hóa (`Thesis-notes` Table 1)
- **Cách tiếp cận vấn đề:**
- Đề xuất **MA-RAG** (Multi-Round Agentic RAG), khung suy luận test-time scaling lặp đa vòng cho hỏi đáp y khoa phức tạp, mô hình hóa trạng thái đầu vào ở vòng $t$ là $S_t = \{I, q, D_t, H_t\}$ và đối chiếu với cơ chế boosting để giảm dần "sai số dư" (xung đột ngữ nghĩa) qua các vòng (Sec. 3.1, 3.5, p. 3, 5).
- **Solver Agent**: Lấy mẫu ngẫu nhiên có kiểm soát nhiệt độ $N$ câu trả lời ứng viên $A_t = \{a_t^1, \dots, a_t^N\}$ từ $S_t$; dừng sớm và bỏ phiếu đa số (MajorityVote) khi đạt đồng thuận vượt ngưỡng $\epsilon$ hoặc toàn bộ ứng viên cùng kết luận (Sec. 3.2, p. 3; Sec. 3.5, p. 5; Algorithm 1, p. 14).
- **Retrieval Agent**: Trích xuất bất đồng ngữ nghĩa trong $A_t$ (chẩn đoán/diễn giải triệu chứng mâu thuẫn) để sinh $K=4$ truy vấn tìm kiếm $R_t$, truy xuất BM25 (Pyserini, top-32 mỗi tiểu kho trong 4 tiểu kho của MedCorp = 128 ứng viên/truy vấn) rồi tái xếp hạng bằng MedCPT-Cross-Encoder giữ top-2 tài liệu/truy vấn ($|D|=8$ tài liệu/vòng) (Sec. 3.3, p. 3-4; Appendix D.2, p. 17).
- **Ranking Agent**: Sắp xếp các chuỗi suy luận vòng trước $A_{t-1}$ theo điểm giảm dần để tạo lịch sử ngữ cảnh $H_t$ nhằm giảm suy giảm ngữ cảnh dài ("lost-in-the-middle"), với 2 hàm điểm: (1) `MA-RAG-int` dùng entropy chuỗi nội tại $Q_{\text{int}}$ (Eq. 5, p. 4) và (2) `MA-RAG-ext` dùng bộ đánh giá ngoài ModernBERT-base (149M tham số) tinh chỉnh phân loại nhị phân, chuẩn hóa điểm về $[0, 10]$ (Sec. 3.4, p. 4-5; Appendix E.2, p. 18).
- **Input:**
- Câu hỏi trắc nghiệm y khoa dạng văn bản $q$ kèm các phương án lựa chọn và chỉ dẫn tác vụ cố định $I$ (Sec. 3.1, p. 3; Appendix D.1, p. 16).
- Ở mỗi vòng lặp $t$, nhận ngữ cảnh tài liệu truy xuất động $D_t$ (từ vòng $t=1$ rỗng hoặc kết hợp SR-RAG warm-start) và lịch sử vết suy luận đã xếp hạng $H_t$ từ vòng trước (Sec. 3.1, p. 3; Algorithm 1, p. 14; Appendix F.6, p. 22).
- **Output:**
- Tập $N$ câu trả lời kèm chuỗi suy luận từng bước tại mỗi vòng $t$, bộ $K$ truy vấn giải quyết xung đột, và câu trả lời cuối cùng được tổng hợp bằng bỏ phiếu đa số (MajorityVote) sau khi hội tụ hoặc hết $T$ vòng (Sec. 3.2-3.3, p. 3-4; Algorithm 1, p. 14).
- **Mô hình được sử dụng:**
- **Backbone suy luận chính**: Qwen3-8B (tắt thinking mode trừ lúc sinh truy vấn xung đột, Appendix D, p. 16) và kiểm chứng mở rộng trên Qwen3-32B (Sec. 4.4, p. 8-9).
- **Backbone đối chiếu**: Llama-3.1-8B-Instruct, UltraMedical-3.1-8B, HuatuoGPT-o1-8B (Table 1, p. 6; Appendix C.1, p. 15).
- **Truy xuất & tái xếp hạng**: BM25 (Pyserini) + MedCPT-Cross-Encoder (Appendix D.2, p. 17).
- **Bộ đánh giá ngoài (`MA-RAG-ext`)**: ModernBERT-base (149M tham số, full fine-tuning FP16) (Appendix E.2, p. 18).
- **Kết quả đạt được:**
- **Kết quả chính (7 benchmark, backbone Qwen3-8B, Table 1, p. 6)**: `MA-RAG-ext` đạt trung bình **62.2%** (vượt Base Qwen3-8B 55.4% **+6.8 điểm**, vượt RAG mạnh nhất TC-RAG 56.9% **+5.3 điểm**, vượt Multi-Refine 58.7% **+3.5 điểm**); `MA-RAG-int` đạt **61.0%** (+5.6 vs Base). Trên MedXpertQA-Text đạt **22.2%** so với Base 16.1% (+6.1 điểm, ~+37% tương đối, p. 6).
- **Ablation (Qwen3-8B, Table 2, p. 7)**: Base 55.4% $\to$ `+Multi-Refine` 58.7% (+3.3) $\to$ `+Retrieval Agent` 60.6% (+1.9) $\to$ `+Ranking Agent` 62.2% (+1.6).
- **Mở rộng quy mô mô hình (Qwen3-32B, Table 4, p. 8)**: Base 64.7% $\to$ `+Multi-Refine` 67.3% $\to$ `+Retrieval Agent` 69.1% $\to$ `+Ranking Agent` **70.2%** (+5.5 điểm trung bình; MedXpertQA tăng từ 20.2% lên 27.3%).
- **Phân tích siêu tham số & biến thể**: $T=1/2/4/8$ đạt lần lượt 57.5 / 61.5 / 62.1 / 62.2% ($N=8$); $N=2/4/8$ đạt 58.5 / 60.0 / 62.2% (Table 3, p. 8); $N=16, T=4$ đạt 62.0% (Medbullets) và 23.5% (MedXpertQA) (Table 10, p. 19). Kết hợp khởi tạo SR-RAG (`Hybrid Context`, không có Ranking Agent) đạt 61.5% so với `Dynamic` 60.6% (Table 15, p. 22).
- **Độ ổn định (4 lần chạy độc lập, Table 16, p. 23)**: `MA-RAG-ext` đạt phương sai thấp hơn các baseline (59.4±0.6 Medbullets, 70.5±0.7 MMLU-Pro, 60.8±0.3 NEJM, 22.0±0.6 MedXpertQA).
- **Insights:**
- Tín hiệu bất định mức token (như ở FLARE, TC-RAG) kém tin cậy vì LLM thường ảo giác với độ tự tin cao hoặc bị chi phối bởi từ không quan trọng; ngược lại, **bất đồng ngữ nghĩa giữa nhiều quỹ đạo suy luận** phản ánh trực tiếp lỗ hổng tri thức và giúp giảm phương sai giữa các lần chạy (Sec. 1, 3.3, p. 2-3; Table 16, p. 23).
- Chỉ tăng suy luận nội tại (`Multi-Refine`) nhanh chóng bão hòa (chỉ đạt 16.3% trên MedXpertQA) do giới hạn tri thức tham số; bổ sung truy xuất dẫn đường bởi xung đột giúp phá vỡ trần hiệu năng này (+2.9 điểm trên MedXpertQA) (Sec. 4.1-4.2, p. 6-7; Table 2, p. 7).
- Trong cơ chế Best-of-N tĩnh, Recall@2 tăng vọt so với Recall@1 (58.5% $\to$ 63.0%, Table 13, p. 21); do đó giữ và xếp hạng nhiều ứng viên tốt vào $H_t$ (fault tolerance) hiệu quả hơn chọn cứng 1 đáp án top-1 (Appendix F.4, p. 20-21).
- Mở rộng số ứng viên $N$ (4 $\to$ 8 $\to$ 16) vừa tăng đỉnh độ chính xác vừa trì hoãn điểm bão hòa theo số vòng (Sec. 4.3, p. 8; Fig. 5, p. 8; Table 10, p. 19), trong khi `T=4` đạt điểm dừng hiệu quả chi phí tối ưu (Sec. 4.3, p. 8).
- **Scope của bài toán:**
- Phạm vi bài toán: Suy luận hỏi đáp y khoa trắc nghiệm nhiều lựa chọn (4-10 lựa chọn, đơn đáp án và đa đáp án) ở cấp độ thi cấp phép đến lâm sàng chuyên sâu (Sec. 4, p. 5; Table 6, p. 15).
- Hoàn toàn giới hạn ở đầu vào **văn bản thuần** và kho tri thức tĩnh MedCorp (chưa xử lý ảnh y khoa, chưa hỗ trợ hỏi đáp tự do mở không có phương án chọn trong phần đánh giá chính).
- **Data source:**
- **7 benchmark QA y khoa (chỉ văn bản)**: MedQA-USMLE (1,273 câu, 4 lựa chọn), MedMCQA val (4,183 câu, 4 lựa chọn), Medbullets (308 câu, 5 lựa chọn), MMLU-Pro health subset (818 câu, 3-10 lựa chọn), NEJM-AI (655 câu, 4 lựa chọn, đa đáp án), MedExpQA-EN (125 câu, 5 lựa chọn), MedXpertQA-Text (490 câu test tách theo body system, 10 lựa chọn) (Sec. 4, p. 5; Appendix B, Table 6, p. 14-15).
- **Kho tài liệu truy xuất**: MedCorp (MedRAG) gồm 4 tiểu kho: Textbooks (18 sách giáo khoa), PubMed (23.9M tóm tắt), StatPearls (~9,300 bài) và Wikipedia (6.5M bài) (Appendix D.2, p. 17).
- **Dữ liệu được xử lý ra sao:**
- **Kho tri thức MedCorp**: Tái sử dụng tiền xử lý từ MedRAG gồm 18 sách giáo khoa (snippets), 23.9M tóm tắt PubMed, ~9,300 bài StatPearls và 6.5M bài Wikipedia; đánh chỉ mục thưa bằng Pyserini BM25 và tái xếp hạng bằng MedCPT-Cross-Encoder (Appendix D.2, p. 17).
- **Dữ liệu huấn luyện bộ đánh giá ngoài $D_{\text{qa}}$**: Lấy tập train chính thức của MedQA (8,000 câu), MedMCQA (4,000 câu), MedExpQA (428 câu) và tách 4:1 theo thẻ "body system" trên MedXpertQA (1,960 câu train, giữ 490 câu test không chồng lấn); giữ Medbullets, MMLU-Pro, NEJM làm tập kiểm thử ngoài miền hoàn toàn chưa thấy (Appendix E.1, Table 7, p. 17-18).
- **Sinh và cân bằng nhãn $D_{\text{qa}}$**: Dùng Qwen3-8B sinh 128 vết suy luận/câu ($T=1.0$, top-$k=20$, top-$p=0.95$), gắn nhãn nhị phân $y \in \{0, 1\}$ theo đáp án đúng/sai, rồi lấy mẫu phân tầng giữ tối đa 8 vết đúng và 8 vết sai phân bổ đều qua các phương án nhiễu (tổng 148,234 cặp) (Appendix E.1, Table 7, p. 17-18).
- **Đóng góp thực tế:**
- Đề xuất dùng **xung đột ngữ nghĩa giữa các chuỗi suy luận** làm tín hiệu cấp cao thay thế tín hiệu độ bất định mức token nhiễu để định hướng truy vấn RAG đa vòng (Sec. 1, 3.3, p. 2-4).
- Thiết kế **Ranking Agent** đóng vai trò bộ tối ưu ngữ cảnh (context optimizer) sắp xếp lại vết suy luận lịch sử $H_t$ bằng entropy nội tại (`MA-RAG-int`) hoặc bộ kiểm định ModernBERT-base (`MA-RAG-ext`), khắc phục hiện tượng lost-in-the-middle và mở rộng Self-Consistency sang ngưỡng $\epsilon$ thích ứng theo kiểu boosting (Sec. 3.4-3.5, p. 4-5).
- Thực nghiệm toàn diện trên 7 bộ benchmark y khoa, tách bạch đóng góp từng thành phần, phân tích mở rộng theo số vòng $T$, kích thước tập ứng viên $N$, kích thước mô hình (8B $\to$ 32B), tính tương thích với SR-RAG (Hybrid Context) và chi phí suy luận thực tế (Sec. 4, p. 5-9; Appendix F, p. 18-23).
- **Chi phí thực hiện (Inferred):**
- Không công bố trong bài (chỉ nêu chạy dưới "identical hardware conditions" khi đo thời gian suy luận ở Sec. 4.5, p. 9 và Appendix F.8, p. 23; không nêu loại/số lượng GPU hay VRAM).
- Chi phí suy luận thực tế được báo cáo (Qwen3-8B): trên MedXpertQA tốn trung bình 70.7 giây/câu, sinh 12,762 token, truy xuất 13.7 tài liệu (cao hơn ~1.6× thời gian TC-RAG 44.5 giây và nhanh hơn >2× so với MDAgents 146.2 giây) (Table 5, p. 9); trên Medbullets tốn 41.1 giây/câu, sinh 8,810 token, 9.0 tài liệu (Table 17, p. 23).
- (Inferred) Triển khai khung MA-RAG trên mô hình 8B + chỉ mục BM25/MedCPT trên MedCorp và tinh chỉnh ModernBERT-base (149M, 148,234 cặp, max_len 2048, 10 epochs) có thể thực hiện trên 1-2 GPU A100/H100 (40-80GB VRAM), với chi phí suy luận tăng tuyến tính theo số vòng $T$ và số ứng viên $N$ (nhiều nhất $N \times T$ lượt sinh, kèm $K$ truy vấn/vòng).
- **Hạn chế của paper:**
- Chi phí thời gian suy luận đa vòng còn cao (70.7 giây/câu và 12,762 token/câu trên MedXpertQA, Table 5, p. 9; Sec. 5, p. 9).
- Hiệu quả truy xuất bị giới hạn bởi độ bao phủ/chất lượng kho văn bản tĩnh MedCorp (chưa tích hợp tìm kiếm web hay CSDL y khoa có cấu trúc) và mới thử nghiệm trên QA văn bản, chưa đánh giá đa phương thức (Sec. 5, p. 9).
- Phiên bản tốt nhất (`MA-RAG-ext`) cần huấn luyện bộ đánh giá ngoài ModernBERT-base trên dữ liệu gắn nhãn đúng/sai nội miền và chất lượng xếp hạng lịch sử vẫn còn khoảng cách lớn so với giới hạn Oracle (62.2% so với 69.6% trung bình, Table 12, p. 20; Sec. 5, p. 9).
- **Lý do chưa tối ưu:**
- **Không tối ưu tham số LLM backbone**: Trọng số Qwen3-8B/32B giữ nguyên hoàn toàn ở dạng đóng băng; chỉ tinh chỉnh bộ đánh giá phụ ModernBERT-base (149M) cho `MA-RAG-ext`, còn `MA-RAG-int` hoàn toàn không huấn luyện (training-free) nên dễ triển khai trực tiếp nhưng không sửa trực tiếp lệch lạc tri thức trong trọng số backbone.
- **Chi phí suy luận & giới hạn ngữ cảnh của mô hình nhỏ**: Mỗi vòng đòi hỏi lấy mẫu $N$ đường dẫn dài cộng thêm truy vấn BM25 + MedCPT reranker, làm tăng độ trễ và lượng token (12,762 token/câu trên MedXpertQA), đồng thời phụ thuộc năng lực làm theo chỉ dẫn phân tích xung đột và học trong ngữ cảnh dài $S_t = \{I, q, D_t, H_t\}$ của backbone.
- **Khoảng cách với Oracle và thiếu kênh thị giác**: Hiệu năng xếp hạng của cả entropy nội tại lẫn ModernBERT-base vẫn kém xa giới hạn Oracle (62.2% so với 69.6%, Table 12, p. 20), và cơ chế truy xuất chưa kiểm chứng mâu thuẫn thị giác-văn bản cho bài toán VQA y khoa đa phương thức.
- **Hội nghị kiểm duyệt:** ICML 2026

## Bằng chứng trích dẫn nguyên văn
- (p. 2) Concretely, our pipeline consists of three agents: i) a Solver Agent that produces multiple candidate responses per round; ii) a Retrieval Agent that transforms semantic conflict among candidates into actionable retrieval queries to seek external evidence from a local medical corpus; and iii) a Ranking Agent that optimizes history reasoning traces by prioritizing top-tier candidates, mitigating long-context degradation.
- (p. 5) While MA-RAG optimizes the same objective in Eq. 8, it introduces a confidence threshold ϵ as a gating mechanism. If the maximum consistency probability falls below ϵ, the agent triggers external retrieval to rectify the conflict in the next round.
- (p. 6) Notably, MA-RAG-ext achieves an average accuracy of 62.2%, significantly outperforming the strongest RAG baseline by a margin of 5.3 points.
- (p. 9) Nevertheless, the inference-time cost of multi-round agentic refinement remains a limitation, and retrieval effectiveness is inherently constrained by the coverage and quality of the underlying medical corpus.

## Thẻ cơ chế (`Ma trận cơ chế`)
- `adaptive_retrieval_boundary`: `True`
- `attention_head_intervention`: `False`
- `contrastive_decoding`: `False`
- `hallucination_detector_critic`: `True`
- `preference_dpo_rl`: `False`
- `structured_cot_vkr`: `False`
- `tests_knowledge_conflict`: `False`
- `uncertainty_entropy_gate`: `True`
- `visual_evidence_filter`: `False`

## Khả năng chuyển giao sang CKA-MedVQA
- **Khả năng chuyển giao lên Qwen2.5-VL-3B cho SLAKE / VinDr-CXR / MedXpertQA-MM**:
  1. **Conflict-Guided Adaptive RAG cho VQA đa phương thức**: Áp dụng vòng lặp Solver–Retrieval–Ranking của MA-RAG lên Qwen2.5-VL-3B: lấy mẫu $N=4\sim8$ lộ trình suy luận trên cặp (ảnh, câu hỏi) để phát hiện bất đồng chẩn đoán/thuộc tính thị giác; chuyển bất đồng thành $K$ truy vấn y khoa (MedCorp/Radiopaedia/hướng dẫn lâm sàng) và dừng sớm khi đồng thuận đạt ngưỡng $\epsilon$, giúp tránh lạm dụng RAG khi mô hình 3B đã chắc chắn (đặc biệt hữu ích trên MedXpertQA-MM nhiều suy luận phức hợp và SLAKE cần tri thức y khoa ngoài ảnh).
  2. **Ranking Agent nhẹ & tương thích trực tiếp**: Có thể dùng biến thể hoàn toàn training-free `MA-RAG-int` (dựa trên sequence-level entropy $Q_{\text{int}}$) để xếp hạng vết suy luận lịch sử $H_t$ trên Qwen2.5-VL-3B mà không cần huấn luyện bộ đánh giá ngoài; với tập câu hỏi có nhãn/vết suy luận (SLAKE/MedXpertQA-MM), có thể mở rộng `MA-RAG-ext` bằng một verifier đa phương thức nhỏ hoặc bộ kiểm chứng nhất quán thị giác-văn bản.
  3. **Lưu ý thích ứng cho thị giác (VinDr-CXR / SLAKE / MedXpertQA-MM)**: MA-RAG nguyên bản chỉ giải quyết xung đột tri thức văn bản; trên VinDr-CXR (nhạy với ảo giác vị trí tổn thương/bệnh lý trên X-quang) và MedXpertQA-MM, cần kết hợp tín hiệu xung đột giữa các lần lấy mẫu (hoặc các vùng ảnh cắt/crop khác nhau) với kiểm chứng bằng chứng thị giác (visual grounding/attention) để tránh trường hợp Qwen2.5-VL-3B đồng thuận sai do nhìn nhầm đặc trưng ảnh; đồng thời giới hạn $T=2\sim4, N=4$ để giữ chi phí suy luận khả thi cho mô hình 3B.
