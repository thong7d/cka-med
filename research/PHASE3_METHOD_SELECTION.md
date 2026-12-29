# Pha 3: Phân tích Ma trận Cơ chế (29 bài 2024–2026) & Danh sách 10 Phương pháp Cài đặt

- **Nguồn ma trận:** [mechanism_matrix.csv](file:///d:/000MINHTHONG/Graduation%20Thesis/experiments/CKA-Med/research/mechanism_matrix.csv) (đã đồng bộ lên tab `Ma trận cơ chế` của `Thesis-notes`).
- **Quy mô đối chiếu:** **29 bài bình duyệt 2024–2026** (`15` bài Tier 1 Y tế + `14` bài Tier 2 VLM tổng quát chuyển giao được).

---

## 1. Các ô trống định lượng trong văn liệu Y tế (`Tier 1`, 15 bài)

| Tổ hợp cơ chế | Số bài Tier 1 (Y tế) | Số bài có thử xung đột `Knear` |
|---|---:|---:|
| `Contrastive Decoding (V/K)` (đơn lẻ) | **0 / 15** | **0 / 15** |
| `Cổng bất định / Entropy` × `Lọc bằng chứng theo ảnh` | **0 / 15** | **0 / 15** |
| `Cổng bất định / Entropy` × `Contrastive Decoding (V/K)` | **0 / 15** | **0 / 15** |
| `Lọc bằng chứng theo ảnh` × `Contrastive Decoding (V/K)` | **0 / 15** | **0 / 15** |
| `Truy hồi thích ứng` × `Phân rã V-K-R / CoT cấu trúc` | **0 / 15** | **0 / 15** |
| `Đo ảo giác / Critic kiểm chứng` × `Xung đột tri thức Knear` | **0 / 15** | **0 / 15** |

---

## 2. Danh sách 10 phương pháp chọn cài đặt ở Pha 4 (ngân sách ≤ 12)

Toàn bộ 10 phương pháp đều là **inference-time / training-free** (chạy trực tiếp trên `Qwen2.5-VL-3B` và `7B` không làm méo `Acc_0` hay tăng `FN` như DPO/SFT), chia theo 4 nhóm cơ chế trực giao:

| STT | Mã module (`src/cka_med/research/methods/`) | Paper gốc (Venue) | Cơ chế cốt lõi trích xuất | Trục mục tiêu |
|---:|---|---|---|---|
| 1 | `negation_biomedclip.py` | `#30 Rethinking-MedRAG` (MICCAI 2026) | Lọc phủ định nhận biết dấu (`u_neg = -u`, ngưỡng sụt `delta`) trên BiomedCLIP | Trục `V` (`VinDr-CXR`, `SLAKE`) |
| 2 | `mmed_rcs.py` | `#24 MMed-RAG` (ICLR 2025) | Cắt ngữ cảnh thích ứng `RCS` bằng log-ratio `u_i = log(S_i/S_{i+1}) > gamma` | Trục `V` & `J` |
| 3 | `wiki_prf_compress.py` | `#43 Wiki-PRF` (NeurIPS 2025, 3B zero-shot) | Nén đoạn RAG sách giáo khoa/StatPearls dài thành bằng chứng cô đọng bám ảnh | Trục `J` (`MedXpertQA-MM`) |
| 4 | `cebag_gate.py` | `#17 CEBaG` (MICCAI 2026) | Cổng bất định tất định $\sigma \cdot (1 + |G|/L)$ trong 3 forward pass (dùng được cho câu nhiều token / MCQ) | Trục `V` & `J` |
| 5 | `vase_lite.py` | `#27 VASE` (MICCAI 2025) | Vision-Amplified Semantic Entropy rút gọn phát hiện đáp án do thiên kiến ngôn ngữ | Trục `V` |
| 6 | `vhd_vhr.py` | `#38 VHD` (ACL 2025) | Vision-aware Head Divergence & Reinforcement (chỉ khuếch đại top-50% head nhạy thị giác, sửa lỗi `PAI`) | Trục `V` & `J` |
| 7 | `clearsight_vaf.py` | `#37 ClearSight` (CVPR 2025) | Visual Attention Focusing tái phân bổ attention ở các tầng giữa về token ảnh | Trục `V` |
| 8 | `cad_j_amp.py` | `#19 CAD` (NAACL 2024) | Khuếch đại logit theo ngữ cảnh RAG đã lọc (`(1+β)z_K - βz_0`) để ép tận dụng tri thức đúng trên `J` | Trục `J` (`MedXpertQA-MM`, `SLAKE`) |
| 9 | `coev_verify.py` | `#31 CoEV` (MICCAI 2026) | Hậu kiểm phản chứng cứ bằng che vùng ảnh nghi ngờ, phát hiện đoán theo prior | Trục `V` (`VinDr-CXR`, `SLAKE`) |
| 10 | `pmsr_iter_rag.py` | `#44 PMSR` (ACL 2026) + `#33 MA-RAG` (ICML 2026) | Truy hồi lặp đa bước có điều kiện trên `MedRAG/textbooks + StatPearls` với dừng sớm theo entropy/đồng thuận | Trục `J` (`MedXpertQA-MM`) |

### Thành phần cố định (không tính vào ngân sách 12 phương pháp, đã duyệt ở Q3)
- **Kho RAG bệnh học mở cho Trục `J` (`MedXpertQA-MM`):** `MedRAG/textbooks` (18 sách giáo khoa chuẩn USMLE) + `StatPearls` với bộ truy xuất `BM25` / `MedCPT` (rerank bằng `BiomedCLIP`).

### Các bài loại khỏi danh sách cài đặt trực tiếp (giữ trong Ma trận cơ chế để đối chiếu)
- `#28 MMedPO` (ICML 2025), `#35 ReflectiVA` (CVPR 2025), `#36 MMMC` (ICML 2025), `#39 ActLCD` (EMNLP 2025), `#40 OPA-DPO` (CVPR 2025): đòi hỏi huấn luyện LoRA/RL/BCQ hoặc mô hình judge 70B nặng (và thực nghiệm A100 trước đó cho thấy DPO trên tập y tế nhỏ làm tụt `Acc_0` và tăng `FN` gấp `5,8×`).
- `#32 MR-RAG` (CVPR 2026) và `#41 KCM` (AAAI 2026): mới chỉ truy cập được `abstract_only` (không cài đặt đoán mò khi chưa có PDF).
- `#26 MedXpertQA`, `#29 MedHallu`, `#42 MMKC-Bench`, `#16 CLINHALLU`: là các bộ benchmark/khung đánh giá, dùng để thiết kế kiểm thử thay vì làm mô-đun suy luận.
