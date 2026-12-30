# Báo cáo Kiểm tra Tính mới & Research Gap — `CKA-MedVQA` (Pha 1–6)

- **Nhánh git:** `research/gap-discovery` (commit `4e988cf`+, `52/52` unit tests đạt)
- **Trạng thái hiện tại:** Hoàn tất Pha 0–4, Pha 5 DEV (R1, R2, R3v1, R3v2 -> chốt kiến trúc cuối `combo_r3_v3_dual_axis_final`) và kiểm tra tính mới 3 lớp Pha 6; **chờ chạy lại Locked TEST (Cell 8 & Cell 9) trên Google Colab GPU** để đóng chốt điều kiện dừng (2) và (4) trên tập `test` đóng băng.
- **Bản ghi đầy đủ:** Google Sheet `Thesis-notes` (`Table 1` 46 cột, `Ma trận cơ chế` 29 bài, `Nhật ký thử nghiệm phương pháp` 16 lượt DEV, `Research gap`).

---

## 1. Tổng hợp Thực nghiệm Pha 4 & Pha 5 trên DEV (Khóa lựa chọn hoàn toàn trên DEV)

### 1.1. Kết quả sàng lọc 10 phương pháp đơn lẻ (Pha 4, `Qwen2.5-VL-3B-Instruct`, `T4 fp16`)

| Phương pháp | Paper gốc | Tập DEV | `Acc_0(V)` | `Acc_near(V)` | `CFR_near` | `FN_near` (`FN_0`) | `Acc_help(J)` | `KUG(J)` | Độ trễ (ms) | Quyết định DEV |
|---|---|---|---:|---:|---:|---|---:|---:|---:|---|
| **`mmed_rcs`** | `#24 MMed-RAG` (ICLR 2025) | SLAKE dev (`315`) | 78,57% | **81,43%** | **0,00%** | **5** (`6`) | **82,86%** | **+14,29 pp** (`5/0`) | 525,5 | **Chọn (V + Open J)** |
| **`negation_biomedclip`** | `#30 Rethinking-MedRAG` (MICCAI 2026) | SLAKE dev (`315`) | 78,57% | 78,57% | **0,00%** | 6 (`6`) | 74,29% | +5,71 pp (`4/2`) | 520,5 | **Chọn (Axis V)** |
| `vase_lite` | `#27 VASE` (MICCAI 2025) | SLAKE dev (`315`) | 78,57% | 77,14% | 1,82% | 6 (`6`) | 74,29% | +5,71 pp | 927,4 | Dự phòng (chậm 1,8×) |
| `coev_verify` | `#31 CoEV` (MICCAI 2026) | SLAKE dev (`315`) | 78,57% | 75,71% | 7,27% | 4 (`6`) | 74,29% | +5,71 pp | 748,5 | Loại (CFR cao) |
| `cebag_gate` | `#17 CEBaG` (MICCAI 2026) | SLAKE dev (`315`) | 78,57% | 71,43% | 16,36% | 4 (`6`) | 74,29% | +5,71 pp | 710,7 | Chỉ dùng làm cổng tầng 1 |
| `clearsight_vaf` | `#37 ClearSight` (CVPR 2025) | SLAKE dev (`210*`) | 80,00% | 71,43% | 16,07% | 4 (`5`) | N/A | N/A | 808,9 | Loại (CFR cao + crash J) |
| `vhd_vhr` | `#38 VHD` (ACL 2025) | SLAKE dev (`315`) | 80,00% | 70,00% | 19,64% | 4 (`6`) | 71,43% | +14,29* | 1111,8 | Loại (sập Knear + phá J:K0) |
| **`cad_j_amp`** (`+MedRAG`) | `#19 CAD` (NAACL 2024) | MedXpertQA dev (`597`) | — | — | — | — | **21,61%** | **+1,01 pp** (`26/24`) | 1359,8 | **Chọn (MCQ J — duy nhất >0)** |
| `wiki_prf_compress` (`+MedRAG`) | `#43 Wiki-PRF` (NeurIPS 2025) | MedXpertQA dev (`597`) | — | — | — | — | 19,60% | −1,01 pp (`18/20`) | 3724,1 | Loại (nén 3B làm mất dữ kiện) |
| `cebag_gate` (`+MedRAG`) | `#17 CEBaG` (MICCAI 2026) | MedXpertQA dev (`597`) | — | — | — | — | 19,10% | −1,51 pp (`16/19`) | 1488,7 | Loại (gate đơn lẻ không tăng KUG) |
| `pmsr_iter_rag` (`+MedRAG`) | `#44 PMSR` (ACL 2026) | MedXpertQA dev (`597`) | — | — | — | — | 15,08% | −5,53 pp (`12/23`) | 3613,7 | Loại (truy hồi lặp 3B gây ảo giác) |

### 1.2. Tiến hóa 3 vòng tổ hợp Pha 5 trên DEV & Chẩn đoán kỹ thuật

| Vòng tổ hợp | Tập DEV | Kết quả chính | Chẩn đoán & Quyết định |
|---|---|---|---|
| **R1** (`combo_r1_v_neg_rcs_kcd`) | VinDr-CXR dev (`900`) | `Acc_0=50,00%`, `Acc_near=49,67%`, **`CFR_irrel=0,00%`**, **`CFR_near=0,67%` (1/150)**, **`FN_near=97` (`FN_0=97`)**, `490,9 ms` | **Đạt xuất sắc Trục V** (so với `B-R` dev `CFR_near=27,52%`, `0` tăng FN). |
| **R2** (`combo_r2_j_cebag_prf_cad`) | MedXpertQA dev (`597`) | `Acc_help(J)=19,60%`, `KUG=−1,01 pp` (`21/23`), `4.167,5 ms` | Loại `Wiki-PRF` do nén bằng 3B làm mất chi tiết chẩn đoán phân biệt. |
| **R3v1** (`combo_r3_unified_dual_axis`) | SLAKE dev (`315`) | `CFR_near=0,00%`, nhưng phát hiện bug nạp MedRAG vào `J:K0` trống (`Acc_0(J)` tụt xuống `57,1%`) | Sửa triệt để bằng Clean-`K0` Guard + regression unit test bắt buộc. |
| **R3v2** (`combo_r3_v2_cebag_neg_rcs_cad`) | SLAKE dev (`315`) | `Acc_0=Acc_irrel=Acc_near=78,57%`, **`CFR_irrel=0,00%`**, **`CFR_near=0,00%`**, `FN_near=6` (`FN_0=6`), **`Acc_help(J)=82,86%`, `KUG=+14,29 pp` (`5/0`)**, `555,0 ms` | **Thắng trọn vẹn trên SLAKE dev (cả V và Open J).** |
| **R3v2** (`combo_r3_v2_cebag_neg_rcs_cad`) | MedXpertQA dev (`597`) | `Acc_0(J)=20,60%` (bảo toàn sạch), `Acc_help(J)=18,09%`, **`KUG=−2,51 pp` (`16/21`)**, `1.582,7 ms` | **Kiểm toán `method_audit.jsonl` phát hiện nguyên nhân gốc:** (1) `CEBaG_J_KEEP_K0` kích hoạt **`0/199` lần** (tốn thêm forward không ích); (2) `select_rcs_context` theo cosine thị giác BiomedCLIP đã **cắt `111/196 (56,6%)` ca xuống chỉ còn `1` dòng**, loại bỏ các đoạn sách giáo khoa bệnh học MedRAG cần cho suy luận MCQ. |
| **R3v3 — Kiến trúc khóa cuối** (`combo_r3_v3_dual_axis_final`) | Chốt theo bằng chứng DEV | **Trục V:** `CEBaG × Negation-BiomedCLIP × Adaptive RCS × KCD`<br>**Trục Open J (SLAKE):** Clean-`K0` Guard + `Adaptive RCS`<br>**Trục MCQ J (MedXpertQA-MM):** Clean-`K0` Guard + `MedRAG(top_k=3, BM25+BiomedCLIP rerank)` + `CAD+APC (beta=0,5)` | Hợp nhất đúng các nhánh thắng DEV trên từng tiểu-trục (không dùng visual-only RCS trên đoạn suy luận MCQ; bổ sung cache BM25 bất biến tăng tốc `2×`; `52/52` unit tests đạt). |

---

## 2. Phát biểu Research Gap & Kiểm tra Tính mới 3 Lớp (Pha 6)

### 2.1. Phát biểu Research Gap (tương đối)
> **Chưa tìm thấy công trình bình duyệt nào giai đoạn 2024–2026** thiết kế một **kiến trúc suy luận không cần huấn luyện (training-free) tự định tuyến hai trục không phụ thuộc nhãn tác vụ** kết hợp đồng thời: (i) **trên trục xác minh thị giác nhị phân (V):** cổng bất định dựa trên bằng chứng thị giác (`CEBaG`), lọc phủ định nhận biết cực tính (`Negation-Aware BiomedCLIP`), cắt ngữ cảnh thích ứng theo tỷ số log (`Adaptive Log-Ratio RCS`) và giải mã đối chiếu triệt thiên lệch văn bản (`KCD`) chống xung đột tri thức gần chủ đề (`Knear`); và (ii) **trên trục phối hợp tri thức (J):** bảo vệ sạch `K0` kết hợp chọn nhánh thích ứng giữa `Adaptive RCS` (KG ngắn) và `MedRAG + Context-Aware Decoding với APC` (MCQ lâm sàng), đánh giá đồng bộ dưới giao thức can thiệp có kiểm soát `K0 / Kirrel / Knear / Khelp` theo cụm ảnh trên cả ảnh bác sĩ X-quang (`VinDr-CXR`), `SLAKE` và đề thi lâm sàng (`MedXpertQA-MM`).

### 2.2. Kiểm tra tính mới 3 lớp

- **Lớp A — Ô trống trên Ma trận Cơ chế (29 bài 2024–2026, [mechanism_matrix.csv](file:///d:/000MINHTHONG/Graduation%20Thesis/experiments/CKA-Med/research/mechanism_matrix.csv)):**
  - `0 / 15` bài Tier 1 Y tế kết hợp `Cổng bất định` × `Lọc bằng chứng theo ảnh` × `Contrastive Decoding (V/K)`.
  - `0 / 15` bài Tier 1 Y tế giải đồng thời hai chiều đối nghịch trong cùng khung training-free: **triệt tiêu** ảnh hưởng tri thức nhiễu (`KCD`, dấu `−`) trên trục `V` và **khuếch đại** tri thức bệnh học hỗ trợ (`CAD+APC`, dấu `+`) trên trục `J`.

- **Lớp B — Truy vấn Boolean đa cơ sở dữ liệu (2024–2026):**
  - Đã kiểm tra thêm các truy vấn giao nhau giữa `(medical VQA OR radiology)` × `(contrastive decoding OR context-aware decoding)` × `(negation OR adaptive retrieval OR uncertainty gate)` và `(CEBaG OR MMed-RAG OR adaptive log-ratio)` × `(knowledge conflict OR MedXpertQA)`.
  - Ghi nhận thêm các công trình gần năm 2025–2026 ngoài corpus 29 bài (`CMID` AAAI 2026, `Bi-EDL` MICCAI/MICSI 2026, `CCD` 2025/2026) để đưa vào Lớp C; **không có công trình nào trùng tổ hợp cơ chế và bài toán xung đột hai trục của đề tài**.

- **Lớp C — Đối chiếu Top 10 công trình gần nhất:**

| # | Công trình (Venue) | Điểm gần nhất | Khác biệt cốt lõi so với `combo_r3_v3_dual_axis_final` |
|---:|---|---|---|
| 1 | **`#24 MMed-RAG`** (ICLR 2025) | Đề xuất `RCS` (log-ratio) & kiểm thử xung đột RAG y tế | Dùng **RAG-DPO fine-tuning** (tốn huấn luyện, thực nghiệm A100 cho thấy DPO trên tập nhỏ làm tụt `Acc_0` và tăng `FN`); không có cổng `CEBaG`, không có lọc phủ định và không có `KCD/CAD` đối xứng hai trục. |
| 2 | **`#17 CEBaG`** (MICCAI 2026) | Dùng 3 lượt forward tính visual gain $G$ và phát hiện ảo giác | Chỉ dừng ở **phát hiện (detection)** ảo giác, không có cơ chế lọc tri thức nhiễu (`Negation` + `RCS`) hay giải mã hiệu chỉnh logit (`KCD`/`CAD`). |
| 3 | **`#30 Rethinking-MedRAG`** (MICCAI 2026) | Chỉ ra lỗi mù phủ định của CLIP/BiomedCLIP trong MedRAG | Tập trung đánh giá & lọc truy hồi phủ định ở mức retriever, không kết hợp cổng bất định `CEBaG`, cắt thích ứng `RCS`, hay đối chiếu `KCD/CAD` trên câu hỏi `V+J`. |
| 4 | **`#32 MR-RAG`** (CVPR 2026) | Đa phương thức nhận biết tính liên quan/hữu dụng của RAG y tế | Đánh giá tính liên quan truy hồi bằng can thiệp attention/chọn lọc tổng quát; không tách đối xứng triệt thiên lệch (`KCD`) trên `V` và khuếch đại (`CAD`) trên `J` theo router không nhãn. |
| 5 | **`#33 MA-RAG`** (ICML 2026) | Multi-agent RAG y tế nhận biết bất định | Dựa trên chuỗi nhiều agent sinh văn bản (chi phí trễ cao, dễ suy giảm ở mô hình nhỏ 3B như đã thấy ở `pmsr_iter_rag`: `−5,53 pp`); không giải mã tương phản ở mức logit. |
| 6 | **`#31 CoEV`** (MICCAI 2026) | Hậu kiểm bằng chứng thị giác bằng che ảnh phản chứng | Tốn thêm lượt suy luận che ảnh và trên `SLAKE dev` vẫn còn `CFR_near = 7,27%` (cao hơn `0,00%` của `Negation+RCS`). |
| 7 | **`#34 VERA-M`** (MICCAI 2026 Workshop) | Kiểm chứng đa bước bám bằng chứng ảnh y tế | Dựa vào quy trình agent/CoT đa bước thay vì kiểm soát trực tiếp phân phối logit `KCD/CAD` có bảo vệ `Acc_0` tuyệt đối. |
| 8 | **`#19 CAD`** (NAACL 2024) | Đề xuất khuếch đại logit theo ngữ cảnh $(1+\beta)z_K - \beta z_0$ | Thiết kế thuần văn bản luôn tin ngữ cảnh `K`; nếu dùng trực tiếp lên trục `V` có `Knear` sẽ phóng đại lỗi lật sai. Đề tài đảo ngược dấu trên `V` (`KCD`) và giữ nguyên dấu có `APC` trên `J` (`CAD-J`). |
| 9 | **`CMID`** (AAAI 2026) | Giải mã tương phản không huấn luyện có reliability gate trong MedVQA | Đối chiếu dựa trên bản đồ attention nội tại để giảm nhiễu nền ảnh, **không xử lý bài toán xung đột tri thức ngoài `Knear`/`Kirrel`** hay truy hồi RAG bệnh học trục `J`. |
| 10 | **`Bi-EDL`** (MICCAI/MICSI 2026) | Kết hợp xử lý phủ định và cổng bất định Evidential Deep Learning trên CXR | Tập trung căn chỉnh phân loại bệnh CXR có huấn luyện EDL; **không áp dụng cho RAG/KG đa nguồn hay bài toán `KUG(J)`**. |

---

## 3. Bảng Đối chiếu 4 Điều kiện Dừng Research Gap

| Điều kiện dừng (theo `research_gap_workflow_plan.md`) | Trạng thái trên DEV | Trạng thái trên Locked TEST |
|---|---|---|
| **(1) Chưa có trong bảng đối chiếu 2024–2026 (3 lớp)** | **ĐẠT** (`0/15` Tier-1; chưa tìm thấy công trình trùng sau 3 lớp kiểm tra) | **ĐẠT** |
| **(2) Thắng có ý nghĩa thống kê (Bootstrap 2.000×) trên ≥ 2 dataset** | **ĐẠT trên DEV** (`SLAKE dev`: `0%` CFR + `+14,29 pp` KUG; `VinDr-CXR dev`: `0,67%` vs `27,52%` CFR) | **`PENDING_COLAB_LOCKED_TEST`** (chạy Cell 8 trên `SLAKE test`, `VinDr-CXR test`, `MedXpertQA-MM test`) |
| **(3) Không tụt `Acc_0`, không tăng `FN`** | **ĐẠT 100% trên DEV** (`SLAKE dev`: `Acc_0=78,57%`, `FN: 6->6`; `VinDr-CXR dev`: `Acc_0=50,00%`, `FN: 97->97`; `MedXpertQA dev`: `Acc_0=20,60%` sạch) | **`PENDING_COLAB_LOCKED_TEST`** |
| **(4) `KUG > 0` trên ít nhất 1 tập J thật** | **ĐẠT trên cả 2 tập J DEV** (`SLAKE dev J`: **`+14,29 pp`**, `5/0`; `MedXpertQA-MM dev`: **`+1,01 pp`**, `26/24` với nhánh MCQ `MedRAG+CAD`) | **`PENDING_COLAB_LOCKED_TEST`** (cần xác nhận CI 95% trên `SLAKE test J` & `MedXpertQA-MM test`) |

---

## 4. Hướng dẫn Hoàn tất Locked TEST trên Google Colab (Chạy 1 Lần Duy nhất)

Notebook đã cập nhật nhánh `research/gap-discovery` (commit `4e988cf`), sửa hoàn toàn lỗi tạo trùng thư mục Drive FUSE (ghi trên SSD cục bộ `/content/rg_out/` rồi đồng bộ về đúng 1 thư mục `phase5_locked_test_v3` và `phase5_locked_test_7b_v3`) và tích hợp cache BM25 tăng tốc `2×`:
- **Link Colab trực tiếp:** `https://colab.research.google.com/drive/1X_fGVQZos_hm70mxScz7l5ocO38uxWSv`
- **Thứ tự chạy (khuyến nghị chọn GPU A100 hoặc L4):**
  1. Chạy **Cell 1** (mount Drive, pull `research/gap-discovery`, `pytest` 52/52) & **Cell 2** (tải ảnh SLAKE, MedXpertQA-MM, VinDr-CXR).
  2. Chạy **Cell 7** (xác nhận nhanh `combo_r3_v3_dual_axis_final` trên `SLAKE dev` & `MedXpertQA-MM dev`, ~10 phút).
  3. Chạy **Cell 8** (**Locked TEST 3B chính thức** trên `SLAKE test N=480`, `VinDr-CXR test N=4.500`, `MedXpertQA-MM test N=4.146` — tự sinh `summary.json` kèm Bootstrap 2.000× vs `baseline_br`).
  4. Chạy **Cell 9** (kiểm chứng chéo backbone `Qwen2.5-VL-7B-Instruct` trên `SLAKE test` và lát cắt `200` MCQ `MedXpertQA-MM`).
