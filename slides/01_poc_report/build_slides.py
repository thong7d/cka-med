"""Build the GVHD presentation (pptx, Google Slides compatible) from real PoC numbers."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

SLIDE_DIR = Path(__file__).resolve().parent
REPO_ROOT = SLIDE_DIR.parents[1]
OUT = SLIDE_DIR
IMG = OUT / "img"
IMG.mkdir(parents=True, exist_ok=True)

NAVY = RGBColor(0x14, 0x2B, 0x4D)
BLUE = RGBColor(0x2F, 0x6F, 0xDB)
RED = RGBColor(0xD6, 0x45, 0x45)
GREEN = RGBColor(0x2E, 0x9E, 0x6B)
GREY = RGBColor(0x5A, 0x64, 0x72)
LIGHT = RGBColor(0xEE, 0xF2, 0xF8)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = "Arial"

# ---------------------------------------------------------------- data (real)
rows = {
    (r["model_id"], r["scope"]): r
    for r in csv.DictReader(open(REPO_ROOT / "reports/phase_6/main_results.csv", encoding="utf-8"))
}


def g(model: str, key: str, scope: str = "full_test") -> float:
    return 100.0 * float(rows[(model, scope)][key])


# ---------------------------------------------------------------- charts
C_BLUE, C_RED, C_GREEN, C_GREY = "#2F6FDB", "#D64545", "#2E9E6B", "#9AA4B2"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13})


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.25)


# Chart 1: failure mode
models = ["B-N", "B-R", "B-P_v1", "B-F"]
labels = ["Không tri thức", "Thêm tri thức\n(raw)", "Prompt\nưu tiên ảnh", "Lọc từ khóa"]
fig, ax = plt.subplots(figsize=(9, 4.8))
w = 0.26
x = range(len(models))
for off, key, col, lab in [(-w, "acc_0_v", C_BLUE, "Không nhiễu"),
                           (0, "acc_irrel_v", C_GREY, "Nhiễu không liên quan"),
                           (w, "acc_near_v", C_RED, "Nhiễu gần chủ đề")]:
    vals = [g(m, key) for m in models]
    bars = ax.bar([i + off for i in x], vals, w, color=col, label=lab)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.0f}", ha="center", fontsize=10)
ax.set_xticks(list(x))
ax.set_xticklabels(labels)
ax.set_ylabel("Accuracy câu hỏi ảnh (%)")
style(ax)
ax.set_ylim(50, 100)
ax.legend(loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.13), fontsize=10)
fig.tight_layout()
fig.savefig(IMG / "c1_failure.png", dpi=170)
plt.close(fig)

# Chart 2: dependency on image + knowledge (J)
fig, ax = plt.subplots(figsize=(9, 4.8))
names = ["Chỉ câu hỏi\n(D-Q)", "Câu hỏi + tri thức\nkhông ảnh (D-K)", "Ảnh + câu hỏi\n(B-N)", "Ảnh + câu hỏi\n+ tri thức (B-R)"]
vals = [g("D-Q", "acc_help_j", "J_only_test"), g("D-K", "acc_help_j", "J_only_test"),
        g("B-N", "acc_help_j"), g("B-R", "acc_help_j")]
bars = ax.bar(names, vals, color=[C_GREY, C_GREY, C_BLUE, C_GREEN], width=0.55)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", fontsize=12, fontweight="bold")
ax.set_ylabel("Accuracy câu hỏi cần tri thức (%)")
style(ax)
fig.tight_layout()
fig.savefig(IMG / "c2_dependency.png", dpi=170)
plt.close(fig)

# Chart 3: SFT vs M-C
fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
cats = ["B-R\n(chưa train)", "B-S\n(SFT)", "M-C\n(đề xuất)"]
cfr = [g("B-R", "cfr_near_v"), g("B-S_seed42", "cfr_near_v"), g("M-C_lam05_seed42", "cfr_near_v")]
bars = axes[0].bar(cats, cfr, color=[C_RED, C_BLUE, C_GREEN], width=0.55)
for b, v in zip(bars, cfr):
    axes[0].text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.1f}%", ha="center", fontweight="bold")
axes[0].set_title("Tỉ lệ đổi đúng → sai (thấp hơn tốt hơn)", fontsize=12)
axes[0].spines[["top", "right"]].set_visible(False)
axes[0].set_ylim(0, 19)
acc = [g("B-N", "acc_0_v"), g("B-S_seed42", "acc_0_v"), g("M-C_lam05_seed42", "acc_0_v")]
cats2 = ["B-N\n(gốc)", "B-S\n(SFT)", "M-C\n(đề xuất)"]
bars = axes[1].bar(cats2, acc, color=[C_GREY, C_BLUE, C_GREEN], width=0.55)
for b, v in zip(bars, acc):
    axes[1].text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.1f}%", ha="center", fontweight="bold")
axes[1].set_title("Accuracy sạch (không nhiễu)", fontsize=12)
axes[1].spines[["top", "right"]].set_visible(False)
axes[1].set_ylim(70, 95)
fig.tight_layout()
fig.savefig(IMG / "c3_sft_vs_mc.png", dpi=170)
plt.close(fig)

# Chart 4: data sizes
fig, ax = plt.subplots(figsize=(7, 4.4))
splits = ["train", "dev", "test"]
vg = [360, 70, 115]
jg = [160, 35, 45]
ax.bar(splits, vg, color=C_BLUE, label="V – câu hỏi ảnh", width=0.5)
ax.bar(splits, jg, bottom=vg, color=C_GREEN, label="J – ảnh + tri thức", width=0.5)
for i, (a, b) in enumerate(zip(vg, jg)):
    ax.text(i, a + b + 8, f"{a + b} nhóm", ha="center", fontweight="bold")
ax.set_ylim(0, 600)
ax.set_ylabel("Số nhóm câu hỏi")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(IMG / "c4_data.png", dpi=170)
plt.close(fig)

# ---------------------------------------------------------------- pptx helpers
prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]
SW, SH = prs.slide_width, prs.slide_height


def text(slide, x, y, w, h, s, size=18, bold=False, color=NAVY, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    lines = s.split("\n")
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        r = p.add_run()
        r.text = line
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.rgb = color
        r.font.name = FONT
    return tb


def box(slide, x, y, w, h, s, fill=BLUE, color=WHITE, size=16, bold=True, shape=MSO_SHAPE.ROUNDED_RECTANGLE):
    sh = slide.shapes.add_shape(shape, x, y, w, h)
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    sh.line.fill.background()
    tf = sh.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for i, line in enumerate(s.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = line
        r.font.size = Pt(size if i == 0 else size - 3)
        r.font.bold = bold if i == 0 else False
        r.font.color.rgb = color
        r.font.name = FONT
    return sh


def arrow(slide, x, y, w=Inches(0.4), h=Inches(0.4)):
    a = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, x, y, w, h)
    a.fill.solid()
    a.fill.fore_color.rgb = GREY
    a.line.fill.background()
    return a


def new_slide(title, notes=""):
    s = prs.slides.add_slide(BLANK)
    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, SW, Inches(1.0))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()
    text(s, Inches(0.5), Inches(0.1), Inches(12.3), Inches(0.8), title, size=28, bold=True,
         color=WHITE, anchor=MSO_ANCHOR.MIDDLE)
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


def takeaway(slide, s, color=BLUE):
    box(slide, Inches(0.5), Inches(6.45), Inches(12.33), Inches(0.75), s, fill=color, size=18)


# ---------------------------------------------------------------- slides
# 1. Title
s = prs.slides.add_slide(BLANK)
bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, SW, SH)
bg.fill.solid()
bg.fill.fore_color.rgb = NAVY
bg.line.fill.background()
text(s, Inches(0.8), Inches(1.6), Inches(11.7), Inches(1.0), "CKA-MedVQA", size=54, bold=True, color=WHITE)
text(s, Inches(0.8), Inches(2.8), Inches(11.7), Inches(1.2),
     "Báo cáo Proof of Concept\nTri thức ngoài có làm VLM trả lời sai trên ảnh y tế?", size=26, color=WHITE)
text(s, Inches(0.8), Inches(5.0), Inches(11.7), Inches(1.4),
     "Thành viên: [Họ tên thành viên 1]  •  [Họ tên thành viên 2]\nGVHD: [Họ tên GVHD]   |   Khóa luận tốt nghiệp",
     size=20, color=RGBColor(0xC9, 0xD6, 0xEA))
s.notes_slide.notes_text_frame.text = "Giới thiệu nhóm và mục đích buổi báo cáo: trình bày kết quả PoC tuần vừa rồi."

# 2. Context
s = new_slide("Bối cảnh: tri thức đúng chưa chắc đúng với ảnh này")
box(s, Inches(0.6), Inches(1.5), Inches(3.2), Inches(1.5), "Ảnh y tế\n+ câu hỏi", fill=BLUE, size=22)
text(s, Inches(3.9), Inches(1.95), Inches(0.6), Inches(0.6), "+", size=36, bold=True, color=GREY, align=PP_ALIGN.CENTER)
box(s, Inches(4.6), Inches(1.5), Inches(3.2), Inches(1.5), "Tri thức ngoài\n(Knowledge Graph)", fill=GREY, size=22)
arrow(s, Inches(7.95), Inches(1.95), Inches(0.7), Inches(0.6))
box(s, Inches(8.8), Inches(1.5), Inches(3.9), Inches(1.5), "VLM trả lời", fill=NAVY, size=22)
box(s, Inches(0.6), Inches(3.5), Inches(5.9), Inches(2.6),
    "Mong đợi\nTri thức hỗ trợ khi ảnh chưa đủ", fill=GREEN, size=24)
box(s, Inches(6.8), Inches(3.5), Inches(5.9), Inches(2.6),
    "Rủi ro\nTri thức \"gần chủ đề\" kéo mô hình\nđổi đáp án đúng thành sai", fill=RED, size=24)
takeaway(s, "Câu hỏi PoC: tri thức ngoài giúp hay hại, và có sửa được không?")

# 3. Objectives
s = new_slide("3 câu hỏi cần trả lời trong PoC")
for i, (t, d, col) in enumerate([
    ("1. Có hại không?", "Thêm tri thức có làm\nđáp án đúng thành sai?", RED),
    ("2. Có ích không?", "Câu hỏi cần ảnh + tri thức:\ntri thức có giúp thật?", GREEN),
    ("3. Sửa được không?", "Loss mới (M-C) có hơn\nSFT cùng dữ liệu?", BLUE),
]):
    x = Inches(0.6 + i * 4.15)
    box(s, x, Inches(1.6), Inches(3.9), Inches(1.0), t, fill=col, size=24)
    box(s, x, Inches(2.7), Inches(3.9), Inches(2.3), d, fill=LIGHT, color=NAVY, size=20, bold=False)
text(s, Inches(0.6), Inches(5.3), Inches(12), Inches(0.8),
     "Chấp nhận kết quả âm. Không có bác sĩ review → chỉ kết luận trên benchmark, không kết luận lâm sàng.",
     size=18, color=GREY)
takeaway(s, "Đầu ra: một quyết định có căn cứ về hướng khóa luận + code tái lập được")

# 4. Architecture
s = new_slide("Kiến trúc pipeline (end-to-end, tái lập được)")
stages = [
    ("Dữ liệu", "SLAKE (EN)\n+ KG đi kèm"),
    ("Kiểm toán", "Dedup ảnh\nSHA-256 + dHash"),
    ("Tạo ngữ cảnh", "K0 • Khelp\nKirrel • Knear"),
    ("Huấn luyện", "Qwen2.5-VL-3B\nLoRA, đóng băng ViT"),
    ("Đánh giá", "Bootstrap 2.000×\ntheo ảnh"),
]
bw, gap = Inches(2.15), Inches(0.35)
x0 = Inches(0.55)
for i, (t, d) in enumerate(stages):
    x = x0 + i * (bw + gap)
    box(s, x, Inches(1.7), bw, Inches(1.9), f"{t}\n{d}", fill=[NAVY, BLUE, BLUE, GREEN, NAVY][i], size=19)
    if i < len(stages) - 1:
        arrow(s, x + bw + Inches(0.02), Inches(2.45), Inches(0.3), Inches(0.4))
box(s, Inches(0.55), Inches(4.0), Inches(6.0), Inches(1.0), "Chống rò rỉ: nhãn/triple/location không vào prompt\n(guard trong code + unit test)",
    fill=LIGHT, color=NAVY, size=16, bold=False)
box(s, Inches(6.8), Inches(4.0), Inches(6.0), Inches(1.0), "Chạy trên Modal GPU L4 • 0 USD phát sinh\nRaw predictions + hash + manifest",
    fill=LIGHT, color=NAVY, size=16, bold=False)
text(s, Inches(0.55), Inches(5.25), Inches(12.2), Inches(0.9),
     "Giao thức khóa trước khi chạy test (protocol_v1): chọn mô hình chỉ trên dev, không tune sau khi xem test.",
     size=17, color=GREY)
takeaway(s, "7 phase P0–P7 • 12 unit test • audit dữ liệu PASS (2.355 bản ghi, 0 lỗi)")

# 5. Data
s = new_slide("Dữ liệu: SLAKE tiếng Anh, tách 2 loại câu hỏi")
s.shapes.add_picture(str(IMG / "c4_data.png"), Inches(0.5), Inches(1.3), width=Inches(6.6))
box(s, Inches(7.4), Inches(1.5), Inches(5.4), Inches(1.5), "V – Câu hỏi thị giác (yes/no)\nVD: \"Ảnh có chứa gan không?\"", fill=BLUE, size=18)
box(s, Inches(7.4), Inches(3.2), Inches(5.4), Inches(1.5), "J – Cần ảnh + tri thức\nVD: \"Cơ quan này có chức năng gì?\"", fill=GREEN, size=18)
text(s, Inches(7.4), Inches(4.9), Inches(5.4), Inches(1.4),
     "Test: 160 nhóm • 63 ảnh\n(112 nhóm là ảnh ngực, 30 ảnh)\nLoại 6.248 bản ghi (trùng ảnh, câu điều trị, lộ tên cơ quan…)",
     size=16, color=GREY)
takeaway(s, "Không tạo nhãn y khoa mới • giữ nguyên nhãn gốc của SLAKE")

# 6. Finding 1
s = new_slide("Phát hiện 1: tri thức ngoài làm mô hình sai thật")
s.shapes.add_picture(str(IMG / "c1_failure.png"), Inches(0.5), Inches(1.2), width=Inches(8.2))
box(s, Inches(9.0), Inches(1.6), Inches(3.8), Inches(1.5), f"−{g('B-N','acc_0_v')-g('B-R','acc_near_v'):.1f} điểm %\nkhi thêm tri thức gần chủ đề", fill=RED, size=22)
box(s, Inches(9.0), Inches(3.3), Inches(3.8), Inches(1.5), f"{g('B-R','cfr_near_v'):.1f}%\nđáp án đúng bị đổi thành sai", fill=RED, size=22)
text(s, Inches(9.0), Inches(5.0), Inches(3.8), Inches(1.3),
     "Prompt và lọc từ khóa\nkhông xử lý được\ntri thức gần chủ đề", size=16, color=GREY)
takeaway(s, "Failure mode có thật; baseline rẻ (prompt, lọc từ khóa) không đủ", RED)

# 7. Finding 2
s = new_slide("Phát hiện 2: câu hỏi J cần cả ảnh lẫn tri thức")
s.shapes.add_picture(str(IMG / "c2_dependency.png"), Inches(0.5), Inches(1.2), width=Inches(8.2))
box(s, Inches(9.0), Inches(1.6), Inches(3.8), Inches(1.5), "Thiếu ảnh:\nchỉ đạt 29–49%", fill=GREY, size=22)
box(s, Inches(9.0), Inches(3.3), Inches(3.8), Inches(1.5), f"Đủ ảnh + tri thức:\n{g('B-R','acc_help_j'):.1f}%", fill=GREEN, size=22)
text(s, Inches(9.0), Inches(5.0), Inches(3.8), Inches(1.3),
     "Tri thức đúng ngữ cảnh\ncó ích (+4–7 điểm %),\ncỡ mẫu J nhỏ (45 nhóm)", size=16, color=GREY)
takeaway(s, "Bộ J hợp lệ: không giải được nếu thiếu ảnh hoặc thiếu tri thức", GREEN)

# 8. Method result
s = new_slide("Phát hiện 3: SFT cùng dữ liệu đã sửa gần hết, M-C không hơn")
s.shapes.add_picture(str(IMG / "c3_sft_vs_mc.png"), Inches(0.4), Inches(1.2), width=Inches(8.6))
box(s, Inches(9.2), Inches(1.6), Inches(3.6), Inches(1.4), "M-C − SFT = 0,0\ntrên mọi chỉ số chính", fill=NAVY, size=22)
box(s, Inches(9.2), Inches(3.2), Inches(3.6), Inches(1.4), "CI 95%: [0 ; 0]\n(2 seed, 2.000 bootstrap)", fill=LIGHT, color=NAVY, size=18, bold=False)
text(s, Inches(9.2), Inches(4.8), Inches(3.6), Inches(1.5),
     "Đổi lại: SFT giảm\naccuracy sạch\n88,7% → 84,3%", size=16, color=GREY)
takeaway(s, "Giả thuyết \"M-C hơn SFT\" bị bác bỏ (REFUTE) – kết quả âm hợp lệ", NAVY)

# 9. Decision
s = new_slide("Kết luận và hướng đi tiếp theo")
box(s, Inches(0.6), Inches(1.4), Inches(5.9), Inches(0.9), "Quyết định: GO – benchmark / phân tích", fill=GREEN, size=22)
for i, t in enumerate([
    "Bỏ claim \"loss mới hơn SFT\"",
    "Tập trung vào giao thức đánh giá\nvà phân loại lỗi do tri thức",
    "Xin dữ liệu CXR có nhãn chuyên gia\n(VinDr-CXR) + bác sĩ review",
    "Thử nguồn tri thức/quy tắc chưa thấy\ntrong huấn luyện",
]):
    box(s, Inches(0.6), Inches(2.5 + i * 0.95), Inches(5.9), Inches(0.85), t, fill=LIGHT, color=NAVY, size=16, bold=False)
box(s, Inches(6.9), Inches(1.4), Inches(5.9), Inches(0.9), "Giới hạn", fill=RED, size=22)
for i, t in enumerate([
    "Chưa có bác sĩ kiểm định",
    "J nhỏ (45 nhóm), 63 ảnh → CI rộng",
    "Tri thức là gói có kiểm soát,\nchưa phải RAG thực tế",
    "Một backbone (Qwen2.5-VL-3B)",
]):
    box(s, Inches(6.9), Inches(2.5 + i * 0.95), Inches(5.9), Inches(0.85), t, fill=LIGHT, color=NAVY, size=16, bold=False)
takeaway(s, "Chi phí thực tế: 4,48 USD credit miễn phí • 0 USD thanh toán • tái lập 15/15 mẫu")

# 10. Thanks
s = prs.slides.add_slide(BLANK)
bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, SW, SH)
bg.fill.solid()
bg.fill.fore_color.rgb = NAVY
bg.line.fill.background()
text(s, Inches(0.8), Inches(2.4), Inches(11.7), Inches(1.5), "Thank You", size=66, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
text(s, Inches(0.8), Inches(4.2), Inches(11.7), Inches(1.0), "Q & A\ngithub.com/thong7d/cka-med", size=24,
     color=RGBColor(0xC9, 0xD6, 0xEA), align=PP_ALIGN.CENTER)

prs.save(OUT / "CKA_MedVQA_PoC_GVHD.pptx")
print("saved")
