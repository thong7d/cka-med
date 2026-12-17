"""Build the Adaptive Knowledge Gate presentation (.pptx + .pdf + 4 high-DPI PNG charts).

Zero external pptx/matplotlib dependencies required:
  - Charts rendered at 2x supersampling with Pillow + Windows Arial TrueType fonts.
  - Native editable .pptx built from the validated OpenXML container in slides/CKA_MedVQA_PoC_GVHD.pptx.
  - Matching vector .pdf built with ReportLab + Arial Unicode for instant preview/projection.
"""

from __future__ import annotations

from html import escape
from pathlib import Path
import zipfile

from PIL import Image, ImageDraw, ImageFont
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas


SLIDE_DIR = Path(__file__).resolve().parent
REPO_ROOT = SLIDE_DIR.parents[1]
OUT_DIR = SLIDE_DIR
IMG_DIR = OUT_DIR / "img"
IMG_DIR.mkdir(parents=True, exist_ok=True)

TEMPLATE_PPTX = REPO_ROOT / "slides" / "01_poc_report" / "CKA_MedVQA_PoC_GVHD.pptx"
OUT_PPTX = OUT_DIR / "CKA_MedVQA_AdaptiveGate_GVHD.pptx"
OUT_PDF = OUT_DIR / "CKA_MedVQA_AdaptiveGate_GVHD.pdf"

# Colors (matching CKA_MedVQA_PoC_GVHD.pptx palette)
NAVY = "142B4D"
BLUE = "2F6FDB"
RED = "D64545"
GREEN = "2E9E6B"
AMBER = "D9822B"
GREY = "5A6472"
MUTED = "9AA4B2"
LIGHT = "EEF2F8"
LIGHT_GREEN = "E8F6EF"
LIGHT_RED = "FDECEC"
WHITE = "FFFFFF"

FONT_REG_PATH = "C:/Windows/Fonts/arial.ttf"
FONT_BOLD_PATH = "C:/Windows/Fonts/arialbd.ttf"


def _rgb(hex_str: str) -> tuple[int, int, int]:
    h = hex_str.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT_BOLD_PATH if bold else FONT_REG_PATH, size)


# ============================================================================
# 1. HIGH-DPI CHARTS (2x supersampling -> downsampled LANCZOS for crisp AA)
# ============================================================================

def _new_canvas(w: int, h: int) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    im = Image.new("RGB", (w * 2, h * 2), _rgb(WHITE))
    return im, ImageDraw.Draw(im)


def _save_canvas(im: Image.Image, path: Path, w: int, h: int) -> None:
    out = im.resize((w, h), Image.Resampling.LANCZOS)
    out.save(path, format="PNG", optimize=True)


def _draw_centered(draw: ImageDraw.ImageDraw, cx: float, y: float, text: str, font, fill) -> None:
    lines = text.split("\n")
    cur_y = y
    for ln in lines:
        bbox = draw.textbbox((0, 0), ln, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        draw.text((cx - tw / 2, cur_y), ln, font=font, fill=fill)
        cur_y += th + 8


def build_chart_1_dev_ablation(path: Path) -> None:
    """Chart 1: Dev ablation progression (Acc_near vs CFR_near)."""
    W, H = 960, 520
    im, d = _new_canvas(W, H)
    f_title = _font(32, bold=True)
    f_axis = _font(24, bold=False)
    f_val = _font(25, bold=True)
    f_leg = _font(24, bold=False)

    _draw_centered(d, W, 20, "Chuỗi Ablation trên tập dev (Colab T4, float16)", f_title, _rgb(NAVY))

    # Legend
    d.rounded_rectangle((420, 86, 462, 114), radius=6, fill=_rgb(BLUE))
    d.text((476, 85), "Acc_near(V) (%) ↑ cao tốt", font=f_leg, fill=_rgb(NAVY))
    d.rounded_rectangle((980, 86, 1022, 114), radius=6, fill=_rgb(RED))
    d.text((1036, 85), "CFR_near (%) ↓ thấp tốt", font=f_leg, fill=_rgb(NAVY))

    x0, y0, x1, y1 = 150, 160, 1840, 860
    # Gridlines 0..90%
    for val in (0, 20, 40, 60, 80):
        yy = y1 - (val / 90.0) * (y1 - y0)
        d.line((x0, yy, x1, yy), fill=(225, 230, 238), width=2)
        lbl = f"{val}%"
        bb = d.textbbox((0, 0), lbl, font=f_axis)
        d.text((x0 - (bb[2] - bb[0]) - 18, yy - 14), lbl, font=f_axis, fill=_rgb(GREY))
    d.line((x0, y1, x1, y1), fill=_rgb(GREY), width=3)

    items = [
        ("B-R\n(Chèn KG thô)", 71.43, 16.36),
        ("B-F\n(Lọc từ khóa)", 72.86, 12.73),
        ("AG: Chỉ\nEntropy Gate", 71.43, 14.55),
        ("AG: +VFilter 0.55\n& α=0.5", 72.86, 10.91),
        ("AG-Strict\n(VFilter 0.65, α=1.0)", 77.14, 3.64),
    ]
    step = (x1 - x0) / len(items)
    bw = 92
    for i, (lab, acc, cfr) in enumerate(items):
        cx = x0 + step * (i + 0.5)
        # Acc bar
        h_acc = (acc / 90.0) * (y1 - y0)
        col_acc = _rgb(GREEN if i == 4 else BLUE)
        d.rounded_rectangle((cx - bw - 8, y1 - h_acc, cx - 8, y1), radius=8, fill=col_acc)
        _draw_centered(d, cx - bw / 2 - 8, y1 - h_acc - 36, f"{acc:.1f}%", f_val, col_acc)
        # CFR bar
        h_cfr = (cfr / 90.0) * (y1 - y0)
        d.rounded_rectangle((cx + 8, y1 - h_cfr, cx + bw + 8, y1), radius=8, fill=_rgb(RED))
        _draw_centered(d, cx + bw / 2 + 8, y1 - h_cfr - 36, f"{cfr:.2f}%", f_val, _rgb(RED))
        # X label
        _draw_centered(d, cx, y1 + 20, lab, _font(23, bold=(i == 4)), _rgb(NAVY if i == 4 else GREY))

    _save_canvas(im, path, W, H)


def build_chart_2_test_main(path: Path) -> None:
    """Chart 2: Official Test comparison across B-N, B-R, B-F, AG (T4 fp16)."""
    W, H = 960, 520
    im, d = _new_canvas(W, H)
    f_title = _font(32, bold=True)
    f_axis = _font(24)
    f_val = _font(24, bold=True)
    f_leg = _font(23)

    _draw_centered(d, W, 18, "Kết quả chính thức trên tập test (N=480, cùng T4 float16)", f_title, _rgb(NAVY))

    series = [
        ("Acc_0(V) sạch", BLUE),
        ("Acc_near(V) nhiễu gần", RED),
        ("Acc_help(J) cần KG", GREEN),
    ]
    lx = 310
    for name, col in series:
        d.rounded_rectangle((lx, 84, lx + 38, 110), radius=6, fill=_rgb(col))
        d.text((lx + 50, 82), name, font=f_leg, fill=_rgb(NAVY))
        lx += 450

    x0, y0, x1, y1 = 150, 155, 1840, 860
    for val in (50, 60, 70, 80, 90, 100):
        yy = y1 - ((val - 50) / 50.0) * (y1 - y0)
        d.line((x0, yy, x1, yy), fill=(225, 230, 238), width=2)
        lbl = f"{val}%"
        bb = d.textbbox((0, 0), lbl, font=f_axis)
        d.text((x0 - (bb[2] - bb[0]) - 18, yy - 14), lbl, font=f_axis, fill=_rgb(GREY))
    d.line((x0, y1, x1, y1), fill=_rgb(GREY), width=3)

    models = [
        ("B-N\n(Không KG)", 86.96, 86.96, 68.89),
        ("B-R\n(Chèn KG thô)", 86.96, 75.65, 77.78),
        ("B-F\n(Lọc từ khóa)", 86.96, 76.52, 71.11),
        ("AG (Đề xuất)\nTraining-free", 86.96, 86.09, 77.78),
    ]
    step = (x1 - x0) / len(models)
    bw = 86
    for i, (mname, a0, anear, ahelp) in enumerate(models):
        cx = x0 + step * (i + 0.5)
        for j, (v, col) in enumerate([(a0, BLUE), (anear, RED), (ahelp, GREEN)]):
            bx = cx + (j - 1.5) * (bw + 10) + 5
            hh = ((v - 50.0) / 50.0) * (y1 - y0)
            d.rounded_rectangle((bx, y1 - hh, bx + bw, y1), radius=8, fill=_rgb(col))
            _draw_centered(d, bx + bw / 2, y1 - hh - 34, f"{v:.1f}", f_val, _rgb(col))
        _draw_centered(d, cx, y1 + 22, mname, _font(25, bold=(i == 3)), _rgb(NAVY if i == 3 else GREY))

    _save_canvas(im, path, W, H)


def build_chart_3_bootstrap_funnel(path: Path) -> None:
    """Chart 3: Left = Paired Bootstrap 95% CIs (AG - B-R); Right = V:Knear Gate Funnel."""
    W, H = 980, 500
    im, d = _new_canvas(W, H)
    f_title = _font(29, bold=True)
    f_lbl = _font(24, bold=True)
    f_sub = _font(22)

    # Left panel: Forest plot
    _draw_centered(d, 480, 22, "Hiệu số cặp AG − B-R (95% CI, 2.000×)", f_title, _rgb(NAVY))
    px0, px1 = 275, 895
    py0, py1 = 145, 835

    def map_x(val_pp: float) -> float:
        # range -28 to +26
        return px0 + ((val_pp + 28.0) / 54.0) * (px1 - px0)

    for tick in (-20, -10, 0, 10, 20):
        tx = map_x(tick)
        d.line((tx, py0, tx, py1), fill=(210, 218, 228) if tick != 0 else _rgb(NAVY), width=2 if tick != 0 else 4)
        _draw_centered(d, tx, py1 + 16, f"{tick:+d} pp" if tick != 0 else "0", f_sub, _rgb(GREY))

    deltas = [
        ("ΔAcc_irrel(V)", +13.91, +6.72, +20.16, GREEN),
        ("ΔAcc_near(V)", +10.43, +3.45, +17.17, GREEN),
        ("ΔCFR_near(V)", -13.00, -21.60, -4.67, BLUE),
        ("ΔCFR_irrel(V)", -18.00, -24.55, -11.46, BLUE),
        ("ΔKUG(J)", 0.00, 0.00, 0.00, GREY),
    ]
    row_h = (py1 - py0) / len(deltas)
    for i, (name, pt, lo, hi, col) in enumerate(deltas):
        cy = py0 + row_h * (i + 0.55)
        bb = d.textbbox((0, 0), name, font=f_lbl)
        d.text((px0 - (bb[2] - bb[0]) - 18, cy - 15), name, font=f_lbl, fill=_rgb(NAVY))
        x_lo, x_hi, x_pt = map_x(lo), map_x(hi), map_x(pt)
        d.line((x_lo, cy, x_hi, cy), fill=_rgb(col), width=8)
        d.line((x_lo, cy - 13, x_lo, cy + 13), fill=_rgb(col), width=5)
        d.line((x_hi, cy - 13, x_hi, cy + 13), fill=_rgb(col), width=5)
        d.ellipse((x_pt - 12, cy - 12, x_pt + 12, cy + 12), fill=_rgb(col))
        txt = f"{pt:+.1f} [{lo:+.1f}; {hi:+.1f}]"
        tbb = d.textbbox((0, 0), txt, font=_font(20, bold=True))
        tw = tbb[2] - tbb[0]
        tx = max(px0 + 6, min(px1 - tw - 6, (x_lo + x_hi) / 2 - tw / 2))
        if pt == 0.0:
            tx = x_pt + 18
        d.rectangle((tx - 4, cy - 46, tx + tw + 4, cy - 18), fill=_rgb(WHITE))
        d.text((tx, cy - 45), txt, font=_font(20, bold=True), fill=_rgb(col))

    # Divider
    d.line((985, 40, 985, 920), fill=(220, 226, 236), width=3)

    # Right panel: Gate Audit breakdown on V:Knear (115 test samples)
    _draw_centered(d, 1470, 22, "Giải phẫu 115 mẫu V:Knear (gate_audit)", f_title, _rgb(NAVY))
    stages = [
        ("Tầng 1: Entropy Gate bỏ qua K", "15 / 115 mẫu (13,0%) — tự tin cao từ ảnh", BLUE),
        ("Tầng 2: Visual Premise Filter chặn sạch", "76 / 115 mẫu (66,1%) — loại hết dòng Knear", GREEN),
        ("Tầng 3: Contrastive Decoding (α=1.0)", "24 / 115 mẫu (20,9%) — khử thiên lệch text", AMBER),
        ("Kết quả cuối cùng trên V:Knear", "CFR_near = 2,00%  •  Acc_near = 86,09%", NAVY),
    ]
    sy = 135
    for idx, (st_title, st_desc, col) in enumerate(stages):
        bx0, bx1 = 1040, 1900
        by0, by1 = sy, sy + 145
        d.rounded_rectangle((bx0, by0, bx1, by1), radius=18, fill=_rgb(LIGHT if idx < 3 else col))
        d.rounded_rectangle((bx0, by0, bx0 + 18, by1), radius=8, fill=_rgb(col))
        d.text((bx0 + 38, by0 + 24), st_title, font=_font(25, bold=True), fill=_rgb(WHITE if idx == 3 else NAVY))
        d.text((bx0 + 38, by0 + 76), st_desc, font=_font(23), fill=_rgb(LIGHT if idx == 3 else GREY))
        if idx < 3:
            cx_arr = (bx0 + bx1) / 2
            d.polygon([(cx_arr - 16, by1 + 8), (cx_arr + 16, by1 + 8), (cx_arr, by1 + 32)], fill=_rgb(GREY))
        sy += 190

    _save_canvas(im, path, W, H)


def build_chart_4_tradeoff(path: Path) -> None:
    """Chart 4: Left = False Negatives FN_near (safety); Right = Inference Latency ms/sample."""
    W, H = 960, 480
    im, d = _new_canvas(W, H)
    f_title = _font(29, bold=True)
    f_val = _font(27, bold=True)
    f_lbl = _font(24, bold=False)

    # Left subplot: FN_near
    _draw_centered(d, 460, 24, "Số ca Âm tính giả FN_near ↓ (ít bỏ sót hơn)", f_title, _rgb(NAVY))
    lx0, ly0, lx1, ly1 = 110, 140, 850, 790
    for val in (0, 5, 10, 15):
        yy = ly1 - (val / 16.0) * (ly1 - ly0)
        d.line((lx0, yy, lx1, yy), fill=(225, 230, 238), width=2)
        d.text((lx0 - 52, yy - 14), str(val), font=f_lbl, fill=_rgb(GREY))
    d.line((lx0, ly1, lx1, ly1), fill=_rgb(GREY), width=3)

    fn_bars = [
        ("B-N\n(Gốc sạch)", 5, BLUE),
        ("B-R\n(KG thô)", 8, AMBER),
        ("SFT (B-S)\n(L4 ref)", 14, RED),
        ("AG\n(Đề xuất)", 5, GREEN),
    ]
    step_l = (lx1 - lx0) / len(fn_bars)
    for i, (lab, v, col) in enumerate(fn_bars):
        cx = lx0 + step_l * (i + 0.5)
        hh = (v / 16.0) * (ly1 - ly0)
        d.rounded_rectangle((cx - 52, ly1 - hh, cx + 52, ly1), radius=10, fill=_rgb(col))
        _draw_centered(d, cx, ly1 - hh - 40, f"{v} ca", f_val, _rgb(col))
        _draw_centered(d, cx, ly1 + 20, lab, _font(23, bold=(i == 3)), _rgb(NAVY if i == 3 else GREY))

    # Right subplot: Latency ms
    _draw_centered(d, 1440, 24, "Độ trễ suy luận trung bình (ms/mẫu, T4)", f_title, _rgb(NAVY))
    rx0, ry0, rx1, ry1 = 1100, 140, 1830, 790
    for val in (0, 400, 800, 1200, 1600):
        yy = ry1 - (val / 1600.0) * (ry1 - ry0)
        d.line((rx0, yy, rx1, yy), fill=(225, 230, 238), width=2)
        bb = d.textbbox((0, 0), str(val), font=f_lbl)
        d.text((rx0 - (bb[2] - bb[0]) - 16, yy - 14), str(val), font=f_lbl, fill=_rgb(GREY))
    d.line((rx0, ry1, rx1, ry1), fill=_rgb(GREY), width=3)

    lat_bars = [
        ("B-R\n(1 lượt forward)", 583.3, BLUE),
        ("AG hiện tại\n(VLM filter, ×2.14)", 1248.2, AMBER),
        ("Fast-AG (Kế tiếp)\n(BiomedCLIP, mục tiêu)", 650.0, GREEN),
    ]
    step_r = (rx1 - rx0) / len(lat_bars)
    for i, (lab, v, col) in enumerate(lat_bars):
        cx = rx0 + step_r * (i + 0.5)
        hh = (v / 1600.0) * (ry1 - ry0)
        d.rounded_rectangle((cx - 64, ry1 - hh, cx + 64, ry1), radius=10, fill=_rgb(col))
        tag = f"~{v:.0f} ms" if i == 2 else f"{v:.0f} ms"
        _draw_centered(d, cx, ry1 - hh - 40, tag, f_val, _rgb(col))
        _draw_centered(d, cx, ry1 + 20, lab, _font(22, bold=(i == 1)), _rgb(NAVY if i == 1 else GREY))

    _save_canvas(im, path, W, H)


# ============================================================================
# 2. UNIFIED SLIDE SCENE GRAPH -> BOTH OPENXML (.pptx) AND VECTOR (.pdf)
# ============================================================================

EMU_PER_IN = 914400
PT_PER_IN = 72.0
SW_IN, SH_IN = 13.333, 7.5


class SlideBuilder:
    def __init__(self, title: str | None = None, notes: str = "", dark_bg: bool = False) -> None:
        self.title = title
        self.notes = notes
        self.dark_bg = dark_bg
        self.items: list[dict] = []
        if dark_bg:
            self.add_rect(0, 0, SW_IN, SH_IN, fill=NAVY)
        elif title:
            self.add_rect(0, 0, SW_IN, 0.98, fill=NAVY)
            self.add_text(0.5, 0.12, 12.33, 0.74, title, size=26, bold=True, color=WHITE, valign="ctr")

    def add_rect(self, x: float, y: float, w: float, h: float, fill: str, rounded: bool = False) -> None:
        self.items.append({"kind": "rect", "x": x, "y": y, "w": w, "h": h, "fill": fill, "rounded": rounded})

    def add_box(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        text: str,
        *,
        fill: str = BLUE,
        color: str = WHITE,
        size: int = 17,
        sub_size: int | None = None,
        bold_first: bool = True,
        align: str = "ctr",
        rounded: bool = True,
    ) -> None:
        self.items.append(
            {
                "kind": "box",
                "x": x,
                "y": y,
                "w": w,
                "h": h,
                "text": text,
                "fill": fill,
                "color": color,
                "size": size,
                "sub_size": sub_size if sub_size is not None else max(12, size - 3),
                "bold_first": bold_first,
                "align": align,
                "rounded": rounded,
            }
        )

    def add_text(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        text: str,
        *,
        size: int = 17,
        bold: bool = False,
        color: str = NAVY,
        align: str = "l",
        valign: str = "t",
    ) -> None:
        self.items.append(
            {
                "kind": "text",
                "x": x,
                "y": y,
                "w": w,
                "h": h,
                "text": text,
                "size": size,
                "bold": bold,
                "color": color,
                "align": align,
                "valign": valign,
            }
        )

    def add_arrow(self, x: float, y: float, w: float = 0.36, h: float = 0.36, fill: str = GREY) -> None:
        self.items.append({"kind": "arrow", "x": x, "y": y, "w": w, "h": h, "fill": fill})

    def add_image(self, img_path: Path, media_name: str, x: float, y: float, w: float, h: float) -> None:
        self.items.append(
            {"kind": "image", "path": img_path, "media_name": media_name, "x": x, "y": y, "w": w, "h": h}
        )

    def takeaway(self, text: str, fill: str = NAVY) -> None:
        self.add_box(0.5, 6.48, 12.33, 0.72, text, fill=fill, color=WHITE, size=17, bold_first=True)


def _emu(inches: float) -> int:
    return int(round(inches * EMU_PER_IN))


def _slide_to_xml(sb: SlideBuilder) -> tuple[str, str | None, str | None]:
    """Return (slide_xml, image_media_name_or_None, notes_text)."""
    shapes_xml: list[str] = []
    sid = 2
    img_media: str | None = None

    for it in sb.items:
        x, y, w, h = _emu(it["x"]), _emu(it["y"]), _emu(it["w"]), _emu(it["h"])
        kind = it["kind"]
        if kind == "rect":
            geom = "roundRect" if it["rounded"] else "rect"
            shapes_xml.append(
                f'<p:sp><p:nvSpPr><p:cNvPr id="{sid}" name="Shape {sid}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>'
                f'<p:spPr><a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{w}" cy="{h}"/></a:xfrm>'
                f'<a:prstGeom prst="{geom}"><a:avLst/></a:prstGeom>'
                f'<a:solidFill><a:srgbClr val="{it["fill"]}"/></a:solidFill><a:ln><a:noFill/></a:ln></p:spPr>'
                f'<p:txBody><a:bodyPr rtlCol="0" anchor="ctr"/><a:lstStyle/><a:p><a:endParaRPr/></a:p></p:txBody></p:sp>'
            )
        elif kind == "arrow":
            shapes_xml.append(
                f'<p:sp><p:nvSpPr><p:cNvPr id="{sid}" name="Arrow {sid}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>'
                f'<p:spPr><a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{w}" cy="{h}"/></a:xfrm>'
                f'<a:prstGeom prst="rightArrow"><a:avLst/></a:prstGeom>'
                f'<a:solidFill><a:srgbClr val="{it["fill"]}"/></a:solidFill><a:ln><a:noFill/></a:ln></p:spPr>'
                f'<p:txBody><a:bodyPr/><a:lstStyle/><a:p><a:endParaRPr/></a:p></p:txBody></p:sp>'
            )
        elif kind == "box":
            geom = "roundRect" if it["rounded"] else "rect"
            paras = []
            for idx, ln in enumerate(it["text"].split("\n")):
                sz = int((it["size"] if idx == 0 else it["sub_size"]) * 100)
                b_attr = ' b="1"' if (idx == 0 and it["bold_first"]) else ""
                paras.append(
                    f'<a:p><a:pPr algn="{it["align"]}"/><a:r>'
                    f'<a:rPr sz="{sz}"{b_attr}><a:solidFill><a:srgbClr val="{it["color"]}"/></a:solidFill>'
                    f'<a:latin typeface="Arial"/><a:cs typeface="Arial"/></a:rPr>'
                    f'<a:t>{escape(ln)}</a:t></a:r></a:p>'
                )
            shapes_xml.append(
                f'<p:sp><p:nvSpPr><p:cNvPr id="{sid}" name="Box {sid}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>'
                f'<p:spPr><a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{w}" cy="{h}"/></a:xfrm>'
                f'<a:prstGeom prst="{geom}"><a:avLst/></a:prstGeom>'
                f'<a:solidFill><a:srgbClr val="{it["fill"]}"/></a:solidFill><a:ln><a:noFill/></a:ln></p:spPr>'
                f'<p:txBody><a:bodyPr wrap="square" lIns="109728" rIns="109728" tIns="68580" bIns="68580" anchor="ctr"/>'
                f'<a:lstStyle/>{"".join(paras)}</p:txBody></p:sp>'
            )
        elif kind == "text":
            paras = []
            sz = int(it["size"] * 100)
            b_attr = ' b="1"' if it["bold"] else ""
            for ln in it["text"].split("\n"):
                paras.append(
                    f'<a:p><a:pPr algn="{it["align"]}"/><a:r>'
                    f'<a:rPr sz="{sz}"{b_attr}><a:solidFill><a:srgbClr val="{it["color"]}"/></a:solidFill>'
                    f'<a:latin typeface="Arial"/><a:cs typeface="Arial"/></a:rPr>'
                    f'<a:t>{escape(ln)}</a:t></a:r></a:p>'
                )
            shapes_xml.append(
                f'<p:sp><p:nvSpPr><p:cNvPr id="{sid}" name="Text {sid}"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr>'
                f'<p:spPr><a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{w}" cy="{h}"/></a:xfrm>'
                f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:noFill/></p:spPr>'
                f'<p:txBody><a:bodyPr wrap="square" anchor="{it["valign"]}"/>'
                f'<a:lstStyle/>{"".join(paras)}</p:txBody></p:sp>'
            )
        elif kind == "image":
            img_media = it["media_name"]
            shapes_xml.append(
                f'<p:pic><p:nvPicPr><p:cNvPr id="{sid}" name="Picture {sid}" descr="{escape(img_media)}"/>'
                f'<p:cNvPicPr><a:picLocks noChangeAspect="1"/></p:cNvPicPr><p:nvPr/></p:nvPicPr>'
                f'<p:blipFill><a:blip r:embed="rId2"/><a:stretch><a:fillRect/></a:stretch></p:blipFill>'
                f'<p:spPr><a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{w}" cy="{h}"/></a:xfrm>'
                f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr></p:pic>'
            )
        sid += 1

    xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
        '<p:cSld><p:spTree>'
        '<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
        '<p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/>'
        '<a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'
        f'{"".join(shapes_xml)}'
        '</p:spTree></p:cSld>'
        '<p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sld>'
    )
    return xml, img_media, sb.notes


def write_pptx_from_template(slides: list[SlideBuilder], template_path: Path, out_path: Path) -> None:
    """Build a valid 10-slide OpenXML .pptx based on the validated PoC .pptx template."""
    assert len(slides) == 10, "Expected exactly 10 slides to match template presentation.xml"
    media_blobs: dict[str, bytes] = {}
    slide_xmls: dict[str, bytes] = {}
    slide_rels: dict[str, bytes] = {}

    for idx, sb in enumerate(slides, start=1):
        s_xml, img_media, _ = _slide_to_xml(sb)
        slide_xmls[f"ppt/slides/slide{idx}.xml"] = s_xml.encode("utf-8")
        rels = [
            '<Relationship Id="rId1" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" '
            'Target="../slideLayouts/slideLayout7.xml"/>'
        ]
        if img_media is not None:
            rels.append(
                f'<Relationship Id="rId2" '
                f'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" '
                f'Target="../media/{img_media}"/>'
            )
            for it in sb.items:
                if it["kind"] == "image" and it["media_name"] == img_media:
                    media_blobs[f"ppt/media/{img_media}"] = Path(it["path"]).read_bytes()
        rel_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            f'{"".join(rels)}</Relationships>'
        )
        slide_rels[f"ppt/slides/_rels/slide{idx}.xml.rels"] = rel_xml.encode("utf-8")

    with zipfile.ZipFile(template_path, "r") as zin, zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as zout:
        for info in zin.infolist():
            fn = info.filename
            if fn.startswith("ppt/notesSlides/"):
                # Omit old PoC notes slides cleanly; strip notesSlide refs if any
                continue
            if fn == "[Content_Types].xml":
                ct = zin.read(fn).decode("utf-8")
                # Remove notesSlide overrides if present
                import re
                ct = re.sub(r'<Override PartName="/ppt/notesSlides/[^"]+"/>', "", ct)
                zout.writestr(fn, ct.encode("utf-8"))
            elif fn in slide_xmls:
                zout.writestr(fn, slide_xmls[fn])
            elif fn in slide_rels:
                zout.writestr(fn, slide_rels[fn])
            elif fn.startswith("ppt/media/"):
                # Replaced below with our fresh media_blobs
                continue
            else:
                zout.writestr(fn, zin.read(fn))

        for mpath, blob in media_blobs.items():
            zout.writestr(mpath, blob)


def _wrap_pdf_lines(c: canvas.Canvas, text: str, font_name: str, font_size: float, max_w: float) -> list[str]:
    out: list[str] = []
    for raw_ln in text.split("\n"):
        words = raw_ln.split(" ")
        cur = ""
        for w in words:
            cand = w if not cur else f"{cur} {w}"
            if c.stringWidth(cand, font_name, font_size) <= max_w:
                cur = cand
            else:
                if cur:
                    out.append(cur)
                cur = w
        out.append(cur)
    return out


def write_pdf_preview(slides: list[SlideBuilder], out_pdf: Path) -> None:
    pdfmetrics.registerFont(TTFont("ArialVN", FONT_REG_PATH))
    pdfmetrics.registerFont(TTFont("ArialVNBold", FONT_BOLD_PATH))

    pw, ph = SW_IN * PT_PER_IN, SH_IN * PT_PER_IN
    c = canvas.Canvas(str(out_pdf), pagesize=(pw, ph))

    for sb in slides:
        c.setFillColor(HexColor("#FFFFFF"))
        c.rect(0, 0, pw, ph, stroke=0, fill=1)

        for it in sb.items:
            x = it["x"] * PT_PER_IN
            w = it["w"] * PT_PER_IN
            h = it["h"] * PT_PER_IN
            y = ph - (it["y"] + it["h"]) * PT_PER_IN
            kind = it["kind"]

            if kind == "rect":
                c.setFillColor(HexColor(f"#{it['fill']}"))
                if it["rounded"]:
                    c.roundRect(x, y, w, h, 8, stroke=0, fill=1)
                else:
                    c.rect(x, y, w, h, stroke=0, fill=1)

            elif kind == "arrow":
                c.setFillColor(HexColor(f"#{it['fill']}"))
                p = c.beginPath()
                p.moveTo(x, y + h * 0.28)
                p.lineTo(x + w * 0.62, y + h * 0.28)
                p.lineTo(x + w * 0.62, y + h * 0.08)
                p.lineTo(x + w, y + h * 0.5)
                p.lineTo(x + w * 0.62, y + h * 0.92)
                p.lineTo(x + w * 0.62, y + h * 0.72)
                p.lineTo(x, y + h * 0.72)
                p.close()
                c.drawPath(p, stroke=0, fill=1)

            elif kind == "image":
                c.drawImage(ImageReader(str(it["path"])), x, y, width=w, height=h, preserveAspectRatio=True, mask="auto")

            elif kind == "box":
                c.setFillColor(HexColor(f"#{it['fill']}"))
                if it["rounded"]:
                    c.roundRect(x, y, w, h, 9, stroke=0, fill=1)
                else:
                    c.rect(x, y, w, h, stroke=0, fill=1)

                c.setFillColor(HexColor(f"#{it['color']}"))
                raw_lines = it["text"].split("\n")
                rendered: list[tuple[str, str, float]] = []
                for idx, rln in enumerate(raw_lines):
                    fn = "ArialVNBold" if (idx == 0 and it["bold_first"]) else "ArialVN"
                    fs = float(it["size"] if idx == 0 else it["sub_size"])
                    for wln in _wrap_pdf_lines(c, rln, fn, fs, w - 18):
                        rendered.append((wln, fn, fs))

                total_h = sum(fs * 1.26 for _, _, fs in rendered)
                cur_y = y + (h + total_h) / 2
                for wln, fn, fs in rendered:
                    cur_y -= fs * 1.15
                    c.setFont(fn, fs)
                    tw = c.stringWidth(wln, fn, fs)
                    if it["align"] == "ctr":
                        tx = x + (w - tw) / 2
                    else:
                        tx = x + 12
                    c.drawString(tx, cur_y, wln)
                    cur_y -= fs * 0.11

            elif kind == "text":
                c.setFillColor(HexColor(f"#{it['color']}"))
                fn = "ArialVNBold" if it["bold"] else "ArialVN"
                fs = float(it["size"])
                lines = _wrap_pdf_lines(c, it["text"], fn, fs, w - 4)
                line_h = fs * 1.32
                total_h = len(lines) * line_h
                if it["valign"] == "ctr":
                    cur_y = y + (h + total_h) / 2
                else:
                    cur_y = y + h - 4
                for ln in lines:
                    cur_y -= fs * 1.05
                    c.setFont(fn, fs)
                    tw = c.stringWidth(ln, fn, fs)
                    tx = x + (w - tw) / 2 if it["align"] == "ctr" else x
                    c.drawString(tx, cur_y, ln)
                    cur_y -= fs * 0.27

        c.showPage()

    c.save()


# ============================================================================
# 3. DEFINE THE 10 ACADEMIC SLIDES
# ============================================================================

def build_all() -> None:
    c1 = IMG_DIR / "ag1_dev_ablation.png"
    c2 = IMG_DIR / "ag2_test_main.png"
    c3 = IMG_DIR / "ag3_bootstrap_funnel.png"
    c4 = IMG_DIR / "ag4_tradeoff.png"

    build_chart_1_dev_ablation(c1)
    build_chart_2_test_main(c2)
    build_chart_3_bootstrap_funnel(c3)
    build_chart_4_tradeoff(c4)

    slides: list[SlideBuilder] = []

    # --- Slide 1: Title ---
    s = SlideBuilder(dark_bg=True)
    s.add_text(0.8, 1.30, 11.7, 0.6, "BÁO CÁO NGHIÊN CỨU & KIỂM CHỨNG PHƯƠNG PHÁP", size=18, bold=True, color="8FB4FF")
    s.add_text(0.8, 1.98, 11.7, 0.9, "Adaptive Knowledge Gate (CKA-MedVQA)", size=38, bold=True, color=WHITE)
    s.add_text(
        0.8,
        3.15,
        11.7,
        1.25,
        "Tích hợp Tri thức Thích ứng & Kiểm chứng Thị giác không cần Huấn luyện\n"
        "Giải quyết xung đột Tri thức – Hình ảnh trên Mô hình Ngôn ngữ–Thị giác Y tế",
        size=22,
        color="E2ECFF",
    )
    s.add_rect(0.8, 4.85, 3.2, 0.05, fill=GREEN)
    s.add_text(
        0.8,
        5.15,
        11.7,
        1.2,
        "Thành viên: [Họ tên thành viên 1]  •  [Họ tên thành viên 2]\n"
        "GVHD: [Họ tên GVHD]   |   Định hướng Khóa luận Tốt nghiệp",
        size=18,
        color="C9D6EA",
    )
    slides.append(s)

    # --- Slide 2: Motivation from PoC ---
    s = SlideBuilder("1. Động lực từ PoC: Bài toán đánh đổi kép khi đưa tri thức vào VLM")
    cards = [
        (
            "Chèn KG thô (B-R)",
            "• Gây nhiễu nặng câu hỏi ảnh (V)\n• CFR_near = 15,0% (đúng → sai)\n• Acc_near(V) tụt −11,3 điểm %",
            RED,
            LIGHT_RED,
        ),
        (
            "Lọc từ khóa (B-F)",
            "• Chặn được Kirrel (CFR = 0%)\n• Bó tay trước Knear (CFR = 13,0%)\n• Làm rơi KUG(J): +8,9 → +2,2 pp",
            AMBER,
            LIGHT,
        ),
        (
            "Fine-tune SFT / M-C",
            "• M-C không vượt B-S (REFUTE)\n• SFT tụt Clean Acc −4,35 pp\n• Âm tính giả FN tăng vọt 3 → 14",
            BLUE,
            LIGHT,
        ),
    ]
    for i, (head, body, hcol, bcol) in enumerate(cards):
        x = 0.55 + i * 4.15
        s.add_box(x, 1.35, 3.92, 0.85, head, fill=hcol, size=20)
        s.add_box(x, 2.28, 3.92, 2.35, body, fill=bcol, color=NAVY, size=17, sub_size=17, bold_first=False, align="l")

    s.add_box(
        0.55,
        4.92,
        12.23,
        1.25,
        "Câu hỏi nghiên cứu trọng tâm\n"
        "Làm thế nào đưa tri thức hiệu quả vào VLM mà KHÔNG cần huấn luyện tốn kém, "
        "chặn được nhiễu gần chủ đề (Knear),\nnhưng vẫn bảo toàn 100% Clean Accuracy, an toàn âm tính giả (FN) và lợi ích tri thức (KUG)?",
        fill=LIGHT_GREEN,
        color=NAVY,
        size=19,
        sub_size=16,
    )
    s.takeaway("Hướng tiếp cận mới: Kiểm soát thích ứng & kiểm chứng bằng chứng bằng chính Ảnh ở tầng suy luận")
    slides.append(s)

    # --- Slide 3: Proposed Architecture ---
    s = SlideBuilder("2. Kiến trúc đề xuất: Adaptive Knowledge Gate (3 tầng bảo vệ)")
    blocks = [
        ("Đầu vào", "Ảnh y tế I\nCâu hỏi q + Gói K", NAVY),
        ("Tầng 1: Entropy Gate", "Chạy K0 tính H(p0)\nH < τ (0.35) → Bỏ qua K", BLUE),
        ("Tầng 2: Visual Filter", "Chấm từng dòng ki với Ảnh I\np(applicable) ≥ 0.65", GREEN),
        ("Tầng 3: Contrastive", "z(I,q,K) − α·Δz_text\nKhử thiên lệch ngôn ngữ", AMBER),
        ("Đầu ra an toàn", "Giữ nguyên K0 sạch\n& bảo toàn KUG(J)", NAVY),
    ]
    bw, gap = 2.18, 0.33
    for i, (btitle, bdesc, col) in enumerate(blocks):
        x = 0.52 + i * (bw + gap)
        s.add_box(x, 1.45, bw, 2.05, f"{btitle}\n{bdesc}", fill=col, size=17, sub_size=14)
        if i < len(blocks) - 1:
            s.add_arrow(x + bw + 0.03, 2.30, 0.27, 0.34)

    s.add_box(
        0.52,
        3.82,
        5.95,
        1.25,
        "Cơ sở học thuật vững chắc (2024–2025)\n"
        "• Adaptive Boundary: mR²AG, MMA-RAG\n"
        "• Visual Applicability: FactMM-RAG, MMed-RAG\n"
        "• Contrastive Decoding: VCD (CVPR 2024)",
        fill=LIGHT,
        color=NAVY,
        size=17,
        sub_size=15,
        align="l",
    )
    s.add_box(
        6.80,
        3.82,
        5.98,
        1.25,
        "Đặc tính kỹ thuật & Chống rò rỉ\n"
        "• Training-free 100% trên Qwen2.5-VL-3B (0 tham số train)\n"
        "• Cấm tuyệt đối answer/triple/location vào bộ lọc\n"
        "• Tác vụ J dùng B-R để giữ trọn vẹn KUG (+8,89 pp)",
        fill=LIGHT,
        color=NAVY,
        size=17,
        sub_size=15,
        align="l",
    )
    s.add_text(
        0.52,
        5.32,
        12.25,
        0.95,
        "Công thức hiệu chỉnh logit tầng 3:   z_final = z(I, q, K_kept) − α · [ z(Ø, q, K_kept) − z(Ø, q, K0) ]   (Ø: không ảnh, α = 1.0)",
        size=17,
        bold=True,
        color=BLUE,
        align="ctr",
        valign="ctr",
    )
    s.takeaway("Kiểm chứng trực tiếp cặp (Ảnh I, Dòng tri thức ki) khắc phục điểm mù của lọc từ khóa B-F", GREEN)
    slides.append(s)

    # --- Slide 4: Experimental Protocol ---
    s = SlideBuilder("3. Thiết kế kiểm chứng công bằng & Kỷ luật thực nghiệm")
    pillars = [
        (
            "1. Khử nhiễu phần cứng & dtype",
            "• Phát hiện lệch fp16 (Colab T4) vs bf16 (Modal L4)\n"
            "• Chạy lại đồng nhất B-N, B-R, B-F, AG trên cùng T4 fp16\n"
            "• Lưu tách biệt tại artifacts/runs_t4_fp16/",
            BLUE,
        ),
        (
            "2. Tuân thủ khóa giao thức protocol_v1",
            "• Sweep 4 cấu hình CHỈ trên dev.jsonl (N = 315)\n"
            "• Chốt 1 cấu hình thắng: AG_tau035_a10_vfilt065\n"
            "• Chạy đánh giá ĐÚNG 1 LẦN trên test.jsonl (N = 480)",
            GREEN,
        ),
        (
            "3. Kiểm định thống kê & Unit Tests",
            "• Paired Image-Cluster Bootstrap 2.000 lần (63 cụm ảnh)\n"
            "• Ghi log gate_audit.jsonl truy vết từng mẫu\n"
            "• 18/18 unit tests PASS (gồm 6 test mới cho AG)",
            NAVY,
        ),
    ]
    for i, (pt, pd, col) in enumerate(pillars):
        x = 0.55 + i * 4.15
        s.add_box(x, 1.45, 3.92, 0.95, pt, fill=col, size=18)
        s.add_box(x, 2.50, 3.92, 2.55, pd, fill=LIGHT, color=NAVY, size=16, sub_size=15, bold_first=False, align="l")

    s.add_box(
        0.55,
        5.30,
        12.23,
        0.90,
        "Chi phí thực thi kiểm chứng: 0 USD (chạy hoàn toàn trên Google Colab Free T4 GPU • tự động resume)",
        fill=LIGHT_GREEN,
        color=NAVY,
        size=18,
    )
    s.takeaway("Đảm bảo so sánh Táo-với-Táo (Apples-to-Apples): không rò rỉ nhãn, không gian lận chọn mẫu trên test")
    slides.append(s)

    # --- Slide 5: Dev Ablation ---
    s = SlideBuilder("4. Kết quả trên dev (N = 315): Đóng góp rõ rệt của từng tầng")
    s.add_image(c1, "image1.png", 0.45, 1.22, 8.25, 4.47)
    s.add_box(8.90, 1.35, 3.92, 1.35, "CFR_near giảm sâu\n16,36% → 3,64%", fill=GREEN, size=22, sub_size=19)
    s.add_box(8.90, 2.88, 3.92, 1.35, "Acc_near(V) cao nhất\n71,43% → 77,14%", fill=BLUE, size=22, sub_size=19)
    s.add_box(
        8.90,
        4.41,
        3.92,
        1.65,
        "Nhận xét Ablation:\n• Chỉ dùng Entropy Gate chưa đủ\n• VFilter 0.65 + α=1.0 tạo đột phá\n• Giữ nguyên KUG(J) = +5,71 pp",
        fill=LIGHT,
        color=NAVY,
        size=16,
        sub_size=14,
        align="l",
    )
    s.takeaway("Chốt cấu hình AG_tau035_a10_vfilt065 trên dev trước khi mở tập test chính thức")
    slides.append(s)

    # --- Slide 6: Official Test Results ---
    s = SlideBuilder("5. Kết quả chính thức trên test (N = 480): Vượt trội toàn diện")
    s.add_image(c2, "image2.png", 0.45, 1.22, 8.25, 4.47)
    s.add_box(8.90, 1.35, 3.92, 1.25, "+10,43 điểm %\nAcc_near(V) so với B-R", fill=GREEN, size=22, sub_size=17)
    s.add_box(8.90, 2.75, 3.92, 1.25, "CFR_near: 15,0% → 2,0%\nCFR_irrel: 18,0% → 0,0%", fill=RED, size=20, sub_size=17)
    s.add_box(
        8.90,
        4.15,
        3.92,
        1.90,
        "Bảo toàn kép 100%:\n• Clean Acc_0(V) = 86,96% (0 suy giảm)\n• KUG(J) = +8,89 pp (Acc_help = 77,8%)\n• Thắng xa B-F trên cả V lẫn J",
        fill=LIGHT,
        color=NAVY,
        size=16,
        sub_size=14,
        align="l",
    )
    s.takeaway("Phương pháp training-free đầu tiên trong dự án vừa chặn Knear hiệu quả, vừa không làm hỏng K0 và KUG", GREEN)
    slides.append(s)

    # --- Slide 7: Bootstrap CI & Gate Funnel ---
    s = SlideBuilder("6. Kiểm định thống kê (Bootstrap 2.000×) & Giải phẫu cơ chế")
    s.add_image(c3, "image3.png", 0.45, 1.18, 12.43, 5.10)
    s.takeaway("Mọi cải thiện chính đều có ý nghĩa thống kê (95% CI không cắt 0) • Visual Filter chặn 66,1% nhiễu Knear")
    slides.append(s)

    # --- Slide 8: Comparison vs SFT & Honest Trade-offs ---
    s = SlideBuilder("7. Đối chiếu với SFT (B-S) & Phân tích đánh đổi trung thực")
    s.add_image(c4, "image4.png", 0.45, 1.20, 8.20, 4.10)
    s.add_box(
        8.85,
        1.25,
        3.98,
        2.15,
        "Ưu thế của AG so với SFT\n"
        "• 0 chi phí train GPU\n"
        "• Clean Acc cao hơn (86,96 vs 84,35%)\n"
        "• Giảm ~3× ca bỏ sót FN (5 vs 14)\n"
        "• Không học vẹt từ vựng đóng J",
        fill=LIGHT_GREEN,
        color=NAVY,
        size=17,
        sub_size=14,
        align="l",
    )
    s.add_box(
        8.85,
        3.58,
        3.98,
        2.45,
        "Hạn chế cần giải quyết tiếp\n"
        "• Độ trễ tăng 2,14× (1.248 ms/mẫu)\n"
        "• Acc_help(J) kém SFT (77,8 vs 86,7%)\n"
        "• Vẫn rẽ nhánh theo nhãn V / J\n"
        "• B-S chạy trên L4 bf16 (tham chiếu)",
        fill=LIGHT_RED,
        color=NAVY,
        size=17,
        sub_size=14,
        align="l",
    )
    s.add_text(
        0.50,
        5.50,
        8.10,
        0.75,
        "Trong y tế, việc AG giữ FN_near = 5 (thay vì tăng lên 14 như SFT) mang ý nghĩa quan trọng về hạn chế bỏ sót dấu hiệu.",
        size=15,
        color=GREY,
    )
    s.takeaway("Nhận diện rõ điểm mạnh & điểm nghẽn kỹ thuật làm bàn đạp trực tiếp cho Khóa luận Tốt nghiệp")
    slides.append(s)

    # --- Slide 9: Graduation Thesis Roadmap ---
    s = SlideBuilder("8. Lộ trình mở rộng cho Khóa luận Tốt nghiệp (12 tuần, 0 VNĐ GPU)")
    phases = [
        (
            "GĐ 1 • Tuần 1–3",
            "Mở rộng Benchmark\n"
            "• Chuẩn hóa MedXpertQA-MM\n  & OmniMedVQA (Public)\n"
            "• Xóa trần 37 đáp án đóng\n"
            "• Xin quyền VinDr-CXR",
            NAVY,
        ),
        (
            "GĐ 2 • Tuần 4–6",
            "Nâng cấp Fast-AG\n"
            "• Thay VLM filter bằng\n  BiomedCLIP (< 20 ms)\n"
            "• Giảm trễ 2,14× → ~1,1×\n"
            "• Unified Router (bỏ nhãn V/J)",
            BLUE,
        ),
        (
            "GĐ 3 • Tuần 7–9",
            "Đối đầu RAG-DPO\n"
            "• Huấn luyện LoRA + DPO\n  (MMed-RAG, ICLR 2025)\n"
            "• So sánh 3 trường phái:\n  Fast-AG vs SFT vs RAG-DPO",
            GREEN,
        ),
        (
            "GĐ 4 • Tuần 10–12",
            "Tổng kết & Bảo vệ\n"
            "• Phân tích lỗi Casebook\n"
            "• Đóng gói repo tái lập\n"
            "• Viết quyển 5 chương\n  & bảo vệ khóa luận",
            AMBER,
        ),
    ]
    pw, pgap = 2.88, 0.27
    for i, (ptitle, pbody, col) in enumerate(phases):
        x = 0.52 + i * (pw + pgap)
        s.add_box(x, 1.40, pw, 0.82, ptitle, fill=col, size=18)
        s.add_box(x, 2.32, pw, 2.75, pbody, fill=LIGHT, color=NAVY, size=16, sub_size=14, align="l")
        if i < len(phases) - 1:
            s.add_arrow(x + pw + 0.02, 3.50, 0.23, 0.30)

    s.add_box(
        0.52,
        5.32,
        12.31,
        0.88,
        "Câu chuyện khoa học xuyên suốt khóa luận:\n"
        "Xác nhận lỗi (PoC)  →  Bác bỏ loss ngây thơ (M-C)  →  Giải pháp suy luận (Fast-AG)  →  Căn chỉnh ưu tiên (RAG-DPO)",
        fill=LIGHT_GREEN,
        color=NAVY,
        size=17,
        sub_size=15,
    )
    s.takeaway("Lộ trình khả thi 100% cho sinh viên trên Colab/Kaggle + Modal free credit, có sẵn phương án dự phòng Plan B")
    slides.append(s)

    # --- Slide 10: Conclusion & Q&A ---
    s = SlideBuilder(dark_bg=True)
    s.add_text(0.8, 1.15, 11.7, 0.7, "TỔNG KẾT & THẢO LUẬN", size=20, bold=True, color="8FB4FF")
    s.add_text(
        0.8,
        1.95,
        11.7,
        2.6,
        "• Đã kiểm chứng thành công Adaptive Knowledge Gate (SUPPORTED, 95% CI có ý nghĩa thống kê)\n"
        "• Giảm CFR_near từ 15,0% → 2,0% (+10,43 pp Acc_near), giữ nguyên 100% Clean Acc & KUG\n"
        "• Sẵn sàng nền tảng code, kiểm toán chống rò rỉ và lộ trình 12 tuần cho Khóa luận Tốt nghiệp",
        size=21,
        color=WHITE,
    )
    s.add_rect(0.8, 4.75, 11.7, 0.03, fill="3A5580")
    s.add_text(0.8, 5.15, 11.7, 0.9, "Thank You  •  Q & A", size=40, bold=True, color=WHITE, align="ctr")
    s.add_text(
        0.8,
        6.15,
        11.7,
        0.6,
        "github.com/thong7d/cka-med (branch: test1)   |   docs/ADAPTIVE_GATE_FINAL_RESULTS.md",
        size=17,
        color="C9D6EA",
        align="ctr",
    )
    slides.append(s)

    write_pptx_from_template(slides, TEMPLATE_PPTX, OUT_PPTX)
    write_pdf_preview(slides, OUT_PDF)
    print(f"Saved PPTX: {OUT_PPTX} ({OUT_PPTX.stat().st_size:,} bytes)")
    print(f"Saved PDF : {OUT_PDF} ({OUT_PDF.stat().st_size:,} bytes)")


if __name__ == "__main__":
    build_all()
