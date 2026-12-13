"""Build the 10-slide Progress & 8-Method Benchmark presentation (.pptx + .pdf + 4 PNG charts).

Leaves slides/01_poc_report/ and slides/02_adaptive_gate/ completely untouched.
Reads verified numbers directly from results/t4_fp16/paper_methods_test_comparison.csv
and results/t4_fp16/test_paper_methods_bootstrap_vs_BR.json.
"""

from __future__ import annotations

import csv
from html import escape
import json
from pathlib import Path
import re
import zipfile

from PIL import Image, ImageDraw, ImageFont


SLIDE_DIR = Path(__file__).resolve().parent
REPO_ROOT = SLIDE_DIR.parents[1]
OUT_DIR = SLIDE_DIR
IMG_DIR = OUT_DIR / "img"
IMG_DIR.mkdir(parents=True, exist_ok=True)

TEMPLATE_PPTX = REPO_ROOT / "slides" / "01_poc_report" / "CKA_MedVQA_PoC_GVHD.pptx"
OUT_PPTX = OUT_DIR / "CKA_MedVQA_Progress_Benchmark_GVHD.pptx"
OUT_PDF = OUT_DIR / "CKA_MedVQA_Progress_Benchmark_GVHD.pdf"

TEST_CSV = REPO_ROOT / "results" / "t4_fp16" / "paper_methods_test_comparison.csv"
BOOTSTRAP_JSON = REPO_ROOT / "results" / "t4_fp16" / "test_paper_methods_bootstrap_vs_BR.json"

# Palette
NAVY = "142B4D"
BLUE = "2F6FDB"
RED = "D64545"
GREEN = "2E9E6B"
AMBER = "D9822B"
TEAL = "1B8A8F"
GREY = "5A6472"
MUTED = "9AA4B2"
LIGHT = "EEF2F8"
LIGHT_GREEN = "E8F6EF"
LIGHT_RED = "FDECEC"
LIGHT_AMBER = "FEF5E7"
WHITE = "FFFFFF"

FONT_REG_PATH = "C:/Windows/Fonts/arial.ttf"
FONT_BOLD_PATH = "C:/Windows/Fonts/arialbd.ttf"


def _rgb(hex_str: str) -> tuple[int, int, int]:
    h = hex_str.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT_BOLD_PATH if bold else FONT_REG_PATH, size)


def _load_test_rows() -> dict[str, dict[str, str]]:
    with TEST_CSV.open("r", encoding="utf-8") as fh:
        return {r["run_id"]: r for r in csv.DictReader(fh)}


def _load_bootstrap() -> dict:
    return json.loads(BOOTSTRAP_JSON.read_text(encoding="utf-8"))["bootstrap"]["paired_deltas"]


# ============================================================================
# 1. HIGH-DPI CHARTS (2x supersampled)
# ============================================================================

def _new_canvas(w: int, h: int) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    im = Image.new("RGB", (w * 2, h * 2), _rgb(WHITE))
    return im, ImageDraw.Draw(im)


def _save_canvas(im: Image.Image, path: Path, w: int, h: int) -> None:
    out = im.resize((w, h), Image.Resampling.LANCZOS)
    out.save(path, format="PNG", optimize=True)


def _draw_centered(draw: ImageDraw.ImageDraw, cx: float, y: float, text: str, font, fill) -> None:
    cur_y = y
    for ln in text.split("\n"):
        bb = draw.textbbox((0, 0), ln, font=font)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        draw.text((cx - tw / 2, cur_y), ln, font=font, fill=fill)
        cur_y += th + 8


def build_chart_1_test_8methods(path: Path, rows: dict[str, dict[str, str]]) -> None:
    """Grouped bar chart of all 8 T4_fp16 test runs: Acc_near(V) vs CFR_near(%)."""
    W, H = 980, 520
    im, d = _new_canvas(W, H)
    f_title = _font(31, bold=True)
    f_axis = _font(23)
    f_val = _font(21, bold=True)
    f_leg = _font(23)

    _draw_centered(d, W, 18, "8 Phương pháp trên test (N=480, cùng T4 float16): Acc_near(V) vs CFR_near", f_title, _rgb(NAVY))

    d.rounded_rectangle((310, 82, 350, 108), radius=6, fill=_rgb(BLUE))
    d.text((364, 80), "Acc_near(V) (%) ↑ cao tốt", font=f_leg, fill=_rgb(NAVY))
    d.rounded_rectangle((830, 82, 870, 108), radius=6, fill=_rgb(GREEN))
    d.text((884, 80), "Top đề xuất", font=f_leg, fill=_rgb(NAVY))
    d.rounded_rectangle((1150, 82, 1190, 108), radius=6, fill=_rgb(RED))
    d.text((1204, 80), "CFR_near (%) ↓ thấp tốt", font=f_leg, fill=_rgb(NAVY))

    x0, y0, x1, y1 = 135, 150, 1890, 865
    for val in (0, 20, 40, 60, 80, 100):
        yy = y1 - (val / 100.0) * (y1 - y0)
        d.line((x0, yy, x1, yy), fill=(225, 230, 238), width=2)
        lbl = f"{val}%"
        bb = d.textbbox((0, 0), lbl, font=f_axis)
        d.text((x0 - (bb[2] - bb[0]) - 16, yy - 13), lbl, font=f_axis, fill=_rgb(GREY))
    d.line((x0, y1, x1, y1), fill=_rgb(GREY), width=3)

    order = [
        ("B-N_test", "B-N\n(Gốc)", BLUE),
        ("B-R_test", "B-R\n(KG thô)", BLUE),
        ("B-F_test", "B-F\n(Từ khóa)", BLUE),
        ("AG_tau035_a10_vfilt065_test", "AG\n(Đề xuất)", GREEN),
        ("CRAG_BiomedCLIP_t28_38_a05_test", "BiomedCLIP\nCRAG", GREEN),
        ("VCD_a10_step500_test", "VCD\n(CVPR24)", MUTED),
        ("PAI_b06_a05_test", "PAI\n(ECCV24)", MUTED),
        ("CCoT_sg64_test", "CCoT\n(CVPR24)", MUTED),
    ]
    step = (x1 - x0) / len(order)
    bw = 66
    for i, (rid, lab, acc_hex) in enumerate(order):
        r = rows[rid]
        acc = float(r["Acc_near(V)"])
        cfr = float(r["CFR_near(%)"])
        cx = x0 + step * (i + 0.5)

        h_acc = (acc / 100.0) * (y1 - y0)
        d.rounded_rectangle((cx - bw - 5, y1 - h_acc, cx - 5, y1), radius=7, fill=_rgb(acc_hex))
        _draw_centered(d, cx - bw / 2 - 5, y1 - h_acc - 32, f"{acc:.1f}", f_val, _rgb(acc_hex))

        h_cfr = max(4.0, (cfr / 100.0) * (y1 - y0))
        d.rounded_rectangle((cx + 5, y1 - h_cfr, cx + bw + 5, y1), radius=7, fill=_rgb(RED))
        _draw_centered(d, cx + bw / 2 + 5, y1 - h_cfr - 32, f"{cfr:.0f}%", f_val, _rgb(RED))

        is_win = acc_hex == GREEN
        _draw_centered(d, cx, y1 + 18, lab, _font(21, bold=is_win), _rgb(NAVY if is_win else GREY))

    _save_canvas(im, path, W, H)


def build_chart_2_bootstrap_forest(path: Path, deltas: dict) -> None:
    """Two-panel forest plot: Left = delta Acc_near(V), Right = delta CFR_near(V) vs B-R."""
    W, H = 980, 490
    im, d = _new_canvas(W, H)
    f_title = _font(28, bold=True)
    f_lbl = _font(23, bold=True)
    f_sub = _font(21)

    methods = [
        ("AG", "AG-Strict-tau035-a10__minus__B-R", GREEN),
        ("BiomedCLIP-CRAG", "BiomedCLIP-CRAG__minus__B-R", TEAL),
        ("VCD (CVPR24)", "VCD-CVPR24__minus__B-R", AMBER),
        ("PAI (ECCV24)", "PAI-ECCV24__minus__B-R", RED),
        ("CCoT (CVPR24)", "CCoT-CVPR24__minus__B-R", GREY),
    ]

    # Left panel: delta Acc_near(V) [-40..+24]
    _draw_centered(d, 560, 20, "ΔAcc_near(V) so với B-R (95% CI, 2.000×)", f_title, _rgb(NAVY))
    lx0, lx1 = 290, 930
    ly0, ly1 = 125, 815

    def map_l(v: float) -> float:
        return lx0 + ((v + 40.0) / 64.0) * (lx1 - lx0)

    for tk in (-30, -15, 0, 15):
        tx = map_l(tk)
        d.line((tx, ly0, tx, ly1), fill=(210, 218, 228) if tk != 0 else _rgb(NAVY), width=2 if tk != 0 else 4)
        _draw_centered(d, tx, ly1 + 16, f"{tk:+d}" if tk != 0 else "0", f_sub, _rgb(GREY))

    row_h = (ly1 - ly0) / len(methods)
    for i, (mlab, key, col) in enumerate(methods):
        cy = ly0 + row_h * (i + 0.56)
        bb = d.textbbox((0, 0), mlab, font=f_lbl)
        d.text((lx0 - (bb[2] - bb[0]) - 18, cy - 14), mlab, font=f_lbl, fill=_rgb(NAVY))
        st = deltas[key]["acc_near_v"]
        pt, lo, hi = st["point_delta"] * 100, st["ci_low"] * 100, st["ci_high"] * 100
        xl, xh, xp = map_l(lo), map_l(hi), map_l(pt)
        d.line((xl, cy, xh, cy), fill=_rgb(col), width=8)
        d.line((xl, cy - 13, xl, cy + 13), fill=_rgb(col), width=5)
        d.line((xh, cy - 13, xh, cy + 13), fill=_rgb(col), width=5)
        d.ellipse((xp - 12, cy - 12, xp + 12, cy + 12), fill=_rgb(col))
        txt = f"{pt:+.1f} [{lo:+.1f}; {hi:+.1f}]"
        tbb = d.textbbox((0, 0), txt, font=_font(19, bold=True))
        tw = tbb[2] - tbb[0]
        tx = max(lx0 + 4, min(lx1 - tw - 4, xp - tw / 2))
        d.rectangle((tx - 4, cy - 44, tx + tw + 4, cy - 17), fill=_rgb(WHITE))
        d.text((tx, cy - 43), txt, font=_font(19, bold=True), fill=_rgb(col))

    # Divider
    d.line((995, 35, 995, 910), fill=(220, 226, 236), width=3)

    # Right panel: delta CFR_near(V) [-26..+34]
    _draw_centered(d, 1470, 20, "ΔCFR_near(V) so với B-R (âm = tốt hơn)", f_title, _rgb(NAVY))
    rx0, rx1 = 1080, 1880
    ry0, ry1 = 125, 815

    def map_r(v: float) -> float:
        return rx0 + ((v + 26.0) / 60.0) * (rx1 - rx0)

    for tk in (-20, -10, 0, 10, 20, 30):
        tx = map_r(tk)
        d.line((tx, ry0, tx, ry1), fill=(210, 218, 228) if tk != 0 else _rgb(NAVY), width=2 if tk != 0 else 4)
        _draw_centered(d, tx, ry1 + 16, f"{tk:+d}" if tk != 0 else "0", f_sub, _rgb(GREY))

    for i, (mlab, key, col) in enumerate(methods):
        cy = ry0 + row_h * (i + 0.56)
        st = deltas[key]["cfr_near_v"]
        pt, lo, hi = st["point_delta"] * 100, st["ci_low"] * 100, st["ci_high"] * 100
        xl, xh, xp = map_r(lo), map_r(hi), map_r(pt)
        d.line((xl, cy, xh, cy), fill=_rgb(col), width=8)
        d.line((xl, cy - 13, xl, cy + 13), fill=_rgb(col), width=5)
        d.line((xh, cy - 13, xh, cy + 13), fill=_rgb(col), width=5)
        d.ellipse((xp - 12, cy - 12, xp + 12, cy + 12), fill=_rgb(col))
        txt = f"{pt:+.1f} [{lo:+.1f}; {hi:+.1f}]"
        tbb = d.textbbox((0, 0), txt, font=_font(19, bold=True))
        tw = tbb[2] - tbb[0]
        tx = max(rx0 + 4, min(rx1 - tw - 4, xp - tw / 2))
        d.rectangle((tx - 4, cy - 44, tx + tw + 4, cy - 17), fill=_rgb(WHITE))
        d.text((tx, cy - 43), txt, font=_font(19, bold=True), fill=_rgb(col))

    _save_canvas(im, path, W, H)


def build_chart_3_pareto_latency(path: Path, rows: dict[str, dict[str, str]]) -> None:
    """Scatter plot: Latency (ms/sample) vs Acc_near(V) (%) with Pareto frontier."""
    W, H = 920, 500
    im, d = _new_canvas(W, H)
    f_title = _font(30, bold=True)
    f_axis = _font(23)
    f_pt = _font(22, bold=True)

    _draw_centered(d, W, 20, "Đường biên đánh đổi: Độ trễ (ms) vs Acc_near(V) (%)", f_title, _rgb(NAVY))

    x0, y0, x1, y1 = 155, 130, 1730, 840
    # X: 450..1700 ms, Y: 48..92 %
    def mx(ms: float) -> float:
        return x0 + ((ms - 450.0) / 1250.0) * (x1 - x0)

    def my(acc: float) -> float:
        return y1 - ((acc - 48.0) / 44.0) * (y1 - y0)

    for yv in (50, 60, 70, 80, 90):
        yy = my(yv)
        d.line((x0, yy, x1, yy), fill=(225, 230, 238), width=2)
        lbl = f"{yv}%"
        bb = d.textbbox((0, 0), lbl, font=f_axis)
        d.text((x0 - (bb[2] - bb[0]) - 16, yy - 13), lbl, font=f_axis, fill=_rgb(GREY))
    for xv in (600, 800, 1000, 1200, 1400, 1600):
        xx = mx(xv)
        d.line((xx, y0, xx, y1), fill=(235, 238, 244), width=2)
        _draw_centered(d, xx, y1 + 18, f"{xv}", f_axis, _rgb(GREY))
    d.line((x0, y1, x1, y1), fill=_rgb(GREY), width=3)
    d.line((x0, y0, x0, y1), fill=_rgb(GREY), width=3)
    _draw_centered(d, (x0 + x1) / 2, y1 + 58, "Độ trễ suy luận trung bình (ms / mẫu, thấp hơn nhanh hơn)", _font(23, bold=True), _rgb(NAVY))

    # Pareto frontier line: B-N -> BiomedCLIP-CRAG -> AG
    pareto_ids = ["B-N_test", "CRAG_BiomedCLIP_t28_38_a05_test", "AG_tau035_a10_vfilt065_test"]
    p_pts = [(mx(float(rows[r]["Latency(ms)"])), my(float(rows[r]["Acc_near(V)"]))) for r in pareto_ids]
    d.line(p_pts, fill=_rgb(GREEN), width=5)

    specs = [
        ("B-N_test", "B-N (87,0% | 565ms)", BLUE, (18, -44)),
        ("B-F_test", "B-F (76,5% | 563ms)", GREY, (-110, 20)),
        ("B-R_test", "B-R (75,7% | 583ms)", AMBER, (22, -16)),
        ("CRAG_BiomedCLIP_t28_38_a05_test", "BiomedCLIP-CRAG (85,2% | 720ms)", TEAL, (20, -44)),
        ("AG_tau035_a10_vfilt065_test", "AG (86,1% | 1248ms)", GREEN, (-120, -48)),
        ("VCD_a10_step500_test", "VCD (75,7% | 895ms)", MUTED, (20, -14)),
        ("PAI_b06_a05_test", "PAI (60,0% | 694ms)", RED, (22, -14)),
        ("CCoT_sg64_test", "CCoT (53,0% | 1570ms)", RED, (-250, -46)),
    ]
    for rid, lab, col, (dx, dy) in specs:
        r = rows[rid]
        px, py = mx(float(r["Latency(ms)"])), my(float(r["Acc_near(V)"]))
        rad = 17 if col in (GREEN, TEAL) else 13
        d.ellipse((px - rad, py - rad, px + rad, py + rad), fill=_rgb(col), outline=_rgb(WHITE), width=3)
        d.text((px + dx, py + dy), lab, font=f_pt, fill=_rgb(col))

    _save_canvas(im, path, W, H)


def build_chart_4_fn_j_tradeoff(path: Path, rows: dict[str, dict[str, str]]) -> None:
    """Two-panel bar chart: Left = FN_near (vs SFT 14), Right = Acc_help(J) (CCoT 82.2%)."""
    W, H = 940, 480
    im, d = _new_canvas(W, H)
    f_title = _font(28, bold=True)
    f_val = _font(23, bold=True)
    f_lbl = _font(20)

    # Left: FN_near
    _draw_centered(d, 470, 20, "Số ca Âm tính giả FN_near ↓ (an toàn y tế)", f_title, _rgb(NAVY))
    lx0, ly0, lx1, ly1 = 95, 130, 880, 790
    for val in (0, 5, 10, 15, 20):
        yy = ly1 - (val / 24.0) * (ly1 - ly0)
        d.line((lx0, yy, lx1, yy), fill=(225, 230, 238), width=2)
        d.text((lx0 - 44, yy - 12), str(val), font=f_lbl, fill=_rgb(GREY))
    d.line((lx0, ly1, lx1, ly1), fill=_rgb(GREY), width=3)

    fn_items = [
        ("B-N", int(rows["B-N_test"]["FN_near"]), BLUE),
        ("AG", int(rows["AG_tau035_a10_vfilt065_test"]["FN_near"]), GREEN),
        ("CRAG", int(rows["CRAG_BiomedCLIP_t28_38_a05_test"]["FN_near"]), TEAL),
        ("B-R", int(rows["B-R_test"]["FN_near"]), AMBER),
        ("SFT*\n(L4)", 14, RED),
        ("CCoT", int(rows["CCoT_sg64_test"]["FN_near"]), RED),
    ]
    step_l = (lx1 - lx0) / len(fn_items)
    for i, (lab, v, col) in enumerate(fn_items):
        cx = lx0 + step_l * (i + 0.5)
        hh = (v / 24.0) * (ly1 - ly0)
        d.rounded_rectangle((cx - 40, ly1 - hh, cx + 40, ly1), radius=8, fill=_rgb(col))
        _draw_centered(d, cx, ly1 - hh - 34, f"{v}", f_val, _rgb(col))
        _draw_centered(d, cx, ly1 + 16, lab, _font(21, bold=(col in (GREEN, TEAL))), _rgb(NAVY))

    # Right: Acc_help(J)
    _draw_centered(d, 1430, 20, "Độ chính xác tác vụ J: Acc_help(J) (%) ↑", f_title, _rgb(NAVY))
    rx0, ry0, rx1, ry1 = 1040, 130, 1830, 790
    for val in (50, 60, 70, 80, 90):
        yy = ry1 - ((val - 50.0) / 42.0) * (ry1 - ry0)
        d.line((rx0, yy, rx1, yy), fill=(225, 230, 238), width=2)
        d.text((rx0 - 52, yy - 12), f"{val}%", font=f_lbl, fill=_rgb(GREY))
    d.line((rx0, ry1, rx1, ry1), fill=_rgb(GREY), width=3)

    j_items = [
        ("B-N", float(rows["B-N_test"]["Acc_help(J)"]), MUTED),
        ("B-F", float(rows["B-F_test"]["Acc_help(J)"]), MUTED),
        ("PAI", float(rows["PAI_b06_a05_test"]["Acc_help(J)"]), RED),
        ("AG/\nCRAG", float(rows["AG_tau035_a10_vfilt065_test"]["Acc_help(J)"]), BLUE),
        ("CCoT", float(rows["CCoT_sg64_test"]["Acc_help(J)"]), GREEN),
        ("SFT*\n(L4)", 86.67, NAVY),
    ]
    step_r = (rx1 - rx0) / len(j_items)
    for i, (lab, v, col) in enumerate(j_items):
        cx = rx0 + step_r * (i + 0.5)
        hh = ((v - 50.0) / 42.0) * (ry1 - ry0)
        d.rounded_rectangle((cx - 40, ry1 - hh, cx + 40, ry1), radius=8, fill=_rgb(col))
        _draw_centered(d, cx, ry1 - hh - 34, f"{v:.1f}", f_val, _rgb(col))
        _draw_centered(d, cx, ry1 + 16, lab, _font(20, bold=(col == GREEN)), _rgb(NAVY))

    _save_canvas(im, path, W, H)


# ============================================================================
# 2. UNIFIED SCENE GRAPH -> OPENXML (.pptx) + VECTOR (.pdf)
# ============================================================================

EMU_PER_IN = 914400
PT_PER_IN = 72.0
SW_IN, SH_IN = 13.333, 7.5


class SlideBuilder:
    def __init__(self, title: str | None = None, dark_bg: bool = False) -> None:
        self.items: list[dict] = []
        if dark_bg:
            self.add_rect(0, 0, SW_IN, SH_IN, fill=NAVY)
        elif title:
            self.add_rect(0, 0, SW_IN, 0.98, fill=NAVY)
            self.add_text(0.5, 0.12, 12.33, 0.74, title, size=25, bold=True, color=WHITE, valign="ctr")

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

    def add_arrow(self, x: float, y: float, w: float = 0.32, h: float = 0.34, fill: str = GREY) -> None:
        self.items.append({"kind": "arrow", "x": x, "y": y, "w": w, "h": h, "fill": fill})

    def add_image(self, img_path: Path, media_name: str, x: float, y: float, w: float, h: float) -> None:
        self.items.append(
            {"kind": "image", "path": img_path, "media_name": media_name, "x": x, "y": y, "w": w, "h": h}
        )

    def takeaway(self, text: str, fill: str = NAVY) -> None:
        self.add_box(0.5, 6.48, 12.33, 0.72, text, fill=fill, color=WHITE, size=17, bold_first=True)


def _emu(inches: float) -> int:
    return int(round(inches * EMU_PER_IN))


def _slide_to_xml(sb: SlideBuilder) -> tuple[str, str | None]:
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
    return xml, img_media


def write_pptx_from_template(slides: list[SlideBuilder], template_path: Path, out_path: Path) -> None:
    """Build a valid N-slide OpenXML .pptx based on the validated PoC .pptx template."""
    n_slides = len(slides)
    media_blobs: dict[str, bytes] = {}
    slide_xmls: dict[str, bytes] = {}
    slide_rels: dict[str, bytes] = {}

    for idx, sb in enumerate(slides, start=1):
        s_xml, img_media = _slide_to_xml(sb)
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

    # Build dynamic slideIdLst & relationships (rId101..rId{100+n_slides}, id=256..{255+n_slides})
    sld_id_tags = "".join(
        f'<p:sldId id="{255 + idx}" r:id="rId{100 + idx}"/>'
        for idx in range(1, n_slides + 1)
    )
    slide_rel_tags = "".join(
        f'<Relationship Id="rId{100 + idx}" '
        f'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" '
        f'Target="slides/slide{idx}.xml"/>'
        for idx in range(1, n_slides + 1)
    )
    slide_ct_tags = "".join(
        f'<Override PartName="/ppt/slides/slide{idx}.xml" '
        f'ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>'
        for idx in range(1, n_slides + 1)
    )

    with zipfile.ZipFile(template_path, "r") as zin, zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as zout:
        for info in zin.infolist():
            fn = info.filename
            if fn.startswith("ppt/notesSlides/") or fn.startswith("ppt/media/"):
                continue
            if fn.startswith("ppt/slides/slide") or fn.startswith("ppt/slides/_rels/slide"):
                continue
            if fn == "[Content_Types].xml":
                ct = zin.read(fn).decode("utf-8")
                ct = re.sub(r'<Override PartName="/ppt/notesSlides/[^"]+"/>', "", ct)
                ct = re.sub(r'<Override PartName="/ppt/slides/slide[^"]+"/>', "", ct)
                ct = ct.replace("</Types>", f"{slide_ct_tags}</Types>")
                zout.writestr(fn, ct.encode("utf-8"))
            elif fn == "ppt/presentation.xml":
                pres = zin.read(fn).decode("utf-8")
                pres = re.sub(r"<p:sldIdLst>.*?</p:sldIdLst>", f"<p:sldIdLst>{sld_id_tags}</p:sldIdLst>", pres)
                zout.writestr(fn, pres.encode("utf-8"))
            elif fn == "ppt/_rels/presentation.xml.rels":
                prels = zin.read(fn).decode("utf-8")
                prels = re.sub(r'<Relationship[^>]*Target="slides/slide[^"]+"[^>]*/>', "", prels)
                prels = prels.replace("</Relationships>", f"{slide_rel_tags}</Relationships>")
                zout.writestr(fn, prels.encode("utf-8"))
            elif fn == "docProps/app.xml":
                app = zin.read(fn).decode("utf-8")
                app = re.sub(r"<Slides>\d+</Slides>", f"<Slides>{n_slides}</Slides>", app)
                zout.writestr(fn, app.encode("utf-8"))
            else:
                zout.writestr(fn, zin.read(fn))

        for path_in_zip, blob in slide_xmls.items():
            zout.writestr(path_in_zip, blob)
        for path_in_zip, blob in slide_rels.items():
            zout.writestr(path_in_zip, blob)
        for mpath, blob in media_blobs.items():
            zout.writestr(mpath, blob)


def _wrap_pil_lines(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, max_w: float) -> list[str]:
    out: list[str] = []
    for raw_ln in text.split("\n"):
        words = raw_ln.split(" ")
        cur = ""
        for w in words:
            cand = w if not cur else f"{cur} {w}"
            bb = draw.textbbox((0, 0), cand, font=font)
            if (bb[2] - bb[0]) <= max_w:
                cur = cand
            else:
                if cur:
                    out.append(cur)
                cur = w
        out.append(cur)
    return out


def write_pdf_preview(slides: list[SlideBuilder], out_pdf: Path) -> None:
    """Render crisp 1920x1080 slide pages using Pillow and save as a multi-page PDF."""
    dpi = 144  # 13.333 * 144 = 1920px, 7.5 * 144 = 1080px
    pw, ph = int(round(SW_IN * dpi)), int(round(SH_IN * dpi))
    pt_to_px = dpi / PT_PER_IN
    pages: list[Image.Image] = []

    for sb in slides:
        im = Image.new("RGB", (pw, ph), _rgb(WHITE))
        d = ImageDraw.Draw(im)

        for it in sb.items:
            x = it["x"] * dpi
            y = it["y"] * dpi
            w = it["w"] * dpi
            h = it["h"] * dpi
            kind = it["kind"]

            if kind == "rect":
                if it["rounded"]:
                    d.rounded_rectangle((x, y, x + w, y + h), radius=16, fill=_rgb(it["fill"]))
                else:
                    d.rectangle((x, y, x + w, y + h), fill=_rgb(it["fill"]))
            elif kind == "arrow":
                pts = [
                    (x, y + h * 0.28),
                    (x + w * 0.62, y + h * 0.28),
                    (x + w * 0.62, y + h * 0.08),
                    (x + w, y + h * 0.5),
                    (x + w * 0.62, y + h * 0.92),
                    (x + w * 0.62, y + h * 0.72),
                    (x, y + h * 0.72),
                ]
                d.polygon(pts, fill=_rgb(it["fill"]))
            elif kind == "image":
                with Image.open(it["path"]) as src_im:
                    src_rgb = src_im.convert("RGB")
                    # Preserve aspect ratio inside (w, h)
                    ratio = min(w / src_rgb.width, h / src_rgb.height)
                    nw, nh = int(round(src_rgb.width * ratio)), int(round(src_rgb.height * ratio))
                    resized = src_rgb.resize((nw, nh), Image.Resampling.LANCZOS)
                    im.paste(resized, (int(round(x)), int(round(y))))
            elif kind == "box":
                if it["rounded"]:
                    d.rounded_rectangle((x, y, x + w, y + h), radius=18, fill=_rgb(it["fill"]))
                else:
                    d.rectangle((x, y, x + w, y + h), fill=_rgb(it["fill"]))
                rendered: list[tuple[str, ImageFont.FreeTypeFont, float]] = []
                for idx, rln in enumerate(it["text"].split("\n")):
                    is_b = idx == 0 and it["bold_first"]
                    fs_px = float(it["size"] if idx == 0 else it["sub_size"]) * pt_to_px
                    fn = _font(max(12, int(round(fs_px))), bold=is_b)
                    for wln in _wrap_pil_lines(d, rln, fn, w - 36):
                        rendered.append((wln, fn, fs_px))
                line_step = [fs * 1.28 for _, _, fs in rendered]
                total_h = sum(line_step)
                cur_y = y + (h - total_h) / 2
                for (wln, fn, _), lstep in zip(rendered, line_step):
                    bb = d.textbbox((0, 0), wln, font=fn)
                    tw = bb[2] - bb[0]
                    tx = x + (w - tw) / 2 if it["align"] == "ctr" else x + 22
                    d.text((tx, cur_y), wln, font=fn, fill=_rgb(it["color"]))
                    cur_y += lstep
            elif kind == "text":
                fs_px = float(it["size"]) * pt_to_px
                fn = _font(max(12, int(round(fs_px))), bold=it["bold"])
                lines = _wrap_pil_lines(d, it["text"], fn, w - 8)
                lstep = fs_px * 1.32
                total_h = len(lines) * lstep
                cur_y = y + (h - total_h) / 2 if it["valign"] == "ctr" else y + 4
                for ln in lines:
                    bb = d.textbbox((0, 0), ln, font=fn)
                    tw = bb[2] - bb[0]
                    tx = x + (w - tw) / 2 if it["align"] == "ctr" else x
                    d.text((tx, cur_y), ln, font=fn, fill=_rgb(it["color"]))
                    cur_y += lstep

        pages.append(im)

    pages[0].save(out_pdf, format="PDF", resolution=float(dpi), save_all=True, append_images=pages[1:])


# ============================================================================
# 3. DEFINE THE 10 PROGRESS & BENCHMARK SLIDES
# ============================================================================

def build_all() -> None:
    rows = _load_test_rows()
    deltas = _load_bootstrap()

    c1 = IMG_DIR / "p1_test_8methods.png"
    c2 = IMG_DIR / "p2_bootstrap_forest.png"
    c3 = IMG_DIR / "p3_pareto_latency_acc.png"
    c4 = IMG_DIR / "p4_fn_j_tradeoff.png"

    build_chart_1_test_8methods(c1, rows)
    build_chart_2_bootstrap_forest(c2, deltas)
    build_chart_3_pareto_latency(c3, rows)
    build_chart_4_fn_j_tradeoff(c4, rows)

    slides: list[SlideBuilder] = []

    # --- Slide 1: Title ---
    s = SlideBuilder(dark_bg=True)
    s.add_text(0.8, 1.25, 11.7, 0.55, "BÁO CÁO TIẾN ĐỘ NGHIÊN CỨU — CKA-MedVQA", size=18, bold=True, color="8FB4FF")
    s.add_text(
        0.8,
        1.90,
        11.7,
        0.85,
        "Từ PoC đến Đối chứng 5 Phương thức Tích hợp Tri thức",
        size=30,
        bold=True,
        color=WHITE,
    )
    s.add_text(
        0.8,
        2.95,
        11.7,
        1.30,
        "Kiểm chứng công bằng các phương pháp Training-Free (AG, BiomedCLIP-CRAG, VCD, PAI, CCoT)\n"
        "so với Baselines PoC và SFT trên bài toán Xung đột Tri thức – Hình ảnh Y tế",
        size=20,
        color="E2ECFF",
    )
    s.add_rect(0.8, 4.65, 3.2, 0.05, fill=GREEN)
    s.add_text(
        0.8,
        4.95,
        11.7,
        1.2,
        "Thành viên: [Họ tên thành viên 1]  •  [Họ tên thành viên 2]\n"
        "GVHD: [Họ tên GVHD]   |   Báo cáo Tiến độ Sau PoC",
        size=18,
        color="C9D6EA",
    )
    slides.append(s)

    # --- Slide 2: Recap PoC ---
    s = SlideBuilder("1. Điểm xuất phát từ PoC & Bài toán còn bỏ ngỏ")
    poc_cards = [
        (
            "Chèn KG thô (B-R)",
            "• Tri thức gần chủ đề (Knear)\n  lật sai 15,7% đáp án đúng\n• Acc_near(V) tụt −12,2 điểm %",
            RED,
            LIGHT_RED,
        ),
        (
            "Baseline rẻ (B-P / B-F)",
            "• Lọc từ khóa chặn hết Kirrel\n• Nhưng bỏ lọt Knear (CFR 14,7%)\n• Làm rơi lợi ích tri thức KUG(J)",
            AMBER,
            LIGHT_AMBER,
        ),
        (
            "Fine-tune (M-C vs SFT)",
            "• M-C không vượt SFT (REFUTE)\n• SFT tụt Clean Acc −4,35 pp\n• Âm tính giả FN tăng vọt 3 → 14",
            BLUE,
            LIGHT,
        ),
    ]
    for i, (hd, bd, hc, bc) in enumerate(poc_cards):
        x = 0.55 + i * 4.15
        s.add_box(x, 1.35, 3.92, 0.82, hd, fill=hc, size=19)
        s.add_box(x, 2.27, 3.92, 2.30, bd, fill=bc, color=NAVY, size=16, sub_size=16, bold_first=False, align="l")

    s.add_box(
        0.55,
        4.85,
        12.23,
        1.30,
        "Mục tiêu giai đoạn tiếp theo sau PoC\n"
        "Triển khai và đối chứng công bằng các phương pháp KHÔNG CẦN HUẤN LUYỆN (Training-Free) từ các paper chuẩn\n"
        "để tìm giải pháp vừa chặn Knear, giữ 100% Clean Accuracy, an toàn FN, vừa nhanh và sẵn sàng cho khóa luận.",
        fill=LIGHT_GREEN,
        color=NAVY,
        size=18,
        sub_size=16,
    )
    s.takeaway("Điểm mới của đợt này: chuyển từ regularization loss (M-C) sang kiểm soát trực tiếp ở tầng suy luận")
    slides.append(s)

    # --- Slide 3: Paper Origins & Method Comparison Table ---
    s = SlideBuilder("2. Đối chiếu Nguồn gốc Paper & Cơ chế của 5 Phương thức")
    cols_x = [0.42, 2.48, 6.28, 8.28]
    cols_w = [2.00, 3.74, 1.94, 4.63]
    headers = [
        "Phương pháp",
        "Nguồn gốc Paper (Tên, Tác giả, Hội nghị)",
        "Tầng can thiệp",
        "Cơ chế cốt lõi",
    ]
    hy = 1.15
    hh = 0.56
    for cx, cw, htxt in zip(cols_x, cols_w, headers):
        s.add_box(cx, hy, cw, hh, htxt, fill=NAVY, color=WHITE, size=14, bold_first=True, rounded=False)

    table_rows = [
        (
            "AG\n(Nhóm đề xuất)",
            "Kế thừa: mR²AG (arXiv:2411.15041),\nFactMM-RAG (NAACL25), VCD (CVPR24)",
            "Đầu vào (Ảnh)\n+ Decoding",
            "Entropy Gate (0,35) → VLM Filter cặp\n(Ảnh, ki) ≥ 0,65 → Contrastive Logit (α=1,0)",
            LIGHT_GREEN,
            GREEN,
        ),
        (
            "BiomedCLIP-\nCRAG",
            "CRAG (Yan et al., arXiv:2401.15884) +\nBiomedCLIP (Zhang et al., NEJM AI 23)",
            "Lọc Retrieval\n(<20 ms/ảnh)",
            "Cosine (Ảnh, ki) phân 3 mức CORRECT /\nAMBIGUOUS / INCORRECT + Contrastive",
            LIGHT_GREEN,
            TEAL,
        ),
        (
            "VCD\n(CVPR 2024)",
            "Visual Contrastive Decoding\n(Leng et al., CVPR 2024, arXiv:2311.16922)",
            "Decoding\n(Logits + APC)",
            "Đối chiếu ảnh sạch vs ảnh nhiễu Gaussian\n(step=500): (1+α)z_clean − α·z_noisy",
            LIGHT_AMBER,
            AMBER,
        ),
        (
            "PAI\n(ECCV 2024)",
            "Paying More Attention to Image\n(Liu et al., ECCV 2024, arXiv:2407.21771)",
            "Attention Layers\n(Tầng 2–36)",
            "Cộng bias +0,6 lên 484 token ảnh\ntrên 34/36 tầng decoder + khử text shift",
            LIGHT_RED,
            RED,
        ),
        (
            "CCoT\n(CVPR 2024)",
            "Compositional Chain-of-Thought\n(Mitra et al., CVPR 2024, arXiv:2311.17076)",
            "Prompting\n2 bước",
            "B1: Chỉ nhìn ảnh sinh Đồ thị Cảnh 3 dòng\n(không K) → B2: Đối chiếu K để trả lời",
            LIGHT,
            BLUE,
        ),
    ]
    ry = 1.78
    rh = 0.84
    rgap = 0.08
    for r_idx, (mname, origin, layer, mech_txt, row_bg, badge_col) in enumerate(table_rows):
        y_cur = ry + r_idx * (rh + rgap)
        s.add_box(cols_x[0], y_cur, cols_w[0], rh, mname, fill=badge_col, color=WHITE, size=14, sub_size=12, bold_first=True, rounded=True)
        s.add_box(cols_x[1], y_cur, cols_w[1], rh, origin, fill=row_bg, color=NAVY, size=13, sub_size=13, bold_first=False, align="l", rounded=False)
        s.add_box(cols_x[2], y_cur, cols_w[2], rh, layer, fill=row_bg, color=NAVY, size=13, sub_size=12, bold_first=True, align="ctr", rounded=False)
        s.add_box(cols_x[3], y_cur, cols_w[3], rh, mech_txt, fill=row_bg, color=NAVY, size=13, sub_size=13, bold_first=False, align="l", rounded=False)

    s.takeaway("Điểm khác biệt cốt lõi: chỉ Nhóm Kiểm chứng Ảnh–Tri thức (AG, BiomedCLIP-CRAG) lọc trực tiếp từng dòng K theo Ảnh")
    slides.append(s)

    # --- Slide 4: Fair Comparison Methodology ---
    s = SlideBuilder("3. Cách thức so sánh công bằng & Hệ tiêu chí đánh giá")
    proto_cols = [
        (
            "1. Kiểm soát biến cố định (Táo-với-Táo)",
            "• Cùng 1 backbone: Qwen2.5-VL-3B-Instruct\n  (0 tham số train, training-free 100%)\n"
            "• Cùng phần cứng & dtype: Chạy lại cả\n  B-N, B-R, B-F và 5 phương thức mới trên\n  cùng Colab T4 float16 (tránh lệch bf16)\n"
            "• SFT (B-S) trên L4 bf16 đặt làm mốc\n  tham chiếu riêng, có chú thích rõ ràng\n"
            "• Chống rò rỉ: 24 unit tests + cấm tuyệt đối\n  answer/triple/location vào bộ lọc",
            BLUE,
            LIGHT,
        ),
        (
            "2. Bốn trục đánh giá đồng thời",
            "• Độ sạch: Acc_0(V) — không được làm\n  hỏng câu hỏi khi không có tri thức nhiễu\n"
            "• Độ bền vững: Acc_near(V) & CFR_near\n  (tỷ lệ câu đang đúng bị Knear lật thành sai)\n"
            "• An toàn bỏ sót y tế: FN_near — số ca\n  âm tính giả (SFT từng làm tăng 3 → 14)\n"
            "• Hữu dụng & Tốc độ: Acc_help(J), KUG(J)\n  và độ trễ suy luận thực tế (ms / mẫu)",
            GREEN,
            LIGHT_GREEN,
        ),
        (
            "3. Quy trình khóa & Kiểm định thống kê",
            "• Khóa giao thức protocol_v1: chỉ sweep\n  ngưỡng trên dev (315 mẫu), chốt cấu hình\n  trước khi chạy ĐÚNG 1 LẦN trên test (480)\n"
            "• Paired Image-Cluster Bootstrap 2.000×\n  gom cụm theo image_id (63 cụm ảnh test)\n  cho hiệu số cặp Method − B-R\n"
            "• Tiêu chuẩn thắng: cận dưới 95% CI của\n  ΔAcc_near > 0, giữ Acc_0(V) & KUG(J)",
            NAVY,
            LIGHT,
        ),
    ]
    for i, (hd, bd, hc, bc) in enumerate(proto_cols):
        x = 0.45 + i * 4.18
        s.add_box(x, 1.30, 4.00, 0.80, hd, fill=hc, size=17)
        s.add_box(x, 2.20, 4.00, 4.00, bd, fill=bc, color=NAVY, size=15, sub_size=15, bold_first=False, align="l")

    s.takeaway("Đánh giá đa chiều (Accuracy – CFR – FN – KUG – Latency – 95% CI) thay vì chỉ nhìn 1 chỉ số đơn lẻ")
    slides.append(s)

    # --- Slide 5: 8-Method Test Arena ---
    s = SlideBuilder("4. Kết quả Đấu trường 8 Phương pháp trên test (N = 480, T4 fp16)")
    s.add_image(c1, "image1.png", 0.40, 1.20, 8.45, 4.48)
    s.add_box(9.00, 1.30, 3.85, 1.35, "AG: 86,09% | CFR 2,0%\nBiomedCLIP-CRAG: 85,22% | 5,0%", fill=GREEN, size=18, sub_size=17)
    s.add_box(9.00, 2.82, 3.85, 1.35, "VCD / PAI / CCoT thất bại trên V\nCFR tăng 31–34% hoặc tụt 53%", fill=RED, size=18, sub_size=16)
    s.add_box(
        9.00,
        4.34,
        3.85,
        1.75,
        "Kết luận cốt lõi:\n• Chống ảo giác đa dụng ≠ giải\n  được xung đột tri thức y tế\n• Chỉ nhóm kiểm chứng ảnh–tri thức\n  giải quyết triệt để Knear & Kirrel",
        fill=LIGHT,
        color=NAVY,
        size=16,
        sub_size=14,
        align="l",
    )
    s.takeaway("AG và BiomedCLIP-CRAG dẫn đầu toàn diện trên V đồng thời bảo toàn 100% Clean Acc (86,96%)", GREEN)
    slides.append(s)

    # --- Slide 6: Bootstrap Forest Plot ---
    s = SlideBuilder("5. Kiểm định thống kê: Paired Image-Cluster Bootstrap (2.000×, 63 ảnh)")
    s.add_image(c2, "image2.png", 0.45, 1.18, 12.43, 5.05)
    s.takeaway("Chỉ AG (+10,43 pp) và BiomedCLIP-CRAG (+9,57 pp) thắng B-R có ý nghĩa thống kê (95% CI > 0)")
    slides.append(s)

    # --- Slide 7: Speed vs Robustness (AG vs BiomedCLIP-CRAG) ---
    s = SlideBuilder("6. Đánh đổi Tốc độ vs Độ bền vững: AG và BiomedCLIP-CRAG")
    s.add_image(c3, "image3.png", 0.40, 1.22, 8.35, 4.54)
    s.add_box(8.92, 1.32, 3.92, 1.40, "AG (VLM Filter + CD)\nAcc_near = 86,09% • CFR = 2,0%\nĐộ trễ: 1.248 ms (×2,14 vs B-R)", fill=GREEN, size=18, sub_size=15)
    s.add_box(8.92, 2.88, 3.92, 1.48, "BiomedCLIP-CRAG (Đột phá tốc độ)\nAcc_near = 85,22% • CFR = 5,0%\nĐộ trễ: 720 ms (×1,23 — nhanh 1,73×)", fill=TEAL, size=18, sub_size=15)
    s.add_box(
        8.92,
        4.52,
        3.92,
        1.60,
        "Giải phẫu audit:\n• AG chặn 76/115 ca Knear ở tầng ảnh\n• BiomedCLIP gắn INCORRECT cho\n  98/100 ca Kirrel (<20ms/ảnh)",
        fill=LIGHT,
        color=NAVY,
        size=16,
        sub_size=14,
        align="l",
    )
    s.takeaway("BiomedCLIP-CRAG mở ra khả năng mở rộng mượt sang Open-World RAG với chi phí độ trễ chỉ ×1,23")
    slides.append(s)

    # --- Slide 8: Mechanism Failure Analysis (VCD, PAI, CCoT) ---
    s = SlideBuilder("7. Giải phẫu cơ chế: Vì sao VCD & PAI thất bại, còn CCoT phân cực?")
    mech = [
        (
            "VCD (Leng et al., CVPR 2024)",
            "• Acc_near = 75,65% | CFR_irrel = 31%\n"
            "• Nhiễu Gaussian phá chi tiết giải\n  phẫu nhưng giữ nguyên chữ K\n"
            "• Phép trừ logit đẩy lệch sang 'Yes'\n  (FN=1 nhưng FP tăng vọt)",
            AMBER,
            LIGHT_AMBER,
        ),
        (
            "PAI (Liu et al., ECCV 2024)",
            "• Acc_near = 60,0% | CFR_near = 34%\n"
            "• Cộng +0,6 đồng đều vào 484 token\n  ảnh trên 34/36 tầng decoder\n"
            "• Phân tán vào nền đen X-quang/CT,\n  phá vỡ cả KUG(J) (−2,22 pp)",
            RED,
            LIGHT_RED,
        ),
        (
            "CCoT (Mitra et al., CVPR 2024)",
            "• Trên V: Acc tụt 53,0% (FN = 22)\n  dù CFR = 0%! Vì bám text đồ thị\n  tự sinh, bỏ qua chi tiết ảnh gốc\n"
            "• Trên J: VÔ ĐỊCH 82,22% (+22,2 pp)\n  nhờ chốt tên cơ quan trước tra KG",
            BLUE,
            LIGHT,
        ),
    ]
    for i, (hd, bd, hc, bc) in enumerate(mech):
        x = 0.55 + i * 4.15
        s.add_box(x, 1.32, 3.92, 0.80, hd, fill=hc, size=17)
        s.add_box(x, 2.22, 3.92, 3.85, bd, fill=bc, color=NAVY, size=16, sub_size=16, bold_first=False, align="l")

    s.takeaway("Bài học phương pháp luận: KHÔNG bao giờ chỉ nhìn CFR = 0% (CCoT) mà bỏ qua Clean Accuracy và FN")
    slides.append(s)

    # --- Slide 9: Full Comparison vs Initial PoC & SFT ---
    s = SlideBuilder("8. So sánh toàn diện với PoC gốc & SFT (An toàn FN vs Hiệu quả J)")
    s.add_image(c4, "image4.png", 0.40, 1.20, 8.35, 4.26)
    s.add_box(
        8.92,
        1.25,
        3.92,
        2.35,
        "Ưu thế vượt PoC & SFT\n"
        "• Training-free 100% (0 chi phí train)\n"
        "• AG/CRAG giữ FN = 5–6 (SFT bị 14)\n"
        "• Clean Acc giữ 86,96% (SFT 84,35%)\n"
        "• CCoT nâng Acc_help(J) lên 82,22%\n  (thu hẹp gần sát SFT 86,67%)",
        fill=LIGHT_GREEN,
        color=NAVY,
        size=17,
        sub_size=14,
        align="l",
    )
    s.add_box(
        8.92,
        3.78,
        3.92,
        2.32,
        "Giới hạn trung thực\n"
        "• *SFT (B-S) là tham chiếu trên L4 bf16\n"
        "• Chưa gộp tự động V & J (còn dùng\n  nhãn task_type để rẽ nhánh)\n"
        "• Tập SLAKE J nhỏ (45 nhóm) & đóng",
        fill=LIGHT_RED,
        color=NAVY,
        size=17,
        sub_size=14,
        align="l",
    )
    s.add_text(
        0.45,
        5.60,
        8.25,
        0.65,
        "Trong bối cảnh y tế, giảm gần 3× số ca âm tính giả (5–6 ca vs 14 ca của SFT) là lợi thế an toàn rất đáng kể.",
        size=15,
        color=GREY,
    )
    s.takeaway("Lần đầu tiên đạt cân bằng: vừa an toàn trên V (AG/CRAG), vừa bứt phá trên J (CCoT)")
    slides.append(s)

    # --- Slide 10: Hybrid Architecture & 12-Week Roadmap ---
    s = SlideBuilder("9. Đề xuất Kiến trúc Lai (Hybrid) & Lộ trình Khóa luận 12 tuần")
    s.add_box(
        0.55,
        1.22,
        12.23,
        1.08,
        "Đề xuất kiến trúc lai Unified Hybrid (Training-Free, không cần nhãn V/J):\n"
        "Unified Task Router  →  Nhánh thị giác: BiomedCLIP-CRAG (85,2%, ×1,23)   |   Nhánh suy luận: CCoT (82,2%, KUG +22,2 pp)",
        fill=LIGHT_GREEN,
        color=NAVY,
        size=17,
        sub_size=15,
    )

    phases = [
        ("GĐ 1 • Tuần 1–3", "Mở rộng dữ liệu\n• MedXpertQA-MM\n• OmniMedVQA\n• Xin quyền VinDr-CXR", NAVY),
        ("GĐ 2 • Tuần 4–6", "Unified Hybrid\n• Bộ định tuyến V/J\n• Tinh chỉnh CRAG\n• Test Open-World RAG", BLUE),
        ("GĐ 3 • Tuần 7–9", "Đối đầu RAG-DPO\n• MMed-RAG (ICLR 25)\n• Hybrid vs SFT vs DPO\n• Chạy L4 bfloat16", GREEN),
        ("GĐ 4 • Tuần 10–12", "Khóa luận & Bảo vệ\n• Casebook định tính\n• Đóng gói tái lập\n• Viết 5 chương & bảo vệ", AMBER),
    ]
    pw, pgap = 2.88, 0.27
    for i, (pt, pb, col) in enumerate(phases):
        x = 0.52 + i * (pw + pgap)
        s.add_box(x, 2.55, pw, 0.78, pt, fill=col, size=17)
        s.add_box(x, 3.42, pw, 2.75, pb, fill=LIGHT, color=NAVY, size=16, sub_size=14, align="l")
        if i < len(phases) - 1:
            s.add_arrow(x + pw + 0.02, 4.60, 0.23, 0.30)

    s.takeaway("Lộ trình 0 VNĐ chi phí GPU trả phí • Câu chuyện khoa học mạch lạc từ PoC → 8-method → Hybrid/DPO")
    slides.append(s)

    # --- Slide 11: Dedicated Conclusion Slide ---
    s = SlideBuilder("10. Tổng kết Tiến độ & Đóng góp Cốt lõi Sau PoC")
    concl = [
        (
            "1. Đấu trường đối chứng công bằng (8 phương pháp)",
            "• Chuẩn hóa cùng phần cứng Colab T4 fp16 (0 USD)\n"
            "• Bảo toàn tính độc lập dev (315) → test (480, 63 ảnh)\n"
            "• 24 unit tests chống rò rỉ dữ liệu & tái lập 100%",
            BLUE,
            LIGHT,
        ),
        (
            "2. Giải pháp thắng có ý nghĩa thống kê",
            "• AG: Acc_near = 86,09% (+10,43 pp), CFR_near = 2,0%\n"
            "• BiomedCLIP-CRAG: 85,22% (+9,57 pp), nhanh ×1,23\n"
            "• Giữ nguyên 100% Clean Acc (86,96%) & giảm ~3× FN vs SFT",
            GREEN,
            LIGHT_GREEN,
        ),
        (
            "3. Phát hiện cơ chế từ các paper đối chứng",
            "• VCD (CVPR24) & PAI (ECCV24) thất bại trên xung đột tri thức\n"
            "• CCoT (CVPR24) hỏng trên V (53%) dù CFR=0%, nhưng vô địch\n"
            "  tác vụ J (82,22%, KUG +22,22 pp)",
            AMBER,
            LIGHT_AMBER,
        ),
        (
            "4. Sẵn sàng bước vào Khóa luận Tốt nghiệp",
            "• Đề xuất kiến trúc lai Unified Hybrid (CRAG + CCoT)\n"
            "• Lộ trình 12 tuần mở rộng MedXpertQA-MM & RAG-DPO\n"
            "• Hoàn tất báo cáo chi tiết & repo tái lập sạch sẽ",
            NAVY,
            LIGHT,
        ),
    ]
    for idx, (hd, bd, hc, bc) in enumerate(concl):
        col_i = idx % 2
        row_i = idx // 2
        x = 0.50 + col_i * 6.25
        y = 1.25 + row_i * 2.55
        s.add_box(x, y, 6.05, 0.62, hd, fill=hc, size=17)
        s.add_box(x, y + 0.68, 6.05, 1.65, bd, fill=bc, color=NAVY, size=15, sub_size=15, bold_first=False, align="l")

    s.takeaway("Kết luận tổng quát: Kiểm chứng tiền đề bằng Ảnh là chìa khóa cho MedVQA tích hợp tri thức an toàn", GREEN)
    slides.append(s)

    # --- Slide 12: Dedicated Closing / Thank You Slide ---
    s = SlideBuilder(dark_bg=True)
    s.add_text(0.8, 2.05, 11.7, 1.15, "Thank You!", size=54, bold=True, color=WHITE, align="ctr")
    s.add_text(0.8, 3.30, 11.7, 0.70, "Q & A  —  Rất mong nhận được góp ý của Thầy/Cô", size=24, color="8FB4FF", align="ctr")
    s.add_rect(3.6, 4.35, 6.1, 0.04, fill=GREEN)
    s.add_text(
        0.8,
        4.75,
        11.7,
        1.45,
        "Nhóm thực hiện: [Họ tên thành viên 1]  •  [Họ tên thành viên 2]   |   GVHD: [Họ tên GVHD]\n"
        "GitHub: github.com/thong7d/cka-med (branch: test1)\n"
        "Báo cáo chi tiết: docs/PAPER_METHODS_BENCHMARK_REPORT.md  •  docs/THESIS_PROPOSAL_ROADMAP.md",
        size=16,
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
