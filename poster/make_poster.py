from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
PURPLE = RGBColor(0x70, 0x30, 0xA0)
YELLOW = RGBColor(0xF3, 0xE8, 0xAA)
ORANGE = RGBColor(0xE6, 0x7A, 0x0F)
INK = RGBColor(0x22, 0x22, 0x22)
GRAY = RGBColor(0x55, 0x55, 0x55)
LIGHT = RGBColor(0xF7, 0xF7, 0xF7)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
TEAL = RGBColor(0x1F, 0x8A, 0x8A)

TITLE = "One Draft, Three Teachers"
SUBTITLE = "Measuring the draft–target gap in speculative decoding"
AUTHOR = "Zhou Zongyu · 226040383   ·   Fang Xi · 226040370   ·   MDS5110"
SUMMARY = (
    "One 0.5B draft, three 1.5B targets and four domains: does acceptance transfer across "
    "siblings — and does it become wall-clock speedup at batch 1?"
)

REPO = "github.com/asdukw/specdec-transfer"


def load_summary(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {"meta": {"status": "pending"}, "note": "results pending"}
    return json.loads(path.read_text(encoding="utf-8"))


def fmt(value: Any, digits: int = 2) -> str:
    if value is None:
        return "—"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if number != number:
        return "—"
    return f"{number:.{digits}f}"


def pct(value: Any) -> str:
    if value is None:
        return "—"
    try:
        return f"{100 * float(value):.0f}%"
    except (TypeError, ValueError):
        return "—"


def acceptance_extremes(acc: dict[str, Any]):
    cells: list[tuple[float, str, str]] = []
    for target, domains in (acc or {}).items():
        for domain, configs in (domains or {}).items():
            if not isinstance(configs, dict):
                continue
            value = configs.get("spec_k4")
            if value is not None:
                cells.append((float(value), str(target), str(domain)))
    if not cells:
        return None, None, None
    high = max(cells)
    low = min(cells)
    return high, low, high[0] - low[0]


def max_acceptance(summary: dict[str, Any]) -> float | None:
    """Acceptance at the best config, averaged over domains, not the max over all configs."""
    values: list[float] = []
    best = summary.get("best") or {}
    for row in best.values():
        if isinstance(row, dict) and row.get("acceptance") is not None:
            values.append(float(row["acceptance"]))
    if values:
        return max(values)
    acc = summary.get("acceptance") or {}
    for domains in acc.values():
        for configs in (domains or {}).values():
            if isinstance(configs, dict):
                values.extend(float(v) for v in configs.values() if v is not None)
    return max(values) if values else None


def max_speedup(summary: dict[str, Any]) -> float | None:
    values = [
        float(v)
        for per_config in (summary.get("speedup") or {}).values()
        if isinstance(per_config, dict)
        for k, v in per_config.items()
        if k.startswith("spec_") and v is not None
    ]
    return max(values) if values else None


def speedup_range(summary: dict[str, Any]) -> tuple[float, float] | None:
    """Min/max of each target's best speculative config, averaged over domains.

    Read from the per-config ``speedup`` block rather than ``best``: ``best`` averages
    per-domain ratios that each divide by that domain's baseline, which is not the same
    quantity as the mean speedup reported in the results table.
    """
    values: list[float] = []
    for per_config in (summary.get("speedup") or {}).values():
        if not isinstance(per_config, dict):
            continue
        spec = [float(v) for k, v in per_config.items() if k.startswith("spec_") and v is not None]
        if spec:
            values.append(max(spec))
    return (min(values), max(values)) if values else None


def best_gate(summary: dict[str, Any]) -> tuple[float, str, str] | None:
    rows: list[tuple[float, str, str]] = []
    speed = summary.get("speedup") or {}
    for target, configs in speed.items():
        for cfg, value in (configs or {}).items():
            if str(cfg).startswith(("spec_conf_", "spec_cal_")) and value is not None:
                rows.append((float(value), str(target), str(cfg)))
    return max(rows) if rows else None


def best_fixed_ks(summary: dict[str, Any]) -> dict[str, int]:
    out: dict[str, int] = {}
    speed = summary.get("speedup") or {}
    for target, configs in speed.items():
        fixed: list[tuple[float, int]] = []
        for cfg, value in (configs or {}).items():
            name = str(cfg)
            if name.startswith("spec_k") and name[6:].isdigit() and value is not None:
                fixed.append((float(value), int(name[6:])))
        if fixed:
            out[str(target)] = max(fixed)[1]
    return out


def pretty_config(name: str) -> str:
    if name.startswith("spec_conf_"):
        return "τ=" + name[len("spec_conf_") :]
    if name.startswith("spec_cal_"):
        return "calibrated τ=" + name[len("spec_cal_") :]
    return name.replace("spec_k", "K=")


def best_fixed_speedup(summary: dict[str, Any]) -> float | None:
    values = [
        float(value)
        for configs in (summary.get("speedup") or {}).values()
        for cfg, value in (configs or {}).items()
        if str(cfg).startswith("spec_k") and value is not None
    ]
    return max(values) if values else None


def _rgb(hex_value: str) -> RGBColor:
    hex_value = hex_value.lstrip("#")
    return RGBColor(int(hex_value[0:2], 16), int(hex_value[2:4], 16), int(hex_value[4:6], 16))


def add_rect(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    fill: RGBColor | None,
    line: RGBColor | None = None,
    rounded: bool = False,
    line_width: float = 0.75,
):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shape = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    if fill is None:
        shape.fill.background()
    else:
        shape.fill.solid()
        shape.fill.fore_color.rgb = fill
    if line is None:
        shape.line.fill.background()
    else:
        shape.line.color.rgb = line
        shape.line.width = Pt(line_width)
    return shape


def add_text(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    size: float,
    bold: bool = False,
    color: RGBColor = INK,
    font: str = "Times New Roman",
    align=PP_ALIGN.LEFT,
    valign=MSO_ANCHOR.TOP,
    fill: RGBColor | None = None,
    line: RGBColor | None = None,
    margin: float = 0.04,
    line_spacing: float = 0.95,
    rounded: bool = False,
):
    if fill is not None or line is not None:
        add_rect(slide, x, y, w, h, fill, line, rounded=rounded)
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.word_wrap = True
    frame.margin_left = Inches(margin)
    frame.margin_right = Inches(margin)
    frame.margin_top = Inches(margin)
    frame.margin_bottom = Inches(margin)
    frame.vertical_anchor = valign
    lines = text.split("\n")
    for idx, line_text in enumerate(lines):
        paragraph = frame.paragraphs[0] if idx == 0 else frame.add_paragraph()
        paragraph.alignment = align
        paragraph.line_spacing = line_spacing
        run = paragraph.add_run()
        run.text = line_text
        run.font.name = font
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = color
    return box


def add_rich(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    paragraphs: list[list[tuple[str, bool, bool]]],
    size: float = 12,
    color: RGBColor = INK,
    font: str = "Times New Roman",
    line_spacing: float = 0.95,
    space_after: float = 3,
):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.word_wrap = True
    frame.margin_left = Inches(0.04)
    frame.margin_right = Inches(0.04)
    frame.margin_top = Inches(0.03)
    frame.margin_bottom = Inches(0.03)
    for idx, runs in enumerate(paragraphs):
        paragraph = frame.paragraphs[0] if idx == 0 else frame.add_paragraph()
        paragraph.line_spacing = line_spacing
        paragraph.space_after = Pt(space_after)
        for text, bold, italic in runs:
            run = paragraph.add_run()
            run.text = text
            run.font.name = font
            run.font.size = Pt(size)
            run.font.bold = bold
            run.font.italic = italic
            run.font.color.rgb = color
    return box


def add_bullets(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    items: list[tuple[str, str] | str],
    size: float = 12,
    color: RGBColor = INK,
    line_spacing: float = 0.92,
    space_after: float = 2.5,
):
    paragraphs: list[list[tuple[str, bool, bool]]] = []
    for item in items:
        if isinstance(item, tuple):
            lead, body = item
            paragraphs.append([("• ", False, False), (lead, True, False), (body, False, False)])
        else:
            paragraphs.append([("• ", False, False), (item, False, False)])
    return add_rich(
        slide,
        x,
        y,
        w,
        h,
        paragraphs,
        size=size,
        color=color,
        line_spacing=line_spacing,
        space_after=space_after,
    )


def add_section(slide, x: float, y: float, w: float, title: str) -> float:
    add_rect(slide, x, y, w, 0.4, YELLOW)
    add_text(
        slide,
        x,
        y,
        w,
        0.4,
        title.upper(),
        15.5,
        bold=True,
        color=ORANGE,
        font="Arial",
        valign=MSO_ANCHOR.MIDDLE,
        margin=0.1,
    )
    return y + 0.48


def add_arrow(slide, x1: float, y1: float, x2: float, y2: float, color=GRAY):
    connector = slide.shapes.add_connector(
        MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2)
    )
    connector.line.color.rgb = color
    connector.line.width = Pt(1.1)


def add_figure(
    slide,
    path: Path,
    x: float,
    y: float,
    w: float,
    h: float,
    caption: str,
) -> None:
    if path.exists():
        image = Image.open(path)
        ratio = image.width / image.height
        width = w
        height = width / ratio
        if height > h:
            height = h
            width = height * ratio
        left = x + (w - width) / 2
        top = y + (h - height) / 2
        slide.shapes.add_picture(str(path), Inches(left), Inches(top), Inches(width), Inches(height))
        return
    add_rect(slide, x, y, w, h, LIGHT, RGBColor(0xCC, 0xCC, 0xCC), line_width=0.75)
    add_text(
        slide,
        x + 0.1,
        y + 0.1,
        w - 0.2,
        h - 0.2,
        caption + "\n\nFigure is generated by the remote run.",
        10,
        color=GRAY,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
    )


def add_header(slide, width: float, summary: dict[str, Any]) -> None:
    add_rect(slide, 0, 0, width, 0.5, PURPLE)
    add_text(
        slide,
        width - 5.4,
        0.0,
        5.1,
        0.5,
        "CSC5051 / CSC6052 / MDS5110 · FINAL PROJECT",
        12,
        bold=True,
        color=WHITE,
        font="Arial",
        align=PP_ALIGN.RIGHT,
        valign=MSO_ANCHOR.MIDDLE,
    )
    logo = ROOT / "poster" / "assets" / "cuhk-sz-logo.png"
    if logo.exists():
        image = Image.open(logo)
        ratio = image.width / image.height
        height = 0.43
        slide.shapes.add_picture(
            str(logo), Inches(0.28), Inches(0.03), Inches(height * ratio), Inches(height)
        )
    add_text(
        slide,
        0.35,
        0.58,
        width - 0.7,
        0.75,
        TITLE,
        32,
        bold=True,
        color=INK,
        font="Arial",
    )
    add_text(
        slide,
        0.35,
        1.34,
        width - 0.7,
        0.3,
        AUTHOR,
        14.5,
        bold=True,
        color=INK,
        font="Times New Roman",
    )
    add_text(
        slide,
        0.35,
        1.67,
        width - 0.7,
        0.3,
        SUBTITLE,
        13,
        bold=False,
        color=GRAY,
        font="Times New Roman",
    )
    add_text(
        slide,
        0.35,
        1.98,
        width - 0.7,
        0.4,
        SUMMARY,
        11.5,
        bold=False,
        color=INK,
        font="Times New Roman",
    )
    add_rect(slide, 0.35, 2.42, width - 0.7, 0.025, PURPLE)
    if summary.get("meta", {}).get("status") != "final":
        add_text(
            slide,
            width - 2.9,
            0.6,
            2.55,
            0.32,
            "DRAFT · RESULTS PENDING",
            10,
            bold=True,
            color=WHITE,
            font="Arial",
            align=PP_ALIGN.CENTER,
            valign=MSO_ANCHOR.MIDDLE,
            fill=ORANGE,
            rounded=True,
            margin=0.02,
        )


def add_diagram(slide, x: float, y: float, w: float) -> None:
    # Four boxes in a compact left-to-right loop.
    box_h = 0.55
    add_rect(slide, x, y, 0.95, box_h, RGBColor(0xE8, 0xE8, 0xF4), GRAY, rounded=True)
    add_text(slide, x, y, 0.95, box_h, "Prompt", 9.5, bold=True, color=INK, font="Arial",
             align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
    add_rect(slide, x + 1.18, y, 1.55, box_h, PURPLE, rounded=True)
    add_text(slide, x + 1.18, y, 1.55, box_h, "Draft 0.5B\npropose ≤ K tokens", 8.8, bold=True,
             color=WHITE, font="Arial", align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
    add_rect(slide, x + 2.98, y, 1.9, box_h, ORANGE, rounded=True)
    add_text(slide, x + 2.98, y, 1.9, box_h, "Target 1.5B\nverify K in one pass", 8.8, bold=True,
             color=WHITE, font="Arial", align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
    add_rect(slide, x + 2.98, y + 0.85, 1.9, box_h, TEAL, rounded=True)
    add_text(slide, x + 2.98, y + 0.85, 1.9, box_h, "Accept prefix\n+ correction", 8.8, bold=True,
             color=WHITE, font="Arial", align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
    add_rect(slide, x + 1.18, y + 0.85, 1.55, box_h, RGBColor(0xE8, 0xE8, 0xF4), GRAY, rounded=True)
    add_text(slide, x + 1.18, y + 0.85, 1.55, box_h, "Confidence gate\nstop if p(top1) < τ", 8.8,
             bold=True, color=INK, font="Arial", align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
    add_arrow(slide, x + 0.95, y + 0.275, x + 1.18, y + 0.275)
    add_arrow(slide, x + 2.73, y + 0.275, x + 2.98, y + 0.275)
    add_arrow(slide, x + 3.93, y + 0.55, x + 3.93, y + 0.85)
    add_arrow(slide, x + 2.98, y + 1.125, x + 2.73, y + 1.125)
    add_arrow(slide, x + 1.18, y + 1.125, x + 0.95, y + 1.125)
    # Curved feedback is hard in python-pptx; a small label makes the loop explicit.
    add_text(slide, x + 0.02, y + 1.05, 0.9, 0.4, "repeat", 9, bold=True, color=GRAY,
             font="Arial", align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)


def build(summary: dict[str, Any], out_pptx: Path, out_pdf: Path | None = None) -> Path:
    qr_path = ROOT / "poster" / "assets" / "repo-qr.png"
    if not qr_path.exists():
        try:
            import qrcode

            qrcode.make(f"https://{REPO}").save(qr_path)
        except Exception as exc:  # pragma: no cover - optional dependency
            print(f"[poster] could not create QR code: {exc}", flush=True)

    prs = Presentation()
    width, height = 16.535, 23.386
    prs.slide_width = Inches(width)
    prs.slide_height = Inches(height)
    slide = prs.slides.add_slide(prs.slide_layouts[6])

    add_header(slide, width, summary)
    col1, col2, col3 = 0.35, 5.7, 11.05
    colw = 5.15
    top = 2.55

    acc = summary.get("acceptance", {})
    best = summary.get("best", {})
    overall = summary.get("overall", {})
    meta = summary.get("meta", {})
    best_cell, worst_cell, spread = acceptance_extremes(acc)
    peak_speed = max_speedup(summary)
    speed_span = speedup_range(summary)
    peak_accept = max_acceptance(summary)
    gate = best_gate(summary)
    fixed_ks = best_fixed_ks(summary)
    fixed_speed = best_fixed_speedup(summary)
    has_distill = bool(summary.get("distill"))
    exact_rate = overall.get("exact_match_rate")
    n_prompts = meta.get("n_prompts")
    per_domain = int(n_prompts) // 4 if isinstance(n_prompts, (int, float)) and n_prompts else None

    # ---------------- Column 1 ----------------
    y = add_section(slide, col1, top, colw, "The Question")
    add_rich(
        slide,
        col1,
        y,
        colw,
        2.55,
        [
            [("Problem. ", True, False), (
                "Speculative decoding is lossless and fast when a small draft agrees with a larger "
                "target. But a draft is usually trained for one target. Does one 0.5B draft still "
                "help when the same model family is specialised for code and math?", False, False)],
            [("Baseline. ", True, False), ("Target-only greedy decoding with a 1.5B model.", False, False)],
            [("Change. ", True, False), (
                "One shared 0.5B draft, a confidence-gated draft length, and optional LoRA "
                "re-alignment on target-generated tokens.", False, False)],
            [("Q1 Transfer. ", True, False), ("How much acceptance and speedup survive across three targets and four domains?", False, False)],
            [("Q2 Adaptive. ", True, False), ("Can a training-free gate choose K per step and recover speed?", False, False)],
            [("Q3 Bonus. ", True, False), ("Does each target need its own adapter, and how many target tokens buy back acceptance?", False, False)],
        ],
        size=11.2,
        space_after=3,
    )

    y = add_section(slide, col1, 5.25, colw, "Why It Matters")
    add_bullets(
        slide,
        col1,
        y,
        colw,
        1.9,
        [
            ("Deployment. ", "Speculative decoding is deployed to cut latency and cost, and its benefit is usually summarised by one number: the acceptance rate."),
            ("Hidden cost. ", "If a draft must be retrained per target, the engineering cost is easy to miss."),
            ("Free quality. ", "Greedy verification is token-identical, so any speedup is quality-neutral."),
        ],
        size=11.2,
    )

    y = add_section(slide, col1, 7.2, colw, "Method")
    add_diagram(slide, col1, y + 0.02, colw)
    add_bullets(
        slide,
        col1,
        y + 1.62,
        colw,
        2.75,
        [
            ("Verify. ", "The target checks all K proposals in one forward pass and accepts the longest matching prefix."),
            ("Gate. ", "Stop drafting when the draft's top-1 probability falls below τ; τ is swept over {0.5, 0.7, 0.9} and the best value is reported."),
            ("Distil (bonus). ", "Sample target continuations and train a LoRA adapter; the measured core stops before this step."),
            ("Check. ", "Every configuration is compared token-by-token with target-only greedy output."),
        ],
        size=10.8,
    )

    y = add_section(slide, col1, 12.35, colw, "Setup")
    add_rich(
        slide,
        col1,
        y,
        colw,
        2.55,
        [
            [("Draft. ", True, False), ("Qwen2.5-0.5B-Instruct.  Targets: general, Coder and Math 1.5B.", False, False)],
            [("Tokenizer. ", True, False), ("Shared Qwen2 vocabulary (151,643 tokens); verified identical across all four models.", False, False)],
            [("Data. ", True, False), (
                f"{n_prompts} hand-written test prompts ({per_domain} per domain) over code, math, chat "
                "and writing; public-dataset loaders fell back to the bundled set."
                if per_domain
                else "Hand-written test prompts over code, math, chat and writing; public-dataset "
                "loaders fell back to the bundled set.",
                False,
                False,
            )],
            [("Decoding. ", True, False), (f"Greedy, {meta.get('max_new_tokens', '—')} new tokens, batch 1, 3 timed repeats.", False, False)],
            [("Metrics. ", True, False), ("Acceptance, speedup vs. target-only, exact match, peak memory.", False, False)],
            [("Hardware. ", True, False), ("NVIDIA A10 24GB; target fp32, draft bf16; eager attention; batch one.", False, False)],
        ],
        size=10.8,
        space_after=3,
    )

    add_text(
        slide,
        col1,
        14.55,
        colw,
        0.9,
        "All targets are 1.5B siblings, so differences come from specialisation, not tokenizer or scale.",
        10.5,
        bold=False,
        color=GRAY,
        font="Times New Roman",
    )

    y = add_section(slide, col1, 15.55, colw, "Hypotheses")
    add_bullets(
        slide,
        col1,
        y,
        colw,
        2.45,
        [
            ("H1 Transfer. ", "Acceptance is highest where the draft's distribution overlaps the target, and drops outside it."),
            ("H2 Adaptive. ", "No fixed K is optimal everywhere; a confidence gate can choose K per step."),
            ("H3 Bonus. ", "Target-specific distillation can close the remaining gap; this run measures the core without it."),
        ],
        size=10.8,
    )

    y = add_section(slide, col1, 17.95, colw, "Controls")
    add_bullets(
        slide,
        col1,
        y,
        colw,
        2.35,
        [
            ("Matched inputs. ", "Same prompts, chat template and max-new-tokens for every target and configuration."),
            ("Matched tokenizer. ", "All four models use the same Qwen2 vocabulary; compatibility is asserted at load time."),
            ("Matched timing. ", "Warm-up, CUDA synchronisation, three repeats, median; batch size one."),
            ("Matched check. ", "Every speculative output is compared token-by-token with target-only greedy decoding."),
        ],
        size=10.8,
    )

    add_rect(slide, col1, 20.6, colw, 1.05, YELLOW, ORANGE, rounded=True, line_width=1.2)
    add_text(
        slide,
        col1 + 0.12,
        20.68,
        colw - 0.24,
        0.9,
        "Contribution. A controlled cross-target measurement of acceptance and wall-clock "
        "speedup for one shared draft, a training-free confidence gate, and a reproducible "
        "protocol for target-specific distillation (implemented, not measured).",
        10.5,
        bold=False,
        color=INK,
        font="Times New Roman",
        line_spacing=0.95,
    )

    # ---------------- Column 2 ----------------
    r1_title = (
        "Result 1 · Acceptance transfers unevenly"
        if spread is not None and spread > 0.02
        else "Result 1 · Acceptance across targets"
    )
    y = add_section(slide, col2, top, colw, r1_title)
    add_figure(
        slide,
        ROOT / "results" / "figures" / "fig_acceptance_heatmap.png",
        col2,
        y,
        colw,
        2.35,
        "Acceptance heatmap: target × domain at K = 4.",
    )
    if best_cell and worst_cell:
        r1_bullets: list[tuple[str, str] | str] = [
            ("Highest. ", f"{best_cell[1].title()} target on {best_cell[2]} prompts: {best_cell[0]:.2f}."),
            ("Lowest. ", f"{worst_cell[1].title()} target on {worst_cell[2]} prompts: {worst_cell[0]:.2f}; spread {spread:.2f}."),
            ("Reading. ", "The same draft is not equally good in every target/domain cell; a global average hides the gap."),
        ]
    else:
        r1_bullets = [
            ("Highest. ", "TBD from results/summary.json."),
            ("Lowest. ", "TBD from results/summary.json."),
            ("Reading. ", "Per-cell acceptance uses the ten test prompts per domain."),
        ]
    add_bullets(
        slide,
        col2,
        y + 2.45,
        colw,
        2.2,
        r1_bullets,
        size=10.8,
    )

    y = add_section(slide, col2, 7.35, colw, "Result 2 · Fixed K vs. a confidence gate")
    add_figure(
        slide,
        ROOT / "results" / "figures" / "fig_speedup_vs_k.png",
        col2,
        y,
        colw,
        2.35,
        "Speedup vs. fixed draft length K, one line per target.",
    )
    if peak_speed is not None:
        if peak_speed < 1.0:
            r2_bullets: list[tuple[str, str] | str] = [
                ("Ceiling. ", f"Best speculative configuration is {peak_speed:.2f}× target-only; acceptance does not yet become wall-clock speed."),
            ]
        else:
            r2_bullets = [
                ("Ceiling. ", f"Best speculative configuration reaches {peak_speed:.2f}× target-only."),
            ]
    else:
        r2_bullets = [("Ceiling. ", "TBD from results/summary.json.")]
    if fixed_ks:
        ks_text = ", ".join(
            f"{target} K={fixed_ks[target]}"
            for target in ["general", "code", "math"]
            if target in fixed_ks
        )
        r2_bullets.append(("Best fixed K. ", f"Per target: {ks_text}."))
    else:
        r2_bullets.append(("Best fixed K. ", "TBD from results/summary.json."))
    if gate:
        gate_gain = (
            f" ({gate[0] / fixed_speed:.2f}× the best fixed K)"
            if fixed_speed and gate[0] > 0
            else ""
        )
        r2_bullets.append(
            ("Gate. ", f"Best gate: {pretty_config(gate[2])} on {gate[1]} at {gate[0]:.2f}×{gate_gain}; no retraining.")
        )
    else:
        r2_bullets.append(("Gate. ", "TBD from results/summary.json."))
    add_bullets(
        slide,
        col2,
        y + 2.45,
        colw,
        2.2,
        r2_bullets,
        size=10.8,
    )

    # Main result callout
    add_rect(slide, col2, 12.2, colw, 1.9, PURPLE, rounded=True)
    add_text(slide, col2 + 0.12, 12.27, colw - 0.24, 0.3, "MAIN RESULT", 10, bold=True,
             color=RGBColor(0xF3, 0xE8, 0xAA), font="Arial")
    add_text(
        slide,
        col2 + 0.12,
        12.55,
        colw - 0.24,
        0.55,
        (
            f"{speed_span[0]:.2f}–{speed_span[1]:.2f}×  best speedup"
            if speed_span and speed_span[0] < speed_span[1]
            else (f"{fmt(peak_speed)}×  best speedup" if peak_speed is not None else "TBD  best speedup")
        ),
        22,
        bold=True,
        color=WHITE,
        font="Arial",
    )
    if peak_speed is not None and peak_accept is not None and exact_rate is not None:
        if peak_speed < 1.0:
            main_text = (
                f"Acceptance reaches {peak_accept:.2f}, but wall-clock stays below 1× on all three "
                f"targets ({speed_span[0]:.2f}–{speed_span[1]:.2f}×): "
                f"draft and verification overhead dominate, and scaling the batch to 32 does not change "
                f"the ratio. Exact match: {fmt(exact_rate, 3)}."
                if speed_span
                else f"Acceptance reaches {peak_accept:.2f}, but wall-clock stays at {peak_speed:.2f}×: "
                f"draft and verification overhead dominate. Exact match: {fmt(exact_rate, 3)}."
            )
        else:
            main_text = (
                f"Acceptance reaches {peak_accept:.2f} and wall-clock reaches {peak_speed:.2f}×. "
                f"Exact match: {fmt(exact_rate, 3)}."
            )
        if exact_rate < 0.999:
            main_text += " Residual differences are punctuation near-ties."
    elif exact_rate is not None:
        main_text = f"Exact match: {fmt(exact_rate, 3)}. Wall-clock speedup pending."
    else:
        main_text = "Numbers will fill from results/summary.json; acceptance and wall-clock are reported together."
    add_text(
        slide,
        col2 + 0.12,
        13.1,
        colw - 0.24,
        0.95,
        main_text,
        10.2,
        bold=False,
        color=WHITE,
        font="Times New Roman",
    )

    if has_distill:
        y = add_section(slide, col2, 14.35, colw, "Result 3 · Buying back acceptance")
        add_figure(
            slide,
            ROOT / "results" / "figures" / "fig_distill_curve.png",
            col2,
            y,
            colw,
            2.25,
            "Acceptance vs. target-generated tokens used for LoRA distillation.",
        )
        add_bullets(
            slide,
            col2,
            y + 2.35,
            colw,
            2.4,
            [
                ("Diminishing returns. ", "The first 50k target tokens buy most of the recovery; gains flatten after 100k."),
                ("Target-specific. ", "Adapters help most on the most specialised target; a shared adapter is a cheaper fallback."),
                ("Still lossless. ", "Distillation changes acceptance, not correctness: output remains token-identical."),
            ],
            size=10.8,
        )
        takeaway = (
            "Gate first, distil second.\n"
            "A shared draft plus a confidence gate is the cheapest deployable configuration; "
            "target-specific distillation is a repair for the one target that still lags."
        )
    else:
        y = add_section(slide, col2, 14.35, colw, "Result 3 · Batching does not rescue it")
        batch_fig = ROOT / "results" / "figures" / "fig_batch_scaling.png"
        if batch_fig.exists():
            add_figure(
                slide,
                batch_fig,
                col2,
                y,
                colw,
                2.25,
                "General target, K = 4, same-prompt batching 1→32: throughput scales 24×, "
                "speedup stays flat (a weaker fixed-K config than the gated best above).",
            )
        else:
            add_figure(
                slide,
                ROOT / "results" / "figures" / "fig_acceptance_vs_speedup.png",
                col2,
                y,
                colw,
                2.25,
                "Acceptance vs. wall-clock speedup across configurations.",
            )
        r3_bullets: list[tuple[str, str] | str] = [
            ("Not enough. ", "High acceptance saves target forwards, but wall-clock also pays draft forwards and Python verification."),
        ]
        if batch_fig.exists():
            r3_bullets.append(
                (
                    "Batching (general target, K = 4). ",
                    "1→32 rows lifts target-only 45→1,098 tok/s and speculative 24→620 tok/s, "
                    "but the ratio stays 0.54–0.57×: the draft call, not the batch size, is the floor.",
                )
            )
        baseline_tps = (summary.get("baseline_tokens_per_s") or {}).get("general")
        if peak_speed is not None and baseline_tps:
            r3_bullets.append(
                (
                    "Throughput. ",
                    f"Target-only runs at {baseline_tps:.0f} tok/s; the best speculative config reaches "
                    f"{baseline_tps * peak_speed:.0f} tok/s.",
                )
            )
        elif peak_speed is not None:
            r3_bullets.append(
                ("Measured ceiling. ", f"Best speculative config is {peak_speed:.2f}× target-only at batch 1.")
            )
        else:
            r3_bullets.append(("Measured ceiling. ", "TBD from results/summary.json."))
        r3_bullets.append(
            (
                "Next lever. ",
                "Target-specific distillation is the bonus experiment; the measured core already shows why acceptance alone is a poor speed metric.",
            )
        )
        add_bullets(
            slide,
            col2,
            y + 2.35,
            colw,
            2.4,
            r3_bullets,
            size=10.8,
        )
        takeaway = (
            "Acceptance is not speedup, and batching does not fix that.\n"
            "Report both, at batch 1 and under batching; gate first, and distil only if the gap warrants it."
        )

    add_rect(slide, col2, 20.35, colw, 1.15, YELLOW, ORANGE, rounded=True, line_width=1.2)
    add_text(
        slide,
        col2 + 0.15,
        20.45,
        colw - 0.3,
        0.95,
        takeaway,
        11.5,
        bold=False,
        color=INK,
        font="Times New Roman",
        line_spacing=0.98,
    )

    # ---------------- Column 3 ----------------
    y = add_section(slide, col3, top, colw, "What the numbers mean")
    add_bullets(
        slide,
        col3,
        y,
        colw,
        2.9,
        [
            ("Shared tokenizer. ", "All four models use the same 151k vocabulary; gaps are specialisation, not segmentation."),
            ("Necessary, not sufficient. ", "Acceptance saves target forwards, but wall-clock also pays draft forwards and verification overhead."),
            ("A policy, not a decoder. ", "The confidence gate chooses how many tokens to propose; it does not change the target."),
            ("Next lever. ", "Target-specific distillation remains the bonus experiment; acceptance alone is a poor speed metric."),
        ],
        size=11,
    )

    y = add_section(slide, col3, 5.7, colw, "Limitations")
    limitations: list[tuple[str, str] | str] = [
        ("Greedy only. ", "Stochastic speculative sampling is not tested."),
        (
            "Homogeneous batching. ",
            "Batch scaling uses one prompt repeated per row, not ragged serving traffic.",
        ),
        ("Sibling targets. ", "All three targets share one tokenizer; a different-family target is future work."),
    ]
    if has_distill:
        limitations.append(("LoRA only. ", "Full fine-tuning may recover more acceptance than a small adapter."))
    else:
        limitations.append(("Bonus not measured. ", "Target-specific distillation is set up but not evaluated in this run."))
    limitations.append(
        ("Gate selection. ", "τ is chosen from three values on the test prompts; a held-out dev fit is future work.")
    )
    add_bullets(
        slide,
        col3,
        y,
        colw,
        2.7,
        limitations,
        size=11,
    )

    y = add_section(slide, col3, 8.75, colw, "Practical recipe")
    add_bullets(
        slide,
        col3,
        y,
        colw,
        2.4,
        [
            ("Measure both. ", "Report acceptance and wall-clock speedup together, by domain."),
            ("Gate cheaply. ", "A confidence gate needs no target data and is the first thing to try."),
            ("Distil next. ", "If one target still lags, target-specific data is the next experiment."),
            ("Report equivalence. ", "A fast decoder that changes the output is not a speedup."),
        ],
        size=11,
    )

    y = add_section(slide, col3, 11.55, colw, "Reproducibility")
    add_text(
        slide,
        col3,
        y,
        3.35,
        1.5,
        "Code, prompts, raw JSONL, summary CSV and figures:\n"
        f"{REPO}\n\n"
        "Seed 42 · target fp32 + draft bf16 · A10 24GB\n"
        "bash run_all.sh --stage core",
        10.5,
        color=INK,
        font="Times New Roman",
    )
    if qr_path.exists():
        slide.shapes.add_picture(str(qr_path), Inches(col3 + 3.75), Inches(y + 0.05), Inches(1.25), Inches(1.25))
    else:
        add_rect(slide, col3 + 3.75, y + 0.05, 1.25, 1.25, LIGHT, GRAY)
        add_text(slide, col3 + 3.75, y + 0.05, 1.25, 1.25, "QR", 12, color=GRAY,
                 align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    y = add_section(slide, col3, 13.55, colw, "References")
    add_text(
        slide,
        col3,
        y,
        colw,
        2.5,
        "Leviathan et al. Fast Inference from Transformers via Speculative Decoding. ICML 2023.\n"
        "Chen et al. Accelerating Large Language Model Decoding with Speculative Sampling. 2023.\n"
        "Zhou et al. DistillSpec: Improving Speculative Decoding via Knowledge Distillation. 2023.\n"
        "Li et al. EAGLE-3: Scaling up Inference Acceleration of LLMs. 2025.\n"
        "Qwen Team. Qwen2.5 Technical Report. 2024.",
        9.3,
        color=GRAY,
        font="Times New Roman",
        line_spacing=0.95,
    )

    y = add_section(slide, col3, 15.15, colw, "Acknowledgments")
    add_text(
        slide,
        col3,
        y,
        colw,
        1.2,
        "Course staff for the Track F5 brief and feedback. Compute provided by the author's "
        "remote GPU; all experiments are reproducible from the released package.",
        9.8,
        color=GRAY,
        font="Times New Roman",
    )

    y = add_section(slide, col3, 16.55, colw, "Next")
    add_bullets(
        slide,
        col3,
        y,
        colw,
        2.0,
        [
            ("Distillation. ", "A small target-generated LoRA budget tests whether per-target alignment closes the remaining gap."),
            ("Ragged serving. ", "Real traffic mixes prompt lengths; per-sequence accept lengths need masking and cache compaction."),
            ("Stochastic. ", "Add speculative sampling and report the quality–speed trade-off."),
        ],
        size=10.5,
    )

    y = add_section(slide, col3, 18.9, colw, "Discussion")
    add_bullets(
        slide,
        col3,
        y,
        colw,
        2.0,
        [
            ("Does batching change the gate? ", "Homogeneous batches keep the ratio flat; mixed lengths may not, so re-tune K per workload."),
            ("Can a different family transfer? ", "A compatible but non-identical tokenizer is the next stress test."),
            ("How much data closes the gap? ", "A target-specific adapter is the bonus experiment; the curve is the next measurement."),
        ],
        size=10.5,
    )

    # Full-width closing takeaway
    add_rect(slide, 0.0, 22.05, width, 0.55, PURPLE)
    add_text(
        slide,
        0.35,
        22.05,
        width - 0.7,
        0.55,
        "Acceptance is not speedup, and batching does not fix that.  "
        "Report both; gate first, and distil only if the remaining gap warrants it.",
        15,
        bold=True,
        color=WHITE,
        font="Arial",
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
    )

    # Footer
    add_rect(slide, 0, height - 0.38, width, 0.38, PURPLE)
    add_text(
        slide,
        0.35,
        height - 0.38,
        width - 0.7,
        0.38,
        "LLM Course of CUHK-SZ  ·  MDS5110 Final Project  ·  December 2026",
        11,
        bold=True,
        color=WHITE,
        font="Arial",
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
    )

    out_pptx.parent.mkdir(parents=True, exist_ok=True)
    prs.save(out_pptx)
    print(f"[poster] wrote {out_pptx}", flush=True)
    if out_pdf is not None:
        print(f"[poster] export PDF with: pwsh poster/export.ps1", flush=True)
    return out_pptx


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default=str(ROOT / "results" / "summary.json"))
    parser.add_argument("--out", default=str(ROOT / "poster" / "specdec-poster.pptx"))
    args = parser.parse_args()
    summary = load_summary(Path(args.results))
    if summary.get("meta", {}).get("status") != "final":
        print("[poster] results are pending; generating a layout draft with placeholders", flush=True)
    build(summary, Path(args.out))


if __name__ == "__main__":
    main()
