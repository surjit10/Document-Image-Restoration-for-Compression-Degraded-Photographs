#!/usr/bin/env python
"""Builds slides/final_presentation.pptx in the style of the original deck (same master, palette and fonts).

Run from the repository root:  python slides/build_deck.py
"""
import copy
import re
import sys

# python-pptx / Pillow / lxml must be installed (pip install python-pptx)
from PIL import Image, ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt
from lxml import etree

TEMPLATE = "slides/assets/original_template.pptx"
OUT = "slides/final_presentation.pptx"
A = "slides/assets/"

NAVY, RUST, AMBER, CREAM, CARD = "14213D", "B4531B", "F2A65A", "F6F4EE", "FDFCF8"
SLATE, GRAYTXT, PALE, SAND, RULE = "4A5568", "7A8496", "C9D3E3", "EADFCB", "C4C3BE"
HEAD, BODY = "Space Grotesk", "Inter"
LM, CW = 0.89, 11.90          # left margin and content width (inches)
WARNINGS = []

_fonts = {}


def _font(size, bold):
    key = (round(size * 4), bold)
    if key not in _fonts:
        path = "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans%s.ttf" % ("-Bold" if bold else "")
        _fonts[key] = ImageFont.truetype(path, int(round(size * 4)))
    return _fonts[key]


def est_lines(text, width_in, size, bold=False, factor=0.93):
    """Estimated wrapped line count (DejaVu is wider than Inter, factor compensates; stays conservative)."""
    f = _font(size, bold)
    maxw = width_in * 72 * 4 / factor
    lines = 0
    for para in text.split("\n"):
        words, cur, n = para.split(" "), "", 1
        for w in words:
            t = (cur + " " + w).strip()
            if f.getlength(t) <= maxw or not cur:
                cur = t
            else:
                n += 1
                cur = w
        lines += n
    return lines


def rgb(h):
    return RGBColor.from_string(h)


def set_bg(slide, color):
    bg = slide.background
    bg.fill.solid()
    bg.fill.fore_color.rgb = rgb(color)


def _run_fmt(run, size, color, bold=False, font=BODY, italic=False):
    f = run.font
    f.size = Pt(size)
    f.bold = bold
    f.italic = italic
    f.name = font
    f.color.rgb = rgb(color)
    rPr = run._r.get_or_add_rPr()
    for tag in ("a:ea", "a:cs"):
        el = rPr.find(qn(tag))
        if el is None:
            el = etree.SubElement(rPr, qn(tag))
        el.set("typeface", font)


def add_text(slide, x, y, w, h, paras, size=14, color=SLATE, bold=False, font=BODY, align="l", anchor="t",
             spacing=1.22, space_after=0, name=None, check=True, bullet=False):
    """paras: str or list of str; '**x**' makes a bold segment. Returns the shape."""
    if isinstance(paras, str):
        paras = [paras]
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = {"t": MSO_ANCHOR.TOP, "m": MSO_ANCHOR.MIDDLE, "b": MSO_ANCHOR.BOTTOM}[anchor]
    total = 0.0
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[align]
        p.line_spacing = Pt(size * spacing)
        if space_after:
            p.space_after = Pt(space_after)
        plain = para.replace("**", "")
        text = ("•  " + para) if bullet else para
        for j, seg in enumerate(re.split(r"\*\*", text)):
            if not seg:
                continue
            r = p.add_run()
            r.text = seg
            _run_fmt(r, size, color, bold=(bold or j % 2 == 1), font=font)
        n = est_lines(("•  " if bullet else "") + plain, w, size, bold)
        total += n * size * spacing + space_after
    if check and total / 72 > h + 0.02:
        WARNINGS.append(f"text may overflow ({total/72:.2f}in > {h:.2f}in): {paras[0][:50]!r}")
    return tb


def add_rect(slide, x, y, w, h, fill, name=None):
    from pptx.enum.shapes import MSO_SHAPE
    s = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = rgb(fill)
    s.line.fill.background()
    s.shadow.inherit = False
    if name:
        s.name = name
    return s


def add_line(slide, x1, y1, x2, y2, color, width_pt=3.0):
    c = slide.shapes.add_connector(1, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = rgb(color)
    c.line.width = Pt(width_pt)
    return c


def card(slide, x, y, w, h, accent=RUST, fill=CARD):
    add_rect(slide, x, y, w, h, fill)
    add_line(slide, x, y + 0.02, x + w, y + 0.02, accent)


def eyebrow(slide, text, dark=False):
    add_text(slide, LM, 0.89, CW, 0.23, text.upper(), size=12, color=AMBER if dark else RUST, bold=True, spacing=1.2,
             name="Eyebrow")
    # letter spacing like the original
    for r in slide.shapes[-1].text_frame.paragraphs[0].runs:
        r._r.get_or_add_rPr().set("spc", "150")


def title(slide, text, size=32, dark=False, y=1.20, h=0.52):
    ph = None
    for shp in slide.placeholders:
        if shp.placeholder_format.type is not None and "TITLE" in str(shp.placeholder_format.type):
            ph = shp
    if ph is None:
        ph = slide.shapes.title
    ph.left, ph.top, ph.width, ph.height = Inches(LM), Inches(y), Inches(CW), Inches(h)
    tf = ph.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.TOP
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    p.line_spacing = Pt(size * 1.1)
    r = p.add_run()
    r.text = text
    _run_fmt(r, size, CREAM if dark else NAVY, bold=True, font=HEAD)
    n = est_lines(text, CW, size, True, factor=0.88)
    if n * size * 1.1 / 72 > h + 0.05:
        WARNINGS.append(f"title wraps to {n} lines: {text[:60]!r}")
    return ph


def footer(slide, n, left="Classical vs. Learned · DIP Project", note=None):
    add_text(slide, LM, 6.86, 8.8, 0.23, note or left, size=12, color=GRAYTXT, name="Footer")
    add_text(slide, 12.0, 6.86, 0.45, 0.23, str(n), size=12, color=GRAYTXT, align="r", name="Slide number")


def new_slide(prs, dark=False):
    layout = prs.slide_layouts[1]
    s = prs.slides.add_slide(layout)
    for shp in list(s.placeholders):
        if "TITLE" not in str(shp.placeholder_format.type):
            shp._element.getparent().remove(shp._element)
    set_bg(s, NAVY if dark else CREAM)
    return s


def notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def picture(slide, path, x, y, w, h, frame=True):
    """Fit the image inside (x,y,w,h) keeping its aspect; returns the placed picture."""
    iw, ih = Image.open(path).size
    scale = min(w / iw, h / ih)
    pw, ph = iw * scale, ih * scale
    px, py = x + (w - pw) / 2, y + (h - ph) / 2
    if frame:
        add_rect(slide, px - 0.04, py - 0.04, pw + 0.08, ph + 0.08, CARD)
    return slide.shapes.add_picture(path, Inches(px), Inches(py), Inches(pw), Inches(ph))


def _cell_borders(cell, color=RULE, w=12700):
    tcPr = cell._tc.get_or_add_tcPr()
    for tag in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
        old = tcPr.find(qn(tag))
        if old is not None:
            tcPr.remove(old)
    els = []
    for tag in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
        ln = etree.Element(qn(tag), w=str(w), cap="flat", cmpd="sng", algn="ctr")
        sf = etree.SubElement(ln, qn("a:solidFill"))
        etree.SubElement(sf, qn("a:srgbClr"), val=color)
        etree.SubElement(ln, qn("a:prstDash"), val="solid")
        els.append(ln)
    for i, ln in enumerate(els):
        tcPr.insert(i, ln)


def add_table(slide, x, y, w, col_w, rows, size=13, row_h=0.33, header=True, highlight=(), bold_first_col=False,
              align=None, hdr_size=None, header_h=None):
    """rows: list of lists of str. col_w: relative column widths. highlight: row indexes with sand fill."""
    nr, nc = len(rows), len(rows[0])
    gf = slide.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(row_h * nr))
    tbl = gf.table
    tblPr = tbl._tbl.tblPr
    for child in list(tblPr):
        tblPr.remove(child)
    for k in ("firstRow", "bandRow", "firstCol", "lastRow", "lastCol", "bandCol"):
        tblPr.attrib.pop(k, None)
    tot = float(sum(col_w))
    for j, cw in enumerate(col_w):
        tbl.columns[j].width = Inches(w * cw / tot)
    total_h = 0.0
    for i, row in enumerate(rows):
        rh_i = header_h if (header and i == 0 and header_h) else row_h
        tbl.rows[i].height = Inches(rh_i)
        lines_max = 1
        for j, val in enumerate(row):
            c = tbl.cell(i, j)
            c.margin_left = c.margin_right = Inches(0.08)
            c.margin_top = c.margin_bottom = Inches(0.045)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            is_hdr = header and i == 0
            fill = NAVY if is_hdr else (SAND if i in highlight else CARD)
            c.fill.solid()
            c.fill.fore_color.rgb = rgb(fill)
            _cell_borders(c)
            tf = c.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if (j == 0 or (align and align[j] == "l")) else PP_ALIGN.CENTER
            p.line_spacing = Pt(size * 1.2)
            r = p.add_run()
            r.text = val
            sz = (hdr_size or size) if is_hdr else size
            _run_fmt(r, sz, CREAM if is_hdr else NAVY, bold=(is_hdr or (bold_first_col and j == 0) or i in highlight and False))
            cw_in = w * col_w[j] / tot - 0.16
            lines_max = max(lines_max, est_lines(val, cw_in, sz, is_hdr))
        needed = lines_max * size * 1.2 / 72 + 0.09
        total_h += max(rh_i, needed)
        if needed > rh_i + 0.01:
            tbl.rows[i].height = Inches(needed)
    return gf, total_h


def stat_block(slide, x, y, w, big, small, big_color=RUST, size=44):
    add_text(slide, x, y, w, size / 72 * 1.25, big, size=size, color=big_color, bold=True, font=HEAD, spacing=1.15)
    add_text(slide, x, y + size / 72 * 1.3, w, 0.8, small, size=14, color=SLATE)


# ---------------------------------------------------------------------------------------------------------------------
def build():
    prs = Presentation(TEMPLATE)
    sldIdLst = prs.slides._sldIdLst
    for sldId in list(sldIdLst):
        prs.part.drop_rel(sldId.rId)
        sldIdLst.remove(sldId)
    n = 0

    def nxt():
        nonlocal n
        n += 1
        return n

    # 1 ── Title ----------------------------------------------------------------------------------------------------
    s = new_slide(prs, dark=True); nxt()
    eyebrow(s, "Digital Image Processing · Project presentation", dark=True)
    title(s, "Classical vs. Learned", size=60, dark=True, y=1.37, h=0.99)
    add_text(s, LM, 2.49, 10.0, 0.67, "A stage-wise comparison of document image restoration for compression-degraded photographs",
             size=20, color=CREAM, font=HEAD, spacing=1.2)
    add_text(s, LM, 6.30, CW, 0.34, "Shourya Sarkar · Kushal Mukherjee · Surjit Mandal", size=16, color=PALE)
    notes(s, "Introduce the team and the one-line idea: when you send a photo of a document on WhatsApp, the app quietly lowers its quality and OCR makes more mistakes. "
             "We built a classical image-processing pipeline, compared it stage by stage with two pretrained neural networks, and tested everything on real WhatsApp photos and on a public 4,260-photo dataset. "
             "Time plan: about 4 minutes of context (contributions, problem, motivation, background), the rest on results and what they mean.")

    # 2 ── Individual contributions -----------------------------------------------------------------------------------
    s = new_slide(prs); k = nxt()
    eyebrow(s, "Team"); title(s, "Individual contributions")
    cols = [
        ("Surjit Mandal", "Pipeline core",
         ["The four classical stages: geometry, illumination, artifact repair, binarisation", "Reusable C0 runner and the shared stage cache",
          "Verified FBCNN and DE-GAN adapters (checksums, tiling)", "Fidelity-gated V2/V3 pipeline variants"]),
        ("Kushal Mukherjee", "Evaluation and channel",
         ["OCR scoring, CER/WER, paired bootstrap, grouped splits", "Pair validation, registration and channel comparison",
          "WhatsApp channel simulator and frozen decisions", "Variant and ablation runner; demo app"]),
        ("Shourya Sarkar", "Scale and improvement",
         ["SmartDoc-QA adapter and 4,260-photo runs on the GPU cluster", "Capture-only, simulated-WhatsApp and resize-only conditions",
          "Scale-normalised geometry and the exploratory variants", "Final report and slides"]),
    ]
    cw = 3.70
    for i, (who, role, items) in enumerate(cols):
        x = LM + i * (cw + 0.40)
        card(s, x, 2.00, cw, 3.95)
        add_text(s, x + 0.25, 2.25, cw - 0.5, 0.35, who, size=20, color=NAVY, bold=True, font=HEAD)
        add_text(s, x + 0.25, 2.66, cw - 0.5, 0.3, role.upper(), size=12, color=RUST, bold=True)
        add_text(s, x + 0.25, 3.10, cw - 0.5, 2.7, items, size=14, color=SLATE, bullet=True, space_after=5)
    add_text(s, LM, 6.15, CW, 0.5, "Shared by all three: project design and decisions, data collection and transcripts, experiments, the report and this talk.",
             size=15, color=NAVY)
    footer(s, k)
    notes(s, "Each of us owned one third of the system. Surjit built the classical pipeline stages and the learned-model adapters. Kushal built the evaluation harness, the pair registration and the WhatsApp channel simulator. "
             "Shourya ran the large SmartDoc-QA experiments on the cluster and led the scale and improvement study. The split follows the repository history; the data collection, planning, report and talk were shared. "
             "(Edit this slide if your own split differs.) About 30 seconds.")

    # 3 ── Problem statement ------------------------------------------------------------------------------------------
    s = new_slide(prs); k = nxt()
    eyebrow(s, "Problem statement"); title(s, "WhatsApp quietly degrades document photos")
    items = [("1", "Resized", "Long edge cut to at most 1600 px"), ("2", "Re-compressed", "JPEG quality drops from about 90 to about 70"),
             ("3", "Colour halved", "4:2:0 chroma subsampling"), ("4", "No metadata", "All EXIF information removed")]
    for i, (num, head, body) in enumerate(items):
        x = LM + i * 2.99
        card(s, x, 2.10, 2.72, 2.05)
        add_text(s, x + 0.25, 2.33, 2.2, 0.36, num, size=20, color=RUST, bold=True, font=HEAD)
        add_text(s, x + 0.25, 2.76, 2.25, 0.35, head, size=20, color=NAVY, bold=True, font=HEAD)
        add_text(s, x + 0.25, 3.22, 2.25, 0.8, body, size=14, color=SLATE)
    add_text(s, LM, 4.45, CW, 0.7, "Text strokes are sharp edges, exactly the detail JPEG discards first. Broken strokes, ringing and 8×8 blocks make OCR misread the page.",
             size=16, color=SLATE)
    add_rect(s, LM, 5.35, CW, 1.05, NAVY)
    add_text(s, LM + 0.3, 5.5, CW - 0.6, 0.8,
             "**Our problem:** restore such photos so a machine can read them, and find out, stage by stage, whether a learned model beats classical image processing.",
             size=17, color=CREAM, anchor="m", spacing=1.25)
    footer(s, k)
    notes(s, "People photograph forms, notes and textbook pages and send them on WhatsApp. By default WhatsApp applies four lossy steps: it shrinks the image, recompresses it at lower JPEG quality, halves the colour resolution and strips metadata. "
             "Text is the worst-affected content, because letter strokes are exactly the high-frequency detail JPEG throws away. So our problem has two parts: how much can we restore, and does a learned model do better than a classical method for each stage. About 45 seconds.")

    # 4 ── Motivation -------------------------------------------------------------------------------------------------
    s = new_slide(prs); k = nxt()
    eyebrow(s, "Motivation"); title(s, "Why this problem matters")
    cards = [("Documents travel as photos", "Forms, receipts, notes and textbook pages are shared by phone camera every day, and the recipient often has to read or digitise them."),
             ("The loss is invisible", "A compressed photo still looks fine to a person, but OCR errors rise, and tilt, shadows and blur compound the damage."),
             ("A practical choice", "A phone app can run a fast classical pipeline on a CPU, or heavy neural networks that need a GPU and can fail silently. Which one pays off?")]
    for i, (h, b) in enumerate(cards):
        x = LM + i * (3.70 + 0.40)
        card(s, x, 2.05, 3.70, 2.85)
        add_text(s, x + 0.25, 2.3, 3.2, 0.7, h, size=20, color=NAVY, bold=True, font=HEAD, spacing=1.15)
        add_text(s, x + 0.25, 3.15, 3.2, 1.7, b, size=14, color=SLATE)
    add_text(s, LM, 5.35, CW, 0.9, "We judge success by OCR accuracy, not by how the image looks: the goal of a document is to be read.",
             size=18, color=NAVY, font=HEAD, bold=True, spacing=1.25)
    footer(s, k)
    notes(s, "Why care? Photographed documents are everywhere, and the degradation is invisible to a human but costly for a machine. "
             "The engineering question is also practical: a classical pipeline runs in a fraction of a second on a CPU, while the neural models need hundreds of megabytes, a GPU for speed, and can fail without warning. "
             "That is why we measure OCR accuracy rather than pixel fidelity. About 45 seconds.")

    # 5 ── Background 1: the channel ----------------------------------------------------------------------------------
    s = new_slide(prs); k = nxt()
    eyebrow(s, "Background · the channel"); title(s, "What WhatsApp does, measured on 24 real pairs", size=30)
    rows = [["Read from the JPEG headers", "Original (camera)", "After WhatsApp"],
            ["Long edge (pixels)", "2177–3682", "1286–1600"], ["File size (mean)", "1202 KB", "204 KB (6.1× smaller)"],
            ["Luminance DC quantisation step", "3", "6"], ["Mean luminance quantisation step", "11.5", "35.6"],
            ["Approximate JPEG quality", "≈ 90", "≈ 70"], ["Chroma subsampling", "4:2:0", "4:2:0"]]
    add_table(s, LM, 1.95, 7.2, [3.2, 1.9, 2.1], rows, size=13, row_h=0.36)
    card(s, 8.45, 1.95, 4.35, 2.52)
    add_text(s, 8.7, 2.17, 3.9, 0.3, "JPEG IN ONE LINE", size=12, color=RUST, bold=True)
    add_text(s, 8.7, 2.55, 3.9, 1.85, "Each 8×8 block of pixels is transformed (DCT) and divided by a quantisation table. Bigger table values throw away more fine detail, so thin text strokes break first.",
             size=14, color=SLATE)
    add_text(s, LM, 4.75, CW, 0.6, "These measurements became our channel simulator: it reproduces WhatsApp’s exact quantisation table, 1600 px limit and 4:2:0 colour, so we can also test photos we never sent.",
             size=15, color=NAVY)
    add_text(s, LM, 5.6, CW, 0.6, "Two harsher presets (1024 px / quality 35 and 800 px / quality 20) stress-test the pipeline beyond today’s WhatsApp.", size=14, color=SLATE)
    footer(s, k)
    notes(s, "We photographed 24 textbook pages on a phone, sent each through WhatsApp in normal image mode and downloaded what arrived. Reading the JPEG headers tells us exactly what WhatsApp did: it resized to at most 1600 pixels, "
             "doubled the DC quantisation step and roughly tripled the average step, which is roughly JPEG quality 90 down to 70, and kept 4:2:0 colour. We turned this into a simulator so the same transform can be applied to any photo. About 45 seconds.")

    # 6 ── Background 2: pipeline and configurations ------------------------------------------------------------------
    s = new_slide(prs); k = nxt()
    eyebrow(s, "Background · the method"); title(s, "Four stages; swap one learned stage at a time", size=30)
    stages = [("1  Geometry", "Canny → page outline → homography; Hough deskew fallback"), ("2  Illumination", "Large morphological filter estimates the background; divide it out"),
              ("3  Artifact repair", "JPEG quantisation table sets smoothing at 8×8 block edges"), ("4  Binarisation", "Sauvola local threshold with integral images")]
    for i, (h, b) in enumerate(stages):
        x = LM + i * 2.99
        card(s, x, 1.95, 2.72, 1.75)
        add_text(s, x + 0.2, 2.15, 2.35, 0.35, h, size=16, color=NAVY, bold=True, font=HEAD)
        add_text(s, x + 0.2, 2.6, 2.35, 1.0, b, size=13, color=SLATE)
    rows = [["Config", "Stage 3 repair", "Stage 4 binarise"], ["C0", "Classical", "Classical"], ["C3", "FBCNN", "Classical"], ["C4", "Classical", "DE-GAN"], ["C34", "FBCNN", "DE-GAN"]]
    add_table(s, LM, 3.95, 5.6, [1, 1.5, 1.5], rows, size=13, row_h=0.33, highlight=(1,))
    rows = [["Ablation", "C0 without…"], ["A1", "Geometry"], ["A2", "Illumination"], ["A3", "Artifact repair"], ["A4", "Binarisation"]]
    add_table(s, 6.85, 3.95, 5.95, [1, 2.2], rows, size=13, row_h=0.33)
    add_text(s, LM, 5.85, CW, 0.7, "**FBCNN** (ICCV 2021): blind JPEG artifact removal.   **DE-GAN** (TPAMI 2022): GAN binarisation trained on DIBCO.   Both pretrained, inference only, checkpoint hashes verified.",
             size=13, color=SLATE)
    footer(s, k)
    notes(s, "Stage 1 finds the page and straightens it, with a deskew fallback. Stage 2 divides out uneven lighting. Stage 3 smooths JPEG block edges, with strength set by the file's own quantisation table. Stage 4 turns the page black and white with a local threshold. "
             "We wrote the geometry, binarisation and artifact repair ourselves. To compare with learned methods without testing all 16 combinations, we hold every stage classical and swap one at a time: C3 uses FBCNN for stage 3, C4 uses DE-GAN for stage 4, C34 uses both. "
             "The A1 to A4 ablations remove each classical stage in turn. About 60 seconds.")

    # 7 ── Comparison with original results (optional) ----------------------------------------------------------------
    s = new_slide(prs); k = nxt()
    eyebrow(s, "Comparison with the original work"); title(s, "Our results vs. the original methods")
    rows = [["Method", "Original setting and claim", "What we measured"],
            ["FBCNN\n(ICCV 2021)", "Flexible blind JPEG artifact removal, evaluated on pixel-fidelity benchmarks", "Same OCR accuracy as our classical repair (Δ +0.010, p = 0.74) at ~130× the CPU time; at best −0.016 CER on simulated WhatsApp"],
            ["DE-GAN\n(TPAMI 2022)", "Document binarisation with strong results on DIBCO scans of historical documents", "+0.29 CER vs. Sauvola, worse on all 16 held-out pages: it does not transfer to phone photos of modern print"],
            ["SmartDoc-QA\n(CBDAR 2015)", "Dataset of smartphone capture distortions, quality scored by OCR accuracy", "Used here for the first time as a restoration benchmark: 4,260 photos × 3 channel conditions"]]
    add_table(s, LM, 1.95, CW, [1.7, 4.6, 5.6], rows, size=14, row_h=0.9, bold_first_col=True, align=["l", "l", "l"], header_h=0.45)
    add_text(s, LM, 5.75, CW, 0.7, "The original papers report pixel-level metrics on their own benchmarks, so this is a comparison of behaviour on a new task (OCR on real phone photos), not of numbers.",
             size=14, color=SLATE)
    footer(s, k)
    notes(s, "This slide is optional context. We did not reproduce the published numbers; those papers measure pixel fidelity on their own benchmarks. We tested whether the two models help on a different and practical task, OCR on phone photos. "
             "FBCNN, which is built for JPEG artifacts, matches our cheap classical repair. DE-GAN, strong on DIBCO scans, does not transfer and makes OCR worse. SmartDoc-QA was published as a quality-assessment dataset; we use it as a restoration benchmark. About 40 seconds.")

    # 8 ── Setup --------------------------------------------------------------------------------------------------------
    s = new_slide(prs); k = nxt()
    eyebrow(s, "Results · setup"); title(s, "Three experiments, then an exploratory study")
    cards = [("24", "Real WhatsApp pages", "Textbook pages photographed and actually sent. 8 development, 16 held-out test."),
             ("2", "Harsher channels", "Same 24 pages simulated at 1024 px / q35 and 800 px / q20."),
             ("4,260", "SmartDoc-QA photos", "30 documents, 2 phones, controlled blur, light and angle. Native resolution on a GPU cluster."),
             ("+", "Exploratory study", "Fixing the scale mismatch found on SmartDoc-QA. Labelled exploratory throughout.")]
    for i, (big, h, b) in enumerate(cards):
        x = LM + i * 2.99
        card(s, x, 2.0, 2.72, 2.75, accent=AMBER if big == "+" else RUST)
        add_text(s, x + 0.22, 2.2, 2.3, 0.5, big, size=30, color=RUST, bold=True, font=HEAD)
        add_text(s, x + 0.22, 2.8, 2.3, 0.6, h, size=16, color=NAVY, bold=True, font=HEAD, spacing=1.15)
        add_text(s, x + 0.22, 3.45, 2.3, 1.25, b, size=13, color=SLATE)
    add_text(s, LM, 5.0, CW, 1.75,
             ["**Metric:** character error rate (CER) = Levenshtein distance ÷ transcript length, read by Tesseract. Lower is better; a paired difference below 0 means improvement.",
              "**Frozen settings:** all pipeline parameters fixed beforehand; the only choice made from data was Tesseract’s page-segmentation mode (PSM 11), picked on the 8 development pages.",
              "**Statistics:** paired differences with 95% bootstrap intervals; on SmartDoc-QA the bootstrap resamples the 30 documents."],
             size=14, color=SLATE, space_after=6)
    footer(s, k)
    notes(s, "Four pieces of evidence. One: 24 real pages, 8 used to choose the OCR setting, 16 held out and never touched. Two: the same pages under harsher simulated compression. Three: SmartDoc-QA, 4,260 photos at full resolution, "
             "each tested as captured, through our simulated WhatsApp channel, and with a resize-only control that separates downscaling from JPEG compression. Four: an exploratory study, clearly labelled, that tries to fix what the SmartDoc-QA results exposed. "
             "CER is the share of wrong characters; paired differences below zero mean the pipeline helps. About 45 seconds.")

    # 9 ── Headline (dark) ---------------------------------------------------------------------------------------------
    s = new_slide(prs, dark=True); k = nxt()
    eyebrow(s, "Result · 16 held-out WhatsApp pages", dark=True); title(s, "The classical pipeline cuts OCR errors", dark=True, y=1.31)
    add_text(s, LM, 2.09, CW, 1.0, "0.537 → 0.382", size=60, color=AMBER, bold=True, font=HEAD, spacing=1.15)
    add_text(s, LM, 3.17, 10.7, 0.34, "Mean character error rate, WhatsApp input → classical pipeline (C0). 15 of 16 pages improved.", size=16, color=PALE)
    add_text(s, LM, 4.2, 10.7, 1.5, ["Frozen settings, pages never used for any decision.", "About a 29% relative reduction, in 0.2 seconds per page on a laptop CPU."], size=18, color=CREAM, space_after=8)
    add_text(s, LM, 6.38, CW, 0.26, "Paired difference −0.155, 95% CI [−0.245, −0.080], Wilcoxon p = 0.0002. Frozen setting (PSM 11).", size=12, color=PALE)
    notes(s, "This is the main result on the 16 pages we never used for any decision. Character errors fall from about 54 percent to 38 percent, roughly a 29 percent relative reduction, and 15 of the 16 pages improve. "
             "The paired difference is minus 0.155 with an interval that excludes zero. It takes a fifth of a second per page on a laptop. About 30 seconds.")

    # 10 ── Table of every configuration -------------------------------------------------------------------------------
    s = new_slide(prs); k = nxt()
    eyebrow(s, "Result · 16 held-out WhatsApp pages"); title(s, "Every configuration, side by side")
    rows = [["Configuration", "CER", "Paired Δ CER", "Pages improved", "Time / page"],
            ["Original photo (ceiling)", "0.526", "", "", ""], ["WhatsApp input (baseline)", "0.537", "", "", ""],
            ["C0 · all classical", "0.382", "−0.155 vs baseline", "15 / 16", "0.21 s"], ["C3 · FBCNN repair", "0.382", "−0.000 vs C0", "14 / 16", "27.0 s"],
            ["C4 · DE-GAN binarise", "0.673", "+0.291 vs C0", "2 / 16", "8.8 s"], ["C34 · both learned", "0.671", "+0.289 vs C0", "2 / 16", "35.8 s"],
            ["A1 · no geometry", "0.520", "+0.138 vs C0", "11 / 16", "0.20 s"], ["A2 · no illumination", "0.382", "−0.000 vs C0", "15 / 16", "0.14 s"],
            ["A3 · no artifact repair", "0.382", "−0.000 vs C0", "14 / 16", "0.15 s"], ["A4 · no binarisation", "0.378", "−0.004 vs C0", "14 / 16", "0.16 s"]]
    add_table(s, LM, 1.92, 11.6, [3.6, 1.2, 2.8, 2.2, 1.8], rows, size=13, row_h=0.35, highlight=(3,))
    footer(s, k, note="Lower CER is better · negative Δ is better")
    notes(s, "Read the table in three lines. One: FBCNN gives exactly the same accuracy as our classical repair, but takes 27 seconds instead of 0.2. Two: DE-GAN makes things much worse and is worse than doing nothing on most pages. "
             "Three: in the ablations, only removing geometry costs accuracy significantly on these pages; the other stages make no measurable difference once the page is straightened. About 60 seconds.")

    # 11 ── Example WA_0006 ----------------------------------------------------------------------------------------------
    s = new_slide(prs); k = nxt()
    eyebrow(s, "Example"); title(s, "A steeply tilted page, restored")
    picture(s, A + "wa0006_comparison.jpg", LM, 1.97, CW - 0.35, 3.82)
    add_text(s, LM, 5.95, CW, 0.7, "WA_0006 · WhatsApp input → C0 classical → C3 FBCNN → C4 DE-GAN. An 11° deskew plus binarisation takes CER from 1.00 to 0.10 (C0); DE-GAN only reaches 0.31. Exploratory mode-3 run.",
             size=13, color=SLATE)
    footer(s, k)
    notes(s, "This page was photographed at a steep angle next to a keyboard. On the WhatsApp image OCR returned essentially nothing usable, CER 1.0. The classical pipeline rotated it by 11 degrees and removed the shading, and CER fell to 0.10. "
             "FBCNN gives the same result. DE-GAN, on the right, only reaches 0.31. About 30 seconds.")

    # 12 ── Why DE-GAN fails -----------------------------------------------------------------------------------------------
    s = new_slide(prs); k = nxt()
    eyebrow(s, "Result · learned binarisation"); title(s, "Why DE-GAN makes OCR worse")
    picture(s, A + "wa0006_zoom.jpg", LM, 1.97, 5.97, 4.21)
    pts = [("Thickens and merges strokes", " into shapes OCR cannot separate (bottom row)."),
           ("Wrong training domain:", " DIBCO scans of historical documents, not phone photos of modern print."),
           ("Fails silently:", " confident-looking output, no warning."),
           ("+0.29 CER vs. Sauvola;", " worse on all 16 test pages.")]
    y = 1.97
    for h, b in pts:
        add_line(s, 7.33, y, 7.33, y + 0.62, RUST)
        add_text(s, 7.51, y, 5.1, 0.9, f"**{h}**{b}", size=15, color=SLATE, spacing=1.25)
        y += 1.08
    footer(s, k)
    notes(s, "Top row: the WhatsApp text, blurred and tilted. Middle: after our classical pipeline the characters are crisp and separated. Bottom: DE-GAN makes strokes thick and blobby so neighbouring letters merge. "
             "It was trained on historical document scans from the DIBCO benchmarks, a very different domain, and it never reports a problem. About 40 seconds.")

    # 13 ── Harsher channels ----------------------------------------------------------------------------------------------
    s = new_slide(prs); k = nxt()
    eyebrow(s, "Result · harsher simulated channels"); title(s, "Heavier compression: classical still helps, but less", size=30)
    rows = [["All 24 pages", "WhatsApp (real)", "Harsh · 1024 px, q35", "Severe · 800 px, q20"], ["Baseline CER", "0.531", "0.575", "0.700"], ["C0 CER", "0.378", "0.478", "0.645"],
            ["C0 − baseline", "−0.153", "−0.097", "−0.055"], ["C3 − C0 (FBCNN)", "not run", "−0.009", "−0.007"], ["C4 − C0 (DE-GAN)", "not run", "+0.374", "+0.292"]]
    add_table(s, LM, 1.98, CW, [3, 2.6, 2.8, 2.8], rows, size=14, row_h=0.4, highlight=(3,))
    add_text(s, LM, 4.7, CW, 1.2, "This is the only setting where FBCNN beats classical repair with statistical support, and by less than 0.01 CER. DE-GAN stays clearly harmful. Ceiling CER is 0.527 throughout.",
             size=15, color=SLATE)
    footer(s, k, note="Negative Δ is better · all intervals in the report")
    notes(s, "We pushed the same 24 originals through two stronger compression settings. Now compression clearly costs accuracy: the baseline rises from 0.531 to 0.575 and then 0.700. The classical pipeline still helps but recovers less as the damage grows. "
             "This is also the only setting where FBCNN beats the classical repair with statistical support, but by less than one hundredth of CER. About 40 seconds.")

    # 14 ── SmartDoc-QA frozen -----------------------------------------------------------------------------------------------
    s = new_slide(prs); k = nxt()
    eyebrow(s, "Result · SmartDoc-QA, 4,260 photos"); title(s, "At scale, the same story holds")
    picture(s, A + "smartdoc_frozen.png", LM, 1.85, CW - 0.35, 3.75)
    add_text(s, LM, 5.75, CW, 0.9, ["C0 lowers CER in every condition (native −0.111, simulated −0.072, resize-only −0.090); DE-GAN raises it in every condition (+0.224, +0.133, +0.129).",
                                     "FBCNN equals classical repair except on simulated WhatsApp, where it is slightly better (−0.016)."], size=14, color=NAVY, space_after=4)
    footer(s, k, note="Change in mean CER vs. unrestored · negative is better · frozen pipeline, PSM 11")
    notes(s, "Shourya ran all 4,260 SmartDoc-QA photos on the university cluster, with no item-level errors. Each photo was tested as captured at full resolution, through our simulated WhatsApp channel, and with a resize-only control. "
             "Every dot is a configuration; left of zero means better than doing nothing. The classical pipeline helps in all three conditions; DE-GAN hurts in all three. FBCNN equals the classical repair except for the simulated channel where it is slightly better. About 50 seconds.")

    # 15 ── Resize vs compression ---------------------------------------------------------------------------------------------
    s = new_slide(prs); k = nxt()
    eyebrow(s, "Result · interpretation"); title(s, "The resize matters more than the JPEG compression", size=30)
    card(s, LM, 2.0, 3.6, 2.2)
    stat_block(s, LM + 0.25, 2.2, 3.2, "−0.110", "CER change from downscaling alone (resize-only control vs. native capture)", big_color=NAVY, size=40)
    card(s, LM + 3.9, 2.0, 3.6, 2.2)
    stat_block(s, LM + 4.15, 2.2, 3.2, "+0.005", "CER change from JPEG compression alone (simulated minus control)", size=40)
    card(s, LM + 7.8, 2.0, 4.1, 2.2, accent=AMBER)
    stat_block(s, LM + 8.05, 2.2, 3.7, "417 → 1,978", "documents and letters where the page outline was found: native size vs. 1,600 px (of 2,840)", big_color=NAVY, size=30)
    add_text(s, LM, 4.5, CW, 2.2,
             ["**Why:** the frozen parameters were chosen for pages of at most 1,600 px. On 12-megapixel photos their pixel scales no longer fit.",
              "**Stage effects flip sign with resolution:** removing illumination costs +0.202 CER at native size but gains −0.081 at 1,600 px.",
              "**Coverage is the weak spot:** Stage 1 fails on 14% of receipts at native size and 50% after the simulated channel; failures are flagged, never silent."],
             size=15, color=SLATE, space_after=7)
    footer(s, k)
    notes(s, "A surprising result: the simulated WhatsApp photos read better than the originals. The resize-only control explains why: downscaling alone helps by 0.11 CER, while JPEG compression alone costs only 0.005. "
             "So the channel effect is the resize, and we must not read it as 'compression helps'. Our pipeline parameters were tuned for 1,600-pixel pages; at full resolution they are mismatched. "
             "The page outline is found for only 417 of 2,840 documents at native size versus 1,978 at 1,600 pixels, and stage effects change sign. That mismatch is what the exploratory study targets. About 60 seconds.")

    # 16 ── Running time ------------------------------------------------------------------------------------------------------
    s = new_slide(prs); k = nxt()
    eyebrow(s, "Result · running time"); title(s, "Learned stages cost 40–170× more time")
    bars = [("C0 · all classical", 0.21, "0.21 s"), ("C4 · DE-GAN", 8.8, "8.8 s"), ("C3 · FBCNN", 27.0, "27.0 s · same accuracy as C0"), ("C34 · both learned", 35.8, "35.8 s")]
    maxw = 6.4
    for i, (lab, v, txt) in enumerate(bars):
        y = 2.1 + i * 0.52
        add_text(s, LM, y + 0.03, 2.58, 0.26, lab, size=14, color=NAVY, bold=True)
        w = max(0.06, maxw * v / 35.8)
        add_rect(s, 3.56, y, w, 0.33, RUST if i else NAVY)
        add_text(s, 3.56 + w + 0.15, y + 0.03, 3.6, 0.29, txt, size=14, color=NAVY, bold=True, font=HEAD)
    add_text(s, LM, 4.45, CW, 0.7, "On a GPU, FBCNN runs about 24× and DE-GAN about 5× faster (measured on 1024×1024 crops), but the classical pipeline needs no GPU at all.",
             size=15, color=SLATE)
    add_text(s, LM, 5.35, CW, 0.9, "At 12 megapixels the frozen classical pipeline takes several seconds per image (about 7 s median in a 12-image sample) versus about 1 s at 1,600 px.", size=14, color=SLATE)
    footer(s, k, note="Median pipeline time per page, laptop CPU, OCR excluded · 16 held-out pages")
    notes(s, "Running time was measured for every configuration. The classical pipeline cleans a page in about a fifth of a second on a normal laptop. FBCNN takes 27 seconds for the same accuracy, roughly 130 times longer, and DE-GAN about 9 seconds while making things worse. "
             "On a GPU the learned stages are faster, 24 times for FBCNN and 5 times for DE-GAN on test crops, but the classical pipeline needs no GPU. About 30 seconds.")

    # 17 ── Failure analysis -------------------------------------------------------------------------------------------------
    s = new_slide(prs); k = nxt()
    eyebrow(s, "Evaluation · failure analysis"); title(s, "Where the pipeline fails")
    picture(s, A + "wa0022_failure.jpg", LM, 1.97, 4.96, 4.17)
    pts = ["**Clutter survives:** cloth and the facing page become black blobs that OCR tries to read (WA_0022, left).",
           "**Only deskewing ran:** no full page outline was visible in any of the 24 open-book photos, so perspective was never corrected.",
           "**Small pages are missed:** Stage 1 fails on 14% of SmartDoc-QA receipts at full size, 50% after the simulated channel.",
           "**But it fails visibly,** so an app can fall back to the original image."]
    y = 1.97
    for t in pts:
        add_line(s, 6.31, y, 6.31, y + 0.62, RUST)
        add_text(s, 6.5, y, 6.1, 0.95, t, size=14, color=SLATE, spacing=1.25)
        y += 1.06
    footer(s, k)
    notes(s, "Two of the 24 real pages got worse. On WA_0022 the photo had strong perspective, but the page detector found no complete page outline, so only a 5 degree deskew ran, and binarisation then turned the background clutter into big black regions. "
             "On SmartDoc-QA the stage-1 failures are mostly small receipts. The important point is that the classical pipeline fails visibly, so a real app can fall back to the original image. About 40 seconds.")

    # 18 ── Exploratory: the idea ------------------------------------------------------------------------------------------------
    s = new_slide(prs); k = nxt()
    eyebrow(s, "Exploratory study · improving the pipeline"); title(s, "Fixing the scale mismatch", size=32)
    cards = [("Scale-normalised geometry", "Find the page on a 1,600 px copy, then at full size; process at 1,600 px. If nothing is found, pass the image on instead of failing."),
             ("Drop illumination", "Its 41-px kernel is too small for 12 MP pages. Removing the stage was the single most useful change."),
             ("Larger Sauvola window", "Window 25, k 0.15 (the V2 schema’s values, not tuned by us). A sweep from 25 to 75 gives the same result.")]
    for i, (h, b) in enumerate(cards):
        x = LM + i * 4.10
        card(s, x, 1.95, 3.70, 2.55, accent=AMBER)
        add_text(s, x + 0.25, 2.15, 3.2, 0.6, h, size=18, color=NAVY, bold=True, font=HEAD, spacing=1.15)
        add_text(s, x + 0.25, 2.85, 3.2, 1.6, b, size=14, color=SLATE)
    add_rect(s, LM, 4.85, CW, 1.45, NAVY)
    add_text(s, LM + 0.3, 5.0, CW - 0.6, 1.2,
             ["**Why “exploratory”:** these changes were designed after seeing the SmartDoc-QA results, so they are not a frozen test.",
              "**Safeguard:** choose on even-numbered documents, report on odd-numbered ones; the rule was written down before the runs finished."],
             size=15, color=CREAM, space_after=6, anchor="m")
    footer(s, k)
    notes(s, "The SmartDoc-QA ablations showed that removing illumination or binarisation helped at 1,600 pixels but hurt at native size, which points at pixel-scale parameters. So we tried three changes: detect the page at 1,600 pixels and then at full size and process at the scale the parameters were chosen for; "
             "drop the illumination stage, whose kernel is far too small for 12-megapixel pages; and use a larger Sauvola window. Be clear that this is exploratory: we designed it after seeing these results, so we guard it with a document split chosen in advance. About 50 seconds.")

    # 19 ── Exploratory: results ---------------------------------------------------------------------------------------------------
    s = new_slide(prs); k = nxt()
    eyebrow(s, "Exploratory study · results"); title(s, "Beats the frozen pipeline on all 4,260 images", size=30)
    picture(s, A + "improved_variants.png", LM, 1.85, 7.15, 4.2)
    stat_block(s, 8.35, 1.95, 4.4, "−0.319", "CER vs. unrestored, native captures (frozen C0: −0.106)", size=36)
    stat_block(s, 8.35, 3.35, 4.4, "−0.218", "simulated WhatsApp (frozen C0: −0.060)", big_color=NAVY, size=36)
    add_text(s, 8.35, 4.75, 4.45, 1.5, ["vs. frozen C0: **−0.214** [−0.262, −0.167] native, **−0.158** [−0.185, −0.132] simulated.", "100% of images processed; WER 1.36 → 0.75 (native)."],
             size=13, color=SLATE, space_after=4)
    footer(s, k, note="Change in mean CER vs. unrestored input · negative is better · 95% document bootstrap · PSM 11")
    notes(s, "On all 4,260 images, the best exploratory variant, scale-normalised geometry without illumination and with Sauvola window 25, lowers CER by 0.32 on native captures and 0.22 on simulated WhatsApp photos, against 0.11 and 0.06 for the frozen pipeline. "
             "Compared directly with the frozen C0 that is an improvement of 0.214 and 0.158 with intervals that exclude zero. It also processes every image and cuts word errors from 1.36 to 0.75 on native captures. "
             "The experimental V2 schema is the closest competitor on simulated photos but cannot handle native resolution. About 60 seconds.")

    # 20 ── Exploratory: robustness --------------------------------------------------------------------------------------------------
    s = new_slide(prs); k = nxt()
    eyebrow(s, "Exploratory study · how far to trust it"); title(s, "Checks on the improvement")
    cards = [("Held-out documents", "Dev vs. held-out: −0.328 vs. −0.311 (native), −0.216 vs. −0.219 (simulated)."),
             ("Second OCR setting", "PSM 3, 1,500 images: D beats the frozen C0 by −0.162 (native) and −0.171 (simulated)."),
             ("Any window works", "Sauvola 25, 35, 51, 75 differ by at most 0.004 CER; 101 is slightly worse.")]
    for i, (h, b) in enumerate(cards):
        x = LM + i * 4.10
        card(s, x, 1.95, 3.70, 2.35)
        add_text(s, x + 0.25, 2.15, 3.2, 0.6, h, size=18, color=NAVY, bold=True, font=HEAD, spacing=1.15)
        add_text(s, x + 0.25, 2.8, 3.2, 1.45, b.split("\n"), size=14, color=SLATE, space_after=4)
    add_text(s, LM, 4.6, CW, 2.0,
             ["**Strict count:** if images that only passed through the fallback count as failures, the gain is −0.310 native and −0.193 simulated.",
              "**Resolution:** about −0.110 of the native gain is just working at 1,600 px (the resize effect); against the resolution-matched baseline the pipeline changes themselves give −0.210.",
              "**Not tested yet:** the 24 real WhatsApp pages and any new dataset. Only 30 documents, so we call this a strong hypothesis, not a frozen result."],
             size=14, color=SLATE, space_after=7)
    footer(s, k)
    notes(s, "We checked the result three ways. First, development and held-out documents agree to within 0.02. Second, under a different Tesseract page-segmentation mode, PSM 3, on 1,500 images the improvement is the same size. Third, the result does not depend on the exact Sauvola window. "
             "We also report a strict count that treats fallback images as failures. Be honest about two limits: a large part of the native gain is simply working at 1,600 pixels, and we have not yet tested the new settings on the real WhatsApp pages or on a new dataset. About 50 seconds.")

    # 21 ── Classical vs learned beyond accuracy ---------------------------------------------------------------------------------------------
    s = new_slide(prs); k = nxt()
    eyebrow(s, "Discussion"); title(s, "Classical vs. learned, beyond accuracy")
    rows = [["", "Classical", "Learned (FBCNN, DE-GAN)"], ["Accuracy", "Best or equal everywhere", "FBCNN ≈ classical; DE-GAN worse (PSM 11)"],
            ["Speed", "0.2 s per page on a CPU", "9–36 s per page on a CPU"], ["When it fails", "Detects it and falls back", "Silently, with plausible output"],
            ["Interpretability", "Every stage gives an inspectable image", "Black box"], ["Needs", "Any CPU, no training data", "124–288 MB models; GPU for scale"],
            ["Generalisation", "Works on phone photos as is; scale-sensitive parameters", "DE-GAN does not transfer from DIBCO"]]
    add_table(s, LM, 1.98, CW, [2.2, 4.8, 4.9], rows, size=14, row_h=0.5, bold_first_col=True, align=["l", "l", "l"])
    footer(s, k)
    notes(s, "The proposal promised a comparison beyond raw accuracy. Classical wins or ties on every row. The most important practical difference is failure behaviour: our stages know when they fail, for example when no page is found, and fall back, "
             "while the learned stages fail silently with plausible but wrong output. The classical pipeline's weak spot, which our study exposed, is that its pixel-scale parameters depend on resolution. About 40 seconds.")

    # 22 ── Limitations --------------------------------------------------------------------------------------------------------------------------
    s = new_slide(prs); k = nxt()
    eyebrow(s, "Discussion"); title(s, "Limitations")
    add_text(s, 0.95, 1.95, 11.8, 4.7,
             ["Only 24 real transmitted pairs (the target was 80–100); SmartDoc-QA’s WhatsApp channel is simulated, not sent through the app.",
              "WhatsApp transcripts were prepared with AI assistance and not yet checked line by line by a person. SmartDoc-QA receipts are French but read with the English OCR model.",
              "PSM 11 was chosen on eight WhatsApp pages and applied to SmartDoc-QA; absolute errors and some rankings change under PSM 3 (e.g. DE-GAN on native captures).",
              "Frozen parameters are in pixels, so stage effects depend on resolution. The improved variants were designed after seeing SmartDoc-QA results and not tested on the real pages.",
              "Only 30 independent documents, so intervals are wide for small subgroups."],
             size=16, color=SLATE, bullet=True, space_after=9)
    footer(s, k)
    notes(s, "Be upfront about these. We collected 24 real pairs instead of the 80 to 100 planned, and only printed textbook pages. SmartDoc-QA makes up for the scale, but its WhatsApp step is simulated. The OCR setting was chosen on a small set of pages and the "
             "SmartDoc-QA receipts are French but read with an English model. The improved variants are exploratory. And there are only 30 independent documents. About 30 seconds.")

    # 23 ── Takeaways (dark) --------------------------------------------------------------------------------------------------------------------------
    s = new_slide(prs, dark=True); k = nxt()
    eyebrow(s, "Takeaways", dark=True); title(s, "What we found", dark=True)
    cards = [("Classical works", "OCR errors 0.537 → 0.382 on held-out pages, in 0.2 s per page on a laptop."),
             ("Learned doesn’t pay off here", "FBCNN matches classical at ~130× the time; DE-GAN makes OCR worse."),
             ("Capture and scale beat compression", "WhatsApp’s JPEG costs little; resolution, tilt and page detection matter most."),
             ("The scale fix helps", "Working at 1,600 px, no illumination, Sauvola 25: a further −0.21 / −0.16 CER (exploratory).")]
    for i, (h, b) in enumerate(cards):
        x = LM + i * 2.99
        add_rect(s, x, 2.0, 2.72, 3.3, "1E2E52")
        add_line(s, x, 2.02, x + 2.72, 2.02, AMBER)
        add_text(s, x + 0.22, 2.25, 2.3, 0.9, h, size=18, color=CREAM, bold=True, font=HEAD, spacing=1.15)
        add_text(s, x + 0.22, 3.3, 2.3, 1.9, b, size=14, color=PALE)
    add_text(s, LM, 5.7, CW, 0.7, "Next: confirm the scale-normalised variant on new real transmitted pages and add page detection that copes with small or partly visible pages.", size=15, color=AMBER)
    notes(s, "Four messages. One: a classical pipeline is enough to make WhatsApp document photos much more readable, and it is fast. Two: the learned models did not justify their cost here; FBCNN matches the classical stage and DE-GAN hurts. "
             "Three: WhatsApp's own compression matters little; capture conditions and especially resolution matter. Four: fixing the scale mismatch gave a further large gain, but it is exploratory and the next step is confirming it on new real pages. About 45 seconds.")

    # 24 ── Thank you ----------------------------------------------------------------------------------------------------------------------------------
    s = new_slide(prs, dark=True); nxt()
    eyebrow(s, "Classical vs. Learned · DIP project", dark=True); title(s, "Thank you. Questions?", size=60, dark=True, y=1.37, h=0.99)
    add_text(s, LM, 5.96, CW, 0.34, "Shourya Sarkar · Kushal Mukherjee · Surjit Mandal", size=16, color=PALE)
    add_text(s, LM, 6.38, CW, 0.26, "Code: github.com/surjit10/Document-Image-Restoration-for-Compression-Degraded-Photographs", size=12, color=PALE)
    notes(s, "Likely questions. Why OCR and not PSNR? Because readability is the goal. Why does DE-GAN fail? Wrong training domain: DIBCO historical scans. Why not report the recovery fraction? Ceiling and baseline are almost equal on real WhatsApp pages, which makes the ratio unstable. "
             "Is the improvement real? It holds on held-out documents and under a second OCR setting, but it is exploratory and needs confirming on new real pages. Where is the code? On GitHub, link on the slide.")

    prs.save(OUT)
    print("saved", OUT, "slides:", len(prs.slides))
    for w in WARNINGS:
        print("WARN", w)


if __name__ == "__main__":
    build()
