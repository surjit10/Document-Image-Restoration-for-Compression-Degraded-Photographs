#!/usr/bin/env python
"""Rough wireframe preview of a pptx (positions, fills, wrapped text, pictures) to catch overlap/overflow without PowerPoint."""
import sys
# python-pptx / Pillow / lxml must be installed (pip install python-pptx)
from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.util import Emu
PX = 100  # pixels per inch
def font(size, bold):
    return ImageFont.truetype("/usr/share/fonts/dejavu-sans-fonts/DejaVuSans%s.ttf" % ("-Bold" if bold else ""), max(8, int(size * PX / 72 * 0.93)))
def wrap(draw, text, f, maxw):
    out = []
    for para in text.split("\n"):
        cur = ""
        for w in para.split(" "):
            t = (cur + " " + w).strip()
            if draw.textlength(t, font=f) <= maxw or not cur: cur = t
            else: out.append(cur); cur = w
        out.append(cur)
    return out
def hexc(h): return tuple(int(h[i:i+2], 16) for i in (0, 2, 4))
def draw_tf(d, tf, x, y, w, h, over):
    cy = y
    for p in tf.paragraphs:
        runs = p.runs
        if not runs: continue
        txt = "".join(r.text for r in runs); sz = runs[0].font.size.pt if runs[0].font.size else 14
        bold = bool(runs[0].font.bold); col = runs[0].font.color.rgb if runs[0].font.color and runs[0].font.color.type else None
        col = tuple(col) if col is not None else (0, 0, 0)
        f = font(sz, bold); lh = (p.line_spacing.pt if p.line_spacing and hasattr(p.line_spacing, "pt") else sz * 1.2) * PX / 72
        for ln in wrap(d, txt, f, w):
            ax = x
            if p.alignment is not None and "CENTER" in str(p.alignment): ax = x + (w - d.textlength(ln, font=f)) / 2
            if p.alignment is not None and "RIGHT" in str(p.alignment): ax = x + w - d.textlength(ln, font=f)
            d.text((ax, cy), ln, font=f, fill=col); cy += lh
        sa = p.space_after.pt * PX / 72 if p.space_after is not None else 0
        cy += sa
    if cy > y + h + 6: over.append((round((cy - y) / PX, 2), round(h / PX, 2), tf.text[:40]))
prs = Presentation(sys.argv[1]); outdir = sys.argv[2]
for i, s in enumerate(prs.slides, 1):
    bg = s.background.fill.fore_color.rgb
    img = Image.new("RGB", (int(13.333 * PX), int(7.5 * PX)), tuple(bg)); d = ImageDraw.Draw(img); over = []
    for sh in s.shapes:
        x, y, w, h = [v / 914400 * PX for v in (sh.left, sh.top, sh.width, sh.height)]
        if sh.shape_type == 13:
            im = Image.open(__import__("io").BytesIO(sh.image.blob)).convert("RGB").resize((max(1, int(w)), max(1, int(h)))); img.paste(im, (int(x), int(y)))
        elif sh.has_text_frame and not sh.has_text_frame is False and sh.shape_type in (17, 14, 1) and sh.text_frame.text.strip():
            draw_tf(d, sh.text_frame, x, y, w, h, over)
        elif sh.shape_type == 19 or getattr(sh, "has_table", False) and sh.has_table:
            tbl = sh.table; cy = y
            for r in tbl.rows:
                cx = x; rh = r.height / 914400 * PX; mx = rh
                for ci, c in enumerate(r.cells):
                    cw = tbl.columns[ci].width / 914400 * PX
                    fill = c.fill.fore_color.rgb if c.fill.type == 1 else None
                    d.rectangle([cx, cy, cx + cw, cy + rh], fill=tuple(fill) if fill else None, outline=(196, 195, 190))
                    tf = c.text_frame; draw_tf(d, tf, cx + 8, cy + 4, cw - 16, rh - 8, over); cx += cw
                cy += rh
        elif sh.shape_type == 1 and not (sh.has_text_frame and sh.text_frame.text.strip()):
            try:
                if sh.fill.type == 1: d.rectangle([x, y, x + w, y + h], fill=tuple(sh.fill.fore_color.rgb))
            except Exception: pass
        elif sh.shape_type == 9 or "Connector" in sh.name or sh.shape_type is None:
            try:
                d.line([x, y, x + w, y + h], fill=tuple(sh.line.color.rgb), width=max(1, int(sh.line.width.pt)))
            except Exception: pass
    img.save(f"{outdir}/s{i:02d}.png")
    print(i, "OVERFLOW" if over else "ok", over[:3])
