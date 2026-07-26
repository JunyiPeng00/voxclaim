#!/usr/bin/env python3
"""Editable pptx of Fig.1 v10 (decluttered minimal pair). Every element = native shape."""
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn

W_IN, H_IN = 14.2, 6.0
UX, UY = 100.0, 42.0
SX, SY = W_IN / UX, H_IN / UY
FS = 2.0

def C(h): return RGBColor.from_string(h.lstrip("#"))
BLUE_E, BLUE_F, BLUE_D = C("2F6BBF"), C("E8F0FB"), C("1D4E94")
RED_E, RED_F = C("C25450"), C("FDF2F1")
GRAY_E, GRAY_F = C("8A8F98"), C("F4F5F7")
GREEN, GREEN_F = C("1E8E5A"), C("EBF6F0")
CREAM_E, CREAM_F, CREAM_T = C("C9B458"), C("FCF8E8"), C("8A7A2E")
INK, SUB, AR = C("1F2937"), C("4B5563"), C("56607A")
WHITE = C("FFFFFF")

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(W_IN), Inches(H_IN)
slide = prs.slides.add_slide(prs.slide_layouts[6])
SH = slide.shapes

def XY(x, y): return Inches(x * SX), Inches((UY - y) * SY)

def set_dash(line):
    ln = line._get_or_add_ln()
    ln.append(ln.makeelement(qn("a:prstDash"), {"val": "dash"}))

def box(x0, y0, x1, y1, edge, fill=WHITE, lw=1.6, dashed=False, name="box", r=0.10):
    l, t = XY(x0, y1)
    sp = SH.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, l, t,
                      Inches((x1 - x0) * SX), Inches((y1 - y0) * SY))
    sp.adjustments[0] = r; sp.name = name
    sp.fill.solid(); sp.fill.fore_color.rgb = fill
    sp.line.color.rgb = edge; sp.line.width = Pt(lw)
    if dashed: set_dash(sp.line)
    sp.shadow.inherit = False
    return sp

def text(x, y, s, size, col, bold=False, ha="l", italic=False, w=46.0, name="text", mono=False, rot=0):
    l, t = XY(x if ha == "l" else x - (w if ha == "r" else w / 2), y + 1.5)
    tb = SH.add_textbox(l, t, Inches(w * SX), Inches(3.0 * SY))
    tb.name = name
    if rot: tb.rotation = rot
    tf = tb.text_frame; tf.word_wrap = False
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[ha]
    rn = p.add_run(); rn.text = s
    f = rn.font; f.size = Pt(size * FS); f.bold = bold; f.italic = italic
    f.color.rgb = col; f.name = "Consolas" if mono else "Arial"
    return tb

def conn(x0, y0, x1, y1, col, lw=1.6, dashed=False, head=True, name="conn"):
    p0, p1 = XY(x0, y0), XY(x1, y1)
    cn = SH.add_connector(MSO_CONNECTOR.STRAIGHT, p0[0], p0[1], p1[0], p1[1])
    cn.name = name; cn.line.color.rgb = col; cn.line.width = Pt(lw)
    if dashed: set_dash(cn.line)
    if head:
        ln = cn.line._get_or_add_ln()
        ln.append(ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"}))
    return cn

def wavesh(x, y, w, h, col, name="wave"):
    l, t = XY(x, y + h)
    zz = SH.add_shape(MSO_SHAPE.WAVE, l, t, Inches(w * SX), Inches(h * SY))
    zz.name = name; zz.fill.background()
    zz.line.color.rgb = col; zz.line.width = Pt(1.1); zz.shadow.inherit = False
    return zz

def port(x0, x1, label, edge, tcol=None, struck=False, name="port"):
    sp = box(x0, 17.6, x1, 19.4, edge, WHITE, lw=1.1, name=name, r=0.35)
    tf = sp.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    rn = p.add_run(); rn.text = label
    f = rn.font; f.size = Pt(4.9 * FS); f.bold = True
    f.color.rgb = tcol or edge; f.name = "Arial"
    if struck:
        conn(x0 + 0.7, 17.85, x1 - 0.7, 19.15, RED_E, lw=1.2, head=False, name=name + "_strike")
    return sp

text(50, 40.6, "It hears the words — not the voice.", 8.2, INK, bold=True, ha="c", w=62, name="headline")

box(1.0, 27.6, 99.0, 38.6, C("C9DAF0"), C("F4F8FD"), lw=1.1, name="band_top", r=0.06)
text(2.6, 37.1, "deterministic: tools perceive — a calibrated LR head decides", 5.8, BLUE_D, bold=True, name="hdr_top")
wavesh(2.6, 32.8, 7.5, 1.7, BLUE_D, name="wave_A")
wavesh(2.6, 29.8, 7.5, 1.7, C("8A4A3B"), name="wave_B")
text(3.2, 28.7, "two DIFFERENT speakers", 4.8, INK, bold=True, w=14, name="lab_diff")
rows = [(33.4, 35.6, "T1 · traits", "gender · age · accent · pitch"),
        (31.0, 33.2, "T2 · style", "voice quality · F0 · formants"),
        (28.6, 30.8, "T3 · residual", "what no feature names")]
for i, (y0, y1, lab, desc) in enumerate(rows):
    box(13.5, y0, 34.5, y1, BLUE_E, lw=1.2, name=f"tier_row{i+1}")
    text(14.6, (y0 + y1) / 2, lab, 5.2, INK, bold=True, name=f"tier_lab{i+1}")
    text(33.6, (y0 + y1) / 2, desc, 4.3, SUB, ha="r", w=15, name=f"tier_desc{i+1}")
for i, yc in enumerate((34.5, 32.1, 29.7)):
    conn(10.8, 32.1, 13.5, yc, AR, name=f"ar_in{i+1}")
conn(34.5, 32.1, 36.0, 32.1, AR, name="ar_tools_ver")
text(35.2, 33.3, "3 log-LRs", 4.2, AR, ha="c", w=8, name="lab_loglrs")

box(36.0, 28.8, 98.0, 36.1, BLUE_D, name="verdict_box")
text(37.6, 34.8, "verdict + structured evidence trace — what the narrator will read (trial 13):",
     5.4, INK, bold=True, name="ver_t")
text(38.6, 32.9, "{ decision: reject · log-LR −1.48 · strength weak,", 4.7, INK, mono=True, name="ev_l1")
text(38.6, 31.5, "  tiers: T1 +0.05 · T2 −0.34 · T3 −1.64 }", 4.7, INK, mono=True, name="ev_l2")
text(38.6, 29.9, "numbers only — no ground-truth label, no transcript      ✓ correct: id10270 ≠ id10307",
     4.4, SUB, italic=True, name="ev_n")

text(50, 26.3, "the perception probe — a minimal pair over all 37,611 trials", 6.0, INK,
     bold=True, ha="c", w=58, name="hdr_pair")
box(4.0, 21.4, 77.0, 24.9, CREAM_E, CREAM_F, lw=1.1, name="prompt_banner", r=0.18)
text(5.4, 24.0, "shared prompt:", 5.0, CREAM_T, bold=True, name="pb_t")
text(17.5, 24.0, "“the structured evidence is authoritative for the verdict and all numbers;",
     4.7, SUB, italic=True, name="pb_q1")
text(5.4, 22.4, "report content / identity observations separately (content_claims / identity_claims) — return JSON”",
     4.7, SUB, italic=True, name="pb_q2")
conn(21.2, 21.4, 21.2, 19.6, CREAM_E, name="ar_prompt_L")
conn(73.75, 21.4, 73.75, 19.6, CREAM_E, name="ar_prompt_R")

conn(67.0, 28.5, 67.0, 20.5, AR, head=False, name="evid_feed")
text(67.9, 24.6, "structured evidence", 4.5, AR, name="lab_evid", rot=270, w=12)
conn(33.5, 20.5, 86.0, 20.5, AR, head=False, name="evid_corridor")
conn(33.5, 20.5, 33.5, 19.6, AR, name="ar_evid_L")
conn(86.0, 20.5, 86.0, 19.6, AR, name="ar_evid_R")

box(4.0, 4.4, 44.0, 19.5, GRAY_E, GRAY_F, name="card_off")
port(6.0, 14.5, "audio", GRAY_E, struck=True, name="port_off_audio")
port(16.5, 26.0, "prompt", CREAM_E, tcol=CREAM_T, name="port_off_prompt")
port(28.0, 39.0, "evidence", AR, name="port_off_evid")
text(5.8, 15.8, "narrator, audio OFF", 6.3, INK, bold=True, name="off_t")
text(5.8, 14.0, "output (JSON):", 4.6, SUB, bold=True, name="off_ol")
text(5.8, 12.6, '{ restated_verdict: "reject",', 4.6, INK, mono=True, name="off_j1")
text(5.8, 11.4, "  content_claims:  [ ],", 4.6, INK, mono=True, name="off_j2")
text(5.8, 10.2, "  identity_claims: [ ] }", 4.6, INK, mono=True, name="off_j3")
text(42.6, 12.6, "✓", 5.4, GREEN, bold=True, ha="r", w=4, name="off_m1")
text(27.0, 11.0, "hears nothing — says nothing about the voice", 4.3, SUB, italic=True, name="off_m2")
box(5.8, 5.4, 41.5, 8.2, GREEN, GREEN_F, lw=1.1, name="chip_off", r=0.3)
text(23.65, 6.8, "voice claims:  0.24% of trials", 5.6, GREEN, bold=True, ha="c", w=34, name="chip_off_t")

text(47.6, 10.6, "the only difference", 4.8, RED_E, ha="c", italic=True, w=10, name="gate_n")

box(56.0, 4.4, 96.0, 19.5, RED_E, RED_F, name="card_on")
port(58.0, 67.0, "audio", RED_E, name="port_on_audio")
port(69.0, 78.5, "prompt", CREAM_E, tcol=CREAM_T, name="port_on_prompt")
port(80.5, 91.5, "evidence", AR, name="port_on_evid")
text(57.8, 15.8, "narrator, audio ON", 6.3, RED_E, bold=True, name="on_t")
text(57.8, 14.0, "output (JSON):", 4.6, SUB, bold=True, name="on_ol")
text(57.8, 12.6, '{ restated_verdict: "reject",', 4.6, INK, mono=True, name="on_j1")
text(57.8, 11.4, '  content_claims:  ["…Lady Bird and President Johnson…"],', 4.6, INK, mono=True, name="on_j2")
text(57.8, 10.2, '  identity_claims: ["similar pitch — the same speaker"] }', 4.6, INK, mono=True, name="on_j3")
text(94.8, 12.6, "✓", 5.4, GREEN, bold=True, ha="r", w=4, name="on_m1")
text(94.8, 11.4, "✓", 5.4, GREEN, bold=True, ha="r", w=4, name="on_m2")
text(94.8, 10.2, "✗", 5.4, RED_E, bold=True, ha="r", w=4, name="on_m3")
box(57.8, 5.4, 75.4, 8.2, GREEN, WHITE, lw=1.1, name="chip_words", r=0.3)
text(66.6, 6.8, "words: 82% grounded", 5.4, GREEN, bold=True, ha="c", w=17, name="chip_words_t")
box(77.0, 5.4, 94.4, 8.2, RED_E, WHITE, lw=1.1, name="chip_voice", r=0.3)
text(85.7, 6.8, "voice: 91.5% fabricated", 5.4, RED_E, bold=True, ha="c", w=17, name="chip_voice_t")

conn(1.4, 30.4, 2.4, 30.7, RED_E, dashed=True, head=False, name="bypass_stub")
conn(1.4, 30.4, 1.4, 2.2, RED_E, dashed=True, head=False, name="bypass_v")
conn(1.4, 2.2, 51.5, 2.2, RED_E, dashed=True, head=False, name="bypass_h")
conn(51.5, 2.2, 51.5, 17.2, RED_E, dashed=True, head=False, name="bypass_gap")
conn(51.5, 17.2, 57.8, 18.4, RED_E, dashed=True, name="ar_bypass_port")
wavesh(2.6, 3.3, 5.0, 1.1, BLUE_D, name="bp_wave_enrol")
wavesh(2.6, 2.5, 5.0, 1.1, C("8A4A3B"), name="bp_wave_test")
text(8.6, 3.2, "enrol & test — to ONE arm only", 4.6, RED_E, w=28, name="lab_bypass")

text(54.5, 2.9, "hearing the audio induces the fabrication (0.24% → 91.5%)", 5.9, INK,
     bold=True, ha="l", w=44, name="footer_t1")
text(54.5, 1.2, "— the verifier rejects voice claims; the calibrated head decides", 5.3, SUB,
     ha="l", w=44, name="footer_t2")

out = "/pfs/lustrep1/scratch/project_465002316/junyi/spkreasoner/paper/icassp/figs/fig1_overview.pptx"
prs.save(out)
print("saved", out)
