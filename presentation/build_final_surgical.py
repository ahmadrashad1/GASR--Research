#!/usr/bin/env python3
"""
FYP-2 final-evaluation deck — the red-and-white "operating theatre" design, the
same one as the mid-evaluation deck of 26 November.

The theme (CSS, the light recolour, the deck JS) is imported from
surgical_theme.py, which was lifted verbatim out of build_surgical.py. Neither deck
owns the design, so the two cannot drift apart. build_surgical.py no longer
reproduces the 26 November deck byte for byte: it imports arch_svg.py, whose
architecture figure was corrected on 9 December (32-frame window, 6-channel input,
pre-norm blocks, learned temporal encoding).

    python3 build_final_surgical.py           # red on white -- the deck we present
    python3 build_final_surgical.py --dark    # the same deck on black

Two decks from one source, for a 10-minute slot laid out as the evaluation
guidelines set it:

    FYP2_Final_Eval_Deck.html    11 slides, presented
      goals and objectives (1-2)                    1 min
      the mid-evaluation feedback, literature (3-4) 1.5 min
      work since the mid evaluation (5-7)           2.5 min
      results: the comparison, five findings (8-9)  2 min
      demonstration, close (10-11)                  3 min, a screen recording
    FYP2_Final_Eval_Backup.html   9 slides, shown only if a question needs one

Every measured number is in R below, each traced to the file it came from.
Nothing is typed twice, so a pipeline re-run is a one-line edit rather than a hunt
through twenty slides — the same discipline the manuscript's macros use.
"""
import base64, html, pathlib, re, sys

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE))
from surgical_theme import CSS, JS, _lighten, VIEWPORT_BASE, FONTS  # noqa: E402

IMG = HERE / 'images' / 'crop'
# The deck we present is the red-and-white one, so that is what a bare run builds.
# The black ground is the same deck and stays available behind --dark; the
# mid-evaluation script keeps its own --light default, which is the opposite way
# round, because its committed deck is the black one.
DARK = '--dark' in sys.argv
LIGHT = not DARK
# The plots are generated on both grounds by paper/lncs/make_figures.py, from the same
# JSON the manuscript reads. A dark plot dropped on the white deck is a hole in the
# slide, and the reverse is worse.
FIG = HERE / 'images' / 'final' / ('light' if LIGHT else 'dark')
OUT = HERE / ('FYP2_Final_Eval_Deck_Dark.html' if DARK
              else 'FYP2_Final_Eval_Deck.html')
RIGHT = 'Final Evaluation · FYP-2'

e = lambda t: html.escape(str(t), quote=False)
# Two decks from one source: the presented one, and the backup slides kept for
# questions. A slide goes to whichever DECK[0] names when it is built.
DECK = ['main']
DECKS = {'main': [], 'backup': []}

# ════════════════════════════════════════════════════════════════════
# Every measured value on the deck, and where it came from:
#   paper/lncs/generated_macros.tex   <- results/*.json, written by the pipeline
#   results/module5_quality_tests.json · results/module10_imagespace.json
#   docs/TESTING.md                   <- the run of 30 November 2026
# ════════════════════════════════════════════════════════════════════
R = dict(
    recon_mean='26.37', recon_best='30.71', recon_worst='22.70', recon_ssim='0.8508',
    recon_min='16.9', recon_videos='10', pub_lo='34', pub_hi='38', frames='2,507',
    train_windows='5,233', val_windows='1,298', anchors='512',
    n_methods='11', ours_mpe='0.00746', gain_static='20.6', gain_cv='9.1',
    gain_next='7.3', next_params='157 k', our_params='16.3 M', p_next='0.010',
    wins_next='9', worst_holm='0.014', median_gain='12.7',
    cos_one='0.707', mag_ratio='0.963', old_gain='+0.0',
    motion_px='0.88', err_px='0.55', residual='62',
    cv_one='0.00300', ours_one='0.00311', cross='5', growth='1.006', cv_ten='1.7',
    calib_r='0.76', hypotheses='5',
    im_renders='240', im_origins='80', im_recon='27.26', im_ours='23.60',
    im_static='23.30', im_head='3.96', im_full='7.7', im_tissue='11.6',
    im_wins='9', im_median='+0.65', im_p='0.004', im_k1='20', im_k3='−0.3',
    tests='215', gates='6',
    # generated_macros.tex: \ckptEpoch, \baselineEpochs. The learned baselines were
    # trained for fewer epochs than our model, and the deck says so wherever it ranks.
    ckpt_epoch='100', baseline_epochs='60', n_baselines='10',
    # results/module7_comparison.json: PointLSTM [base paper] best_val_mpe 0.0083916
    # against ours 0.007461, a gain of 11.1%.
    base_mpe='0.00839', gain_base='11.1',
    # paper/lncs/GASR_LNCS.pdf: 19 pages, references from page 16, 45 entries.
    paper_pages='19', paper_body='15', paper_refs='45',
    # docs/TESTING.md section 8 lists the defects the suite caught.
    defects='4',
    # Compute estimates printed in the cell headers: module8_study_c.py and
    # module10_reviewer_gaps.py (Study B).
    study_c_hours='2.9', lovo_hours='3',
)


def data_uri(path):
    p = pathlib.Path(path)
    mime = 'image/jpeg' if p.suffix.lower() in ('.jpg', '.jpeg') else 'image/png'
    return f'data:{mime};base64,' + base64.b64encode(p.read_bytes()).decode()


def fig(path, cls='', cap=None):
    c = f'<figcaption>{cap}</figcaption>' if cap else ''
    return f'<figure class="fig {cls}"><img src="{data_uri(path)}" alt="">{c}</figure>'


# ── components, worded for this deck ────────────────────────────────
# Slides point at each other ("slide 12"). Those numbers are written as [[sid]] and
# filled in once every slide exists, so inserting a slide cannot leave a stale
# cross-reference behind. An unresolved [[sid]] stops the build.
SID = {'main': {}, 'backup': {}}


def slide(cls, body, notes='', sid=None):
    slides = DECKS[DECK[0]]
    n = len(slides) + 1
    if sid:
        SID[DECK[0]][sid] = n
    note = f'\n<!-- SPEAKER NOTE (slide {n}): {notes} -->' if notes else ''
    if '<!--FLOW-->' in body:
        chrome, flow = body.split('<!--FLOW-->', 1)
        if 'class="lead' in chrome:
            cls += ' has-lead'
        body = chrome + f'<div class="content">{flow}</div>'
    slides.append(f'<section class="slide {cls}" data-n="{n}">{note}\n{body}\n</section>')


def head(kicker, title, lead=None):
    out = (f'<div class="kick r">{e(kicker)}</div>'
           f'<div class="kick-r r">{e(RIGHT)}</div><div class="hr-top"></div>'
           f'<h1 class="r" style="--d:.07s">{title}</h1>')
    if lead:
        out += f'<p class="lead r" style="--d:.14s">{lead}</p>'
    return out + '<!--FLOW-->'


def card(title, lines, tone='', dense=False):
    ls = ''.join(f'<li>{l}</li>' for l in lines)
    return (f'<div class="card {tone}{" dense" if dense else ""}">'
            f'<h3>{title}</h3><ul>{ls}</ul></div>')


def stat(v, label, tone='green'):
    return f'<div class="stat {tone}"><b>{v}</b><i>{e(label)}</i></div>'


def rows(items, lh=None, rh=None):
    """Left claim → right outcome.

    Items are (status, left, leftsub, right, rightsub). `status` is '', 'done',
    'part' or 'not', and colours the left heading and its mark. A deck that scores
    itself needs those three to be three visibly different things -- and on a
    projector the mark has to carry it as well as the colour.
    """
    hdr = (f'<div class="rows-hdr"><span class="lh">{e(lh)}</span>'
           f'<span class="rh">{e(rh)}</span></div>') if lh else ''
    return '<div class="rows">' + hdr + ''.join(
        f'<div class="row"><div class="rl">'
        f'<b{f' class="st-{st}"' if st else ""}>{a}</b>'
        f'{f"<span>{b}</span>" if b else ""}</div><div class="rarrow"></div>'
        f'<div class="rr"><b>{c}</b><span>{d}</span></div></div>'
        for st, a, b, c, d in items) + '</div>'


def steps(items):
    return '<div class="steps">' + ''.join(
        f'<div class="step"><span class="num">{i}</span><div><b>{h}</b>'
        f'{f"<span>{d}</span>" if d else ""}</div></div>'
        for i, (h, d) in enumerate(items, 1)) + '</div>'


def objs(items):
    """Four status cards. `items` are (head, detail, state, state-word)."""
    return '<div class="objs r" style="--d:.2s">' + ''.join(
        f'<div class="obj"><b>{h}</b><span>{d}</span><i class="{s}">{w}</i></div>'
        for h, d, s, w in items) + '</div>'


def verdict(text):
    return f'<div class="verdict r" style="--d:.36s">{text}</div>'


def note(text, live=False):
    return f'<div class="note-bar{" live" if live else ""} r" style="--d:.34s">{text}</div>'


# ── diagram pieces (inline SVG, in stage pixels) ────────────────────
def _defs(uid):
    return (f'<defs><marker id="ah{uid}" viewBox="0 0 10 10" refX="9" refY="5" '
            f'markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
            f'<path class="ahp" d="M0,0 L10,5 L0,10 z"/></marker></defs>')


def bx(x, y, w, h, name, lines=(), tag='', key=False, center=False, small=False):
    """A box: a bold name, an optional module tag, and up to two short lines."""
    tx, anchor = ((x + w / 2, ' text-anchor="middle"') if center else (x + 22, ''))
    n = len(lines)
    block = 19 + (34 + 27 * (n - 1) if n else 0) + 5
    base = y + (h - block) / 2 + 19
    nm = (f'<tspan class="tag">{tag}</tspan><tspan dx="12">{e(name)}</tspan>'
          if tag else e(name))
    out = [f'<g class="bx{" key" if key else ""}">'
           f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6"/>'
           f'<text class="bn{" sm" if small else ""}" x="{tx:.0f}" y="{base:.0f}"{anchor}>'
           f'{nm}</text>']
    out += [f'<text class="bd" x="{tx:.0f}" y="{base + 34 + 27 * i:.0f}"{anchor}>{e(l)}</text>'
            for i, l in enumerate(lines)]
    return ''.join(out) + '</g>'


def ar(d, uid, head=True):
    return f'<path class="ar" d="{d}"' + (f' marker-end="url(#ah{uid})"' if head else '') + '/>'


def lbl(x, y, text):
    w = len(text) * 10.4 + 24
    return (f'<rect class="lblbg" x="{x - w / 2:.0f}" y="{y - 15}" width="{w:.0f}" '
            f'height="30"/><text class="lbl" x="{x}" y="{y + 6}" '
            f'text-anchor="middle">{e(text)}</text>')


def plus(cx, cy, r=20):
    return (f'<circle class="plus" cx="{cx}" cy="{cy}" r="{r}"/>'
            f'<path class="plusv" d="M{cx - 9},{cy} H{cx + 9} M{cx},{cy - 9} V{cy + 9}"/>')


# A third status colour. The theme ships `ok` (muted) and `part` (red); a deck that
# scores itself needs "done", "partly" and "not done" to be three different things,
# and on a projector the word has to carry it as well as the colour.
# Gold has to be re-picked for the white ground: #D9A441 is legible on black and
# washes out on paper. Everything else below is expressed in theme variables, so the
# light recolour reaches it without a second copy of these rules.
WARN = '#8A6212' if LIGHT else '#D9A441'

EXTRA = f"""
/* A third status colour. The theme ships `ok` (muted) and `part` (red); a deck that
   scores itself needs done, partly and not-done to be three different things -- and
   on a projector the mark has to carry it as well as the colour. */
.obj i.warn{{color:{WARN}}}
.rl b.st-done{{color:var(--fg)}}   .rl b.st-done::before{{content:'\u2713  '}}
.rl b.st-part{{color:{WARN}}}      .rl b.st-part::before{{content:'~  '}}
.rl b.st-not{{color:var(--blood)}} .rl b.st-not::before{{content:'\u2717  '}}
.slide.score .row{{margin-bottom:9px}}
.slide.score .rl b,.slide.score .rr b{{font-size:20px}}
.slide.score .rl span,.slide.score .rr span{{font-size:16px}}

/* The theme centres .content over the whole stage, which is right for text and wrong
   for a full-width plot: the plot runs under the heading and over the footer. A
   figure slide instead hangs its stack off the bottom of the band. */
.slide.cmp .content,.slide.hor .content{{justify-content:flex-end;
  padding-bottom:72px;box-sizing:border-box}}
.fig.deckfig{{margin:0 auto}}
.fig.deckfig img{{border-color:rgba(245,245,247,.14);
  width:auto;max-width:100%;max-height:430px;margin:0 auto;display:block}}
.fig-wide-stats{{margin-top:20px}}

/* Cards in a row read as one band only if they end on the same line. The theme's
   grids are align-items:start, which is right for a figure beside text and wrong for
   two cards of different lengths. */
.twocol{{display:grid;grid-template-columns:1fr 1fr;gap:44px;margin-top:20px;
  align-items:stretch}}
.three{{align-items:stretch}}

/* Bulleted cards. The slides are read aloud from the notes, so each card holds a few
   short points in a size the back of the room can read. The marker sits in a
   hanging indent so a wrapped point stays aligned. */
.card li{{position:relative;padding-left:26px;margin-bottom:9px;font-size:22px;
  line-height:1.35;color:var(--fg)}}
.card li:last-child{{margin-bottom:0}}
.card li::before{{content:'\u2022';position:absolute;left:3px;top:0;color:var(--blood);
  font-weight:700}}
.card.dense li{{font-size:20px;margin-bottom:6px}}
.slide.score .rl b,.slide.score .rr b,.slide.fb .rl b,.slide.fb .rr b{{font-size:22px;
  margin-bottom:0}}
.slide.fb .row{{margin-bottom:14px}}

/* The mid-evaluation panel found the slides hard to read. The theme's smallest labels
   (13-15px on a 1920 stage) are the ones a projector loses first, so they are raised
   here rather than in the shared theme, which the mid-evaluation deck still uses. */
.stat i{{font-size:17px}}
.obj i{{font-size:16px}}
.rows-hdr span{{font-size:16px}}
.card h3{{font-size:17px}}
.qlab{{font-size:16px}}
.fig figcaption{{font-size:16px}}

/* Diagrams are inline SVG drawn in theme variables, so they stay sharp on a projector
   and follow the light/dark recolour with the rest of the deck. */
.dg .lane{{fill:var(--raised);stroke:var(--line);stroke-width:1.5}}
.dg .lane.hot{{fill:rgba(214,40,40,.045);stroke:rgba(214,40,40,.45)}}
.dg .ln{{font-family:var(--mono);font-size:17px;letter-spacing:.14em;fill:var(--blood)}}
.dg g.bx rect{{fill:var(--slide-bg);stroke:var(--dim);stroke-opacity:.45;stroke-width:1.5}}
.dg g.bx.key rect{{fill:var(--crimson);stroke:none}}
.dg g.bx.key text{{fill:#FFFFFF}}
.dg g.bx.key .tag{{fill:#FFFFFF}}
.dg .bn{{font-family:var(--sans);font-size:24px;font-weight:600;fill:var(--fg)}}
.dg .bn.sm{{font-size:22px}}
.dg .tag{{font-family:var(--mono);font-size:18px;font-weight:500;fill:var(--blood)}}
.dg .bd{{font-family:var(--sans);font-size:19px;fill:var(--dim)}}
.dg g.bx.key .bd{{fill:rgba(255,255,255,.86)}}
.dg .ar{{fill:none;stroke:var(--dim);stroke-width:2.5}}
.dg .ar.hot{{stroke:var(--blood)}}
.dg .ahp{{fill:var(--dim)}}
.dg .ahp.hot{{fill:var(--blood)}}
.dg .lblbg{{fill:var(--slide-bg)}}
.dg .lbl{{font-family:var(--mono);font-size:17px;fill:var(--dim)}}
.dg .plus{{fill:var(--slide-bg);stroke:var(--dim);stroke-width:2}}
.dg .plusv{{stroke:var(--fg);stroke-width:2.5}}
.dg-cards{{margin-top:18px}}

/* The literature table: one row per line of work, the last row is ours. */
.lit{{width:100%;border-collapse:collapse;font-size:20px;line-height:1.3}}
.lit th{{font-family:var(--mono);font-size:16px;font-weight:500;letter-spacing:.1em;
  text-transform:uppercase;color:var(--dim);text-align:left;padding:0 14px 10px;
  border-bottom:2px solid var(--blood)}}
.lit td{{padding:8px 14px;border-bottom:1px solid var(--line);color:var(--fg);
  vertical-align:top}}
.lit td:first-child{{font-weight:600}}
.lit td.n{{color:var(--dim)}}
.lit tr.us td{{color:var(--blood);font-weight:600;border-bottom:none;
  background:rgba(214,40,40,.06)}}
.lit-foot{{margin-top:8px;font-size:16px;color:var(--dim)}}
/* The results table is read from the back of the room: fewer, larger rows. */
.res-t{{font-size:24px}}
.res-t td{{padding:17px 16px}}
.res-t th{{font-size:17px;padding:0 16px 12px}}
"""


# ════════════════════════════════════════════════════════════════════
# 1 · title
# ════════════════════════════════════════════════════════════════════
slide('title', f"""
<div class="kick r">S26-017-R-GASR</div>
<div class="kick-r r">{RIGHT}</div><div class="hr-top"></div>
<h1 class="big r" style="--d:.1s">From Reconstruction<br>to <em>Anticipation</em></h1>
<div class="incision r" style="--d:.34s"></div>
<p class="lead wide r" style="--d:.26s">The finished system — and the one result
that <b>outlives it</b>.</p>
<div class="byline r" style="--d:.4s"><span>Ahmad Rashad &nbsp;·&nbsp; Shehroz Kashif
&nbsp;·&nbsp; Humair Khan</span><br>Supervisor — Dr Akhtar Jamil · Computer Science,
FAST NUCES Islamabad</div>
<div class="hero"><img src="{data_uri(IMG / 'titlebg.jpg')}" alt="">
<div class="hero-fade"></div><div class="hero-tint"></div></div>""",
      'Good morning. Ahmad Rashad, with Shehroz Kashif and Humair Khan, supervised by '
      'Dr Akhtar Jamil. In one sentence: we reconstruct the surgical scene in 4D from '
      'a single laparoscope and predict where the tissue goes next, with no clinical '
      'labels anywhere in the pipeline.')

# ════════════════════════════════════════════════════════════════════
# 2 · goals and objectives
# ════════════════════════════════════════════════════════════════════
# The slides carry bullets; the speaker notes carry the script. Every detail cut from
# a slide is in that slide's note, so nothing a presenter needs is lost.
slide('score', head('Goals and objectives',
                    'What we set out to do, and what we delivered',
                    lead='Rebuild the surgical scene in 3D from one camera — then predict '
                         'how the tissue moves next.')
      + rows([
          ('done', 'Preprocessing pipeline', '', 'Met', ''),
          ('part', '4D reconstruction at state of the art', '',
           f'Partly — {R["recon_mean"]} dB (published: {R["pub_lo"]}–{R["pub_hi"]} dB)',
           ''),
          ('done', 'Time-consistent 4D trajectory', '',
           f'Met — {R["anchors"]} points tracked', ''),
          ('done', 'Self-supervised dataset, about 7,000 windows', '',
           f'Met — {R["train_windows"]} train · {R["val_windows"]} held out', ''),
          ('done', 'Beat the no-motion baseline', '',
           f'Exceeded — 1st of {R["n_methods"]}, +{R["gain_static"]}%', ''),
      ], 'The objective we set in FYP-1', 'What we delivered')
      + verdict('Four of five met. Reconstruction is below the published state of the '
                'art.'),
      'Forty seconds. A surgeon works from one flat camera that only shows what has '
      'already happened; a robot or on-screen guidance needs to know where the tissue '
      'is going. Five objectives from FYP-1: four met. Say the miss plainly: '
      f'reconstruction reaches {R["recon_mean"]} dB, published methods '
      f'{R["pub_lo"]}–{R["pub_hi"]} dB.', sid='goals')

# ════════════════════════════════════════════════════════════════════
# 3 · faculty feedback from the FYP-2 mid-evaluation (score 30.3 / 40)
#   Panel comments, as sent: the slides were poor and the text unreadable; the
#   architecture and module-wise diagrams were missing or unreadable, so present a
#   complete architecture integrating all modules and the overall pipeline; deepen
#   the literature review and analysis; evaluate the results against SOTA.
# ════════════════════════════════════════════════════════════════════
slide('fb', head('Addressing feedback · FYP-2 mid evaluation',
                 'Feedback from the mid evaluation, and what we changed')
      + rows([
          ('done', 'Slides hard to read; prepare more thoroughly', '',
           'Rebuilt — short points, larger type, every diagram redrawn', ''),
          ('done', 'One complete architecture, all modules, one pipeline', '',
           'Done — slides [[arch]] and [[model]]', ''),
          ('done', 'Deeper literature review and analysis', '',
           'Done — slide [[lit]]; analysis on slide [[res]]', ''),
          ('done', 'Evaluate against SOTA — prediction', '',
           f'Done — {R["n_methods"]} methods, incl. the base paper (slide [[cmp]])', ''),
          ('part', 'Evaluate against SOTA — reconstruction', '',
           'Partly — against published results; EndoNeRF run set up', ''),
      ], 'What the panel asked for', 'What we did'),
      'Fifty seconds. The feedback from the previous evaluation, so the panel checks '
      'it first. Say each comment back, then where it is answered. For reconstruction '
      'say it straight: compared with published EndoNeRF-benchmark numbers; the '
      'like-for-like run on EndoNeRF is set up as Module 10 Study C but not yet run.',
      sid='fb')

# ════════════════════════════════════════════════════════════════════
# 4 · literature review: where the work sits
#   paper/main.tex, Related Work and Positioning, and its Table (tab:positioning).
# ════════════════════════════════════════════════════════════════════
LIT = [
    ('Surgical 4D reconstruction', 'EndoNeRF · LerPlane · EndoGaussian · Deform3DGS',
     'No — past only', '3D geometry', 'None', '—'),
    ('Surgical video anticipation', 'Gao et al. 2021 · SurgVista 2026',
     'Yes', '2D pixels', 'Instrument actions', 'No'),
    ('Point cloud forecasting', 'PointRNN · MoNet · PCPNet',
     'Yes', '3D, rigid outdoor scenes', 'None', 'No'),
    ('Medical point cloud diffusion', 'Xie et al. 2025',
     'No — present only', '3D points', 'Patient-specific', 'No'),
    ('Gaussian motion forecasting*', 'SurgGMF 2026',
     'Yes', 'Rendered images', 'Teacher model', 'No'),
    ('Tool-driven forecasting*', 'Observation-referenced, 2026',
     'Yes', '3D tissue geometry', 'Planned tool path', 'No'),
]
_lit_rows = ''.join(
    '<tr>' + ''.join(f'<td{" class=\"n\"" if c in ("No", "—") or c.startswith("No —") else ""}>'
                     f'{e(c)}</td>' for c in row) + '</tr>' for row in LIT)
_lit_rows += ('<tr class="us"><td>This work</td><td>—</td><td>Yes</td>'
              '<td>3D tissue geometry</td><td>None</td><td>Yes, measured</td></tr>')

slide('lit arch', head('Addressing feedback · literature review',
                       'Where this work sits in the literature')
      + '<div class="r" style="--d:.18s"><table class="lit"><thead><tr>'
        '<th>Line of work</th><th>Representative work</th><th>Predicts the future?</th>'
        '<th>Output</th><th>Labels needed</th><th>Confidence</th></tr></thead>'
      + f'<tbody>{_lit_rows}</tbody></table>'
        '<div class="lit-foot">* concurrent preprints, 2026</div></div>'
      + verdict('The gap: future 3D tissue shape, from one camera, with no labels — '
                '<em>and a confidence for each prediction</em>.')
      + note(f'Built on EndoGaussian (reconstruction) · PointRNN (base paper) · Luo &amp; '
             f'Hu, CVPR 2021 (diffusion) · {R["paper_refs"]} references in the paper'),
      'One minute. Six lines of work, each close to ours, each missing something. '
      'Surgical reconstruction, EndoNeRF to Deform3DGS, rebuilds the past and never '
      'predicts. Surgical video anticipation predicts the future, but as pixels, and '
      'it needs the instrument actions as input. Point cloud forecasting, PointRNN and '
      'its successors, predicts 3D, but for rigid outdoor LiDAR scenes with no point '
      'identity and no confidence. Medical point cloud diffusion estimates the present '
      'shape, not the future. Two concurrent 2026 preprints move in our direction: '
      'SurgGMF forecasts Gaussian motion but is scored on how the image looks and gives '
      'one answer; tool-driven forecasting predicts geometry but is given the planned '
      'tool path. Say plainly that we do not claim to be first to forecast in surgery. '
      'What no one else combines is the last row: future 3D tissue shape, one camera, '
      'no labels, and a measured confidence. Our base lines: EndoGaussian for '
      'reconstruction, PointRNN as the prediction baseline, and Luo and Hu’s point '
      'cloud diffusion as the model family.', sid='lit')

# ════════════════════════════════════════════════════════════════════
# 5 · the complete architecture: every module, one pipeline
#   Module list: README.md and the notebook headings. M10 is module10_reviewer_gaps.py:
#   Study A (image space) has run; B (leave-one-video-out) and C (EndoNeRF) are set up.
# ════════════════════════════════════════════════════════════════════
_A = 'a'
ARCH = ''.join([
    f'<svg class="archsvg dg" viewBox="0 0 1656 680" role="img" '
    f'aria-label="The complete pipeline: ten modules in three stages">', _defs(_A),
    *[f'<rect class="lane{" hot" if hot else ""}" x="1" y="{y + 1}" width="1654" '
      f'height="194" rx="10"/><text class="ln" x="1632" y="{y + 34}" '
      f'text-anchor="end">{lab}</text>'
      for y, lab, hot in (
          (0, '1 · RECONSTRUCT — WHAT ALREADY HAPPENED', False),
          (240, '2 · LEARN AND PREDICT — WHAT HAPPENS NEXT  (OUR CONTRIBUTION)', True),
          (480, '3 · EVALUATE AND DELIVER', False))],
    bx(24, 52, 250, 126, 'Endoscope video', ['one camera,', 'no depth sensor'], key=True),
    bx(334, 52, 380, 126, 'Preprocessing', ['frames, tool masks,', 'monocular depth'],
       tag='M1'),
    bx(774, 52, 380, 126, '4D reconstruction',
       ['deformable Gaussian', 'splatting, per video'], tag='M2'),
    bx(1214, 52, 418, 126, 'Trajectory extraction',
       ['every tissue point keeps', 'its identity over time'], tag='M3'),
    bx(24, 292, 360, 126, 'Training dataset',
       [f'{R["anchors"]} points, 32-frame', 'windows, no labels'], tag='M4'),
    bx(440, 292, 360, 126, 'Diffusion predictor',
       [f'{R["our_params"]} parameters,', f'trained for {R["ckpt_epoch"]} epochs'],
       tag='M5'),
    bx(856, 292, 360, 126, 'Inference', ['1–3 frames ahead,',
                                          f'{R["hypotheses"]} sampled futures'], tag='M6'),
    bx(1272, 292, 360, 126, 'Future tissue shape',
       ['where each point goes,', 'and how sure we are'], key=True),
    bx(24, 532, 372, 126, 'Comparison', [f'{R["n_methods"]} methods, one protocol,',
                                         'paired tests'], tag='M7'),
    bx(436, 532, 372, 126, 'Tuning studies', ['inference cost,', 'context length'],
       tag='M8'),
    bx(848, 532, 372, 126, 'Demo export', ['offline demonstrator',
                                           '+ live inference server'], tag='M9'),
    bx(1260, 532, 372, 126, 'Extra tests', ['image-space test done;',
                                            'LOVO, EndoNeRF set up'], tag='M10'),
    *[ar(f'M{a},115 H{b}', _A) for a, b in ((274, 334), (714, 774), (1154, 1214))],
    *[ar(f'M{a},355 H{b}', _A) for a, b in ((384, 440), (800, 856), (1216, 1272))],
    ar('M1423,178 V218 H204 V292', _A), lbl(814, 218, 'tracked 3D trajectory'),
    ar('M1036,418 V458', _A, head=False), ar('M210,458 H1300', _A, head=False),
    *[ar(f'M{x},458 V532', _A) for x in (210, 622, 1034, 1300)],
    lbl(416, 458, 'predictions + trained model'),
    '</svg>'])

slide('arch', head('Work since the mid evaluation · system architecture',
                   'The complete pipeline: ten modules, one system')
      + f'<div class="archwrap r" style="--d:.16s">{ARCH}</div>',
      'One minute. This answers the panel directly: one diagram, every module, how '
      'they connect. Read it as three stages. Stage one reconstructs what already '
      'happened: video in, Module 1 extracts frames, masks the instruments and '
      'estimates depth from one camera; Module 2 builds a deformable 4D Gaussian '
      'reconstruction; Module 3 reads out a trajectory in which every piece of tissue '
      'keeps its identity across frames, which is what makes prediction possible. '
      f'Stage two is our contribution: Module 4 turns that trajectory into training '
      f'windows of {R["anchors"]} points and 32 frames, with no labels; Module 5 trains '
      f'the diffusion predictor; Module 6 runs it to predict one to three frames ahead '
      f'with {R["hypotheses"]} sampled futures. Stage three evaluates and delivers: '
      'Module 7 compares eleven methods, Module 8 runs the tuning studies, Module 9 '
      'exports the demonstrator and the live server, and Module 10 holds the extra '
      'tests: the image-space test has run; leave-one-video-out and EndoNeRF are set '
      'up.', sid='arch')

# ════════════════════════════════════════════════════════════════════
# 6 · inside the predictor (Modules 5 and 6)
#   From module5_diffusion.py ConditionalDenoiser and the checkpoint's arch_cfg:
#   W = 32, CTX_MODE rel6 (motion relative to the latest frame + its position),
#   3 transformer layers, 8 heads, latent 512; horizon embedded into BOTH branches;
#   two cross-attentions; a 3-layer output MLP; TARGET_MODE cv_residual.
#   paper/figures/architecture.png still draws the superseded 4-frame model, so it
#   is deliberately not used here.
# ════════════════════════════════════════════════════════════════════
_M = 'm'
MODEL = ''.join([
    f'<svg class="archsvg dg" viewBox="0 0 1656 510" role="img" '
    f'aria-label="One forward pass of the prediction model">', _defs(_M),
    '<text class="ln" x="0" y="30">CONTEXT — WHAT HAS ALREADY HAPPENED</text>',
    '<text class="ln" x="0" y="304">CANDIDATE — THE GUESS BEING CLEANED UP</text>',
    bx(0, 48, 290, 114, 'Past 32 frames', [f'{R["anchors"]} points, each as',
                                           'motion + position'], key=True),
    bx(340, 48, 210, 114, 'Point encoder', ['shared MLP']),
    bx(600, 48, 240, 114, 'Transformer', ['3 layers, across', 'the 32 frames']),
    plus(890, 105),
    bx(0, 318, 290, 114, 'Noisy guess', ['of the next motion,',
                                         f'for {R["anchors"]} points'], key=True),
    bx(340, 318, 210, 114, 'Point encoder', ['shared MLP']),
    plus(890, 375),
    bx(815, 198, 150, 84, 'Horizon k', ['1, 2 or 3'], center=True),
    bx(790, 452, 200, 52, 'Diffusion step', [], center=True, small=True),
    bx(960, 48, 230, 384, 'Cross-attention', ['context ↔ guess,', 'both directions'],
       center=True, small=True),
    bx(1240, 185, 180, 110, 'Decoder', ['3-layer MLP'], center=True),
    bx(1470, 185, 186, 110, 'Prediction', ['denoised motion,',
                                           f'{R["anchors"]} points'], key=True,
       center=True),
    *[ar(f'M{a},105 H{b}', _M) for a, b in ((290, 340), (550, 600), (840, 868),
                                             (910, 960))],
    *[ar(f'M{a},375 H{b}', _M) for a, b in ((290, 340), (550, 868), (910, 960))],
    ar('M890,198 V127', _M), ar('M890,282 V353', _M), ar('M890,452 V397', _M),
    ar('M1190,240 H1240', _M), ar('M1420,240 H1470', _M),
    '</svg>'])

slide('arch', head('Work since the mid evaluation · Modules 5 and 6',
                   'Inside the prediction model')
      + f'<div class="archwrap r" style="--d:.16s">{MODEL}</div>'
      + '<div class="twocol dg-cards r" style="--d:.3s">'
      + card('TRAINING · MODULE 5', [
          'Learns to remove noise from real tissue motion',
          'Target: what constant velocity gets wrong',
          f'{R["ckpt_epoch"]} epochs · {R["our_params"]} parameters'], dense=True)
      + card('PREDICTING · MODULE 6', [
          'Start from pure noise: 20 denoising steps',
          'Add the constant-velocity estimate back',
          f'{R["hypotheses"]} sampled futures: spread = confidence'], tone='tissue',
          dense=True)
      + '</div>',
      'Forty seconds. The top row is what the model sees: the last 32 frames of 512 tissue '
      'points. Each point is given as its motion relative to the latest frame plus its '
      'position; that input choice is the fix found since the mid evaluation. A shared point encoder, '
      'then a 3-layer transformer that looks across the 32 frames, one point at a time. '
      'The bottom row is the guess being refined: a noisy version of the next motion. '
      'The horizon, one, two or three frames ahead, is added to both rows, and the '
      'diffusion step to the guess. Cross-attention lets the history and the guess '
      'inform each other, and a small decoder outputs the cleaned-up motion. Training: '
      'the model learns to remove noise from real motion, and its target is only what '
      'constant velocity gets wrong, so even a model that learned nothing would fall '
      'back to constant velocity. Predicting: start from noise, twenty denoising steps, '
      f'add the constant-velocity estimate back; repeat {R["hypotheses"]} times and the '
      'spread between the answers is the confidence.', sid='model')

# ════════════════════════════════════════════════════════════════════
# 7 · what we promised at the mid-evaluation
# ════════════════════════════════════════════════════════════════════
slide('score', head('Work since the mid evaluation · progress',
                    'What we promised last time, and what happened')
      + rows([
          ('done', 'Re-run Module 6 at epoch 100', '', 'Done', ''),
          ('done', 'Finish the tuning studies', '', 'Done', ''),
          ('done', 'Test the two planned corrections', '', 'Done — found the real cause', ''),
          ('done', 'Put the results in the paper', '', 'Done', ''),
      ], 'What we promised', 'What happened')
      + note(f'Unplanned extras: an image-space test · a test plan with {R["tests"]} '
             f'automated tests, all passing'),
      'Forty seconds. Every result slide is now epoch 100, nothing left at 60. The '
      'tuning studies are finished. Neither planned correction was the cause: the '
      'encoder was being fed absolute coordinates. Both corrections are deployed anyway. '
      f'The paper is {R["paper_pages"]} pages, {R["paper_body"]} of text plus '
      f'{R["paper_refs"]} references.')

# ════════════════════════════════════════════════════════════════════
# 8 · the comparison
# ════════════════════════════════════════════════════════════════════
slide('cmp', head('Results · against state of the art',
                  f'First of {R["n_methods"]} methods, including the base paper')
      + fig(FIG / 'comparison.png', 'wide deckfig')
      + '<div class="stats3 fig-wide-stats r" style="--d:.26s">'
      + stat(R['ours_mpe'], 'our Mean Point Error')
      + stat(f'+{R["gain_static"]}%', 'over assuming no motion')
      + stat(f'{R["wins_next"]} / 10', 'recordings beat the next best', 'gold')
      + '</div>'
      + note(f'5 classical · 5 learned, incl. PointRNN (base paper) · <em>p</em> = '
             f'{R["p_next"]} vs next best, all 10 survive Holm · baselines '
             f'{R["baseline_epochs"]} epochs, ours {R["ckpt_epoch"]}'),
      'Left: accuracy against horizon, all eleven methods, ours in red. Right: '
      'accuracy against model size; we are the largest model on the slide, and that is '
      'a fair criticism, so say it first. The point of the bar: the test is paired '
      'across the ten recordings rather than pooled, exact two-sided Wilcoxon, median '
      f'per-recording gain {R["median_gain"]}%, and all ten comparisons survive '
      f'Holm–Bonferroni; the largest adjusted p is {R["worst_holm"]}. This is not one '
      'lucky recording. The eleven: five classical (no motion, constant velocity, '
      'constant acceleration, linear fit, Kalman) and five learned (MLP, GRU, LSTM, '
      'Transformer, and PointRNN run as PointLSTM, the base paper), all on identical '
      'held-out windows with the same metric code. Read the training-budget caveat '
      'aloud: part of the margin over the learned baselines may be budget, and '
      'retraining them at ours is the obvious next run.', sid='cmp')

# ════════════════════════════════════════════════════════════════════
# 9 · results in one table: the findings behind the ranking
#   Each row is a backup slide in full: diagnosis, rollout, confidence, image space,
#   reconstruction. Every value is from R.
# ════════════════════════════════════════════════════════════════════
RES = [
    ('Diagnosis', f'Predicted motion: size about 0 → {R["mag_ratio"]} of the true size',
     'Input was position; feeding motion fixed it'),
    ('Horizon', f'Constant velocity wins at 1 frame ({R["cv_one"]} vs {R["ours_one"]})',
     'Useful range: 1–3 frames ahead'),
    ('Confidence', f'Spread of {R["hypotheses"]} futures vs real error: r = {R["calib_r"]}',
     'It knows when it is unsure'),
    ('Real video frames', f'Closer than “no motion” on {R["im_wins"]} / 10 recordings '
     f'(p = {R["im_p"]})', 'A real gain, but a small one'),
    ('Reconstruction', f'{R["recon_mean"]} dB PSNR · SSIM {R["recon_ssim"]}',
     f'Below published {R["pub_lo"]}–{R["pub_hi"]} dB; enough to predict from'),
]
_res_rows = ''.join('<tr>' + ''.join(f'<td>{e(c)}</td>' for c in row) + '</tr>'
                    for row in RES)

slide('arch', head('Results · what else we measured', 'Five findings behind the ranking')
      + '<div class="r" style="--d:.18s"><table class="lit res-t"><thead><tr>'
        '<th>Finding</th><th>What we measured</th><th>What it means</th></tr></thead>'
      + f'<tbody>{_res_rows}</tbody></table></div>'
      + verdict('Useful one to three frames ahead — <em>and it knows when it is '
                'unsure</em>.'),
      'Sixty seconds, row by row. Diagnosis: at the mid evaluation the predictions had '
      'the right direction and almost no size; the encoder was fed absolute coordinates, '
      'and one frame of motion is under one per cent of them. Horizon: constant velocity '
      'is slightly better one frame ahead, so the claim is one to three frames. '
      f'Confidence: spread against realised error, r = {R["calib_r"]}, nothing fitted. '
      'Real frames: scored against the camera image, not our reconstruction. '
      'Reconstruction: below the state of the art, and enough to predict from. Each row '
      'has a backup slide.', sid='res')

# ════════════════════════════════════════════════════════════════════
# 10 · demonstration
# ════════════════════════════════════════════════════════════════════
slide('demo', head('Demonstration', 'What you are about to see')
      + '<div class="split-img wide-l r" style="--d:.2s"><div>'
      + steps([
          ('A held-out moment, never trained on', ''),
          ('Prediction and truth, overlaid', ''),
          ('Confidence drawn per point', ''),
          ('Names the baseline when one wins', ''),
      ])
      + '</div>' + fig(IMG / 'sidebyside.jpg') + '</div>'
      + note('A screen recording of the demonstrator, in one take · the page itself '
             'opens by double-click, offline', live=True),
      'Fifteen seconds, then play demo/GASR_demo_recording.mp4 full screen (2 min 49 s, '
      'silent) and speak over it. Every moment shown is in the held-out tail the model '
      'never trained on. If the video will not play, double-click '
      'demo/clinical/index.html and step through the scenes with the right arrow key.',
      sid='demo')

# ════════════════════════════════════════════════════════════════════
# 11 · close
# ════════════════════════════════════════════════════════════════════
slide('close', head('What we contributed',
                    'A system that predicts forward, and a finding that outlives it')
      + '<div class="twocol r" style="--d:.2s">'
      + card('THE SYSTEM', [
          'Predicts future 3D tissue shape',
          'One camera, no labels',
          'A confidence for every prediction'])
      + card('THE FINDING', [
          'A signal under 1% of its input is ignored',
          'Holds well beyond surgery'], tone='tissue')
      + '</div>'
      + '<div class="twocol r" style="--d:.3s">'
      + card('THE DELIVERABLES', [
          'Ten-module pipeline',
          f'{R["paper_pages"]}-page LNCS paper',
          'Offline demonstrator',
          f'{R["tests"]} automated tests'], dense=True)
      + card('WHAT WE DO NOT CLAIM', [
          'State-of-the-art reconstruction',
          'Readiness for clinical use'], tone='green')
      + '</div>'
      + verdict('Thank you. <em>Questions.</em>'),
      'Ten seconds. One sentence: future 3D tissue shape from one camera, with no '
      'labels, and a confidence for every prediction. Then thank the panel and invite '
      'questions. Leave this slide up during questions; it is the summary they will '
      'read.')

# ════════════════════════════════════════════════════════════════════
# BACKUP DECK — not presented. Written to its own file, for questions only.
# ════════════════════════════════════════════════════════════════════
DECK[0] = 'backup'
_bk = [('The diagnosis, in full', 'root'), ('How far ahead it works', 'hor'),
       ('Confidence', 'unc'), ('The image-space test', 'imsp'),
       ('The reconstruction', 'recon'), ('Code quality and testing', 'qual'),
       ('Limitations and next steps', 'lim'), ('Feedback from the FYP-1 final', 'fbone')]
slide('arch', head('Backup slides', 'Shown only if the panel asks')
      + '<div class="r" style="--d:.18s"><table class="lit res-t"><thead><tr>'
        '<th>Topic</th><th>Slide</th></tr></thead><tbody>'
      + ''.join(f'<tr><td>{e(t)}</td><td>[[{s}]]</td></tr>' for t, s in _bk)
      + '</tbody></table></div>',
      'Not presented. Jump to the slide a question needs, then back.')

# ════════════════════════════════════════════════════════════════════
# B2 · the root cause
# ════════════════════════════════════════════════════════════════════
slide('root', head('Backup · the diagnosis',
                   'A signal below the scale of its own input')
      + '<div class="twocol r" style="--d:.2s">'
      + card('BEFORE THE FIX', [
          'Right direction, almost zero size',
          f'Scored exactly like “no motion”: {R["old_gain"]}%'], tone='tissue')
      + card('THE CAUSE', [
          'Input was absolute coordinates',
          'One frame of motion: under 1% of that',
          'Predicting the average scored nearly as well'])
      + '</div>'
      + verdict('Fix: feed the encoder <em>motion</em>, not position.')
      + '<div class="stats3 r" style="--d:.4s">'
      + stat(R['cos_one'], 'direction agreement at k = 1')
      + stat(R['mag_ratio'], 'magnitude ratio — was about zero')
      + stat(f'{R["motion_px"]} px → {R["err_px"]} px', 'tissue moves · we are wrong',
             'gold')
      + '</div>',
      'The result that generalises past surgery. Before the fix the model agreed with '
      'the truth about direction and collapsed in magnitude, and we assumed a tuning '
      'problem and wrote two corrections. The real cause: one frame of displacement is '
      'under one per cent of the absolute coordinates, so the target sat below the '
      'resolution of the input, and predicting the mean scored almost as well. The fix '
      'feeds motion relative to the most recent frame, at unit variance, keeping the '
      f'absolute frame only as an anchor. In pixels: one frame ahead the tissue moves '
      f'{R["motion_px"]} px on a 640×360 frame and we are wrong by {R["err_px"]} px, '
      f'so {R["residual"]}% of the motion is still unexplained. Pixels mean something '
      'to a surgeon; scene units do not.', sid='root')

# ════════════════════════════════════════════════════════════════════
# B3 · the horizon
# ════════════════════════════════════════════════════════════════════
slide('hor', head('Backup · rollout',
                  'Where a learned prior pays is a property of the horizon')
      + fig(FIG / 'analysis.png', 'wide deckfig')
      + '<div class="stats3 fig-wide-stats r" style="--d:.26s">'
      + stat(f'{R["cv_one"]} vs {R["ours_one"]}', 'constant velocity beats us at k = 1',
             'gold')
      + stat(f'step {R["cross"]}', 'where doing nothing overtakes it')
      + stat(R['growth'], 'our rollout growth — linear')
      + '</div>'
      + note(f'Constant velocity wins at 1 frame · {R["cv_ten"]}× worse than doing '
             f'nothing by step 10 · useful range: 1–3 frames'),
      'Do not skip the admission: a two-line formula beats a 16-million-parameter '
      f'model one frame ahead, and by step ten that same formula is {R["cv_ten"]} times '
      'worse than assuming nothing moves. The crossover exists and we have located it. '
      'The useful horizon for the learned model is one to three frames, and nothing '
      'here supports using it further. An examiner who spots the admission alone '
      'trusts the deck less; one who hears it from you trusts it more.', sid='hor')

# ════════════════════════════════════════════════════════════════════
# B4 · uncertainty
# ════════════════════════════════════════════════════════════════════
slide('unc', head('Backup · confidence',
                  'The model knows when it should not be trusted')
      + '<div class="twocol r" style="--d:.2s">'
      + card('HOW IT WORKS', [
          f'{R["hypotheses"]} different futures from one input',
          'Their spread is the confidence',
          'No extra training or labels'])
      + card('WHY IT MATTERS', [
          'Confidently wrong is worse than unsure',
          f'None of the other {R["n_baselines"]} methods offers it'], tone='green')
      + '</div>'
      + '<div class="stats3 r" style="--d:.34s">'
      + stat(f'r = {R["calib_r"]}', 'spread against realised error')
      + stat(R['hypotheses'], 'plausible futures per window')
      + stat(f'0 of {R["n_baselines"]}', 'other methods supplying one', 'gold')
      + '</div>'
      + note('r is a plain correlation on held-out data — nothing is fitted'),
      'Raising the sampler’s randomness gives several plausible futures from one '
      'context window instead of a single answer, and the spread between them is the '
      'confidence estimate; it falls out of the generative model at no extra cost. If '
      'you remember one argument for why this had to be a diffusion model rather than '
      f'a regressor, it is this slide: the margin over an MLP is {R["gain_next"]} per '
      'cent, the confidence estimate has no substitute at any margin. If asked whether '
      'a Kalman filter also gives uncertainty: in principle yes, but the Kalman '
      'baseline here runs on hand-set noise and nobody has measured whether its '
      'covariance tracks error. Our spread has been measured.', sid='unc')

# ════════════════════════════════════════════════════════════════════
# B5 · image-space evaluation
# ════════════════════════════════════════════════════════════════════
slide('imsp', head('Backup · the circularity question',
                   'We tested the hardest objection to this work')
      + note('<em>The objection:</em> the model is scored against our own '
             'reconstruction.', live=True)
      + '<div class="twocol r" style="--d:.24s">'
      + card('THE TEST', [
          f'{R["im_origins"]} held-out moments, all 10 videos',
          'Render our prediction and “no motion”',
          'Score both against the real frame'])
      + card('THE ANSWER', [
          f'Ours {R["im_ours"]} dB · no motion {R["im_static"]} dB',
          f'Recovers {R["im_full"]}% of the gap ({R["im_tissue"]}% on tissue)',
          'A real gain, but a small one'], tone='tissue')
      + '</div>'
      + '<div class="stats3 r" style="--d:.38s">'
      + stat(f'{R["im_wins"]} / 10', 'recordings improved, tissue mask')
      + stat(f'{R["im_median"]} dB', f'median, exact p = {R["im_p"]}')
      + stat(f'{R["im_k1"]}% → {R["im_k3"]}%', 'recovered at k = 1, then k = 3', 'gold')
      + '</div>'
      + verdict('The gain <em>survives rendering</em> — at short horizons only.'),
      'The objection in full: a model that learned the reconstruction’s errors '
      'perfectly would score well and tell a surgeon nothing. So at each of '
      f'{R["im_origins"]} held-out origins we rendered three scenes: the '
      'reconstruction of the true frame, our prediction, and the last geometry left '
      f'where it was; {R["im_renders"]} renders over all ten recordings. This depends '
      'on the reconstruction only through the renderer, never through the target. '
      f'Reconstruction {R["im_recon"]} dB, ours {R["im_ours"]}, static '
      f'{R["im_static"]}: {R["im_head"]} dB of headroom, of which we recover '
      f'{R["im_full"]}%, and {R["im_tissue"]}% inside the tissue mask. Honest reading: '
      'one frame ahead the prediction is a measurable refinement of assuming the '
      'tissue stands still, not a substitute for seeing it.', sid='imsp')

# ════════════════════════════════════════════════════════════════════
# B6 · reconstruction, honestly
# ════════════════════════════════════════════════════════════════════
slide('recon', head('Backup · reconstruction',
                    'The reconstruction: what it is, and what it is not')
      + '<div class="twocol r" style="--d:.2s">'
      + card('WHAT WE MEASURED', [
          f'{R["recon_mean"]} dB PSNR · SSIM {R["recon_ssim"]}',
          f'Best {R["recon_best"]} dB · worst {R["recon_worst"]} dB',
          f'{R["recon_min"]} min per video on one T4 GPU'])
      + card('WHY NOT LIKE FOR LIKE', [
          f'Published: {R["pub_lo"]}–{R["pub_hi"]} dB on EndoNeRF',
          'They use stereo depth; we use one camera',
          'Their clips: shorter, less occluded'], tone='tissue')
      + '</div>'
      + verdict('No state-of-the-art claim for reconstruction.')
      + note('What it must do: be good enough to predict from — slide [[imsp]] shows '
             'it is.'),
      f'Measured across {R["recon_videos"]} recordings and {R["frames"]} frames. The '
      'spread is not noise: the two weakest recordings have the most sustained '
      'instrument occlusion. Published Gaussian methods report '
      f'{R["pub_lo"]}–{R["pub_hi"]} dB on the EndoNeRF benchmark; the numbers are not '
      'comparable anyway, because of different recordings, stereo depth against our '
      'monocular prior, and shorter, centred, less occluded sequences. If challenged, '
      'do not argue that 26 dB is competitive. Argue that reconstruction is an enabling '
      'stage, that what it must deliver is sufficiency for prediction, and that slide '
      '[[imsp]] measured it: prediction built on it improves the rendered frame on nine '
      'of ten recordings. Running on EndoNeRF is scaffolded as Module 10 Study C.',
      sid='recon')

# ════════════════════════════════════════════════════════════════════
# B7 · engineering quality
# ════════════════════════════════════════════════════════════════════
slide('qual', head('Backup · code quality and testing',
                   'How we know the software does what we say it does')
      + '<div class="stats3 r" style="--d:.18s">'
      + stat(f'{R["tests"]} / {R["tests"]}', 'automated tests passing, 0 failing')
      + stat(f'{R["gates"]} / {R["gates"]}', 'model quality gates passed')
      + stat(R['defects'], 'defects the suite caught', 'gold')
      + '</div>'
      + '<div class="three r" style="--d:.28s">'
      + card('WHAT IS TESTED', [
          'Demonstrator and inference server',
          'The paper’s number pipeline',
          'Runs on CPU, no GPU or network'])
      + card('WHAT IS NOT', [
          'Modules 1–3 and 5–7: no unit tests',
          f'Checked by measurement and {R["gates"]} quality gates'], tone='tissue')
      + card('DEFECTS CAUGHT', [
          'Blank page when opened from a file',
          'Two errors in a never-run cell',
          'A “nan” printed in the PDF',
          'Assumed camera settings shown as measured'], tone='green', dense=True)
      + '</div>'
      + note('No number is typed by hand — the paper and this deck read the result '
             'files.'),
      'Thirty seconds. The suite covers everything that ships to a reader or a user: '
      'the demonstrator, the inference server, the paper’s number pipeline and the '
      'notebook-cell contracts, and it runs on CPU with no GPU, no Drive and no '
      'network, so a marker can run it. The honest card is the middle one: Modules 1 to '
      '3 and 5 to 7 need a GPU and produce a measured fit, so they are verified by '
      'measurement, PSNR per recording and the quality gates, and docs/TESTING.md says '
      'so. The blank-page defect passed every test under a headless DOM. Mention that '
      'the deck reads the result files: it says a lot about how the project was run.', sid='qual')

# ════════════════════════════════════════════════════════════════════
# B8 · limitations
# ════════════════════════════════════════════════════════════════════
slide('lim', head('Backup · limitations', 'Two gaps we are closing next')
      + '<div class="twocol r" style="--d:.2s">'
      + card('NO PUBLIC BENCHMARK YET', [
          'Our recordings are not a public dataset',
          'Next: run on EndoNeRF (already set up)'], tone='tissue')
      + card('PIXELS, NOT MILLIMETRES', [
          'One camera cannot measure real size',
          'Pixels: what a surgeon actually sees'], tone='tissue')
      + '</div>'
      + steps([
          ('Run the pipeline on EndoNeRF', ''),
          ('Add a second type of surgery', ''),
      ]),
      'Thirty seconds: two gaps, each with its next step. EndoNeRF is the standard '
      'public benchmark, scaffolded as Module 10 Study C, and it makes the '
      'reconstruction figures comparable with published ones. Millimetres would need '
      'a stereo camera or another source of real-world scale. If the panel raises '
      'anything else, answer it directly; the report states each one. The useful '
      'horizon is one to three frames (slide [[hor]]). Reconstruction takes '
      f'{R["recon_min"]} minutes per scene, too slow for live use. Selection and '
      'reporting share the held-out windows, and the learned baselines trained for '
      f'{R["baseline_epochs"]} epochs against our {R["ckpt_epoch"]}; '
      'leave-one-recording-out at one budget (Module 10 Study B) removes both. The '
      'corpus is ten recordings of one procedure type.', sid='lim')

# ════════════════════════════════════════════════════════════════════
# B9 · faculty feedback from the FYP-1 final evaluation
#   The four items are the faculty feedback on record from FYP-1, answered at the
#   mid-evaluation as "implemented"; this slide reports what each produced.
# ════════════════════════════════════════════════════════════════════
slide('fb', head('Backup · FYP-1 feedback',
                 'Earlier feedback, from the FYP-1 final')
      + rows([
          ('done', 'Implement a base paper', '',
           f'Done — PointRNN, beaten by {R["gain_base"]}%', ''),
          ('done', 'Implement state-of-the-art methods', '',
           f'Done — {R["n_methods"]} methods, paired tests', ''),
          ('done', 'Tuning and optimisation analysis', '',
           'Done — tuning studies finished', ''),
          ('done', 'Write an IEEE or Springer paper', '',
           f'Done — Springer LNCS, {R["paper_pages"]} pages', ''),
      ], 'What the faculty asked for', 'What we did'),
      'One to two minutes. Say each item back as it was given, then what it produced. '
      f'Base paper: PointRNN by Fan and Yang, run as PointLSTM, MPE {R["base_mpe"]} '
      f'against our {R["ours_mpe"]}; Luo and Hu, CVPR 2021, is the diffusion formulation '
      'our model builds on. Methods: five classical, five learned and ours, with paired '
      f'tests across ten recordings; the learned baselines trained {R["baseline_epochs"]} '
      f'epochs, ours {R["ckpt_epoch"]}. Tuning: the Module 8 studies are finished. '
      f'Paper: {R["paper_refs"]} references, every number '
      'generated from the result files, ready but not yet submitted.', sid='fbone')

# ════════════════════════════════════════════════════════════════════
CSS = (_lighten(CSS) if LIGHT else CSS) + EXTRA

OUT_BACKUP = HERE / ('FYP2_Final_Eval_Backup_Dark.html' if DARK
                     else 'FYP2_Final_Eval_Backup.html')


def render(deck, out, title, foot):
    """Write one deck. [[sid]] resolves within the deck it appears in, and an
    unresolved one stops the build rather than printing a stale number."""
    sids = SID[deck]

    def _resolve(m):
        if m.group(1) not in sids:
            raise SystemExit(f'unresolved slide reference [[{m.group(1)}]] in the '
                             f'{deck} deck')
        return str(sids[m.group(1)])

    slides = [re.sub(r'\[\[([a-z]+)\]\]', _resolve, s) for s in DECKS[deck]]
    body = []
    for idx, s in enumerate(slides, 1):
        s = re.sub(r'data-n="[0-9]+"', 'data-n="%d"' % idx, s)
        chrome = ('' if 'class="slide title' in s
                  else f'<div class="foot">{foot}</div>'
                       f'<div class="pager">{idx:02d}</div>')
        body.append(s.replace('</section>', chrome + '</section>'))

    html_doc = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>From Reconstruction to Anticipation — {title}</title>
<style>
/* === EMBEDDED FONTS (offline-safe) ====================== */
{FONTS}
/* === MANDATORY FIXED-STAGE BASE ========================= */
{VIEWPORT_BASE}
{CSS}
</style></head>
<body>
<div id="bar"></div>
<div class="deck-viewport"><div class="deck-stage">
{chr(10).join(body)}
</div>
<nav class="deck-controls"><button id="prev">&larr;</button>
<span id="cnt">1 / {len(slides)}</span>
<button id="next">&rarr;</button><span>· arrows / space · F fullscreen</span></nav>
</div>
<script>
{JS}
document.getElementById('prev').onclick=function(e){{e.stopPropagation();show(i-1);}};
document.getElementById('next').onclick=function(e){{e.stopPropagation();show(i+1);}};
</script>
</body></html>"""
    out.write_text(html_doc, encoding='utf-8')
    print(f'wrote {out}')
    print(f'  {len(slides)} slides, {len(html_doc)//1024} KB '
          f'(fonts + figures embedded, fully offline)')


render('main', OUT, 'FYP-2 Final Evaluation', 'GASR · S26-017-R-GASR')
render('backup', OUT_BACKUP, 'FYP-2 Final Evaluation, backup slides',
       'GASR · S26-017-R-GASR · backup')
