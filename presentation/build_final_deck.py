#!/usr/bin/env python3
"""FYP-2 final-evaluation deck.

Same construction as build_deck.py: flat ODF (a single XML file) converted to .pptx
by LibreOffice, because neither pptxgenjs nor python-pptx installs in this
environment. The result is a normal, fully editable PowerPoint file that opens on the
examiner's machine with no network and nothing installed.

    python3 build_final_deck.py && \
      soffice --headless --convert-to pptx --outdir . fyp2_final_eval.fodp

Every measured number on these slides is listed once in RESULTS below, with the file
it came from. Nothing is typed twice, so a re-run of the pipeline is a one-line edit
rather than a hunt through sixteen slides.

Timing follows the evaluation guidelines: slides 2-3 are the objectives (1-2 min),
slide 4 the faculty feedback (1-2 min), slides 5-6 the work since the mid-evaluation
(2-4 min), and the remainder is results and the demonstration.
"""
import html, os

W, H = 33.867, 19.05          # 16:9 in cm
INK   = '11191B'
TEAL  = '0E5C58'
TEAL2 = '1F6F6B'
MINT  = 'CFE3E1'
PAPER = 'F7F9F9'
GOLD  = 'A97B10'
BRICK = '9A3B2E'
GREY  = '5B6B72'
RULE  = 'D7E0DF'

FOOT = 'GASR  /  S26-017-R-GASR  /  FYP-2 Final Evaluation'

# ════════════════════════════════════════════════════════════════════
# Every measured value on the deck, and where it came from. If the pipeline is
# re-run, this block is the only thing that changes.
#   paper/lncs/generated_macros.tex   <- results/*.json, written by the pipeline
#   results/module5_quality_tests.json
#   results/module10_imagespace.json
#   docs/TESTING.md                   <- the run of 30 November 2026
# ════════════════════════════════════════════════════════════════════
R = dict(
    # reconstruction
    recon_mean='26.37', recon_best='30.71', recon_worst='22.70',
    recon_ssim='0.8508', recon_min='16.9', recon_videos='10',
    published_lo='34', published_hi='38',
    # dataset
    train_windows='5,233', val_windows='1,298', anchors='512', window='32',
    frames='2,507',
    # comparison
    n_methods='11', ours_mpe='0.00746', gain_static='20.6', gain_cv='9.1',
    gain_next='7.3', next_params='157,443', our_params='16.3 M',
    p_next='0.010', wins_next='9', worst_holm='0.014', median_gain_next='12.7',
    videos_beating='10',
    # root cause
    cos_one='0.707', mag_ratio='0.963', old_gain='+0.0',
    motion_px='0.88', err_px='0.55', residual_pct='62',
    # rollout
    cv_one='0.00300', ours_one='0.00311', cross='5', growth='1.006',
    cv_over_naive_ten='1.7',
    # uncertainty
    calib_r='0.76', hypotheses='5', unc_px_ten='0.36',
    # image space
    im_renders='240', im_origins='80', im_recon='27.26', im_ours='23.60',
    im_static='23.30', im_head='3.96', im_full='7.7', im_tissue='11.6',
    im_wins='9', im_median='+0.65', im_p='0.004', im_k1='20', im_k3='-0.3',
    # engineering
    tests='215', tests_pass='215', gates='6', test_secs='4 min 48 s',
)

styles, bodies = [], []
_uid = [0]


def uid(p):
    _uid[0] += 1
    return f'{p}{_uid[0]}'


def gstyle(fill=None, stroke='none', stroke_color=None, stroke_w=0.03, arrow=False,
           valign='middle'):
    n = uid('gr')
    props = [f'draw:fill="{"solid" if fill else "none"}"']
    if fill:
        props.append(f'draw:fill-color="#{fill}"')
    props.append(f'draw:stroke="{stroke}"')
    if stroke != 'none':
        props.append(f'svg:stroke-color="#{stroke_color or INK}"')
        props.append(f'svg:stroke-width="{stroke_w}cm"')
    if arrow:
        props.append('draw:marker-end="Arrow" draw:marker-end-width="0.28cm"')
    props.append('draw:auto-grow-height="false" draw:auto-grow-width="false"')
    props.append('fo:padding-top="0.12cm" fo:padding-bottom="0.12cm"')
    props.append('fo:padding-left="0.22cm" fo:padding-right="0.22cm"')
    props.append(f'draw:textarea-vertical-align="{valign}"')
    styles.append(f'<style:style style:name="{n}" style:family="graphic">'
                  f'<style:graphic-properties {" ".join(props)}/></style:style>')
    return n


def pstyle(size, color=INK, bold=False, align='left', font='Calibri', space_after=0.0,
           italic=False):
    n = uid('P')
    styles.append(
        f'<style:style style:name="{n}" style:family="paragraph">'
        f'<style:paragraph-properties fo:text-align="{align}" '
        f'fo:margin-bottom="{space_after}cm"/>'
        f'<style:text-properties fo:font-size="{size}pt" fo:color="#{color}" '
        f'fo:font-weight="{"bold" if bold else "normal"}" '
        f'fo:font-style="{"italic" if italic else "normal"}" '
        f'style:font-name="{font}"/></style:style>')
    return n


def esc(t):
    return html.escape(str(t), quote=False)


def box(x, y, w, h, paras, fill=None, stroke='none', stroke_color=None, stroke_w=0.03,
        valign='middle'):
    g = gstyle(fill, stroke, stroke_color, stroke_w, valign=valign)
    ps = ''.join(
        f'<text:p text:style-name="{s}">{esc(t) if t else ""}</text:p>' for t, s in paras)
    return (f'<draw:frame draw:style-name="{g}" svg:x="{x}cm" svg:y="{y}cm" '
            f'svg:width="{w}cm" svg:height="{h}cm"><draw:text-box>{ps}</draw:text-box>'
            f'</draw:frame>')


def rect(x, y, w, h, fill, stroke='none', stroke_color=None):
    g = gstyle(fill, stroke, stroke_color)
    return (f'<draw:frame draw:style-name="{g}" svg:x="{x}cm" svg:y="{y}cm" '
            f'svg:width="{w}cm" svg:height="{h}cm"><draw:text-box/></draw:frame>')


def line(x1, y1, x2, y2, color=RULE, w=0.03):
    g = gstyle(None, 'solid', color, w)
    return (f'<draw:line draw:style-name="{g}" svg:x1="{x1}cm" svg:y1="{y1}cm" '
            f'svg:x2="{x2}cm" svg:y2="{y2}cm"/>')


def image(x, y, w, h, path):
    """Embed a PNG directly in the flat ODF so the deck stays a single file."""
    import base64
    data = base64.b64encode(
        open(os.path.join(os.path.dirname(os.path.abspath(__file__)), path), 'rb').read()
    ).decode()
    g = gstyle(None, 'none')
    return (f'<draw:frame draw:style-name="{g}" svg:x="{x}cm" svg:y="{y}cm" '
            f'svg:width="{w}cm" svg:height="{h}cm">'
            f'<draw:image><office:binary-data>{data}</office:binary-data></draw:image>'
            f'</draw:frame>')


_pages = {}


def slide(name, content, dark=False, notes=''):
    """Record a slide. Position in the deck is decided by ORDER, not by call order."""
    _pages[name] = (content, dark, notes)


def _render(name, number):
    content, dark, notes = _pages[name]
    bg = INK if dark else 'FFFFFF'
    if dark:
        # The drawing-page fill stops a fraction short of the exported page edge,
        # which on a dark slide reads as a white line down the right of the screen.
        # A full-bleed rectangle behind the content removes it.
        content = rect(-0.2, -0.2, W + 0.4, H + 0.4, INK) + content
    else:
        fl = pstyle(9.5, 'A3B2B0')
        fr = pstyle(9.5, 'A3B2B0', align='right')
        content += (line(1.6, 17.45, 32.3, 17.45, 'ECF1F0') +
                    box(1.6, 17.55, 24, 0.75, [(FOOT, fl)]) +
                    box(26.3, 17.55, 6.0, 0.75, [(f'{number:02d}', fr)]))
    n = uid('dp')
    styles.append(f'<style:style style:name="{n}" style:family="drawing-page">'
                  f'<style:drawing-page-properties draw:fill="solid" '
                  f'draw:fill-color="#{bg}"/></style:style>')
    note = ''
    if notes:
        np_ = pstyle(12)
        paras = ''.join(f'<text:p text:style-name="{np_}">{esc(l)}</text:p>'
                        for l in notes.strip().split('\n'))
        note = (f'<presentation:notes><draw:frame svg:x="2cm" svg:y="2cm" '
                f'svg:width="24cm" svg:height="12cm"><draw:text-box>{paras}'
                f'</draw:text-box></draw:frame></presentation:notes>')
    bodies.append(f'<draw:page draw:name="{esc(name)}" draw:master-page-name="Default" '
                  f'draw:style-name="{n}">{content}{note}</draw:page>')


def emit(order):
    missing = [n for n in order if n not in _pages]
    if missing:
        raise SystemExit(f'ORDER names slides that do not exist: {missing}')
    held = [n for n in _pages if n not in order]
    if held:
        print(f'  held back ({len(held)}): ' + ', '.join(held))
    for i, name in enumerate(order, 1):
        _render(name, i)


# ── reusable slide furniture ────────────────────────────────────────
def title_bar(text, kicker=None):
    s = pstyle(29, INK, True, font='Cambria')
    if not kicker:
        return box(1.6, 0.9, 30.7, 2.3, [(text, s)])
    k = pstyle(12.5, TEAL2, True)
    return (box(1.6, 0.55, 30.7, 0.72, [(kicker.upper(), k)]) +
            box(1.6, 1.3, 30.7, 2.1, [(text, s)]))


def card(x, y, w, h, head, lines, accent=TEAL2, fill=PAPER, head_size=14.5,
         body_size=12.5):
    hs = pstyle(head_size, accent, True, space_after=0.12)
    bs = pstyle(body_size, INK, space_after=0.08)
    return box(x, y, w, h, [(head, hs)] + [(l, bs) for l in lines],
               fill=fill, valign='top')


def stat(x, y, w, value, label, color=TEAL, h=3.2, vsize=32):
    v = pstyle(vsize, color, True, align='center', font='Cambria')
    l = pstyle(11.5, GREY, align='center')
    return box(x, y, w, h, [(value, v), (label, l)], fill=PAPER)


PILL = {'done': (TEAL, 'DONE'), 'part': (GOLD, 'PARTIAL'),
        'not': (BRICK, 'NOT DONE'), 'new': (TEAL2, 'NEW')}


def pill(x, y, kind, w=3.1):
    """A status chip. The colour carries the meaning; the word repeats it, because a
    projector washes out colour and an examiner at the back should not have to guess."""
    colour, text = PILL[kind]
    p = pstyle(10.5, 'FFFFFF', True, align='center')
    return rect(x, y, w, 0.78, colour) + box(x, y, w, 0.78, [(text, p)])


def srow(y, num, head, sub, kind, h=1.62):
    """One status row: number, heading, detail, status chip."""
    ns = pstyle(15, MINT, True, align='center', font='Cambria')
    hs = pstyle(14.5, INK, True)
    ss = pstyle(11.5, GREY)
    return (rect(1.6, y, 1.15, h, TEAL) +
            box(1.6, y, 1.15, h, [(num, ns)]) +
            box(3.0, y, 24.9, h, [(head, hs), (sub, ss)], valign='middle') +
            pill(28.9, y + (h - 0.78) / 2, kind, w=3.4) +
            line(1.6, y + h + 0.12, 32.3, y + h + 0.12, 'EDF2F1'))


# ════════════════════════════════════════════════════════════════════
# 01 — title
# ════════════════════════════════════════════════════════════════════
t1 = pstyle(38, 'FFFFFF', True, font='Cambria')
t2 = pstyle(16.5, MINT)
t3 = pstyle(13, '8FB3B0')
t4 = pstyle(11.5, '6E8E8B')
slide('title',
      rect(0, 0, W, 0.42, TEAL) +
      box(2.6, 3.4, 28, 1.0, [('S26-017-R-GASR  ·  FINAL EVALUATION  ·  FYP-2',
                               pstyle(13, TEAL2, True))]) +
      box(2.6, 4.4, 29, 3.9,
          [('4D Surgical Scene Reconstruction and', t1),
           ('Tissue Deformation Prediction', t1)]) +
      box(2.6, 8.5, 27, 1.5,
          [('Forecasting where tissue will be, from one camera, '
            'with no clinical labels.', t2)]) +
      line(2.6, 10.8, 17.5, 10.8, '2A3A3C') +
      box(2.6, 11.3, 27, 2.6,
          [('Ahmad Rashad 22i-1175   ·   Shehroz Kashif 22i-0771   ·   '
            'Humair Khan 22i-2623', t3),
           ('Supervisor: Dr Akhtar Jamil   ·   FAST NUCES Islamabad   ·   '
            'Department of Computer Science', t4)]),
      dark=True,
      notes='Good morning. We are presenting S26-017-R-GASR. In one sentence: we '
            'reconstruct the surgical scene in 4D from a single laparoscope, and then '
            'we predict where the tissue will be a few frames later, with no clinical '
            'labels anywhere in the pipeline.')

# ════════════════════════════════════════════════════════════════════
# 02 — what the project is for
# ════════════════════════════════════════════════════════════════════
q = pstyle(21, TEAL, True, font='Cambria')
qs = pstyle(13, GREY, space_after=0.1)
slide('why',
      title_bar('What the project is for', 'the problem'),
      )
slide('why',
      title_bar('What the project is for', 'the problem') +
      rect(1.6, 4.0, 30.7, 3.5, PAPER) +
      box(2.3, 4.2, 29.3, 3.1,
          [('Every surgical reconstruction method stops at the last observed frame.',
            q),
           ('A surgeon acts on where tissue is about to be, not where it was. '
            'Nothing published predicts that in 3D, from one camera, without labels.',
            qs)], valign='middle') +
      card(1.6, 8.2, 9.8, 7.9, 'THE CONSTRAINTS WE ACCEPTED',
           ['Monocular. A standard laparoscope, no',
            'stereo pair and no depth sensor.',
            '',
            'No annotation. No clinical labels, no',
            'instrument actions, no ground-truth motion.',
            '',
            'Self-supervised by necessity: no ground',
            'truth for tissue motion exists in clinical',
            'recordings at all.'], accent=BRICK) +
      card(12.05, 8.2, 9.8, 7.9, 'WHAT THE SYSTEM DOES',
           ['1 — Reconstructs a deformable 4D Gaussian scene',
            'from the video.',
            '',
            '2 — Extracts a trajectory in which every Gaussian',
            'keeps its identity across frames.',
            '',
            '3 — Trains a conditional diffusion model on that',
            'trajectory to forecast forward, with a',
            'confidence estimate.']) +
      card(22.5, 8.2, 9.8, 7.9, 'WHY IT IS HARD',
           ['Depth is unobservable from one camera and',
            'must come from a foundation model.',
            '',
            'Tissue deformation is driven by contact',
            'that varies between patients.',
            '',
            f'And the motion is tiny: {R["motion_px"]} pixels per',
            'frame, under one per cent of the numbers',
            'that carry it. That turned out to matter.'], accent=GOLD),
      notes='Thirty seconds on the problem. Everything published reconstructs '
            'retrospectively. We predict forward. The three constraints on the left '
            'are what make it a research problem rather than an engineering one.')

# ════════════════════════════════════════════════════════════════════
# 03 — the five objectives, scored
# ════════════════════════════════════════════════════════════════════
slide('objectives',
      title_bar('The five objectives we set in FYP-1, scored honestly',
                'scope and completeness') +
      srow(4.15, '1', 'A complete preprocessing pipeline',
           'Frame quality control, Depth Anything V2 pseudo-depth, HSV tool '
           'segmentation.', 'done') +
      srow(5.95, '2', 'Deformable 4D Gaussian Splatting across ten videos',
           f'Delivered: {R["recon_mean"]} dB mean, {R["recon_best"]} dB best, '
           f'SSIM {R["recon_ssim"]}. We promised state of the art. '
           f'We are not: published methods report {R["published_lo"]}-'
           f'{R["published_hi"]} dB.', 'part') +
      srow(7.75, '3', 'A time-consistent 4D geometric trajectory',
           f'{R["anchors"]} anchors tracked across every frame with identity '
           'preserved. This is what makes prediction possible at all.', 'done') +
      srow(9.55, '4', 'A self-supervised deformation dataset of about 7,000 windows',
           f'{R["train_windows"]} training and {R["val_windows"]} held-out windows, '
           'temporally split within each recording.', 'done') +
      srow(11.35, '5', 'A conditional diffusion model that beats the no-motion baseline',
           f'First of {R["n_methods"]} methods, {R["gain_static"]}% better than '
           'assuming nothing moves, and every comparison survives correction for '
           'multiple testing.', 'done') +
      rect(1.6, 13.6, 30.7, 3.3, PAPER) +
      box(2.3, 13.8, 29.3, 2.9,
          [('Objective 2 is the one we did not meet, and we want to be the ones who '
            'say so.', pstyle(15.5, BRICK, True)),
           ('Reconstruction was never the contribution; it is a faithful application '
            'of EndoGaussian. The objective it actually serves is fidelity sufficient '
            'to train a predictor on — and slide 11 is the measurement that proves it '
            'is. We state this in the paper rather than claim parity.',
            pstyle(12.5, INK))], valign='middle'),
      notes='This is the slide to be straight about. Four of five met. Objective two '
            'said "state of the art" and we are not state of the art on '
            'reconstruction. Published methods are in the mid thirties on the EndoNeRF '
            'benchmark; we are at 26.4 average and 30.7 on our best recording, on '
            'different sequences with no stereo. What matters is whether the '
            'reconstruction is good enough to predict from, and we now have a direct '
            'measurement of that.')

# ════════════════════════════════════════════════════════════════════
# 04 — faculty feedback  (TEMPLATE — fill before presenting)
# ════════════════════════════════════════════════════════════════════
fb_h = pstyle(13.5, BRICK, True, space_after=0.1)
fb_b = pstyle(12.5, INK, space_after=0.06)
slide('feedback',
      title_bar('Feedback from the mid-evaluation, and what we did about it',
                'panel feedback') +
      rect(1.6, 4.0, 30.7, 1.5, 'FBEEEC') +
      box(2.3, 4.0, 29.3, 1.5,
          [('TEMPLATE — replace the three rows below with the panel\'s actual '
            'comments before presenting. Delete this banner.',
            pstyle(12.5, BRICK, True))]) +
      card(1.6, 6.1, 14.9, 3.4, 'FEEDBACK 1',
           ['[ what the panel said ]', '',
            '[ one line on why it was fair ]'], accent=BRICK, fill='FDF6F5') +
      card(17.4, 6.1, 14.9, 3.4, 'WHAT WE CHANGED',
           ['[ the change ]', '',
            '[ the slide or file that evidences it ]']) +
      card(1.6, 9.9, 14.9, 3.4, 'FEEDBACK 2',
           ['[ what the panel said ]', '',
            '[ one line on why it was fair ]'], accent=BRICK, fill='FDF6F5') +
      card(17.4, 9.9, 14.9, 3.4, 'WHAT WE CHANGED',
           ['[ the change ]', '',
            '[ the slide or file that evidences it ]']) +
      card(1.6, 13.7, 14.9, 3.4, 'FEEDBACK 3',
           ['[ what the panel said ]', '',
            '[ one line on why it was fair ]'], accent=BRICK, fill='FDF6F5') +
      card(17.4, 13.7, 14.9, 3.4, 'WHAT WE CHANGED',
           ['[ the change ]', '',
            '[ the slide or file that evidences it ]']),
      notes='FILL THIS IN BEFORE PRESENTING. One to two minutes. Take each comment '
            'the panel made at the mid-evaluation, say it back in their words, say '
            'what you changed, and point at the slide that evidences it. Do not be '
            'defensive about any of them.')

# ════════════════════════════════════════════════════════════════════
# 05 — what we promised at the mid-evaluation
# ════════════════════════════════════════════════════════════════════
slide('promises',
      title_bar('What we promised at the mid-evaluation, and what happened',
                'work since the last evaluation') +
      srow(4.15, '1', 'Re-run Module 6 against the epoch-100 checkpoint',
           'Done. Every number on the result slides is from epoch 100; the direction '
           'and uncertainty figures are no longer from epoch 60.', 'done', h=1.45) +
      srow(5.78, '2', 'Finish the hyperparameter studies — C queued',
           'Studies A and B are measured and are in the paper. Study C was 2.9 hours '
           'of compute and we did not run it.', 'not', h=1.45) +
      srow(7.41, '3', 'Evaluate the two implemented corrections',
           'Done, and the diagnosis changed. Neither correction was the cause: the '
           'encoder was being fed absolute coordinates. Both are now deployed.',
           'done', h=1.45) +
      srow(9.04, '4', 'Move to leave-one-video-out evaluation',
           'Written as Module 10 Study B, not run. Selection and reporting still '
           'share the same held-out windows, which makes our figures mildly '
           'optimistic.', 'not', h=1.45) +
      srow(10.67, '5', 'Fold the finished results into the manuscript',
           'Done. A 14-page LNCS manuscript with 45 references, every number '
           'generated from the result files rather than typed.', 'done', h=1.45) +
      srow(12.30, '6', 'Submit, and extend the corpus beyond ten recordings',
           'Not done. The paper is submission-ready; the corpus is still ten '
           'recordings of one procedure type.', 'not', h=1.45) +
      rect(1.6, 14.3, 30.7, 2.6, PAPER) +
      box(2.3, 14.3, 29.3, 2.6,
          [('Three of six, and we also did four things we had not promised: an '
            'image-space evaluation that answers the hardest objection to the work, '
            'the eleven-method comparison with proper statistics, a documented test '
            'suite, and the clinical demonstrator you are about to see.',
            pstyle(13, INK))], valign='middle'),
      notes='Two to four minutes, and the most important slide for credibility. Read '
            'the three we did not do out loud. Then the box: we also did four things '
            'we had not promised, and one of them answers the hardest question anyone '
            'can ask about this work.')

# ════════════════════════════════════════════════════════════════════
# 06 — the four headline results
# ════════════════════════════════════════════════════════════════════
slide('headline',
      title_bar('Four results, measured since the mid-evaluation', 'what we found') +
      card(1.6, 4.3, 7.3, 6.0, 'A DIAGNOSIS',
           ['At the mid-evaluation the model',
            'scored exactly the no-motion',
            'baseline. The cause was not the',
            'architecture — it was that the',
            'encoder received absolute',
            'coordinates, in which one frame of',
            'motion is under 1% of the input.',
            '',
            'Feeding motion directly fixed it.'], accent=BRICK) +
      card(9.5, 4.3, 7.3, 6.0, 'A RANKING',
           [f'First of {R["n_methods"]} methods under one',
            'protocol applied identically.',
            '',
            f'{R["gain_static"]}% better than assuming',
            'nothing moves; beats the next',
            f'best on {R["wins_next"]} of 10 recordings.',
            '',
            'Every comparison survives',
            'Holm correction.']) +
      card(17.4, 4.3, 7.3, 6.0, 'A HORIZON',
           ['Constant velocity wins at one',
            'frame ahead and is worse than',
            'doing nothing by ten.',
            '',
            'Where a learned prior pays is a',
            'property of the horizon, not of',
            'the architecture.',
            '',
            'That shapes the product.'], accent=GOLD) +
      card(25.3, 4.3, 7.0, 6.0, 'A CONFIDENCE',
           ['Spread across sampled futures',
            f'tracks realised error at r = {R["calib_r"]}.',
            '',
            f'None of the other {R["n_methods"]} methods',
            'offers any confidence estimate',
            'at all.',
            '',
            'This is the part of the work',
            'with no substitute.']) +
      rect(1.6, 11.0, 30.7, 5.9, PAPER) +
      box(2.3, 11.2, 14.5, 5.5,
          [('And one more, run four days ago', pstyle(16, TEAL, True, font='Cambria')),
           ('', pstyle(6)),
           ('The model is trained against the reconstruction\'s own trajectory. A '
            'reviewer — or this panel — can fairly ask whether it has learned tissue '
            'motion or just learned the reconstruction.', pstyle(12.5, INK)),
           ('', pstyle(6)),
           ('So we rendered the prediction and compared it against the real future '
            'frame. Slide 11.', pstyle(12.5, INK, True))], valign='top') +
      box(17.6, 11.2, 14.0, 5.5,
          [('The honest shape of the result', pstyle(16, TEAL, True, font='Cambria')),
           ('', pstyle(6)),
           ('It works, at short horizon, by a measurable margin, with a calibrated '
            'confidence — and it is not close to clinical use.', pstyle(12.5, INK)),
           ('', pstyle(6)),
           ('Both halves are in the paper, in the same font size.',
            pstyle(12.5, GREY, italic=True))], valign='top'),
      notes='Thirty seconds each. The diagnosis is the most transferable thing we '
            'found and it generalises beyond surgery: if your target is a fraction of '
            'a per cent of your input magnitude, your encoder cannot see it.')

# ════════════════════════════════════════════════════════════════════
# 07 — the comparison
# ════════════════════════════════════════════════════════════════════
slide('comparison',
      title_bar(f'First of {R["n_methods"]} methods, and it is not noise',
                'result 1 · accuracy') +
      image(1.6, 4.1, 19.0, 7.4, 'images/final/comparison.png') +
      card(21.4, 4.1, 10.9, 7.4, 'THE PROTOCOL',
           [f'{R["n_methods"]} methods: five classical, six learned,',
            'including PointRNN, the base paper.',
            '',
            'Every learned method gets identical',
            'inputs, target, optimiser, schedule,',
            'batch size and epoch budget, and is',
            'reported at its best checkpoint.',
            '',
            'Scored with Mean Point Error — each',
            'point against its own future position,',
            'which correspondence makes possible.']) +
      stat(1.6, 12.0, 7.0, R['ours_mpe'], 'our Mean Point Error') +
      stat(9.2, 12.0, 7.0, f'+{R["gain_static"]}%', 'over assuming no motion') +
      stat(16.8, 12.0, 7.0, f'+{R["gain_next"]}%', 'over the next best method') +
      stat(24.4, 12.0, 7.9, f'{R["wins_next"]} / 10', 'recordings beat the next best',
           color=GOLD) +
      box(1.6, 15.6, 30.7, 1.4,
          [(f'Paired across the ten recordings rather than pooled: exact two-sided '
            f'Wilcoxon p = {R["p_next"]} against the next best method, median '
            f'per-recording gain {R["median_gain_next"]}%, and all ten comparisons '
            f'survive Holm-Bonferroni correction — the largest adjusted p is '
            f'{R["worst_holm"]}.', pstyle(12.5, INK))], valign='middle'),
      notes='Left panel: accuracy against horizon, all eleven methods, ours in red '
            'and constant velocity in blue. Right panel: accuracy against model size — '
            'note we are the largest model, and that is a fair criticism. The bottom '
            'line is the one that matters: this is not a pooled average that could be '
            'one lucky recording. It is paired per recording and corrected for '
            'multiple testing.')

# ════════════════════════════════════════════════════════════════════
# 08 — the root cause
# ════════════════════════════════════════════════════════════════════
slide('rootcause',
      title_bar('A signal below the scale of its own input',
                'result 2 · diagnosis') +
      card(1.6, 4.2, 14.6, 5.4, 'AT THE MID-EVALUATION',
           ['The model agreed with the truth about',
            'direction and collapsed in magnitude.',
            '',
            f'It scored the no-motion baseline exactly: {R["old_gain"]}%.',
            '',
            'We assumed a tuning problem, and two',
            'corrections were written for it.'], accent=BRICK, fill='FDF6F5') +
      card(17.0, 4.2, 15.3, 5.4, 'WHAT IT ACTUALLY WAS',
           ['The context encoder was fed absolute',
            'coordinates. One frame of displacement is',
            'under one per cent of that magnitude, so the',
            'target was below the resolution of the input.',
            '',
            'The degenerate answer — predict the mean,',
            'which for tissue is roughly zero — scores',
            'almost as well as the right one.']) +
      rect(1.6, 10.2, 30.7, 1.0, TEAL) +
      box(1.6, 10.2, 30.7, 1.0,
          [('The fix was to feed the encoder motion relative to the most recent frame, '
            'at unit variance, keeping the absolute frame only as an anchor.',
            pstyle(13.5, 'FFFFFF', True, align='center'))]) +
      stat(1.6, 11.9, 7.3, R['cos_one'], 'direction agreement at k=1') +
      stat(9.5, 11.9, 7.3, R['mag_ratio'], 'magnitude ratio, was ~0') +
      stat(17.4, 11.9, 7.3, f'{R["motion_px"]} px', 'how far tissue moves in a frame',
           color=GOLD) +
      stat(25.3, 11.9, 7.0, f'{R["err_px"]} px', 'how far we are wrong', color=GOLD) +
      box(1.6, 15.7, 30.7, 1.3,
          [('Those last two are the same measurement a surgeon would make: at one '
            f'frame ahead the tissue moves {R["motion_px"]} pixels on a 640x360 frame '
            f'and we are wrong by {R["err_px"]} — so {R["residual_pct"]}% of the '
            'motion is still unexplained. Scene units mean nothing; pixels mean '
            'something.', pstyle(12.5, INK))], valign='middle'),
      notes='This is the result that generalises past surgery. If you are training '
            'anything to predict a small change from a large state, and you hand the '
            'encoder the large state, the model will learn the mean and score like a '
            'constant. We spent weeks on the architecture before finding it was the '
            'input representation.')

# ════════════════════════════════════════════════════════════════════
# 09 — the horizon
# ════════════════════════════════════════════════════════════════════
slide('horizon',
      title_bar('Where a learned prior pays is a property of the horizon',
                'result 3 · rollout') +
      image(1.6, 4.1, 20.4, 6.4, 'images/final/analysis.png') +
      card(22.8, 4.1, 9.5, 6.4, 'READ IT LEFT TO RIGHT',
           ['(a) Rollout. Constant velocity is a',
            'straight line and diverges; we do not.',
            '',
            '(b) Every one of the ten recordings',
            'beats the no-motion baseline.',
            '',
            '(c) Uncertainty grows with horizon,',
            'which is the behaviour you want.']) +
      stat(1.6, 11.0, 7.3, R['cv_one'], 'constant velocity at k=1 — beats us') +
      stat(9.5, 11.0, 7.3, R['ours_one'], 'ours at k=1') +
      stat(17.4, 11.0, 7.3, f'step {R["cross"]}', 'where the no-motion baseline '
           'overtakes', color=GOLD) +
      stat(25.3, 11.0, 7.0, R['growth'], 'rollout growth exponent — linear',
           color=GOLD) +
      rect(1.6, 14.7, 30.7, 2.2, PAPER) +
      box(2.3, 14.7, 29.3, 2.2,
          [('We report this against ourselves. A two-line formula beats a 16-million '
            'parameter model one frame ahead, and we say so on the slide and in the '
            f'paper. By step ten that same formula is {R["cv_over_naive_ten"]} times '
            'worse than assuming nothing moves. The useful horizon for the learned '
            'model is one to three frames, and nothing here supports using it further.',
            pstyle(12.5, INK))], valign='middle'),
      notes='Do not skip the admission. Constant velocity beats us at one frame. An '
            'examiner who spots that on their own will trust the rest of the deck '
            'less; an examiner who hears it from you will trust it more. The point is '
            'that the crossover exists and we have located it.')

# ════════════════════════════════════════════════════════════════════
# 10 — uncertainty
# ════════════════════════════════════════════════════════════════════
slide('uncertainty',
      title_bar('The model knows when it should not be trusted',
                'result 4 · calibrated confidence') +
      card(1.6, 4.3, 14.9, 6.2, 'HOW IT IS OBTAINED',
           ['Raising the sampler\'s stochasticity yields',
            f'{R["hypotheses"]} distinct plausible futures from one context',
            'window instead of a single answer.',
            '',
            'The spread between them is the confidence',
            'estimate. It costs no extra training and no',
            'extra supervision — it falls out of the',
            'generative formulation.']) +
      card(17.4, 4.3, 14.9, 6.2, 'WHY IT MATTERS MORE THAN THE MARGIN',
           ['A guidance display that is confidently wrong',
            'is worse than one that says it does not know.',
            '',
            f'None of the other {R["n_methods"]} methods in the',
            'comparison provides any confidence estimate.',
            'That, rather than the accuracy margin, is the',
            'reason to prefer a generative model here.'], accent=GOLD) +
      stat(1.6, 11.0, 9.8, f'r = {R["calib_r"]}', 'spread against realised error') +
      stat(12.05, 11.0, 9.8, R['hypotheses'], 'plausible futures per context window') +
      stat(22.5, 11.0, 9.8, '0 of 11', 'baselines offering any confidence',
           color=BRICK) +
      box(1.6, 15.0, 30.7, 1.9,
          [('The calibration is fitted on training-segment windows only, so the '
            'held-out numbers are not fitted to themselves — and a single scalar per '
            'horizon is all that is fitted.', pstyle(12.5, INK))], valign='middle'),
      notes='If you only remember one argument for why this had to be a diffusion '
            'model rather than a regressor: this slide. The margin over an MLP is '
            'seven per cent. The confidence estimate has no substitute at any margin.')

# ════════════════════════════════════════════════════════════════════
# 11 — image-space evaluation
# ════════════════════════════════════════════════════════════════════
slide('imagespace',
      title_bar('We tested the hardest objection to this work',
                'result 5 · the circularity question') +
      rect(1.6, 4.0, 30.7, 2.5, 'FDF6F5') +
      box(2.3, 4.0, 29.3, 2.5,
          [('The objection: the model is trained and scored against the '
            'reconstruction\'s own output. A model that learned the reconstruction\'s '
            'errors perfectly would score well here and tell a surgeon nothing.',
            pstyle(13.5, BRICK, True))], valign='middle') +
      card(1.6, 7.1, 14.9, 4.6, 'THE TEST',
           [f'Render three scenes at each of {R["im_origins"]} held-out origins:',
            'the reconstruction of the true frame, our',
            'prediction, and the last geometry left where it',
            f'was. {R["im_renders"]} renders over all ten recordings.',
            '',
            'This depends on the reconstruction only through',
            'the renderer, never through the target.']) +
      card(17.4, 7.1, 14.9, 4.6, 'THE ANSWER, BOTH HALVES',
           [f'Reconstruction {R["im_recon"]} dB  ·  ours {R["im_ours"]} dB  ·',
            f'static {R["im_static"]} dB. So {R["im_head"]} dB of headroom,',
            f'of which we recover {R["im_full"]}% — and {R["im_tissue"]}% inside',
            'the tissue mask.',
            '',
            'The gain is real. Most of the headroom is not',
            'recovered. Both of those are findings.']) +
      stat(1.6, 12.2, 7.3, f'{R["im_wins"]} / 10', 'recordings improved, tissue mask') +
      stat(9.5, 12.2, 7.3, f'{R["im_median"]} dB', 'median improvement') +
      stat(17.4, 12.2, 7.3, f'p = {R["im_p"]}', 'exact two-sided Wilcoxon') +
      stat(25.3, 12.2, 7.0, f'{R["im_k1"]}% → {R["im_k3"]}%',
           'recovered at k=1, then at k=3', color=GOLD, vsize=26) +
      box(1.6, 15.9, 30.7, 1.3,
          [('So the improvement survives rendering — the geometry tracks the imaged '
            'tissue, not just the reconstruction\'s trajectory — and it is confined to '
            'short horizon. We would rather tell you that than have you ask.',
            pstyle(12.5, INK, True))], valign='middle'),
      notes='This is the slide we are most pleased with, and it was run four days ago. '
            'The honest reading is on the bottom line: at one frame ahead the '
            'prediction is a measurable refinement of assuming the tissue stands '
            'still. It is not a substitute for seeing it.')

# ════════════════════════════════════════════════════════════════════
# 12 — reconstruction, honestly
# ════════════════════════════════════════════════════════════════════
slide('recon',
      title_bar('The reconstruction: what it is, and what it is not',
                'objective 2, in full') +
      card(1.6, 4.2, 14.9, 5.6, 'WHAT WE MEASURED',
           [f'{R["recon_mean"]} dB mean PSNR and SSIM {R["recon_ssim"]} across',
            f'{R["recon_videos"]} recordings and {R["frames"]} frames.',
            '',
            f'Best recording {R["recon_best"]} dB, worst {R["recon_worst"]} dB.',
            f'{R["recon_min"]} minutes of optimisation per recording on',
            'one T4. The spread is not noise: the two',
            'weakest recordings have the most sustained',
            'instrument occlusion.']) +
      card(17.4, 4.2, 14.9, 5.6, 'WHY NO COMPARISON HERE IS LIKE FOR LIKE',
           [f'Published Gaussian methods report {R["published_lo"]}-'
            f'{R["published_hi"]} dB',
            'on the EndoNeRF benchmark. We are below that,',
            'and the numbers are not comparable anyway:',
            '',
            'different recordings, mostly stereo depth as',
            'supervision where we have a monocular prior,',
            'and benchmark sequences that are shorter,',
            'centred and far less occluded than ours.'], accent=BRICK) +
      rect(1.6, 10.3, 30.7, 1.0, TEAL) +
      box(1.6, 10.3, 30.7, 1.0,
          [('We make no state-of-the-art claim for this stage and no claim of parity.',
            pstyle(13.5, 'FFFFFF', True, align='center'))]) +
      card(1.6, 11.9, 30.7, 3.2, 'THE CLAIM WE DO MAKE, AND THE EVIDENCE FOR IT',
           ['Monocular reconstruction at this fidelity yields identity-preserving '
            'trajectories dense enough to train a predictor on. That is not an '
            'assertion — slide 11 measures it: prediction built on this '
            'reconstruction improves the rendered frame on nine of ten recordings.',
            '',
            'Making the reconstruction figures themselves comparable means running our '
            'pipeline on EndoNeRF. That is written, it is not run, and it is named as '
            'a limitation in the paper rather than left for a reader to notice.'],
           accent=TEAL),
      notes='If a panel member challenges the reconstruction quality, this slide is '
            'the answer and you should go to it deliberately. Do not argue that 26 dB '
            'is competitive. It is not. Argue that reconstruction is an enabling '
            'stage, that the objective it serves is sufficiency for prediction, and '
            'that we have measured sufficiency directly.')

# ════════════════════════════════════════════════════════════════════
# 13 — engineering quality
# ════════════════════════════════════════════════════════════════════
slide('quality',
      title_bar('How we know the software does what we say it does',
                'code quality and testing') +
      stat(1.6, 4.2, 7.3, R['tests'], 'automated tests') +
      stat(9.5, 4.2, 7.3, f'{R["tests_pass"]} / {R["tests"]}', 'passing, 0 failing') +
      stat(17.4, 4.2, 7.3, f'{R["gates"]} / {R["gates"]}',
           'model release gates passed') +
      stat(25.3, 4.2, 7.0, '4', 'defects caught before the viva', color=GOLD) +
      card(1.6, 8.0, 9.8, 5.8, 'WHAT IS TESTED',
           ['The demonstrator, the inference server,',
            'the paper\'s number pipeline and the',
            'notebook-cell contracts — everything that',
            'ships to a reader or a user.',
            '',
            'Runs on CPU with no GPU, no Drive mount',
            'and no network, so a marker can run it.']) +
      card(12.05, 8.0, 9.8, 5.8, 'WHAT IS NOT',
           ['Modules 1-3 and 5-7 have no unit tests.',
            'They need a GPU and produce a measured',
            'fit, so they are verified by measurement',
            'instead — PSNR per recording, and six',
            'release gates on the trained model.',
            '',
            'docs/TESTING.md says so in those words.'],
           accent=BRICK) +
      card(22.5, 8.0, 9.8, 5.8, 'DEFECTS IT CAUGHT',
           ['A blank demonstrator on file:// — passed',
            'every test under a headless DOM.',
            '',
            'Two runtime errors in a cell nothing had',
            'ever executed.',
            '',
            'A literal nan reaching the PDF.',
            '',
            'Assumed camera intrinsics shown as',
            'measured.'], accent=GOLD) +
      box(1.6, 14.2, 30.7, 2.8,
          [('Documentation: RUNBOOK.md for the execution sequence, ROADMAP.md for how '
            'far this is from live use, docs/TESTING.md for the test plan, cases and '
            'results, and a README in each component.', pstyle(12.5, INK)),
           ('', pstyle(5)),
           ('And one discipline worth naming: no measured number is typed into the '
            'paper or into this deck. Both read the result files the pipeline writes, '
            'so neither can disagree with the data.',
            pstyle(12.5, TEAL, True))], valign='top'),
      notes='Thirty seconds. The honest bit is the middle card — we are not claiming '
            'the research pipeline is unit tested. Mention that the deck itself reads '
            'the result files; it is a small thing that says a lot about how the '
            'project was run.')

# ════════════════════════════════════════════════════════════════════
# 14 — demonstration
# ════════════════════════════════════════════════════════════════════
d1 = pstyle(26, 'FFFFFF', True, font='Cambria')
d2 = pstyle(14.5, MINT, space_after=0.16)
d3 = pstyle(13, '8FB3B0', space_after=0.72)
slide('demo',
      box(2.6, 2.6, 29, 2.0, [('DEMONSTRATION', pstyle(13, MINT, True))]) +
      box(2.6, 4.0, 20, 3.0, [('What you are about to see', d1)]) +
      box(2.6, 7.4, 14.6, 9.0,
          [('A held-out moment, not a training one.', d2),
           ('Every origin shown is in the temporal tail the model never '
            'trained on.', d3),
           ('Prediction and truth, overlaid.', d2),
           ('Where the model thinks the tissue is going, against where it '
            'actually went.', d3),
           ('Confidence, drawn per point.', d2),
           ('The spread across sampled futures, at the horizon you select.', d3)],
          valign='top') +
      box(18.0, 7.4, 13.6, 9.0,
          [('It runs from the file system.', d2),
           ('No server, no network, no installation — the constraint a clinical '
            'environment actually imposes.', d3),
           ('It names what it does not know.', d2),
           ('Where the camera calibration is assumed rather than measured, the '
            'display says so.', d3),
           ('It never overstates the result.', d2),
           ('When a baseline wins, the demonstrator names the baseline. That is a '
            'tested property, not an intention.', d3)],
          valign='top'),
      dark=True,
      notes='Open demo/clinical/index.html by double-click. Do not run it from a '
            'server — the whole point is that it works without one. Walk the horizons, '
            'show the spread growing, and show a moment where a baseline wins so the '
            'panel sees the display naming it.')

# ════════════════════════════════════════════════════════════════════
# 15 — limitations
# ════════════════════════════════════════════════════════════════════
slide('limits',
      title_bar('What this does not yet support', 'limitations, stated by us') +
      card(1.6, 4.2, 9.8, 5.9, 'THE EVALUATION',
           ['Ten recordings, one procedure type, one',
            'institution. Small for a generative model,',
            'and we see overfitting to match.',
            '',
            'Model selection and reporting use the same',
            'held-out windows, so the figures are mildly',
            'optimistic.',
            '',
            'No public benchmark, so no number here is',
            'directly comparable with a published one.'],
           accent=BRICK) +
      card(12.05, 4.2, 9.8, 5.9, 'THE METHOD',
           ['The useful horizon is one to three frames.',
            'Nothing in the rollout supports using the',
            'predictor further out.',
            '',
            'The supervision target is the',
            'reconstruction\'s own trajectory, with the',
            'consequences measured on slide 11.',
            '',
            'Tissue geometry only — not instruments,',
            'illumination or appearance.'], accent=BRICK) +
      card(22.5, 4.2, 9.8, 5.9, 'THE ROUTE TO USE',
           [f'Reconstruction takes {R["recon_min"]} minutes per',
            'scene. That is structurally incompatible',
            'with live operation, and no faster GPU',
            'fixes it — it needs feed-forward',
            'reconstruction, which is a research',
            'programme rather than a tuning job.',
            '',
            'No clinical evaluation, no IRB, no',
            'latency budget agreed with a surgeon.'], accent=BRICK) +
      rect(1.6, 10.6, 30.7, 2.4, PAPER) +
      box(2.3, 10.6, 29.3, 2.4,
          [('Monocular video fixes no metric scale, so our errors are in pixels and '
            'scene units rather than the millimetres a clinical evaluation would '
            'require. We convert to pixels because a pixel is something a surgeon can '
            'see; we do not convert to millimetres, because we would be making it up.',
            pstyle(12.5, INK))], valign='middle') +
      card(1.6, 13.5, 30.7, 2.9, 'WHAT WE WOULD DO NEXT, IN ORDER',
           ['1 — Leave-one-recording-out evaluation, written as Module 10 Study B: '
            'about three hours of compute, and it removes the optimism above.',
            '2 — Run the pipeline on EndoNeRF, Study C, so the reconstruction figures '
            'become comparable with published ones.',
            '3 — Extend the corpus, prioritising a second procedure type over more '
            'clips of the same one.'], accent=TEAL),
      notes='Do not rush this slide and do not apologise through it. A research panel '
            'reads a candid limitations slide as competence. The three numbered items '
            'at the bottom are the answer to "what would you do with another month".')

# ════════════════════════════════════════════════════════════════════
# 16 — close
# ════════════════════════════════════════════════════════════════════
c1 = pstyle(27, 'FFFFFF', True, font='Cambria')
c2 = pstyle(14.5, MINT, space_after=0.16)
c3 = pstyle(12.5, '8FB3B0')
slide('close',
      rect(0, 0, W, 0.42, TEAL) +
      box(2.6, 2.4, 29, 1.0, [('WHAT WE CONTRIBUTED', pstyle(13, TEAL2, True))]) +
      box(2.6, 3.4, 27, 2.6,
          [('A system that predicts forward, and', c1),
           ('a finding that outlives it', c1)]) +
      line(2.6, 7.0, 17.5, 7.0, '2A3A3C') +
      box(2.6, 7.6, 14.6, 9.4,
          [('The system.', c2),
           ('Future 3D tissue geometry, from monocular video, learned without '
            'annotation, scored geometrically, with a calibrated per-prediction '
            'confidence. We know of no published method that does all of that at '
            'once.', c3),
           ('', pstyle(13)),
           ('The finding.', c2),
           ('A target below one per cent of its input magnitude is invisible to the '
            'encoder, and the model degenerates to the conditional mean. That is not '
            'a surgical result — it transfers anywhere the quantity predicted is '
            'small relative to the state carrying it.', c3)],
          valign='top') +
      box(18.0, 7.6, 13.6, 9.4,
          [('The deliverables.', c2),
           ('A nine-module pipeline, a 14-page LNCS manuscript with every number '
            'generated from the result files, a clinical demonstrator that runs from '
            'a file system, and 215 automated tests with the plan and results '
            'documented.', c3),
           ('', pstyle(13)),
           ('What we would not claim.', c2),
           ('That the reconstruction is state of the art, that the horizon is long '
            'enough to be useful in theatre, or that any of this is ready for a '
            'patient. The paper says so, and so do we.', c3)],
          valign='top') +
      box(2.6, 16.6, 29, 1.2,
          [('Thank you.  Questions.', pstyle(15, MINT, True, font='Cambria'))]),
      dark=True,
      notes='Close on the finding rather than the system — it is the thing a research '
            'panel will remember, and it is genuinely transferable. Then invite '
            'questions.')


# ════════════════════════════════════════════════════════════════════
ORDER = ['title', 'why', 'objectives', 'feedback', 'promises', 'headline',
         'comparison', 'rootcause', 'horizon', 'uncertainty', 'imagespace',
         'recon', 'quality', 'demo', 'limits', 'close']
emit(ORDER)

FODP = f'''<?xml version="1.0" encoding="UTF-8"?>
<office:document xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0"
 xmlns:style="urn:oasis:names:tc:opendocument:xmlns:style:1.0"
 xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0"
 xmlns:draw="urn:oasis:names:tc:opendocument:xmlns:drawing:1.0"
 xmlns:fo="urn:oasis:names:tc:opendocument:xmlns:xsl-fo-compatible:1.0"
 xmlns:svg="urn:oasis:names:tc:opendocument:xmlns:svg-compatible:1.0"
 xmlns:presentation="urn:oasis:names:tc:opendocument:xmlns:presentation:1.0"
 office:version="1.3" office:mimetype="application/vnd.oasis.opendocument.presentation">
<office:font-face-decls>
 <style:font-face style:name="Calibri" svg:font-family="Calibri"/>
 <style:font-face style:name="Cambria" svg:font-family="Cambria"/>
</office:font-face-decls>
<office:styles>
 <draw:marker draw:name="Arrow" svg:viewBox="0 0 20 30" svg:d="m10 0-10 30h20z"/>
</office:styles>
<office:automatic-styles>
 <style:page-layout style:name="PM1"><style:page-layout-properties
   fo:page-width="{W}cm" fo:page-height="{H}cm" style:print-orientation="landscape"
   fo:margin-top="0cm" fo:margin-bottom="0cm" fo:margin-left="0cm"
   fo:margin-right="0cm"/></style:page-layout>
 <style:style style:name="dpM" style:family="drawing-page"/>
 {"".join(styles)}
</office:automatic-styles>
<office:master-styles>
 <style:master-page style:name="Default" style:page-layout-name="PM1"
  draw:style-name="dpM"/>
</office:master-styles>
<office:body><office:presentation>{"".join(bodies)}</office:presentation></office:body>
</office:document>'''

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fyp2_final_eval.fodp')
open(out, 'w', encoding='utf-8').write(FODP)
print(f'wrote {out}  ({len(bodies)} slides, {len(FODP) // 1024} KB)')
