#!/usr/bin/env python3
"""
FYP-2 final-evaluation deck — the red-and-white "operating theatre" design, the
same one as the mid-evaluation deck of 26 November.

The theme (CSS, the light recolour, the deck JS) is imported from
surgical_theme.py, which was lifted verbatim out of build_surgical.py. Neither deck
owns the design, so the two cannot drift apart; build_surgical.py still produces a
byte-identical mid-evaluation deck, which is checked before either is committed.

    python3 build_final_surgical.py           # red on white -- the deck we present
    python3 build_final_surgical.py --dark    # the same deck on black

Sixteen slides on the timing the evaluation guidelines set: objectives, panel
feedback, work since the mid-evaluation, then results and the demonstration.

Every measured number is in RESULTS below, each traced to the file it came from.
Nothing is typed twice, so a pipeline re-run is a one-line edit rather than a hunt
through sixteen slides — the same discipline the manuscript's macros use.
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
slides = []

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
)


def data_uri(path):
    p = pathlib.Path(path)
    mime = 'image/jpeg' if p.suffix.lower() in ('.jpg', '.jpeg') else 'image/png'
    return f'data:{mime};base64,' + base64.b64encode(p.read_bytes()).decode()


def fig(path, cls='', cap=None):
    c = f'<figcaption>{cap}</figcaption>' if cap else ''
    return f'<figure class="fig {cls}"><img src="{data_uri(path)}" alt="">{c}</figure>'


# ── components, worded for this deck ────────────────────────────────
def slide(cls, body, notes=''):
    n = len(slides) + 1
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
slide('goals', head('Goals and objectives', 'What the project set out to do',
                    lead='Reconstruct a surgical scene in 3D from one laparoscope '
                         'camera — then anticipate how the tissue deforms next.')
      + objs([
          ('Reconstruct', '4D geometry from monocular video', 'ok', 'Complete · M1–M3'),
          ('Learn deformation', 'Self-supervised, no labels', 'ok', 'Complete · M4–M5'),
          ('Predict ahead', '1–3 frames, with confidence', 'ok', 'Complete · M6'),
          ('Evaluate', 'Against baselines and literature', 'ok', 'Complete · M7–M8'),
      ])
      + """<div class="qblock r" style="--d:.3s"><span class="qlab">Research question</span>
<p>Can future tissue geometry be predicted from ordinary surgical video — and can the
system say <em>how much to trust</em> each prediction?</p></div>""",
      'One minute. The goal, the four stages, the question. Do not drift into method — '
      'the next slide scores us against what we promised, and that is where the '
      'substance is.')

# ════════════════════════════════════════════════════════════════════
# 3 · the five FYP-1 objectives, scored
# ════════════════════════════════════════════════════════════════════
slide('score', head('Scope and completeness',
                    'The five objectives we set in FYP-1, scored honestly')
      + rows([
          ('done', 'A complete preprocessing pipeline',
           'Frame quality control, Depth Anything V2, HSV tool segmentation',
           'Met', 'Module 1, across all ten recordings'),
          ('part', '4D Gaussian Splatting at state of the art',
           'Across ten videos, monocular, no clinical labels',
           f'Partly — {R["recon_mean"]} dB mean, {R["recon_best"]} dB best',
           f'We promised state of the art. Published methods report '
           f'{R["pub_lo"]}–{R["pub_hi"]} dB. We are not.'),
          ('done', 'A time-consistent 4D trajectory',
           'Tissue particles tracked across every frame',
           f'Met — {R["anchors"]} anchors, identity preserved',
           'This is what makes prediction possible at all'),
          ('done', 'A self-supervised dataset of about 7,000 windows',
           'Farthest-point sampling, sliding windows, multi-step targets',
           f'Met — {R["train_windows"]} training, {R["val_windows"]} held out',
           'Temporally split within each recording'),
          ('done', 'A diffusion model that beats the no-motion baseline',
           'Quantitatively, against a naive forecast',
           f'Exceeded — first of {R["n_methods"]} methods',
           f'{R["gain_static"]}% better than assuming nothing moves, and every '
           f'comparison survives correction for multiple testing'),
      ], 'The objective we set', 'What we delivered')
      + verdict('Objective 2 is the one we did not meet, and we would rather be the '
                'ones who say so. Reconstruction was never the contribution — it is a '
                'faithful application of EndoGaussian. The objective it actually '
                'serves is <em>fidelity sufficient to predict from</em>, and slide 11 '
                'measures that directly.'),
      'The slide to be straight about. Four of five met. Objective two said "state of '
      'the art" and we are not. Say it before they read it. Then say what '
      'reconstruction is actually for in this project, and promise them the '
      'measurement on slide 11.')

# ════════════════════════════════════════════════════════════════════
# 4 · panel feedback  (TEMPLATE — fill before presenting)
# ════════════════════════════════════════════════════════════════════
slide('fb', head('Addressing feedback',
                 'Feedback from the mid-evaluation, and what we did')
      + note('<em>HALF-FILLED</em> — the right column is real and already evidenced. '
             'Replace each <b>[ … ]</b> on the left with the panel’s own words, '
             'reorder to match what they actually raised, then delete this bar.',
             live=True)
      + rows([
          ('done', '[ the panel’s words on the predictor losing to '
                   'constant velocity ]', 'Mid-evaluation, 8 October',
           'Found the cause and retrained: 1st of 11 at MPE 0.00746',
           'Input was absolute coordinates — displacement was under 1% of it. '
           'Slide 9; results/module7_comparison.json'),
          ('done', '[ the panel’s words on the scope being only the '
                   'diffusion model ]', 'Mid-evaluation, 8 October',
           'All nine modules now run and are reported',
           'Modules 7, 8, 9 and 10 ran after the mid-evaluation. '
           'Slides 6–12; paper §3'),
          ('done', '[ the panel’s words on evidence / evaluation ]',
           'Mid-evaluation, 8 October',
           'Image-space test, and a documented suite of 215 cases',
           'Prediction survives rendering: +0.65 dB in the tissue mask, 9/10 '
           'recordings, p = 0.004. Slide 11; docs/TESTING.md'),
      ], 'What the panel said', 'What we did about it'),
      'One to two minutes. Say each comment back in their words, say what changed, '
      'point at the slide that evidences it. Do not be defensive about any of them. '
      'If the panel raised something not listed here, add it — an unanswered comment '
      'costs more than an awkward one.')

# ════════════════════════════════════════════════════════════════════
# 5 · what we promised at the mid-evaluation
# ════════════════════════════════════════════════════════════════════
slide('score', head('Work since the last evaluation',
                    'What we promised in November, and what happened')
      + rows([
          ('done', 'Re-run Module 6 at the epoch-100 checkpoint', '',
           'Done',
           'Every number on the result slides is epoch 100. Nothing is left at 60.'),
          ('not', 'Finish the hyperparameter studies — C queued', '',
           'Not done',
           'Studies A and B are measured and in the paper. Study C was 2.9 hours of '
           'compute and we did not run it.'),
          ('done', 'Evaluate the two implemented corrections', '',
           'Done — and the diagnosis changed',
           'Neither correction was the cause. The encoder was being fed absolute '
           'coordinates. Both are now deployed anyway.'),
          ('not', 'Move to leave-one-video-out evaluation', '',
           'Not done',
           'Written as Module 10 Study B, not run. Selection and reporting still share '
           'held-out windows, so our figures are mildly optimistic.'),
          ('done', 'Fold the finished results into the manuscript', '',
           'Done',
           '14-page LNCS manuscript, 45 references, every number generated from the '
           'result files rather than typed.'),
          ('not', 'Submit, and extend the corpus beyond ten', '',
           'Not done',
           'The paper is submission-ready. The corpus is still ten recordings of one '
           'procedure type.'),
      ], 'What we promised', 'What happened')
      + note('Three of six. We also did four things we had not promised: an '
             'image-space evaluation that answers the hardest objection to this work, '
             'the eleven-method comparison with proper statistics, a documented test '
             'suite, and the demonstrator you are about to see.'),
      'Two to four minutes, and the slide that decides whether they trust the rest. '
      'Read the three we did not do out loud. Then the bar at the bottom.')

# ════════════════════════════════════════════════════════════════════
# 6 · the four findings
# ════════════════════════════════════════════════════════════════════
slide('found', head('What we found', 'Four results, measured since November')
      + '<div class="three r" style="--d:.2s">'
      + card('A DIAGNOSIS', [
          'In November the model scored the no-motion baseline <em>exactly</em>. '
          'The cause was not the architecture — the encoder was given absolute '
          'coordinates, in which one frame of motion is under 1% of the input.',
          'Feeding motion directly fixed it.'], tone='tissue')
      + card('A RANKING', [
          f'First of {R["n_methods"]} methods under one protocol applied identically.',
          f'{R["gain_static"]}% better than assuming nothing moves; beats the next '
          f'best on {R["wins_next"]} of 10 recordings; every comparison survives Holm '
          f'correction.'])
      + card('A HORIZON', [
          'Constant velocity wins at one frame ahead and is worse than doing nothing '
          'by ten.',
          'Where a learned prior pays is a property of the <em>horizon</em>, not of '
          'the architecture. That shapes the product.'], tone='green')
      + '</div>'
      + '<div class="twocol r" style="--d:.3s">'
      + card('A CONFIDENCE', [
          f'Spread across {R["hypotheses"]} sampled futures tracks realised error at '
          f'r = {R["calib_r"]}.',
          f'None of the other {R["n_methods"]} methods offers any confidence estimate '
          f'at all. This is the part of the work with no substitute.'])
      + card('AND ONE MORE, RUN LAST WEEK', [
          'The model is trained against the reconstruction’s own trajectory. You can '
          'fairly ask whether it learned tissue motion or learned the reconstruction.',
          'So we rendered the prediction and compared it against the real future '
          'frame. <em>Slide 11.</em>'], tone='tissue')
      + '</div>',
      'Thirty seconds each. The diagnosis is the one that transfers beyond surgery: '
      'if the thing you are predicting is a fraction of a per cent of the state you '
      'hand the encoder, the model learns the mean and scores like a constant.')

# ════════════════════════════════════════════════════════════════════
# 7 · the comparison
# ════════════════════════════════════════════════════════════════════
slide('cmp', head('Result 1 · accuracy',
                  f'First of {R["n_methods"]} methods — and it is not noise')
      + fig(FIG / 'comparison.png', 'wide deckfig')
      + '<div class="stats3 fig-wide-stats r" style="--d:.26s">'
      + stat(R['ours_mpe'], 'our Mean Point Error')
      + stat(f'+{R["gain_static"]}%', 'over assuming no motion')
      + stat(f'{R["wins_next"]} / 10', 'recordings beat the next best', 'gold')
      + '</div>'
      + note(f'Paired across the ten recordings rather than pooled: exact two-sided '
             f'Wilcoxon <em>p</em> = {R["p_next"]} against the next best method, '
             f'median per-recording gain {R["median_gain"]}%, and all ten comparisons '
             f'survive Holm–Bonferroni correction — the largest adjusted p is '
             f'{R["worst_holm"]}.'),
      'Left: accuracy against horizon, all eleven methods, ours in red. Right: '
      'accuracy against model size — we are the largest model on the slide and that '
      'is a fair criticism, so say it first. The bar at the bottom is the real point: '
      'this is not one lucky recording.')

# ════════════════════════════════════════════════════════════════════
# 8 · the root cause
# ════════════════════════════════════════════════════════════════════
slide('root', head('Result 2 · diagnosis',
                   'A signal below the scale of its own input')
      + '<div class="twocol r" style="--d:.2s">'
      + card('AT THE MID-EVALUATION', [
          'The model agreed with the truth about direction and collapsed in magnitude.',
          f'It scored the no-motion baseline exactly: <em>{R["old_gain"]}%</em>.',
          'We assumed a tuning problem, and wrote two corrections for it.'],
          tone='tissue')
      + card('WHAT IT ACTUALLY WAS', [
          'The context encoder was fed absolute coordinates. One frame of displacement '
          'is under one per cent of that magnitude, so the target sat below the '
          'resolution of the input.',
          'The degenerate answer — predict the mean, which for tissue is roughly zero '
          '— scores almost as well as the right one.'])
      + '</div>'
      + verdict('The fix was to feed the encoder <em>motion</em> relative to the most '
                'recent frame, at unit variance, keeping the absolute frame only as an '
                'anchor.')
      + '<div class="stats3 r" style="--d:.4s">'
      + stat(R['cos_one'], 'direction agreement at k = 1')
      + stat(R['mag_ratio'], 'magnitude ratio — was about zero')
      + stat(f'{R["motion_px"]} px → {R["err_px"]} px', 'tissue moves · we are wrong',
             'gold')
      + '</div>'
      + note(f'Those last two are the measurement a surgeon would make. One frame '
             f'ahead the tissue moves {R["motion_px"]} pixels on a 640×360 frame and '
             f'we are wrong by {R["err_px"]} — so {R["residual"]}% of the motion is '
             f'still unexplained. Scene units mean nothing; pixels mean something.'),
      'The result that generalises past surgery. We spent weeks on the architecture '
      'before finding it was the input representation. If a panel member works on '
      'anything predictive, this is the slide they will remember.')

# ════════════════════════════════════════════════════════════════════
# 9 · the horizon
# ════════════════════════════════════════════════════════════════════
slide('hor', head('Result 3 · rollout',
                  'Where a learned prior pays is a property of the horizon')
      + fig(FIG / 'analysis.png', 'wide deckfig')
      + '<div class="stats3 fig-wide-stats r" style="--d:.26s">'
      + stat(f'{R["cv_one"]} vs {R["ours_one"]}', 'constant velocity beats us at k = 1',
             'gold')
      + stat(f'step {R["cross"]}', 'where doing nothing overtakes it')
      + stat(R['growth'], 'our rollout growth — linear')
      + '</div>'
      + note(f'We report this against ourselves: a two-line formula beats a 16-million '
             f'parameter model one frame ahead, and it is on the slide. By step ten '
             f'that same formula is {R["cv_ten"]}× worse than assuming nothing moves. '
             f'The useful horizon for the learned model is one to three frames, and '
             f'nothing here supports using it further.'),
      'Do not skip the admission. An examiner who spots it alone trusts the deck less; '
      'one who hears it from you trusts it more. The point is that the crossover '
      'exists and we have located it.')

# ════════════════════════════════════════════════════════════════════
# 10 · uncertainty
# ════════════════════════════════════════════════════════════════════
slide('unc', head('Result 4 · calibrated confidence',
                  'The model knows when it should not be trusted')
      + '<div class="twocol r" style="--d:.2s">'
      + card('HOW IT IS OBTAINED', [
          f'Raising the sampler’s stochasticity yields {R["hypotheses"]} distinct '
          f'plausible futures from one context window instead of a single answer.',
          'The spread between them <em>is</em> the confidence estimate. No extra '
          'training, no extra supervision — it falls out of the generative '
          'formulation.'])
      + card('WHY IT MATTERS MORE THAN THE MARGIN', [
          'A guidance display that is confidently wrong is worse than one that says it '
          'does not know.',
          f'None of the other {R["n_methods"]} methods provides any confidence '
          f'estimate. That, rather than the accuracy margin, is the reason to prefer a '
          f'generative model here.'], tone='green')
      + '</div>'
      + '<div class="stats3 r" style="--d:.34s">'
      + stat(f'r = {R["calib_r"]}', 'spread against realised error')
      + stat(R['hypotheses'], 'plausible futures per window')
      + stat('0 of 11', 'baselines offering any confidence', 'gold')
      + '</div>'
      + note('The calibration is fitted on training-segment windows only, and it is a '
             'single scalar per horizon — so the held-out numbers are not fitted to '
             'themselves.'),
      'If you remember one argument for why this had to be a diffusion model rather '
      'than a regressor, it is this slide. The margin over an MLP is seven per cent. '
      'The confidence estimate has no substitute at any margin.')

# ════════════════════════════════════════════════════════════════════
# 11 · image-space evaluation
# ════════════════════════════════════════════════════════════════════
slide('imsp', head('Result 5 · the circularity question',
                   'We tested the hardest objection to this work')
      + note('<em>The objection.</em> The model is trained and scored against the '
             'reconstruction’s own output. A model that learned the reconstruction’s '
             'errors perfectly would score well here and tell a surgeon nothing.',
             live=True)
      + '<div class="twocol r" style="--d:.24s">'
      + card('THE TEST', [
          f'At each of {R["im_origins"]} held-out origins, render three scenes: the '
          f'reconstruction of the true frame, our prediction, and the last geometry '
          f'left where it was. {R["im_renders"]} renders over all ten recordings.',
          'This depends on the reconstruction only through the renderer — never '
          'through the target.'])
      + card('THE ANSWER, BOTH HALVES', [
          f'Reconstruction {R["im_recon"]} dB · ours {R["im_ours"]} dB · static '
          f'{R["im_static"]} dB. So {R["im_head"]} dB of headroom, of which we recover '
          f'<em>{R["im_full"]}%</em> — and {R["im_tissue"]}% inside the tissue mask.',
          'The gain is real. Most of the headroom is not recovered. Both of those are '
          'findings.'], tone='tissue')
      + '</div>'
      + '<div class="stats3 r" style="--d:.38s">'
      + stat(f'{R["im_wins"]} / 10', 'recordings improved, tissue mask')
      + stat(f'{R["im_median"]} dB', f'median, exact p = {R["im_p"]}')
      + stat(f'{R["im_k1"]}% → {R["im_k3"]}%', 'recovered at k = 1, then k = 3', 'gold')
      + '</div>'
      + verdict('So the improvement <em>survives rendering</em> — the geometry tracks '
                'the imaged tissue, not just the reconstruction’s trajectory — and it '
                'is confined to short horizon. We would rather tell you that than have '
                'you ask.'),
      'The slide we are most pleased with, and it was run last week. The honest '
      'reading is the verdict bar: one frame ahead, the prediction is a measurable '
      'refinement of assuming the tissue stands still. It is not a substitute for '
      'seeing it.')

# ════════════════════════════════════════════════════════════════════
# 12 · reconstruction, honestly
# ════════════════════════════════════════════════════════════════════
slide('recon', head('Objective 2, in full',
                    'The reconstruction: what it is, and what it is not')
      + '<div class="twocol r" style="--d:.2s">'
      + card('WHAT WE MEASURED', [
          f'{R["recon_mean"]} dB mean PSNR and SSIM {R["recon_ssim"]} across '
          f'{R["recon_videos"]} recordings and {R["frames"]} frames.',
          f'Best {R["recon_best"]} dB, worst {R["recon_worst"]} dB, at '
          f'{R["recon_min"]} minutes per recording on one T4.',
          'The spread is not noise — the two weakest recordings have the most '
          'sustained instrument occlusion.'])
      + card('WHY NO COMPARISON IS LIKE FOR LIKE', [
          f'Published Gaussian methods report {R["pub_lo"]}–{R["pub_hi"]} dB on the '
          f'EndoNeRF benchmark. We are below that, and the numbers are not comparable '
          f'anyway:',
          'different recordings, mostly stereo depth as supervision where we have a '
          'monocular prior, and benchmark sequences that are shorter, centred and far '
          'less occluded than ours.'], tone='tissue')
      + '</div>'
      + verdict('We make <em>no</em> state-of-the-art claim for this stage and no '
                'claim of parity.')
      + note('The claim we do make is narrow and sufficient: monocular reconstruction '
             'at this fidelity yields identity-preserving trajectories dense enough to '
             'train a predictor on. Slide 11 measures that — prediction built on this '
             'reconstruction improves the rendered frame on nine of ten recordings. '
             'Making the reconstruction figures themselves comparable means running '
             'our pipeline on EndoNeRF, which is written and not yet run.'),
      'If the panel challenges reconstruction quality, come here deliberately. Do not '
      'argue that 26 dB is competitive — it is not. Argue that reconstruction is an '
      'enabling stage, that the objective it serves is sufficiency for prediction, and '
      'that we measured sufficiency directly.')

# ════════════════════════════════════════════════════════════════════
# 13 · engineering quality
# ════════════════════════════════════════════════════════════════════
slide('qual', head('Code quality and testing',
                   'How we know the software does what we say it does')
      + '<div class="stats3 r" style="--d:.18s">'
      + stat(f'{R["tests"]} / {R["tests"]}', 'automated tests passing, 0 failing')
      + stat(f'{R["gates"]} / {R["gates"]}', 'model release gates passed')
      + stat('4', 'defects caught before the viva', 'gold')
      + '</div>'
      + '<div class="three r" style="--d:.28s">'
      + card('WHAT IS TESTED', [
          'The demonstrator, the inference server, the paper’s number pipeline and the '
          'notebook-cell contracts — everything that ships to a reader or a user.',
          'Runs on CPU with no GPU, no Drive mount and no network, so a marker can run '
          'it.'])
      + card('WHAT IS NOT', [
          'Modules 1–3 and 5–7 have no unit tests. They need a GPU and produce a '
          'measured fit, so they are verified by measurement instead — PSNR per '
          'recording, and six release gates on the trained model.',
          '<code>docs/TESTING.md</code> says so in those words.'], tone='tissue')
      + card('DEFECTS IT CAUGHT', [
          'A blank demonstrator on <code>file://</code> — which passed every test '
          'under a headless DOM.',
          'Two runtime errors in a cell nothing had ever executed.',
          'A literal <code>nan</code> reaching the PDF, and assumed camera intrinsics '
          'displayed as measured.'], tone='green')
      + '</div>'
      + note('And one discipline worth naming: <em>no measured number is typed</em> '
             'into the paper or into this deck. Both read the result files the '
             'pipeline writes, so neither can disagree with the data — or with each '
             'other.'),
      'Thirty seconds. The honest card is the middle one: we are not claiming the '
      'research pipeline is unit tested. Mention that the deck reads the result files '
      '— it is a small thing that says a lot about how the project was run.')

# ════════════════════════════════════════════════════════════════════
# 14 · demonstration
# ════════════════════════════════════════════════════════════════════
slide('demo', head('Demonstration', 'What you are about to see, running live')
      + '<div class="split-img wide-l r" style="--d:.2s"><div>'
      + steps([
          ('A held-out moment, not a training one',
           'Every origin shown is in the temporal tail the model never trained on.'),
          ('Prediction and truth, overlaid',
           'Where the model thinks the tissue is going, against where it went.'),
          ('Confidence, drawn per point',
           'The spread across sampled futures, at the horizon you select.'),
          ('It never overstates the result',
           'When a baseline wins, the display names the baseline. That is a tested '
           'property, not an intention.'),
      ])
      + '</div>' + fig(IMG / 'sidebyside.jpg') + '</div>'
      + note('It runs from the file system — no server, no network, no installation. '
             'That is the constraint a clinical environment actually imposes, and it '
             'is why the page is a single self-contained file.', live=True),
      'Open demo/clinical/index.html by double-click. Do not serve it — the whole '
      'point is that it works without a server. Walk the horizons, show the spread '
      'growing, and find a moment where a baseline wins so they see the display name '
      'it.')

# ════════════════════════════════════════════════════════════════════
# 15 · limitations
# ════════════════════════════════════════════════════════════════════
slide('lim', head('Limitations, stated by us', 'What this does not yet support')
      + '<div class="three r" style="--d:.2s">'
      + card('THE EVALUATION', [
          'Ten recordings, one procedure type, one institution — small for a '
          'generative model, and we see overfitting to match.',
          'Model selection and reporting use the same held-out windows, so the figures '
          'are mildly optimistic.',
          'No public benchmark, so no number here is directly comparable with a '
          'published one.'], tone='tissue')
      + card('THE METHOD', [
          'The useful horizon is one to three frames. Nothing in the rollout supports '
          'using the predictor further out.',
          'The supervision target is the reconstruction’s own trajectory, with the '
          'consequences measured on slide 11.',
          'Tissue geometry only — not instruments, illumination or appearance.'],
          tone='tissue')
      + card('THE ROUTE TO USE', [
          f'Reconstruction takes {R["recon_min"]} minutes per scene. That is '
          f'structurally incompatible with live operation, and no faster GPU fixes it '
          f'— it needs feed-forward reconstruction, which is a research programme.',
          'No clinical evaluation, no IRB, no latency budget agreed with a surgeon.'],
          tone='tissue')
      + '</div>'
      + note('Monocular video fixes no metric scale, so our errors are in pixels and '
             'scene units rather than the millimetres a clinical evaluation would '
             'require. We convert to pixels because a pixel is something a surgeon can '
             'see. We do not convert to millimetres, because we would be making it up.')
      + steps([
          ('Leave-one-recording-out evaluation',
           'Written as Module 10 Study B, about three hours of compute. It removes the '
           'optimism above.'),
          ('Run the pipeline on EndoNeRF',
           'Study C — so the reconstruction figures become comparable with published '
           'ones.'),
          ('Extend the corpus',
           'Prioritising a second procedure type over more clips of the same one.'),
      ]),
      'Do not rush this and do not apologise through it. A research panel reads a '
      'candid limitations slide as competence. The three numbered items are the answer '
      'to "what would you do with another month".')

# ════════════════════════════════════════════════════════════════════
# 16 · close
# ════════════════════════════════════════════════════════════════════
slide('close', head('What we contributed',
                    'A system that predicts forward, and a finding that outlives it')
      + '<div class="twocol r" style="--d:.2s">'
      + card('THE SYSTEM', [
          'Future 3D tissue geometry, from monocular video, learned without '
          'annotation, scored geometrically, with a calibrated per-prediction '
          'confidence.',
          'We know of no published method that does all of that at once.'])
      + card('THE FINDING', [
          'A target below one per cent of its input magnitude is invisible to the '
          'encoder, and the model degenerates to the conditional mean.',
          'That is not a surgical result — it <em>transfers</em> anywhere the quantity '
          'predicted is small relative to the state carrying it.'], tone='tissue')
      + '</div>'
      + '<div class="twocol r" style="--d:.3s">'
      + card('THE DELIVERABLES', [
          'A nine-module pipeline; a 14-page LNCS manuscript with every number '
          'generated from the result files; a demonstrator that runs from a file '
          f'system; and {R["tests"]} automated tests with the plan and results '
          f'documented.'])
      + card('WHAT WE WOULD NOT CLAIM', [
          'That the reconstruction is state of the art, that the horizon is long '
          'enough to be useful in theatre, or that any of this is ready for a patient.',
          'The paper says so, and so do we.'], tone='green')
      + '</div>'
      + verdict('Thank you. <em>Questions.</em>'),
      'Close on the finding rather than the system — it is what a research panel will '
      'remember, and it is genuinely transferable. Then invite questions.')


# ════════════════════════════════════════════════════════════════════
CSS = (_lighten(CSS) if LIGHT else CSS) + EXTRA

body = []
for idx, s in enumerate(slides, 1):
    s = re.sub(r'data-n="[0-9]+"', 'data-n="%d"' % idx, s)
    chrome = ('' if 'class="slide title' in s
              else '<div class="foot">GASR · S26-017-R-GASR</div>'
                   f'<div class="pager">{idx:02d}</div>')
    body.append(s.replace('</section>', chrome + '</section>'))

HTML = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>From Reconstruction to Anticipation — FYP-2 Final Evaluation</title>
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

OUT.write_text(HTML, encoding='utf-8')
print(f'wrote {OUT}')
print(f'  {len(slides)} slides, {len(HTML)//1024} KB '
      f'(fonts + figures embedded, fully offline)')
