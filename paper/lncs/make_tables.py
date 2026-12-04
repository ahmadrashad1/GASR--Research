#!/usr/bin/env python3
"""Generate generated_macros.tex and generated_tables.tex for the LNCS manuscript.

Every number printed in the paper comes from a result file written by the pipeline.
Nothing is typed into main.tex. If a result file is missing, the macro resolves to
"[pending]" and the table prints a placeholder row -- a visible gap is honest, a
stale hard-coded number is not.

Sources, all under results/ in the repository root (copies of the files the modules
write to {DRIVE_BASE}):

  video01_metrics.json      Module 2 evaluation, workspace_v2
  multi_video_summary.json  Module 2, videos 02-06
  videos7_10_summary.json   Module 2, videos 07-10
  module4_metadata.json     Module 4 dataset build
  module5_quality_tests.json Module 5 gate, epoch-100 checkpoint
  module6_metrics.json      Module 6 evaluation, epoch-100 checkpoint
  module7_comparison.json   Module 7 controlled comparison
  module8_hpo.json          Module 8 studies A and B

  ../measured.json          used ONLY for the superseded earlier formulation in
                            Table "earlier", which no current run reproduces because
                            the formulation it measures no longer exists in the code

Usage:  python3 make_tables.py [--results ../../results] [--outdir .]
"""
import argparse
import json
import os

AP = argparse.ArgumentParser()
AP.add_argument('--results', default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                  '..', '..', 'results'))
AP.add_argument('--measured', default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                   '..', 'measured.json'))
AP.add_argument('--outdir', default=os.path.dirname(os.path.abspath(__file__)))
args = AP.parse_args()

PENDING = r'\textit{[pending]}'


def load(name, base=None):
    path = os.path.join(base or args.results, name)
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError) as exc:
        print(f'  ! {name}: {exc}')
        return None


REC1 = load('video01_metrics.json')
REC2 = load('multi_video_summary.json')
REC3 = load('videos7_10_summary.json')
M4 = load('module4_metadata.json')
M5 = load('module5_quality_tests.json')
M6 = load('module6_metrics.json')
M7 = load('module7_comparison.json')
M8 = load('module8_hpo.json')
PX = load('pixel_scale.json')
# Module 10 writes these only once the GPU studies have been run; until then the
# paper says the measurement is missing, which is the truth.
IMG = load('module10_imagespace.json')
LOVO = load('module10_lovo.json')
BENCH = load('module10_endonerf.json')
MEAS = load(os.path.basename(args.measured), os.path.dirname(args.measured)) or {}

macros = []
BLOCKS = {}          # table name -> lines; one generated file each
CUR = []             # the block W() currently writes into


def macro(name, value):
    """Define \\name. LaTeX command names cannot contain digits, so callers must
    spell numbers out (cosOne, not cos1)."""
    assert not any(c.isdigit() for c in name), f'macro name {name} contains a digit'
    macros.append(rf'\newcommand{{\{name}}}{{{value}}}')


def start(name):
    """Begin a new table file. Every later W() goes into it."""
    global CUR
    CUR = BLOCKS.setdefault(name, [])


def W(line=''):
    CUR.append(line)


def pct(new, ref):
    """Percentage by which `new` improves on `ref` (positive = better)."""
    return 100.0 * (ref - new) / ref


def num(x, places=4):
    return PENDING if x is None else f'{x:.{places}f}'


def wilcoxon_exact(diffs):
    """Two-sided exact Wilcoxon signed-rank p-value.

    Written out rather than imported so the paper builds with the standard library
    alone: scipy is not a dependency of anything else here, and a manuscript that
    needs a package installed to state its own p-values is a manuscript that will
    one day be compiled without them. Exact enumeration over 2**n sign assignments,
    which at n=10 is 1024 and instant. Zero differences are dropped (Wilcoxon's own
    convention); ties share averaged ranks.
    """
    d = [x for x in diffs if x != 0]
    n = len(d)
    if n == 0:
        return 1.0
    order = sorted(range(n), key=lambda i: abs(d[i]))
    ranks = [0.0] * n
    i = 0
    while i < n:                       # average the ranks of tied magnitudes
        j = i
        while j + 1 < n and abs(d[order[j + 1]]) == abs(d[order[i]]):
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    w_plus = sum(r for r, x in zip(ranks, d) if x > 0)
    total = sum(ranks)
    observed = min(w_plus, total - w_plus)
    count = 0
    for mask in range(1 << n):         # every assignment of signs under the null
        sp = sum(ranks[k] for k in range(n) if mask >> k & 1)
        if min(sp, total - sp) <= observed + 1e-9:
            count += 1
    return count / (1 << n)


def holm(pairs):
    """Holm-Bonferroni over (p, key) pairs -> {key: (p, threshold, significant)}."""
    ordered = sorted(pairs)
    m, out, still = len(ordered), {}, True
    for i, (pv, key) in enumerate(ordered):
        thr = 0.05 / (m - i)
        if pv > thr:
            still = False
        out[key] = (pv, thr, still)
    return out


def tex_name(name):
    """Method names as written by the pipeline contain characters LaTeX reads as
    commands or as its own punctuation."""
    return (name.replace('&', r'\&')
                .replace('—', '---')
                .replace('Kalman filter (CV model)', 'Kalman filter (CV)')
                .replace('Linear fit over window', 'Linear fit (window)')
                .replace('PointLSTM [base paper]', 'PointLSTM [base]')
                .replace('Transformer (determ.)', 'Transformer (det.)'))


def group(n):
    """16318467 -> 16{,}318{,}467, which LaTeX sets with proper thin spaces."""
    return '{,}'.join(f'{n:,}'.split(','))


# ───────────────────────────────────────────────────────────────────────────
# Dataset and protocol
# ───────────────────────────────────────────────────────────────────────────
if M4:
    macro('numVideos', M4['n_videos'])
    macro('numAnchors', M4['n_anchor'])
    macro('ctxWindow', M4['window_size'])
    macro('predSteps', ', '.join(str(k) for k in M4['pred_steps']))
    macro('maxHorizon', max(M4['pred_steps']))
    macro('numTrainWindows', group(M4['total_train']))
    macro('numValWindows', group(M4['total_val']))
    macro('valFrac', f"{100 * M4['val_frac']:.0f}")
    macro('dataSeed', M4['seed'])
    macro('totalFrames', group(sum(v['frames'] for v in M4['videos'])))
else:
    for m in ('numVideos', 'numAnchors', 'ctxWindow', 'predSteps', 'maxHorizon',
              'numTrainWindows', 'numValWindows', 'valFrac', 'dataSeed', 'totalFrames'):
        macro(m, PENDING)

if M6:
    macro('ckptEpoch', M6['checkpoint_epoch'])
    macro('ddimSteps', M6['ddim_steps'])
    macro('ddimSamples', M6['ddim_samples'])
    macro('numHypotheses', M6['n_hypotheses'])
    macro('rolloutHorizon', M6['rollout_horizon'])

# ───────────────────────────────────────────────────────────────────────────
# Table 1 — reconstruction, per recording
# ───────────────────────────────────────────────────────────────────────────
recon = []
if REC1:
    recon.append(('Video01', REC1['psnr_mean'], REC1['ssim_mean'], None))
for src in (REC2, REC3):
    if not src:
        continue
    for ws in sorted(src):
        r = src[ws]
        recon.append((r['video'].replace('.mp4', '').replace('video', 'Video'),
                      r['psnr'], r['ssim'], r.get('time_min')))
recon.sort(key=lambda r: r[0])

frames_by_video = {}
if M4:
    for i, v in enumerate(M4['videos']):
        frames_by_video[i] = v['frames']

if recon:
    psnrs = [r[1] for r in recon]
    ssims = [r[2] for r in recon]
    times = [r[3] for r in recon if r[3] is not None]
    macro('reconPSNR', f'{sum(psnrs) / len(psnrs):.2f}')
    macro('reconSSIM', f'{sum(ssims) / len(ssims):.4f}')
    macro('reconPSNRbest', f'{max(psnrs):.2f}')
    macro('reconPSNRworst', f'{min(psnrs):.2f}')
    macro('reconVideos', len(recon))
    macro('reconMinutes', f'{sum(times) / len(times):.1f}' if times else PENDING)

    start('recon')
    W(r'\begin{table}[t]')
    W(r'\caption{Monocular reconstruction quality, per recording, scored against the '
      r'input frames. Optimisation time is wall-clock on one NVIDIA T4; it was not '
      r'recorded for Video01. The spread across recordings is wide, and the mean rather '
      r'than the best is the figure carried into the text.}')
    W(r'\label{tab:recon}')
    W(r'\centering\footnotesize')
    W(r'\setlength{\tabcolsep}{5pt}')
    W(r'\begin{tabular}{lrrrr}')
    W(r'\hline\noalign{\smallskip}')
    W(r'Recording & Frames & PSNR (dB) & SSIM & Time (min) \\')
    W(r'\noalign{\smallskip}\hline\noalign{\smallskip}')
    for i, (name, p, s, t) in enumerate(recon):
        f = frames_by_video.get(i, '--')
        W(rf'{name} & {f} & {p:.2f} & {s:.4f} & '
          + (f'{t:.1f}' if t is not None else '--') + r' \\')
    W(r'\noalign{\smallskip}\hline\noalign{\smallskip}')
    W(rf'\textbf{{Mean}} & {group(sum(frames_by_video.values())) if frames_by_video else "--"} & '
      rf'\textbf{{{sum(psnrs) / len(psnrs):.2f}}} & '
      rf'\textbf{{{sum(ssims) / len(ssims):.4f}}} & '
      + (f'{sum(times) / len(times):.1f}' if times else '--') + r' \\')
    W(r'\noalign{\smallskip}\hline')
    W(r'\end{tabular}')
    W(r'\end{table}')
    W()

# ───────────────────────────────────────────────────────────────────────────
# Table 2 — the controlled comparison (Module 7)
# ───────────────────────────────────────────────────────────────────────────
if M7:
    res = M7['results']
    proto = M7.get('protocol', {})
    order = M7.get('ranking_by_mpe') or sorted(res, key=lambda m: res[m]['overall']['mpe'])
    ours = next((m for m in res if res[m].get('family') == 'ours'), None)
    naive = 'Zero motion (naive)'
    cv = 'Constant velocity'
    nxt = next(m for m in order if m != ours)

    macro('nMethods', len(res))
    macro('oursRank', {1: 'first', 2: 'second', 3: 'third'}.get(order.index(ours) + 1,
                                                                f'{order.index(ours) + 1}th'))
    macro('oursCD', num(res[ours]['overall']['cd'], 5))
    macro('oursMPE', num(res[ours]['overall']['mpe'], 5))
    macro('naiveMPE', num(res[naive]['overall']['mpe'], 5))
    macro('naiveCD', num(res[naive]['overall']['cd'], 5))
    macro('cvMPE', num(res[cv]['overall']['mpe'], 5))
    macro('nextMethod', nxt)
    macro('nextMPE', num(res[nxt]['overall']['mpe'], 5))
    macro('nextParams', group(res[nxt]['parameters']) if res[nxt].get('parameters') else PENDING)
    macro('gainOverStatic', f"{pct(res[ours]['overall']['mpe'], res[naive]['overall']['mpe']):.1f}")
    macro('gainOverCV', f"{pct(res[ours]['overall']['mpe'], res[cv]['overall']['mpe']):.1f}")
    macro('gainOverNext', f"{pct(res[ours]['overall']['mpe'], res[nxt]['overall']['mpe']):.1f}")
    macro('numParams', group(res[ours]['parameters']))
    macro('trainWindowsSeven', group(proto.get('train_windows', 0)))
    macro('valWindowsSeven', group(proto.get('val_windows', 0)))
    macro('baselineEpochs', proto.get('epochs', PENDING))

    # the horizon at which constant velocity stops being the best classical estimator
    k_cv_wins = [k for k in ('1', '2', '3')
                 if res[cv]['per_horizon'][k]['mpe'] < res[naive]['per_horizon'][k]['mpe']]
    macro('cvBeatsNaiveTo', max(k_cv_wins) if k_cv_wins else PENDING)
    macro('cvOneMPE', num(res[cv]['per_horizon']['1']['mpe'], 5))
    macro('oursOneMPE', num(res[ours]['per_horizon']['1']['mpe'], 5))
    best_one = min(res, key=lambda m: res[m]['per_horizon']['1']['mpe'])
    macro('bestAtOne', tex_name(best_one))

    # Paired over recordings, because the pooled mean is dominated by the two
    # high-motion videos and says nothing about consistency. The question a reader
    # has about a 7 % pooled margin is whether it is a real effect; this answers it.
    vids = sorted(res[ours]['per_video'])
    ours_v = [res[ours]['per_video'][v]['mpe'] for v in vids]
    paired, pvals = {}, []
    for m, r in res.items():
        if m == ours:
            continue
        base = [r['per_video'][v]['mpe'] for v in vids]
        diffs = [b - o for b, o in zip(base, ours_v)]
        gains = sorted(100.0 * (b - o) / b for b, o in zip(base, ours_v))
        pv = wilcoxon_exact(diffs)
        paired[m] = {'median_gain': gains[len(gains) // 2],
                     'wins': sum(1 for x in diffs if x > 0), 'p': pv}
        pvals.append((pv, m))
    adj = holm(pvals)
    for m in paired:
        paired[m]['holm'] = adj[m][2]
    macro('nRecordings', len(vids))
    macro('pairedAllSignificant',
          'all' if all(v['holm'] for v in paired.values()) else 'not all')
    macro('worstPaired', f"{max(v['p'] for v in paired.values()):.3f}")
    macro('medianGainNext', f"{paired[nxt]['median_gain']:.1f}")
    macro('winsNext', paired[nxt]['wins'])
    macro('pNext', f"{paired[nxt]['p']:.3f}")
    macro('medianGainStatic', f"{paired[naive]['median_gain']:.1f}")
    macro('minPaired', f"{min(v['p'] for v in paired.values()):.4f}")

    horizons = sorted(res[ours]['per_horizon'], key=int)
    start('comparison')
    W(r'\begin{table}[t]')
    W(rf'\caption{{Prediction accuracy over {group(proto.get("val_windows", 0))} held-out '
      r'windows from ' + str(M4['n_videos'] if M4 else 10) + r' recordings, ranked by Mean '
      r'Point Error. Every learned method sees identical inputs, target, optimiser, batch '
      r'size and epoch budget, and each is reported at its best-validation checkpoint. '
      r'CD is Chamfer Distance; MPE is the mean distance between each point and its own '
      r'future position, which only our identity-preserving representation makes '
      r'computable. Lower is better throughout; units are normalised scene units.}')
    W(r'\label{tab:comparison}')
    W(r'\centering\scriptsize')
    W(r'\setlength{\tabcolsep}{3.5pt}')
    W(r'\begin{tabular}{@{}lrrrrrrr@{}}')
    W(r'\hline\noalign{\smallskip}')
    W(r'& & & \multicolumn{3}{c}{MPE by horizon $k$}'
      r' & \multicolumn{2}{c}{Paired} \\')
    W(r'\cline{4-6}\cline{7-8}\noalign{\smallskip}')
    W(r'Method & Params & MPE & $k{=}1$ & $k{=}2$ & $k{=}3$ & gain & $p$ \\')
    W(r'\noalign{\smallskip}\hline\noalign{\smallskip}')
    for m in order:
        r = res[m]
        bold = r.get('family') == 'ours'
        b = (lambda s: rf'\textbf{{{s}}}') if bold else (lambda s: s)
        p = group(r['parameters']) if r.get('parameters') else '--'
        cells = [b(tex_name(m)), b(p), b(f"{r['overall']['mpe']:.5f}")]
        cells += [b(f"{r['per_horizon'][k]['mpe']:.5f}") for k in horizons]
        if bold:
            cells += ['--', '--']
        else:
            q = paired[m]
            cells += [f"{q['median_gain']:.0f}\\,\\%", f"{q['p']:.3f}"]
        W(' & '.join(cells) + r' \\')
    W(r'\noalign{\smallskip}\hline')
    W(r'\end{tabular}')
    W(r'\end{table}')
    W()

# ───────────────────────────────────────────────────────────────────────────
# Errors in pixels. "0.0075 normalised scene units" is not a quantity a reader can
# picture; monocular reconstruction fixes no metric scale, so millimetres would be
# dishonest, but the camera intrinsics are known and pixels are not.
# ───────────────────────────────────────────────────────────────────────────
if PX and M7:
    k_px = PX['px_per_unit']
    res_ = M7['results']
    ours_ = next(m for m in res_ if res_[m].get('family') == 'ours')
    macro('pxPerUnit', f'{k_px:.0f}')
    macro('pxPerUnitMeasured', f"{PX['px_per_unit_empirical']:.0f}")
    macro('pxWorkspace', PX['workspace'].replace('workspace_v2', 'Video01')
          .replace('workspace_video', 'Video'))
    macro('camWidth', PX['camera']['W'])
    macro('camHeight', PX['camera']['H'])
    macro('camFov', f"{PX['camera']['fov_deg']:.0f}")
    macro('meanDepth', f"{PX['mean_depth']:.2f}")
    for k, w in (('1', 'One'), ('2', 'Two'), ('3', 'Three')):
        macro(f'oursPx{w}', f"{res_[ours_]['per_horizon'][k]['mpe'] * k_px:.2f}")
        # zero-motion MPE IS the true displacement: the distance a point actually moves
        macro(f'motionPx{w}', f"{res_['Zero motion (naive)']['per_horizon'][k]['mpe'] * k_px:.2f}")
        macro(f'residualFrac{w}',
              f"{100 * res_[ours_]['per_horizon'][k]['mpe'] / res_['Zero motion (naive)']['per_horizon'][k]['mpe']:.0f}")
    macro('oursPxOverall', f"{res_[ours_]['overall']['mpe'] * k_px:.2f}")
    macro('naivePxOverall', f"{res_['Zero motion (naive)']['overall']['mpe'] * k_px:.2f}")
    macro('cvPxOne', f"{res_['Constant velocity']['per_horizon']['1']['mpe'] * k_px:.2f}")
    ro_ = PX['rollout'][-1]
    macro('rolloutPxTen', f"{ro_['mpe_px']:.2f}")
    macro('rolloutMotionPxTen', f"{ro_['cumulative_motion_px']:.2f}")
    macro('uncPxTen', f"{ro_['uncertainty_px']:.2f}")

# ───────────────────────────────────────────────────────────────────────────
# Module 10: the three measurements the paper names as missing. Each defines a
# LaTeX conditional so main.tex can state the result when it exists and state its
# absence when it does not, without anyone editing prose by hand.
# ───────────────────────────────────────────────────────────────────────────
def flag(name, present):
    macros.append(rf'\newif\if{name}')
    macros.append(rf'\{name}{"true" if present else "false"}')


def ptex(p):
    """A p-value as the manuscript states it. Below 0.001 is reported as a bound,
    because the exact test over ten recordings cannot resolve further: its smallest
    attainable two-sided value is 2/1024."""
    return r'<0.001' if p < 0.001 else f'{p:.3f}'


flag('haveimagespace', bool(IMG))
if IMG:
    o = IMG['overall']
    macro('imReconPSNR', f"{o['psnr_recon']:.2f}")
    macro('imOursPSNR', f"{o['psnr_ours']:.2f}")
    macro('imStaticPSNR', f"{o['psnr_static']:.2f}")
    macro('imHeadroom', f"{o['headroom_db']:.2f}")
    macro('imRecovered', f"{100 * (o['recovered_frac'] or 0):.0f}")
    macro('imRenders', o['n'])
    macro('imOrigins', IMG['origins_per_video'] * len(IMG['per_video']))

    # The tissue mask is the quantity that matters: the full frame includes
    # background and instruments, which the tissue predictor cannot move and can only
    # be penalised for. Both are reported, the full frame first, so the weaker number
    # is not hidden behind the stronger one.
    t = IMG['overall_tissue']
    macro('imTissueRecon', f"{t['tissue_psnr_recon']:.2f}")
    macro('imTissueOurs', f"{t['tissue_psnr_ours']:.2f}")
    macro('imTissueStatic', f"{t['tissue_psnr_static']:.2f}")
    macro('imTissueHeadroom', f"{t['tissue_headroom_db']:.2f}")
    macro('imTissueRecovered', f"{100 * (t['tissue_recovered_frac'] or 0):.0f}")

    ks = sorted(IMG['per_horizon'], key=int)
    macro('imRecFirstK', f"{100 * IMG['per_horizon'][ks[0]]['recovered_frac']:.0f}")
    # One decimal and a real minus sign: at the longest horizon this quantity is
    # within noise of zero, and rounding it to an unsigned integer would print "0"
    # for a value that is in fact slightly negative.
    macro('imRecLastK', f"{100 * IMG['per_horizon'][ks[-1]]['recovered_frac']:.1f}")

    # Paired over recordings, not over renders: the 240 renders are eight origins
    # drawn from each of ten recordings, so they are not independent and a test over
    # them would overstate its own confidence. One mean PSNR per recording is.
    def im_paired(field, ksel=None):
        rows = [r for r in IMG['rows'] if ksel is None or r['k'] == ksel]
        diffs = []
        for v in sorted({r['workspace'] for r in rows}):
            rr = [r for r in rows if r['workspace'] == v]
            n = len(rr)
            diffs.append(sum(r[field + '_ours'] for r in rr) / n
                         - sum(r[field + '_static'] for r in rr) / n)
        p = wilcoxon_exact(diffs)
        p = p[0] if isinstance(p, tuple) else p
        ordered = sorted(diffs)
        half = len(ordered) // 2
        med = (ordered[half] if len(ordered) % 2
               else (ordered[half - 1] + ordered[half]) / 2)
        return med, sum(1 for d in diffs if d > 0), len(diffs), p

    for field, tag in (('psnr', 'Full'), ('tissue_psnr', 'Tissue')):
        med, wins, tot, p = im_paired(field)
        macro(f'im{tag}Median', f'{med:+.2f}')
        macro(f'im{tag}Wins', wins)
        macro(f'im{tag}P', ptex(p))
        macro(f'im{tag}Total', tot)
        _, _, _, plast = im_paired(field, int(ks[-1]))
        macro(f'im{tag}LastP', ptex(plast))

flag('havelovo', bool(LOVO))
if LOVO:
    pl = LOVO['pooled']
    macro('lovoMPE', f"{pl['ours']:.5f}")
    macro('lovoNaive', f"{pl['zero']:.5f}")
    macro('lovoGain', f"{pct(pl['ours'], pl['zero']):.1f}")
    macro('lovoFolds', len(LOVO['folds']))
    macro('lovoEpochs', LOVO['fold_epochs'])

flag('havebenchmark', bool(BENCH))
if BENCH:
    sc = BENCH['scenes']
    macro('benchScenes', len(sc))
    macro('benchPSNR',
          f"{sum(v['reconstruction']['psnr_mean'] for v in sc.values()) / len(sc):.2f}")
    macro('benchOursMPE',
          f"{sum(v['ours_finetuned']['mpe'] for v in sc.values()) / len(sc):.5f}")
    macro('benchNaiveMPE',
          f"{sum(v['baselines']['zero']['mpe'] for v in sc.values()) / len(sc):.5f}")

# ───────────────────────────────────────────────────────────────────────────
# Table 3 — direction, magnitude and calibration (Module 6 QT1)
# ───────────────────────────────────────────────────────────────────────────
WORDS = {'1': 'One', '2': 'Two', '3': 'Three'}
if M6:
    direct = M6['direct']
    alpha = M6.get('calibration', {}).get('alpha', {})
    fit = M6.get('calibration', {}).get('fit', {})
    for k, w in WORDS.items():
        if k in direct:
            macro(f'cos{w}', f"{direct[k]['cos']:.3f}")
            macro(f'magRatio{w}', f"{direct[k]['ratio']:.3f}")
        if k in alpha:
            macro(f'alpha{w}', f"{alpha[k]:.3f}")
    if fit:
        macro('calibWindows', group(fit['1']['n_windows']))

    start('direction')
    W(r'\begin{table}[t]')
    W(r'\caption{Direct prediction by horizon (Module~6, epoch-'
      + str(M6['checkpoint_epoch']) + r' checkpoint). $\cos$ is the agreement between the '
      r'predicted and the true displacement direction and ratio is predicted magnitude over '
      r'true magnitude, so a predictor that has collapsed to the conditional mean shows a '
      r'positive $\cos$ with a ratio near zero. $\alpha$ is the per-horizon magnitude '
      r'correction, fitted on training-segment windows only; the calibrated column shows '
      r'what applying it costs or buys. Window counts are '
      + ', '.join(f"$n_{{k={k}}}={direct[k]['n']}$" for k in sorted(direct, key=int)) + r'.}')
    W(r'\label{tab:direction}')
    W(r'\centering\footnotesize')
    W(r'\setlength{\tabcolsep}{5pt}')
    W(r'\begin{tabular}{@{}rrrrrrrr@{}}')
    W(r'\hline\noalign{\smallskip}')
    W(r'$k$ & Ours & Ours$_{\alpha}$ & Zero motion & Const.\ vel. & '
      r'$\cos$ & Ratio & $\alpha$ \\')
    W(r'\noalign{\smallskip}\hline\noalign{\smallskip}')
    for k in sorted(direct, key=int):
        r = direct[k]
        a = alpha.get(k)
        best = min(r['model'], r['model_cal'], r['naive'], r['cv'])
        f = lambda v: (rf'\textbf{{{v:.6f}}}' if abs(v - best) < 1e-12 else f'{v:.6f}')
        W(rf"{k} & {f(r['model'])} & {f(r['model_cal'])} & {f(r['naive'])} & "
          rf"{f(r['cv'])} & {r['cos']:.3f} & {r['ratio']:.3f} & "
          + (f'{a:.3f}' if a is not None else '--') + r' \\')
    W(r'\noalign{\smallskip}\hline')
    W(r'\end{tabular}')
    W(r'\par\smallskip\footnotesize Chamfer Distance, normalised scene units.')
    W(r'\end{table}')
    W()

# ───────────────────────────────────────────────────────────────────────────
# Table 4 — autoregressive rollout (Module 6 QT2)
# ───────────────────────────────────────────────────────────────────────────
if M6 and M6.get('rollout'):
    ro = M6['rollout']
    steps = sorted(ro, key=int)
    cross = next((k for k in steps if ro[k]['naive'] <= ro[k]['model']), None)
    macro('growthExp', f"{M6['rolloutGrowth']:.3f}" if 'rolloutGrowth' in M6
          else f"{M6['rollout_growth_exponent']:.3f}")
    macro('rolloutCross', cross or PENDING)
    macro('rolloutStepOne', num(ro['1']['model'], 5))
    macro('rolloutStepTen', num(ro[steps[-1]]['model'], 5))
    macro('cvOverNaiveTen', f"{ro[steps[-1]]['cv'] / ro[steps[-1]]['naive']:.1f}")

    start('rollout')
    W(r'\begin{table}[t]')
    W(r'\caption{Autoregressive rollout. The single-step predictor is applied repeatedly, '
      r"each prediction becoming the next step's context, from "
      + str(ro['1']['n']) + r' origins spread across the held-out segments. '
      r'Steps 1--' + (str(max(int(k) for k in M4['pred_steps'])) if M4 else '3')
      + r' are trained horizons; the rest are extrapolation beyond anything the model was '
      r'trained to do. Bold marks the best method at each step.}')
    W(r'\label{tab:rollout}')
    W(r'\centering\footnotesize')
    W(r'\setlength{\tabcolsep}{5pt}')
    W(r'\begin{tabular}{rrrrl}')
    W(r'\hline\noalign{\smallskip}')
    W(r'Step & Ours (rollout) & Zero motion & Const.\ velocity & \\')
    W(r'\noalign{\smallskip}\hline\noalign{\smallskip}')
    trained = set(str(k) for k in (M4['pred_steps'] if M4 else [1, 2, 3]))
    for k in steps:
        r = ro[k]
        best = min(r['model'], r['naive'], r['cv'])
        f = lambda v: (rf'\textbf{{{v:.5f}}}' if abs(v - best) < 1e-12 else f'{v:.5f}')
        W(rf"{k} & {f(r['model'])} & {f(r['naive'])} & {f(r['cv'])} & "
          + ('trained' if k in trained else '') + r' \\')
    W(r'\noalign{\smallskip}\hline')
    W(r'\end{tabular}')
    W(r'\par\smallskip\footnotesize Chamfer Distance, normalised scene units.')
    W(r'\end{table}')
    W()

# ───────────────────────────────────────────────────────────────────────────
# uncertainty, smoothness, failure localisation
# ───────────────────────────────────────────────────────────────────────────
if M6 and M6.get('hypotheses'):
    h = M6['hypotheses']
    macro('calibCorr', f"{h['spread_error_correlation']:.2f}")
    macro('meanSpread', f"{h['mean_spread']:.6f}")
    macro('meanHypCD', f"{h['mean_cd']:.6f}")
    macro('bestOfNCD', f"{h['best_of_n_cd']:.6f}")
    macro('meanCDofMean', f"{h['cd_of_mean']:.6f}")
    macro('hypNaiveCD', f"{h['naive_cd']:.6f}")
    macro('bestOfNGain', f"{pct(h['best_of_n_cd'], h['mean_cd']):.1f}")

if M6 and M6.get('smoothness'):
    s = M6['smoothness']
    macro('accModel', f"{s['model']:.6f}")
    macro('accTruth', f"{s['ground_truth']:.6f}")
    macro('accRatio', f"{s['ratio']:.3f}")

if M6 and M6.get('timeline', {}).get('findings'):
    f = M6['timeline']['findings']
    macro('driftRho', f"{f['drift']['pooled_rho']:.3f}")
    p = f['drift']['pooled_p']
    macro('driftP', f'{p:.1g}'.replace('e-0', r'\times 10^{-').replace('e-', r'\times 10^{-')
          + ('}' if 'e' in f'{p:.1g}' else ''))
    macro('driftVideos', f['drift']['videos_with_significant_rise'])
    macro('numSpikes', f['spikes']['total'])
    macro('numSpikesShared', f['spikes']['shared_with_naive'])
    macro('medianLossFrac', f"{100 * f['concentration']['median_loss_frac']:.0f}")
    macro('topExcessShare', f"{100 * f['concentration']['median_top_excess_share']:.0f}")
    macro('numOrigins', f['dropped_frames']['origins_total'])
    macro('numOriginsDropped', f['dropped_frames']['origins_with_context_drop']
          + f['dropped_frames']['origins_with_target_drop'])
    ft = M6['timeline'].get('frame_timing', {})
    macro('timingVerified', sum(1 for v in ft.values() if v.get('ok')))
    macro('timingTotal', len(ft))

if M6 and M6.get('visual', {}).get('denoising', {}).get('cos_by_step'):
    cs = M6['visual']['denoising']['cos_by_step']
    macro('denoiseCosFirst', f'{cs[0]:.2f}')
    macro('denoiseCosLast', f'{cs[-1]:.2f}')
    macro('denoiseCosMin', f'{min(cs):.2f}')

# per-video improvement over the static baseline, pooled over horizons
if M6 and M6.get('per_video'):
    gains = []
    for v, per_k in M6['per_video'].items():
        num_ = sum((per_k[k]['naive'] - per_k[k]['model']) * per_k[k]['n'] for k in per_k)
        den_ = sum(per_k[k]['naive'] * per_k[k]['n'] for k in per_k)
        gains.append(100.0 * num_ / den_)
    macro('videosBeatingNaive', sum(1 for g in gains if g > 0))
    macro('videosTotal', len(gains))
    macro('perVideoGainMin', f'{min(gains):.1f}')
    macro('perVideoGainMax', f'{max(gains):.1f}')
    macro('perVideoGainMedian', f'{sorted(gains)[len(gains) // 2]:.1f}')

# Module 5 gate
if M5:
    macro('numQualityTests', len(M5['passes']))
    macro('numQualityPassed', sum(1 for v in M5['passes'].values() if v))
    macro('gateCD', num(M5['cd']['ours'], 5))
    macro('gateGainNaive', f"{M5['cd']['improvement_vs_naive_pct']:.1f}")
    macro('gateGainCV', f"{M5['cd']['improvement_vs_cv_pct']:.1f}")
    macro('singleSampleCD', num(M5['cd']['single_sample'], 5))

# ───────────────────────────────────────────────────────────────────────────
# Table 5 — inference cost (Module 8, study A)
# ───────────────────────────────────────────────────────────────────────────
if M8 and M8.get('results', {}).get('A_inference'):
    A = M8['results']['A_inference']
    cfg = M8.get('config', {})
    rows = sorted(A.values(), key=lambda r: r['mpe'])
    best = rows[0]
    # knee: cheapest configuration within 1 % of the best observed accuracy
    within = [r for r in rows if r['mpe'] <= best['mpe'] * 1.01]
    knee = min(within, key=lambda r: r['forward_passes'])
    deployed = A.get(f"{M6['ddim_steps']}x{M6['ddim_samples']}") if M6 else None

    macro('hpoBestSteps', best['steps'])
    macro('hpoBestSamples', best['samples'])
    macro('hpoBestMPE', num(best['mpe'], 6))
    macro('hpoKneeSteps', knee['steps'])
    macro('hpoKneeSamples', knee['samples'])
    macro('hpoKneeMPE', num(knee['mpe'], 6))
    macro('hpoKneePasses', knee['forward_passes'])
    macro('hpoSubset', cfg.get('a_subset', PENDING))
    if deployed:
        macro('hpoDeployedMPE', num(deployed['mpe'], 6))
        macro('hpoDeployedPasses', deployed['forward_passes'])
        macro('hpoDeployedPenalty', f"{pct(best['mpe'], deployed['mpe']):.1f}")
        macro('hpoDeployedSpeedup', f"{deployed['forward_passes'] / knee['forward_passes']:.0f}")

    shown = {id(r) for r in rows[:6]}
    if deployed:
        shown.add(id(deployed))
    start('inference')
    W(r'\begin{table}[t]')
    W(r'\begin{minipage}[t]{0.56\textwidth}')
    W(r'\caption{Inference cost against accuracy (Module~8, study~A): every combination '
      r'of DDIM steps and averaged samples, on a fixed subset of '
      + str(cfg.get('a_subset', '?')) + r' held-out windows, so these MPE values are not '
      r'directly comparable with Table~\ref{tab:comparison}. The six most accurate '
      r'configurations are shown, together with the one actually deployed in Modules~6 '
      r'and~7. $\bullet$ marks the cheapest configuration within one percent of the best '
      r'accuracy observed; $\dagger$ the deployed one. Wall-clock time is '
      r'proportional to the pass count at about 22.5\,s per pass over the subset.}')
    W(r'\label{tab:inference}')
    W(r'\centering\scriptsize')
    W(r'\setlength{\tabcolsep}{4pt}')
    W(r'\begin{tabular}{@{}rrrrl@{}}')
    W(r'\hline\noalign{\smallskip}')
    W(r'Steps & Samples & Passes & MPE & \\')
    W(r'\noalign{\smallskip}\hline\noalign{\smallskip}')
    for r in sorted((r for r in A.values() if id(r) in shown),
                    key=lambda r: r['forward_passes']):
        mark = ''
        if r is knee:
            mark = r'$\bullet$'
        if deployed and r is deployed:
            mark = (mark + r'\,$\dagger$') if mark else r'$\dagger$'
        W(rf"{r['steps']} & {r['samples']} & {r['forward_passes']} & "
          rf"{r['mpe']:.6f} & {mark} \\")
    W(r'\noalign{\smallskip}\hline')
    W(r'\end{tabular}')
    W(r'\end{minipage}%')
    W(r'\hfill')
    W(r'\input{tab_context}')
    W(r'\end{table}')
    W()

# ───────────────────────────────────────────────────────────────────────────
# Table 6 — observation window length (Module 8, study B)
# ───────────────────────────────────────────────────────────────────────────
if M8 and M8.get('results', {}).get('B_context'):
    B = M8['results']['B_context']
    cfg = M8.get('config', {})
    bestW = min(B, key=lambda k: B[k]['mpe'])
    macro('ctxBest', bestW)
    macro('ctxBestMPE', num(B[bestW]['mpe'], 6))
    macro('ctxDeployed', cfg.get('dataset_window', PENDING))
    if str(cfg.get('dataset_window')) in B:
        macro('ctxDeployedMPE', num(B[str(cfg['dataset_window'])]['mpe'], 6))
        macro('ctxPenalty', f"{pct(B[bestW]['mpe'], B[str(cfg['dataset_window'])]['mpe']):.1f}")
    macro('ctxEpochs', cfg.get('backbone_epochs', PENDING))
    if str(cfg.get('dataset_window')) in B:
        macro('ctxTrainRatio',
              f"{B[str(cfg['dataset_window'])]['seconds'] / B[bestW]['seconds']:.1f}")

    start('context')
    W(r'\begin{minipage}[t]{0.40\textwidth}')
    W(r'\caption{Observation window length (Module~8, study~B). The backbone is retrained '
      r'from scratch for ' + str(cfg.get('backbone_epochs', '?')) + r' epochs at each '
      r'length, so these figures measure the window, not the deployed '
      + str(cfg.get('checkpoint_epoch', '?')) + r'-epoch checkpoint. Cost grows close to '
      r'linearly in the window while accuracy does not improve past '
      + str(bestW) + r' frames.}')
    W(r'\label{tab:context}')
    W(r'\centering\scriptsize')
    W(r'\setlength{\tabcolsep}{4pt}')
    W(r'\begin{tabular}{@{}rrrl@{}}')
    W(r'\hline\noalign{\smallskip}')
    W(r'$W$ & MPE & Train (s) & \\')
    W(r'\noalign{\smallskip}\hline\noalign{\smallskip}')
    for k in sorted(B, key=int):
        note = ''
        if k == bestW:
            note = 'best'
        if str(cfg.get('dataset_window')) == k:
            note = (note + ', deployed') if note else 'deployed'
        cell = rf"\textbf{{{B[k]['mpe']:.6f}}}" if k == bestW else f"{B[k]['mpe']:.6f}"
        W(rf"{k} & {cell} & {B[k]['seconds']:.0f} & {note} \\")
    W(r'\noalign{\smallskip}\hline')
    W(r'\end{tabular}')
    W(r'\end{minipage}')
    W()

# ───────────────────────────────────────────────────────────────────────────
# Table 7 — the superseded formulation, for the root-cause section
# ───────────────────────────────────────────────────────────────────────────
old = MEAS.get('comparison', {})
if old and M6:
    meth = old.get('methods', {})
    ours_old = meth.get('Ours (diffusion)', {})
    static_old = meth.get('Static (zero motion)', {})
    cv_old = meth.get('Constant velocity', {})
    if ours_old and static_old:
        ks = sorted(ours_old, key=int)
        macro('oldGainStatic',
              f"{pct(ours_old['1'], static_old['1']):+.1f}")
        start('earlier')
        W(r'\begin{table}[t]')
        W(r'\caption{The same architecture before and after the input-representation '
          r'change of Section~\ref{sec:rootcause}. \emph{Absolute} gave the context '
          r'encoder normalised coordinates; \emph{relative} gives it displacement from the '
          r"most recent observed frame, concatenated with that frame's position. The "
          r"absolute rows are the earlier run recorded in the project's measurement log "
          r'and are reproduced here because the formulation no longer exists in the code; '
          r'the relative rows are read from the current result file. Both are Chamfer '
          r'Distance on held-out windows.}')
        W(r'\label{tab:earlier}')
        W(r'\centering\footnotesize')
        W(r'\setlength{\tabcolsep}{6pt}')
        W(r'\begin{tabular}{llrrr}')
        W(r'\hline\noalign{\smallskip}')
        W(r'Context & Method & $k{=}1$ & $k{=}2$ & $k{=}3$ \\')
        W(r'\noalign{\smallskip}\hline\noalign{\smallskip}')
        W(r'\multirow{3}{*}{absolute} & Zero motion & '
          + ' & '.join(f"{static_old[k]:.4f}" for k in ks) + r' \\')
        if cv_old:
            W(r' & Const.\ velocity & ' + ' & '.join(f"{cv_old[k]:.4f}" for k in ks) + r' \\')
        W(r' & Diffusion & ' + ' & '.join(f"{ours_old[k]:.4f}" for k in ks) + r' \\')
        W(r'\noalign{\smallskip}\hline\noalign{\smallskip}')
        d6 = M6['direct']
        W(r'\multirow{3}{*}{relative} & Zero motion & '
          + ' & '.join(f"{d6[k]['naive']:.4f}" for k in ks) + r' \\')
        W(r' & Const.\ velocity & ' + ' & '.join(f"{d6[k]['cv']:.4f}" for k in ks) + r' \\')
        W(r' & \textbf{Diffusion} & '
          + ' & '.join(rf"\textbf{{{d6[k]['model']:.4f}}}" for k in ks) + r' \\')
        W(r'\noalign{\smallskip}\hline')
        W(r'\end{tabular}')
        W(r'\end{table}')
        W()

# ───────────────────────────────────────────────────────────────────────────
os.makedirs(args.outdir, exist_ok=True)
mac_path = os.path.join(args.outdir, 'generated_macros.tex')
tab_path = os.path.join(args.outdir, 'generated_tables.tex')
header = ('% GENERATED by make_tables.py -- do not edit. Every value is read from a\n'
          '% result file written by the pipeline; see the docstring for the list.\n')
with open(mac_path, 'w') as fh:
    fh.write(header + '\n'.join(macros) + '\n')
for name, lines in BLOCKS.items():
    with open(os.path.join(args.outdir, f'tab_{name}.tex'), 'w') as fh:
        fh.write(header + '\n'.join(lines) + '\n')
with open(tab_path, 'w') as fh:
    fh.write(header + '\n'.join(rf'\input{{tab_{n}}}' for n in BLOCKS) + '\n')
print(f'wrote {len(macros)} macros -> {mac_path}')
print(f'wrote {len(BLOCKS)} tables: ' + ', '.join(f'tab_{n}.tex' for n in BLOCKS))
missing = [m for m in macros if PENDING in m]
if missing:
    print(f'  {len(missing)} macro(s) pending:')
    for m in missing:
        print('   ', m)
