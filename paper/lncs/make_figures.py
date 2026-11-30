#!/usr/bin/env python3
"""Render the manuscript's result figures from the pipeline's own JSON.

The figures the pipeline writes to Drive are sized for a notebook: a 22-inch-wide
canvas with 10 pt labels. Scaled into a 12.2 cm LNCS column they come out at about
2 pt, which is not readable in print. These are redrawn from the same numbers at the
size they will actually be printed, as vector PDF, with text that survives the
journal's own downscaling.

Nothing here recomputes a result. Every value plotted is read from
results/module6_metrics.json and results/module7_comparison.json.

Usage:  python3 make_figures.py [--results ../../results] [--outdir figures]
"""
import argparse
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

AP = argparse.ArgumentParser()
HERE = os.path.dirname(os.path.abspath(__file__))
AP.add_argument('--results', default=os.path.join(HERE, '..', '..', 'results'))
AP.add_argument('--outdir', default=os.path.join(HERE, 'figures'))
args = AP.parse_args()

M6 = json.load(open(os.path.join(args.results, 'module6_metrics.json')))
M7 = json.load(open(os.path.join(args.results, 'module7_comparison.json')))

# LNCS text width is 12.2 cm = 4.80 in. Draw at exactly that so nothing is rescaled.
CM = 1 / 2.54
WIDTH = 12.2 * CM

plt.rcParams.update({
    'font.size': 7,
    'axes.titlesize': 7.5,
    'axes.labelsize': 7,
    'xtick.labelsize': 6.5,
    'ytick.labelsize': 6.5,
    'legend.fontsize': 6.5,
    'axes.linewidth': 0.6,
    'xtick.major.width': 0.6,
    'ytick.major.width': 0.6,
    'lines.linewidth': 1.1,
    'lines.markersize': 3,
    'grid.linewidth': 0.4,
    'figure.dpi': 200,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.01,
    'pdf.fonttype': 42,
})

OURS = '#C62828'      # the model, and only the model
NAIVE = '#546E7A'
CV = '#1565C0'


def finish(ax, title, xlabel, ylabel):
    ax.set_title(title, pad=3)
    ax.set_xlabel(xlabel, labelpad=1.5)
    ax.set_ylabel(ylabel, labelpad=1.5)
    ax.grid(alpha=0.25, linewidth=0.4)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)


# ───────────────────────────────────────────────────────────────────────────
# Figure: rollout, per-recording gain, uncertainty growth
# ───────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(WIDTH, WIDTH / 3.05))

# (a) autoregressive rollout, with the crossover marked -- the paper's central caveat
ro = M6['rollout']
steps = sorted(ro, key=int)
x = [int(k) for k in steps]
ax = axes[0]
ax.plot(x, [ro[k]['model'] for k in steps], 'o-', color=OURS, label='ours')
ax.plot(x, [ro[k]['naive'] for k in steps], 's--', color=NAIVE, label='zero motion')
ax.plot(x, [ro[k]['cv'] for k in steps], '^--', color=CV, label='const. velocity')
cross = next((int(k) for k in steps if ro[k]['naive'] <= ro[k]['model']), None)
if cross:
    ax.axvline(cross, color='black', linewidth=0.6, linestyle=':')
    ax.annotate(f'zero motion\nahead from {cross}', xy=(cross, ro[str(cross)]['naive']),
                xytext=(cross + 0.4, ro[steps[-1]]['naive'] * 0.42),
                fontsize=6, color='black',
                arrowprops=dict(arrowstyle='-', linewidth=0.5, color='black'))
trained = [int(k) for k in M6['pred_steps']]
ax.axvspan(min(trained) - 0.4, max(trained) + 0.4, color='#2E7D32', alpha=0.07,
           label='trained horizons')
finish(ax, '(a) Autoregressive rollout', 'rollout step', 'Chamfer Distance')
ax.legend(frameon=False, loc='upper left', handlelength=1.4, borderpad=0.1)

# (b) improvement over the static baseline, per recording, pooled over horizons
ax = axes[1]
labels, gains = [], []
for v, per_k in M6['per_video'].items():
    num = sum((per_k[k]['naive'] - per_k[k]['model']) * per_k[k]['n'] for k in per_k)
    den = sum(per_k[k]['naive'] * per_k[k]['n'] for k in per_k)
    labels.append(v.replace('workspace_video', 'V').replace('workspace_v2', 'V1'))
    gains.append(100 * num / den)
order = sorted(range(len(gains)), key=lambda i: gains[i])
ax.barh([labels[i] for i in order], [gains[i] for i in order],
        color=OURS, height=0.72)
ax.axvline(0, color='black', linewidth=0.6)
finish(ax, '(b) Gain over zero motion', '% better than zero motion', '')
ax.tick_params(axis='y', length=0)

# (c) predictive uncertainty against horizon -- the quantity Section 5.6 calibrates
ax = axes[2]
unc = M6['visual']['forecast']['mean_uncertainty_by_step']
ax.plot(range(1, len(unc) + 1), unc, 'o-', color='#6A1B9A')
ax.annotate(f"$r={M6['hypotheses']['spread_error_correlation']:.2f}$ with\nrealised error",
            xy=(0.04, 0.86), xycoords='axes fraction', fontsize=6.5)
finish(ax, '(c) Predicted uncertainty', 'steps ahead', 'mean per-point spread')

fig.tight_layout(pad=0.3, w_pad=1.1)
out = os.path.join(args.outdir, 'analysis.pdf')
fig.savefig(out)
print('wrote', out)

# ───────────────────────────────────────────────────────────────────────────
# Figure: accuracy against horizon and against model size, over all 11 methods
# ───────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(WIDTH, WIDTH / 2.55))
res = M7['results']
ours_key = next(m for m in res if res[m].get('family') == 'ours')
horizons = sorted(res[ours_key]['per_horizon'], key=int)
hx = [int(k) for k in horizons]

ax = axes[0]
for m, r in sorted(res.items(), key=lambda kv: kv[1]['overall']['mpe']):
    is_ours = r.get('family') == 'ours'
    is_cv = m == 'Constant velocity'
    ax.plot(hx, [r['per_horizon'][k]['mpe'] for k in horizons],
            'o-' if is_ours else ('^--' if is_cv else '-'),
            color=OURS if is_ours else (CV if is_cv else '#90A4AE'),
            linewidth=1.6 if (is_ours or is_cv) else 0.7,
            alpha=1.0 if (is_ours or is_cv) else 0.6,
            zorder=4 if is_ours else (3 if is_cv else 1))
ax.plot([], [], 'o-', color=OURS, label='ours')
ax.plot([], [], '^--', color=CV, label='constant velocity')
ax.plot([], [], '-', color='#90A4AE', label='nine other baselines')
ax.set_ylim(0.0015, 0.0265)
ax.set_xticks(hx)
finish(ax, '(a) Accuracy against horizon', 'horizon $k$ (frames)', 'Mean Point Error')
ax.legend(frameon=False, loc='upper left', handlelength=1.4, borderpad=0.1)

ax = axes[1]
for m, r in res.items():
    if not r.get('parameters'):
        continue
    is_ours = r.get('family') == 'ours'
    ax.scatter(r['parameters'], r['overall']['mpe'], s=16 if is_ours else 10,
               color=OURS if is_ours else '#78909C', zorder=3 if is_ours else 2)
    short = (m.replace(' regressor', '').replace(' (per-point)', '')
              .replace(' [base paper]', '').replace(' (determ.)', '')
              .replace('— diffusion', '(diffusion)'))
    offsets = {'MLP': (4, -7), 'GRU': (3, 4), 'LSTM': (4, -8),
               'PointLSTM': (4, 4), 'Transformer': (-6, -9),
               'Ours (diffusion)': (-6, 7)}
    dx, dy = offsets.get(short, (3, 3))
    ax.annotate(short, (r['parameters'], r['overall']['mpe']),
                textcoords='offset points', xytext=(dx, dy), fontsize=5.8,
                ha='right' if dx < 0 else 'left',
                color=OURS if is_ours else '#455A64')
ax.axhline(res['Zero motion (naive)']['overall']['mpe'], color='black',
           linewidth=0.6, linestyle='--')
ax.annotate('zero motion baseline', xy=(0.02, 0.885), xycoords='axes fraction',
            fontsize=6)
ax.set_xscale('log')
ax.set_xlim(1e5, 5e7)
finish(ax, '(b) Accuracy against model size', 'parameters', 'Mean Point Error')

fig.tight_layout(pad=0.3, w_pad=1.4)
out = os.path.join(args.outdir, 'comparison.pdf')
fig.savefig(out)
print('wrote', out)


# ───────────────────────────────────────────────────────────────────────────
# Figure: where the error is -- the drift away from the training split, and how
# concentrated each recording's excess error is. The notebook's own version of
# this plot is 2078 px wide, which is 2 pt type once it is scaled into an LNCS
# column, so it is redrawn here at the printed size.
# ───────────────────────────────────────────────────────────────────────────
import math

TL = M6['timeline']
fig, axes = plt.subplots(1, 2, figsize=(WIDTH, WIDTH / 2.7))

ax = axes[0]
xs_all, ys_all = [], []
cmap = plt.get_cmap('tab10')
for i, (v, d) in enumerate(TL['videos'].items()):
    split = d['split_frame']
    xs = [t - split for t in d['t']]
    ys = [math.log(m / n) for m, n in zip(d['model'], d['naive']) if n > 0]
    xs, ys = xs[:len(ys)], ys
    ax.scatter(xs, ys, s=2.2, color=cmap(i % 10), alpha=0.65, linewidths=0)
    xs_all += xs
    ys_all += ys
# least-squares trend over the pooled points, drawn only to show the sign
n = len(xs_all)
mx, my = sum(xs_all) / n, sum(ys_all) / n
sxy = sum((a - mx) * (b - my) for a, b in zip(xs_all, ys_all))
sxx = sum((a - mx) ** 2 for a in xs_all)
slope = sxy / sxx
ax.plot([min(xs_all), max(xs_all)],
        [my + slope * (min(xs_all) - mx), my + slope * (max(xs_all) - mx)],
        color='black', linewidth=1.1)
ax.axhline(0, color='black', linewidth=0.5, linestyle='--')
f = TL['findings']['drift']
ax.annotate(rf"$\rho={f['pooled_rho']:.2f}$, $p={f['pooled_p']:.0e}$",
            xy=(0.03, 0.05), xycoords='axes fraction', fontsize=6.5)
finish(ax, '(a) Error drifts away from training', 'frames past the train/held-out split',
       r'$\log$(ours / zero motion)')

ax = axes[1]
labels = [v.replace('workspace_video', 'V').replace('workspace_v2', 'V1')
          for v in TL['videos']]
top = [100 * d['excess_share_top'] for d in TL['videos'].values()]
loss = [100 * d['loss_frac'] for d in TL['videos'].values()]
y = range(len(labels))
ax.barh([i + 0.2 for i in y], top, height=0.38, color=OURS, label="excess error in worst 10% of origins")
ax.barh([i - 0.2 for i in y], loss, height=0.38, color='#B0BEC5', label="origins losing to zero motion")
ax.set_yticks(list(y))
ax.set_yticklabels(labels)
ax.axvline(50, color='black', linewidth=0.5, linestyle=':')
finish(ax, '(b) Bad everywhere, or bad in bursts?', '%', '')
ax.tick_params(axis='y', length=0)
ax.legend(frameon=False, loc='lower left', handlelength=1.2, borderpad=0.1,
          fontsize=5.8)

fig.tight_layout(pad=0.3, w_pad=1.2)
out = os.path.join(args.outdir, 'timeline.pdf')
fig.savefig(out)
print('wrote', out)
