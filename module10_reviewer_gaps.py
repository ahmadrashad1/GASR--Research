#!/usr/bin/env python3
# ════════════════════════════════════════════════════════════════════════════
# MODULE 10 — the three measurements the paper is missing
#
# Everything the LNCS manuscript can state without a GPU, it already states. These
# three need one. Each is an independent cell: run STUDY A, B or C alone, in any
# order, and each writes its own JSON that paper/lncs/make_tables.py picks up on the
# next build. Nothing here retrains the predictor.
#
#   STUDY A — image-space evaluation      ~20 min   RUNNABLE. Calls Module 6's own
#                                                   functions by their real names.
#   STUDY B — leave-one-recording-out      ~3 h     RUNNABLE. Calls Module 5's own
#                                                   objective, schedule and sampler;
#                                                   run it in Module 5's runtime.
#   STUDY C — public benchmark (EndoNeRF)  ~4 h     SCAFFOLD. Protocol and output
#                                                   schema; needs wiring (see it).
#
# WHY A IS FIRST. The paper's supervision target is the reconstruction's own
# trajectory, so a reviewer can argue the model has learned to forecast the
# deformation network's artefacts rather than tissue. Section "What the supervision
# target is, and is not" concedes this and names the measurement that settles it:
# render the predicted geometry and compare the rendered frame against the real
# future frame. That path touches the reconstruction only through the renderer, never
# through the target. It is also the cheapest of the three. Run it first.
#
# USAGE IN COLAB. Paste this whole file into a cell, below the Module 6 setup cells so
# that DRIVE_BASE, videos, BUNDLE and the rest already exist. It prints a menu rather
# than running anything. Then, in the next cell:
#
#     run("A")      execute study A in this runtime
#     show("A")     print its source instead, to paste as an editable cell
#
# From a shell it still works the old way: python3 module10_reviewer_gaps.py A
# ════════════════════════════════════════════════════════════════════════════

# ════════════════════════════════════════════════════════════════════════════
# STUDY A — IMAGE-SPACE EVALUATION
# ════════════════════════════════════════════════════════════════════════════
STUDY_A = r"""
# ── Module 10, study A: does the predicted geometry look like the real future? ──
#
# Paste BELOW the Module 6 cells, in the same runtime. It calls Module 6's own
# functions by their real names -- load_scene, scene_at, render_rgb,
# propagate_motion, predict_direct, psnr_u8, videos, BUNDLE, DRIVE_BASE -- and
# defines nothing of its own except the frame reader, which Module 6 keeps nested
# inside its visual section where a later cell cannot reach it.
#
# Module 6 already computes psnr_pred / psnr_naive / psnr_recon. It does so for ONE
# origin of ONE recording, inside the figure code, and only when gsplat is present.
# That is an illustration, not a measurement. This turns it into one: many origins,
# every recording, scored and aggregated.
#
# WHAT IT ANSWERS. The paper's supervision target is the reconstruction's own
# trajectory, so a reviewer can say the model learned the deformation network rather
# than the tissue. Rendering touches the reconstruction only through the renderer,
# never through the target, so if the improvement survives rendering against the REAL
# frame, that objection is answered with a number.
import os, glob, json, math, time
import numpy as np, torch, cv2

try:
    import gsplat  # noqa: F401
except ImportError:
    raise RuntimeError(
        "gsplat is not installed. Run  pip install gsplat  in a cell above and "
        "restart nothing -- then re-run this one. Without it the paper keeps the gap "
        "it names in Section 'What the supervision target is, and is not'.")

OUT           = f"{DRIVE_BASE}/module10/module10_imagespace.json"
HORIZONS      = [1, 2, 3]   # the trained horizons; k>3 would use untrained embeddings
ORIGINS_PER_V = 8           # held-out origins per recording, evenly spread
os.makedirs(os.path.dirname(OUT), exist_ok=True)

rows, skipped = [], {}
t_start = time.time()
for vid in videos:
    ws, n_frames = vid["workspace"], vid["n_frames"]

    scene = load_scene(ws)
    if scene is None:
        skipped[ws] = "no 4dgs_v4.pth checkpoint on Drive"; print(f"  skip {ws}: {skipped[ws]}"); continue

    # Frames, paired 1:1 with trajectory indices exactly as Module 2 and Module 6 do.
    frame_paths = sorted(glob.glob(f"{DRIVE_BASE}/{ws}/frames/*.png"))
    if len(frame_paths) != n_frames:
        skipped[ws] = f"{len(frame_paths)} frame PNGs for {n_frames} trajectory frames"
        print(f"  skip {ws}: {skipped[ws]} -- refusing to pair them"); continue

    cam = json.load(open(f"{DRIVE_BASE}/{ws}/camera_meta.json"))
    H, W = int(cam["H"]), int(cam["W"])
    K_t = torch.tensor([[cam["fx"], 0, cam["cx"]], [0, cam["fy"], cam["cy"]], [0, 0, 1]],
                       device=DEVICE, dtype=torch.float32)

    def read(fi):
        img = cv2.imread(frame_paths[fi])
        if img is None: return None
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img if img.shape[:2] == (H, W) else cv2.resize(img, (W, H))

    def mask_of(fi):
        stem = os.path.splitext(os.path.basename(frame_paths[fi]))[0]
        m = cv2.imread(f"{DRIVE_BASE}/{ws}/masks/{stem}.png", cv2.IMREAD_GRAYSCALE)
        if m is None: return None
        if m.shape != (H, W):
            m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
        return m < 127                      # Module 1 paints instruments white

    tn, dn, scl = vid["traj_n"], vid["disp_norm"], vid["scl"]
    anc_idx = torch.as_tensor(vid["anc"], device=DEVICE)

    lo = max(WINDOW_SIZE, vid["split_frame"])
    hi = n_frames - max(HORIZONS)
    if hi <= lo:
        skipped[ws] = "held-out tail shorter than the horizon"; print(f"  skip {ws}: {skipped[ws]}"); continue
    origins = np.unique(np.linspace(lo, hi - 1, ORIGINS_PER_V).astype(int))

    for t in origins:
        ctx = tn[t - WINDOW_SIZE:t][None]                     # (1, W, N, 3)
        m_b, s_b, q_b = scene_at(scene, t - 1, n_frames)      # last observed frame
        static_r = render_rgb(m_b, s_b, q_b, scene, K_t, H, W)
        last_n = tn[t - 1]

        for k in HORIZONS:
            fi = t + k - 1
            actual = read(fi)
            if actual is None: continue
            msk = mask_of(fi)

            pred_n = predict_direct(ctx, k, disp_norm=dn)[0]  # (N, 3) normalised
            delta_w = ((pred_n - last_n) * scl).to(m_b.dtype)
            pred_means = m_b + propagate_motion(m_b[anc_idx], delta_w, m_b)
            pred_r = render_rgb(pred_means, s_b, q_b, scene, K_t, H, W)

            m_o, s_o, q_o = scene_at(scene, fi, n_frames)     # the reconstruction itself
            recon_r = render_rgb(m_o, s_o, q_o, scene, K_t, H, W)

            r = {"workspace": ws, "t": int(t), "k": int(k)}
            for name, img in (("recon", recon_r), ("ours", pred_r), ("static", static_r)):
                r[f"psnr_{name}"] = float(psnr_u8(img, actual))
                if msk is not None:
                    r[f"tissue_psnr_{name}"] = float(psnr_u8(img, actual, msk))
            rows.append(r)
    print(f"  {ws}: {len(origins) * len(HORIZONS)} renders  "
          f"({time.time() - t_start:.0f}s elapsed)")

if not rows:
    raise RuntimeError(f"nothing rendered. Skipped: {skipped}")

def agg(sel, prefix=""):
    out = {"n": len(sel)}
    for name in ("recon", "ours", "static"):
        key = f"{prefix}psnr_{name}"
        vals = [r[key] for r in sel if key in r]
        out[key] = float(np.mean(vals)) if vals else None
    head = (out[f"{prefix}psnr_recon"] - out[f"{prefix}psnr_static"]
            if out[f"{prefix}psnr_recon"] is not None else None)
    out[f"{prefix}headroom_db"] = head
    # The one number the paper quotes: of the PSNR the reconstruction gains over
    # assuming nothing moved, how much does the prediction actually recover?
    out[f"{prefix}recovered_frac"] = (
        (out[f"{prefix}psnr_ours"] - out[f"{prefix}psnr_static"]) / head
        if head and abs(head) > 1e-9 else None)
    return out

has_mask = any("tissue_psnr_ours" in r for r in rows)
report = {
    "_README": ("Image-space evaluation (Module 10, study A). Renders the predicted "
                "geometry and compares it with the REAL future frame, so it depends "
                "on the reconstruction only through the renderer and not through the "
                "supervision target. recovered_frac is the share of the "
                "reconstruction-minus-static PSNR headroom the prediction recovers."),
    "horizons": HORIZONS, "origins_per_video": ORIGINS_PER_V,
    "checkpoint_epoch": BUNDLE.get("epoch"), "ddim_steps": DDIM_STEPS,
    "ddim_samples": DDIM_SAMPLES, "skipped": skipped,
    "overall": agg(rows),
    "per_horizon": {str(k): agg([r for r in rows if r["k"] == k]) for k in HORIZONS},
    "per_video": {ws: agg([r for r in rows if r["workspace"] == ws])
                  for ws in sorted({r["workspace"] for r in rows})},
    "rows": rows,
}
if has_mask:
    tr = [r for r in rows if "tissue_psnr_ours" in r]
    report["overall_tissue"] = agg(tr, "tissue_")
json.dump(report, open(OUT, "w"), indent=1)

o = report["overall"]
print(f"\n  {o['n']} renders over {len(report['per_video'])} recordings")
print(f"  reconstruction {o['psnr_recon']:.2f} dB | ours {o['psnr_ours']:.2f} dB | "
      f"static {o['psnr_static']:.2f} dB")
print(f"  headroom {o['headroom_db']:.2f} dB, prediction recovers "
      f"{100 * (o['recovered_frac'] or 0):.1f}%")
if has_mask:
    ot = report["overall_tissue"]
    print(f"  tissue only: recovers {100 * (ot['tissue_recovered_frac'] or 0):.1f}%")
print(f"  -> {OUT}")
print("  Copy to results/module10_imagespace.json and rebuild the paper; the "
      "manuscript switches itself from 'this evidence is absent' to reporting it.")
"""


# ════════════════════════════════════════════════════════════════════════════
# STUDY B — LEAVE-ONE-RECORDING-OUT
# ════════════════════════════════════════════════════════════════════════════
STUDY_B = r'''
# ── Module 10, study B: a genuinely unseen recording ──────────────────────────
#
# RUNNABLE. Paste into the notebook in the SAME runtime as Module 5's cell, once it
# has finished. Everything this needs is defined there and is called directly rather
# than reimplemented: ConditionalDenoiser, q_sample, v_target_fn, pred_x0_from_v,
# ddim_sample, base_pred, to_physical, chamfer_distance, min_snr_weight, and the
# CONFIG constants. A fold model therefore differs from the deployed one in exactly
# two ways — its training schedule, and which recordings it was allowed to see.
#
# WHAT IT ANSWERS. The paper concedes that model selection and reporting share the
# same held-out windows, which makes every figure mildly optimistic. Each fold here
# withholds one entire recording from training AND from epoch selection, and scores
# that recording exactly once, at the end.
#
# WHAT TO REPORT. Folds train on a short schedule with no EMA and no plateau
# scheduler, so their absolute MPE is NOT comparable with Table 1, and the output
# JSON says so in its own _README. The comparable quantity is the gap printed at the
# end: the same fold model on SEEN recordings' held-out windows versus on the UNSEEN
# recording. That gap is the size of the optimism the paper apologises for, and it is
# the only figure from this study that belongs in the paper as a headline.
#
# COST. 10 folds x FOLD_EPOCHS. Fold 1 prints a measured projection for the whole run
# before fold 2 starts — read that rather than trusting this comment.

import json, os, time, numpy as np, torch

OUT          = f'{DRIVE_BASE}/module10/module10_lovo.json'
FOLD_EPOCHS  = 40
FOLD_SEED    = 7
EVAL_STEPS   = FINAL_STEPS
EVAL_SAMPLES = FINAL_SAMPLES
os.makedirs(os.path.dirname(OUT), exist_ok=True)

# Per-window provenance. Module 4 already writes these next to the arrays, which is
# what makes a recording-level split possible without rebuilding the dataset. (An
# earlier draft of this file claimed the wiring did not exist; it does.)
tr_vid = np.load(f'{COMBINED_DIR}/train_video_id.npy')
va_vid = np.load(f'{COMBINED_DIR}/val_video_id.npy')
meta4  = json.load(open(f'{COMBINED_DIR}/module4_metadata.json'))
ORDER  = list(meta4['video_order'])
assert len(tr_vid) == len(train_inp) and len(va_vid) == len(val_inp), (
    'video-id arrays do not line up with the window arrays — rebuild Module 4')


def mpe(pred, gt):
    """Mean point error. These are corresponding points, so error is defined per
    point; Chamfer's nearest-neighbour matching would hide an identity swap."""
    return (pred - gt).norm(dim=-1).mean()


@torch.no_grad()
def score(m, idx, inp_t, tgt_t, dnorm_t, ps_t):
    """MPE and CD for the model and the two closed-form baselines, over idx."""
    m.eval()
    rows = max(1, EVAL_ROWS // max(1, EVAL_SAMPLES))
    acc = {k: 0.0 for k in ('mpe', 'cd', 'mpe_zero', 'cd_zero', 'mpe_cv', 'cd_cv')}
    per_h, n = {}, 0
    for bi in range(0, len(idx), rows):
        sl = idx[bi:bi + rows]
        if len(sl) == 0:
            continue
        ctx, tgt = inp_t[sl], tgt_t[sl]
        dnorm, hstep = dnorm_t[sl], ps_t[sl]
        x0 = ddim_sample(m, ctx, hstep, steps=EVAL_STEPS, eta=0.0,
                         n_samples=EVAL_SAMPLES)
        pred = base_pred(ctx, hstep) + to_physical(x0, dnorm)
        zero = ctx[:, -1]
        cv   = const_velocity_pred(ctx, hstep)
        vals = {'mpe': mpe(pred, tgt), 'cd': chamfer_distance(pred, tgt),
                'mpe_zero': mpe(zero, tgt), 'cd_zero': chamfer_distance(zero, tgt),
                'mpe_cv': mpe(cv, tgt), 'cd_cv': chamfer_distance(cv, tgt)}
        for k, v in vals.items():
            acc[k] += v.item() * len(sl)
        for kk in torch.unique(hstep).tolist():
            mk = (hstep == kk)
            nk = int(mk.sum())
            d = per_h.setdefault(int(kk), {'mpe': 0.0, 'mpe_zero': 0.0,
                                           'mpe_cv': 0.0, 'n': 0})
            d['mpe']      += mpe(pred[mk], tgt[mk]).item() * nk
            d['mpe_zero'] += mpe(zero[mk], tgt[mk]).item() * nk
            d['mpe_cv']   += mpe(cv[mk],   tgt[mk]).item() * nk
            d['n']        += nk
        n += len(sl)
    out = {k: v / max(n, 1) for k, v in acc.items()}
    out['n'] = n
    out['per_horizon'] = {k: {kk: (vv / d['n'] if kk != 'n' else vv)
                              for kk, vv in d.items()}
                          for k, d in sorted(per_h.items())}
    return out


def train_fold(tr_idx, sel_idx, epochs, seed):
    """Module 5's objective and optimiser on an arbitrary subset of the training
    windows. Epoch selection uses sel_idx, which never contains the held-out
    recording, so nothing about the held-out recording reaches the weights."""
    torch.manual_seed(seed); np.random.seed(seed)
    m = ConditionalDenoiser().to(DEVICE)
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sc = torch.amp.GradScaler(DEVICE, enabled=USE_AMP)
    rng = np.random.default_rng(seed)
    best = (float('inf'), None)
    M = len(tr_idx)
    # A cheap selection probe: full DDIM scoring every epoch would cost more than
    # the training it is guarding. Same subset every epoch, so epochs are comparable.
    probe = sel_idx if len(sel_idx) <= 256 else rng.choice(sel_idx, 256, replace=False)
    for ep in range(epochs):
        m.train()
        perm = rng.permutation(M)
        for bi in range(0, M - BATCH_SIZE + 1, BATCH_SIZE):
            bidx = tr_idx[perm[bi:bi + BATCH_SIZE]]
            opt.zero_grad(set_to_none=True)
            for mb in range(ACCUM_STEPS):
                sl = bidx[mb * MICRO_BATCH:(mb + 1) * MICRO_BATCH]
                if len(sl) == 0:
                    continue
                ctx = train_inp_t[sl] + torch.randn_like(train_inp_t[sl]) * NOISE_AUG
                x0, hstep = train_x0_t[sl], train_ps_t[sl]
                t = torch.randint(0, T_DIFF, (ctx.shape[0],), device=DEVICE)
                noise = torch.randn_like(x0)
                x_t = q_sample(x0, t, noise)
                v_tgt = v_target_fn(x0, noise, t)
                with torch.autocast(device_type=DEVICE, dtype=torch.float16,
                                    enabled=USE_AMP):
                    v_pred = m(ctx, x_t, t, hstep)
                    w = min_snr_weight[t][:, None, None]
                    loss = (w * (v_pred - v_tgt) ** 2).mean() + \
                           AUX_X0_WEIGHT * F.mse_loss(pred_x0_from_v(x_t, v_pred, t), x0)
                sc.scale(loss / ACCUM_STEPS).backward()
            sc.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(m.parameters(), GRAD_CLIP)
            sc.step(opt); sc.update()
        s = score(m, probe, val_inp_t, val_tgt_t, val_dnorm_t, val_ps_t)['mpe']
        if s < best[0]:
            best = (s, {k: v.detach().clone() for k, v in m.state_dict().items()})
    if best[1] is not None:
        m.load_state_dict(best[1])
    return m, best[0]


folds, t_run = [], time.time()
for held in range(len(ORDER)):
    t0 = time.time()
    name = ORDER[held]
    tr_idx  = np.where(tr_vid != held)[0]        # 9 recordings, training windows
    sel_idx = np.where(va_vid != held)[0]        # 9 recordings, held-out windows
    unseen  = np.where(va_vid == held)[0]        # the 10th, never seen in any form
    m, sel_mpe = train_fold(tr_idx, sel_idx, FOLD_EPOCHS, FOLD_SEED + held)
    seen_sc   = score(m, sel_idx, val_inp_t, val_tgt_t, val_dnorm_t, val_ps_t)
    unseen_sc = score(m, unseen,  val_inp_t, val_tgt_t, val_dnorm_t, val_ps_t)
    folds.append({'held_out': name, 'video_id': held,
                  'n_train_windows': int(len(tr_idx)),
                  'selection_mpe': float(sel_mpe),
                  'seen': seen_sc, 'unseen': unseen_sc,
                  'gap_frac': (unseen_sc['mpe'] - seen_sc['mpe']) / seen_sc['mpe']})
    del m; torch.cuda.empty_cache()
    dt = time.time() - t0
    print(f"  fold {held + 1}/{len(ORDER)}  held out {name:18s} "
          f"seen {seen_sc['mpe']:.6f}  unseen {unseen_sc['mpe']:.6f}  "
          f"gap {100 * folds[-1]['gap_frac']:+.1f}%  cv {unseen_sc['mpe_cv']:.6f}  "
          f"zero {unseen_sc['mpe_zero']:.6f}  [{dt / 60:.1f} min]")
    if held == 0:
        print(f"  -> projected total for {len(ORDER)} folds: "
              f"{dt * len(ORDER) / 3600:.1f} h")


def pooled(where, key):
    w = sum(f[where]['n'] for f in folds)
    return sum(f[where][key] * f[where]['n'] for f in folds) / max(w, 1)


out = {'_README': ('Leave-one-recording-out. Each fold withholds one entire recording '
                   'from training AND from epoch selection, and scores it once. Trained '
                   f'{FOLD_EPOCHS} epochs per fold with no EMA and no plateau scheduler, '
                   'so ABSOLUTE values are not comparable with Table 1. The quantity of '
                   'interest is pooled.gap_frac: how much worse the same model is on a '
                   'recording it has never seen than on held-out windows of recordings '
                   'it has. That is the size of the optimism in the main table.'),
       'fold_epochs': FOLD_EPOCHS, 'seed': FOLD_SEED,
       'eval': {'ddim_steps': EVAL_STEPS, 'n_samples': EVAL_SAMPLES},
       'target_mode': TARGET_MODE, 'video_order': ORDER, 'folds': folds,
       'pooled': {'seen_mpe': pooled('seen', 'mpe'),
                  'unseen_mpe': pooled('unseen', 'mpe'),
                  'unseen_mpe_cv': pooled('unseen', 'mpe_cv'),
                  'unseen_mpe_zero': pooled('unseen', 'mpe_zero'),
                  'gap_frac': (pooled('unseen', 'mpe') - pooled('seen', 'mpe'))
                              / pooled('seen', 'mpe'),
                  'wins_vs_zero': sum(f['unseen']['mpe'] < f['unseen']['mpe_zero']
                                      for f in folds),
                  'wins_vs_cv': sum(f['unseen']['mpe'] < f['unseen']['mpe_cv']
                                    for f in folds),
                  'n_folds': len(folds)}}
json.dump(out, open(OUT, 'w'), indent=1)
p = out['pooled']
print(f"\n  pooled  seen {p['seen_mpe']:.6f}   unseen {p['unseen_mpe']:.6f}   "
      f"optimism {100 * p['gap_frac']:+.1f}%")
print(f"  on unseen recordings: beats zero-motion in {p['wins_vs_zero']}/{p['n_folds']}, "
      f"constant velocity in {p['wins_vs_cv']}/{p['n_folds']}")
print(f"  total {(time.time() - t_run) / 3600:.1f} h  ->  {OUT}")
'''

# ════════════════════════════════════════════════════════════════════════════
# STUDY C — PUBLIC BENCHMARK
# ════════════════════════════════════════════════════════════════════════════
STUDY_C = r'''
# ── Module 10, study C: EndoNeRF, so one number is comparable with the field ──
#
# ⚠️  SCAFFOLD, NOT RUNNABLE AS WRITTEN. Studies A and B call the notebook's own
#     functions by their real names; this one does not, and cannot, because the
#     helpers it needs (run_module1..4, finetune, evaluate_on) do not exist under
#     any name. Modules 1-4 are cell bodies, not functions, and they assume our
#     capture layout rather than EndoNeRF's. Wiring this means either lifting those
#     bodies into functions or writing an EndoNeRF loader that produces the same
#     arrays Module 4 writes — a day, not half an hour, and most of it is the
#     loader. The structure, the protocol and the output schema are what this file
#     contributes; I would rather say so than hand over something that looks ready
#     and is not.
#
# Needs: Modules 1-4 as callable functions, plus the Module 7 harness.
#
# EndoNeRF is the standard public benchmark for deformable endoscopic reconstruction
# and is small: two scenes, stereo, with published PSNR from EndoNeRF, LerPlane,
# EndoGaussian and Deform3DGS. We use the LEFT view only, so our monocular constraint
# is preserved and the reconstruction number is directly comparable with theirs.
#
# Honest expectation: our monocular reconstruction will score BELOW the published
# stereo-supervised figures. That is the correct outcome to report, and it is still
# far more useful to a reviewer than ten in-house recordings with nothing to compare
# against. The prediction result is the new contribution; nobody else has published a
# forecasting number on this data, so ours is the first and the baselines in Table 1
# are what it is measured against.
import json, os, subprocess, numpy as np

OUT  = f'{DRIVE_BASE}/module10/module10_endonerf.json'
ROOT = f'{DRIVE_BASE}/endonerf'
os.makedirs(os.path.dirname(OUT), exist_ok=True)
os.makedirs(ROOT, exist_ok=True)

# 1. Data. EndoNeRF is distributed by its authors; put the two scene folders at
#    {ROOT}/cutting_tissues_twice and {ROOT}/pulling_soft_tissues before running.
SCENES = ['cutting_tissues_twice', 'pulling_soft_tissues']
missing = [s for s in SCENES if not os.path.isdir(f'{ROOT}/{s}')]
if missing:
    raise SystemExit(
        f'EndoNeRF scenes not found under {ROOT}: {missing}\n'
        'Download them from the EndoNeRF release and upload to that folder. '
        'Left view only -- do not use the right view, or the monocular claim fails.')

report = {'_README': ('EndoNeRF evaluation, left view only so the monocular '
                      'constraint holds. Reconstruction PSNR/SSIM are comparable '
                      'with published figures on the same scenes; the prediction '
                      'numbers are measured under the Module 7 protocol against the '
                      'same baselines as the in-house table.'),
          # Checked 2026-12-28 against Deform3DGS (MICCAI 2024) Table 1, which scores
          # all four methods on the EndoNeRF data under one protocol. An earlier
          # version of this file quoted 30.48/30.25/29.46 dB: those are the same
          # table's StereoMIS row, the wrong dataset for this study.
          'published_reference': {'Deform3DGS': 37.90, 'EndoGaussian': 37.66,
                                  'LerPlane': 36.56, 'EndoNeRF': 35.55,
                                  '_note': 'PSNR on the EndoNeRF data from '
                                           'Deform3DGS Table 1; stereo-supervised, '
                                           'and quoted for context, not as a '
                                           'controlled comparison'},
          'scenes': {}}

for scene in SCENES:
    print(f'\n=== {scene} ===')
    ws = f'{ROOT}/{scene}_workspace'

    # 2. Reconstruct with the existing pipeline, unchanged.
    run_module1(src=f'{ROOT}/{scene}', workspace=ws, left_view_only=True)
    run_module2(workspace=ws)
    recon = json.load(open(f'{ws}/metrics.json'))
    print(f"  reconstruction: {recon['psnr_mean']:.2f} dB / {recon['ssim_mean']:.4f}")

    # 3. Trajectory and windows, same settings as the in-house corpus.
    run_module3(workspace=ws)
    meta = run_module4(workspaces=[ws], n_anchor=512, window=32, pred_steps=[1, 2, 3])

    # 4. Score the existing checkpoint zero-shot, then after fine-tuning on this
    #    scene's own training split. Zero-shot is the stronger claim if it holds;
    #    fine-tuned is the fair one if it does not, and reporting both is honest.
    zero_shot = evaluate_on(meta, checkpoint=BUNDLE['path'])
    tuned     = evaluate_on(meta, checkpoint=finetune(BUNDLE['path'], meta, epochs=40))
    baselines = {b: evaluate_baseline_on(meta, b)
                 for b in ('zero', 'const_velocity', 'const_accel', 'mlp', 'lstm')}

    report['scenes'][scene] = {'reconstruction': recon, 'dataset': meta,
                               'ours_zero_shot': zero_shot, 'ours_finetuned': tuned,
                               'baselines': baselines}
    print(f"  prediction MPE: zero-shot {zero_shot['mpe']:.6f}  "
          f"fine-tuned {tuned['mpe']:.6f}  zero-motion {baselines['zero']['mpe']:.6f}")

json.dump(report, open(OUT, 'w'), indent=1)
print(f'\n-> {OUT}')
print('Copy to results/module10_endonerf.json and rebuild the paper.')
'''

STUDIES = {'A': STUDY_A, 'B': STUDY_B, 'C': STUDY_C}

_MENU = """  A  image-space evaluation      ~20 min  runnable  (done — module10_imagespace.json)
  B  leave-one-recording-out     ~3 h     runnable  (needs Module 5's runtime)
  C  public benchmark, EndoNeRF  ~4 h     scaffold  (needs an EndoNeRF loader)"""


def _in_notebook():
    """True inside Colab or Jupyter. The file is written to be used both ways: as a
    shell command that prints a cell, and pasted whole into a notebook cell."""
    try:
        from IPython import get_ipython
        return get_ipython() is not None
    except Exception:
        return False


def run(which):
    """Execute a study in the caller's notebook namespace.

    The studies call Module 6's own functions -- videos, BUNDLE, render_rgb and the
    rest -- so they must run where those names live. exec() against the caller's
    globals does that; importing would not.
    """
    which = str(which).strip().upper()
    if which not in STUDIES:
        raise ValueError(f'no study {which!r}. Choose one of:\n{_MENU}')
    import inspect
    caller = inspect.currentframe().f_back.f_globals
    missing = [n for n in ('DRIVE_BASE', 'videos', 'BUNDLE', 'WINDOW_SIZE')
               if n not in caller]
    if missing:
        raise RuntimeError(
            f'these Module 6 names are not defined in this runtime: {missing}. '
            'Run the Module 6 setup cells first, in this same session -- the studies '
            'call its functions rather than reimplementing them.')
    exec(compile(STUDIES[which], f'<study {which}>', 'exec'), caller)


def show(which):
    """Print a study's source, to paste into a cell of its own."""
    print(STUDIES[str(which).strip().upper()])


if _in_notebook():
    # Pasted into a notebook cell. Do not exit the kernel -- say what to do next.
    print('Module 10 loaded. Three studies are available:\n' + _MENU)
    print('\nRun one in the NEXT cell, in the runtime where Module 6 is already set up:')
    print('\n    run("A")\n')
    print('or  show("A")  to print its source and paste it as an editable cell.')
elif __name__ == '__main__':
    import sys
    arg = sys.argv[1].upper() if len(sys.argv) > 1 else ''
    if arg not in STUDIES:
        print('usage: python3 module10_reviewer_gaps.py {A|B|C}'
              '   # prints that study, ready to paste into Colab\n')
        print(_MENU)
        sys.exit(1)
    print(STUDIES[arg])
