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
#   STUDY B — leave-one-recording-out      ~3 h     SCAFFOLD. Protocol and output
#   STUDY C — public benchmark (EndoNeRF)  ~4 h     schema; needs wiring (see each).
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
# ⚠️  SCAFFOLD, NOT RUNNABLE AS WRITTEN. Unlike study A, this one calls helpers that
#     do not exist under these names in the notebook (gather_windows, train_diffusion,
#     evaluate, evaluate_baseline for B; run_module1..4, finetune, evaluate_on for C).
#     Module 5 and Module 7 do all of this, but inline, in cell bodies rather than in
#     functions a later cell can call. Running it means either lifting those bodies
#     into functions first, or pasting this logic into the Module 7 cell where its
#     locals are already in scope. The structure, the protocol and the output schema
#     are what this file contributes; the wiring is a half-hour of your time, and I
#     would rather say so than hand you something that looks ready and is not.
#
# Needs: the Module 5 training function and the Module 7 evaluation harness.
#
# The paper concedes that model selection and reporting use the same held-out
# windows, which makes every figure mildly optimistic. This removes that: for each
# fold, one entire recording is withheld from training AND from checkpoint selection,
# and is scored only once at the end. Ten folds at ~18 min each on a T4.
#
# Cost control: folds train for FOLD_EPOCHS rather than the full schedule, so these
# numbers are NOT comparable with Table 1 in absolute terms. What is comparable is
# the gap between the within-split and leave-one-out columns, which is the size of
# the optimism the paper is apologising for. Report it as that, not as a new headline.
import json, os, numpy as np

OUT = f'{DRIVE_BASE}/module10/module10_lovo.json'
os.makedirs(os.path.dirname(OUT), exist_ok=True)
FOLD_EPOCHS = 40
SEED        = 7

folds = []
for held in range(len(VIDEOS)):
    name = VIDEOS[held]['workspace']
    tr_idx = [i for i in range(len(VIDEOS)) if i != held]

    Xtr, Ytr, Ktr = gather_windows(tr_idx, split='all')   # the whole of 9 recordings
    Xte, Yte, Kte = gather_windows([held], split='all')   # all of the 10th

    model = train_diffusion(Xtr, Ytr, Ktr, epochs=FOLD_EPOCHS, seed=SEED,
                            select_on=(Xtr, Ytr, Ktr))     # selection stays inside train
    ours = evaluate(model, Xte, Yte, Kte)
    base = {b: evaluate_baseline(b, Xte, Yte, Kte)
            for b in ('zero', 'const_velocity', 'mlp')}

    folds.append({'held_out': name, 'n_windows': int(len(Xte)),
                  'ours': ours, 'baselines': base})
    print(f"  fold {held + 1}/{len(VIDEOS)}  held out {name:18s} "
          f"MPE ours {ours['mpe']:.6f}  zero {base['zero']['mpe']:.6f}  "
          f"mlp {base['mlp']['mpe']:.6f}")

def pooled(key):
    num = sum(f[key if key == 'ours' else 'baselines'][
                  'mpe' if key == 'ours' else key]['mpe'] * f['n_windows']
              if key != 'ours' else f['ours']['mpe'] * f['n_windows'] for f in folds)
    return num / sum(f['n_windows'] for f in folds)

out = {'_README': ('Leave-one-recording-out. Each fold withholds one entire recording '
                   'from training and from checkpoint selection. Trained for '
                   f'{FOLD_EPOCHS} epochs per fold, so absolute values are not '
                   'comparable with the main table; the quantity of interest is how '
                   'much worse the model is on a recording it has never seen than on '
                   'held-out windows of recordings it has.'),
       'fold_epochs': FOLD_EPOCHS, 'seed': SEED, 'folds': folds,
       'pooled': {'ours': pooled('ours'),
                  'zero': pooled('zero'),
                  'const_velocity': pooled('const_velocity'),
                  'mlp': pooled('mlp')}}
json.dump(out, open(OUT, 'w'), indent=1)
p = out['pooled']
print(f"\n  pooled over folds: ours {p['ours']:.6f}  zero {p['zero']:.6f}  "
      f"({100 * (p['zero'] - p['ours']) / p['zero']:+.1f}% vs zero motion)")
print(f"  -> {OUT}")
'''

# ════════════════════════════════════════════════════════════════════════════
# STUDY C — PUBLIC BENCHMARK
# ════════════════════════════════════════════════════════════════════════════
STUDY_C = r'''
# ── Module 10, study C: EndoNeRF, so one number is comparable with the field ──
#
# ⚠️  SCAFFOLD, NOT RUNNABLE AS WRITTEN. Unlike study A, this one calls helpers that
#     do not exist under these names in the notebook (gather_windows, train_diffusion,
#     evaluate, evaluate_baseline for B; run_module1..4, finetune, evaluate_on for C).
#     Module 5 and Module 7 do all of this, but inline, in cell bodies rather than in
#     functions a later cell can call. Running it means either lifting those bodies
#     into functions first, or pasting this logic into the Module 7 cell where its
#     locals are already in scope. The structure, the protocol and the output schema
#     are what this file contributes; the wiring is a half-hour of your time, and I
#     would rather say so than hand you something that looks ready and is not.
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
          'published_reference': {'Deform3DGS': 30.48, 'EndoGaussian': 30.25,
                                  'LerPlane': 29.46,
                                  '_note': 'PSNR as reported by those papers; '
                                           'stereo-supervised, and quoted here for '
                                           'context, not as a controlled comparison'},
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

_MENU = """  A  image-space evaluation      ~20 min  (run this one first)
  B  leave-one-recording-out     ~3 h
  C  public benchmark, EndoNeRF  ~4 h"""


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
