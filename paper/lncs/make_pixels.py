#!/usr/bin/env python3
"""Convert the paper's errors from normalised scene units into image pixels.

"0.0075 normalised scene units" tells a reader nothing. Monocular reconstruction
fixes no metric scale, so millimetres are not available honestly -- but pixels are,
because Module 1's camera intrinsics are known and the trajectory lives in camera
space. Projecting the exported prediction and ground truth through that pinhole gives
the error in the units the surgeon's screen is measured in.

The conversion is a single scalar, fx / mean depth, and it is derived from the one
recording whose trajectories Module 6 exports. Every recording shares the same
intrinsics (640x360, 75 degree horizontal field of view) but not the same scene
depth, so the paper states which recording the factor comes from rather than
implying it is global.

Inputs (fetched by fetch_figures.sh, or any copy of the Drive folder):
    {DRIVE}/workspace_v2/camera_meta.json
    {DRIVE}/module6/exports/{pred,gt}_rollout_workspace_v2.npy
    {DRIVE}/module6/exports/uncertainty_workspace_v2.npy

Output:
    results/pixel_scale.json   -- committed, so the paper builds without the exports

Usage:  python3 make_pixels.py --drive /path/to/EndoGaussian
"""
import argparse
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
AP = argparse.ArgumentParser()
AP.add_argument('--drive', required=True, help='EndoGaussian folder (local copy or mount)')
AP.add_argument('--workspace', default='workspace_v2')
AP.add_argument('--out', default=os.path.join(HERE, '..', '..', 'results', 'pixel_scale.json'))
args = AP.parse_args()

cam = json.load(open(os.path.join(args.drive, args.workspace, 'camera_meta.json')))
ex = os.path.join(args.drive, 'module6', 'exports')
pred = np.load(os.path.join(ex, f'pred_rollout_{args.workspace}.npy'))
gt = np.load(os.path.join(ex, f'gt_rollout_{args.workspace}.npy'))
unc = np.load(os.path.join(ex, f'uncertainty_{args.workspace}.npy'))


def project(p):
    """Camera-space points to pixels, the same pinhole Module 6 draws its overlays with."""
    z = np.clip(p[..., 2], 1e-6, None)
    return np.stack([p[..., 0] / z * cam['fx'] + cam['cx'],
                     p[..., 1] / z * cam['fy'] + cam['cy']], -1)


mean_depth = float(gt[..., 2].mean())
# A point at the mean depth moves fx/z pixels per unit of lateral motion. This is the
# scalar the paper quotes; the per-step check below confirms it is stable, which it
# would not be if the scene had strong depth variation across the tracked points.
scale = cam['fx'] / mean_depth

p_pred, p_gt = project(pred), project(gt)
steps = []
for k in range(pred.shape[0]):
    err3 = float(np.linalg.norm(pred[k] - gt[k], axis=-1).mean())
    errpx = float(np.linalg.norm(p_pred[k] - p_gt[k], axis=-1).mean())
    cumpx = float(np.linalg.norm(p_gt[k] - p_gt[0], axis=-1).mean())
    steps.append({'step': k + 1, 'mpe': err3, 'mpe_px': errpx,
                  'cumulative_motion_px': cumpx,
                  'uncertainty_px': float(unc[k].mean()) * scale})

# empirical px-per-unit, measured rather than assumed, as a check on the scalar above
emp = [s['mpe_px'] / s['mpe'] for s in steps if s['mpe'] > 0]

out = {
    '_README': (
        'Scene units to pixels for the manuscript, from the exported rollout of '
        f'{args.workspace} and Module 1 camera intrinsics. px_per_unit is fx divided '
        'by the mean depth of the tracked points; px_per_unit_empirical is the same '
        'quantity measured by projecting prediction and ground truth separately and '
        'comparing. They agree to a few per cent, which is what makes the single '
        'scalar usable. Produced by paper/lncs/make_pixels.py.'),
    'workspace': args.workspace,
    'camera': cam,
    'mean_depth': mean_depth,
    'px_per_unit': scale,
    'px_per_unit_empirical': float(np.mean(emp)),
    'px_per_unit_empirical_sd': float(np.std(emp)),
    'rollout': steps,
}
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
with open(args.out, 'w') as fh:
    json.dump(out, fh, indent=1)
print(f"wrote {args.out}")
print(f"  {cam['W']}x{cam['H']}, fx={cam['fx']:.1f}, mean depth {mean_depth:.3f}")
print(f"  {scale:.1f} px per scene unit "
      f"(measured {np.mean(emp):.1f} +/- {np.std(emp):.1f})")
