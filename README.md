# GASR — 4D Surgical Scene Reconstruction and Deformation Prediction

Final-year project **S26-017-R-GASR**, FAST National University of Computer and
Emerging Sciences, Islamabad.
Ahmad Rashad (22i-1175), Shehroz Kashif (22i-0771), Humair Khan (22i-2623).
Supervisor: Dr Akhtar Jamil.

Reconstructs a deformable 4D scene from **monocular** laparoscopic video and forecasts
where tissue will be some frames later, with a calibrated estimate of its own
uncertainty. Trained without clinical, action or instrument annotation.

---

## Start here

| | |
|---|---|
| **[RUNBOOK.md](RUNBOOK.md)** | The ordered execution sequence, pass/fail thresholds, submission checklist |
| **[docs/TESTING.md](docs/TESTING.md)** | Test plan, 215 test cases, and the results of the last run |
| **[paper/main.pdf](paper/research_paper.pdf)** | The manuscript |
| **[demo/](demo/)** | Browser viewer for the predictions — runs with no build step |
| **[ROADMAP.md](ROADMAP.md)** | How far this is from live operation, and the route there |

---

## The pipeline

Nine modules, run as cells of `FYP_MultiVideo_Pipeline_(11).ipynb`. Each is mirrored as
a `.py` file in the repository root; the notebook is the thing that executes, the `.py`
files are what gets reviewed and diffed. They are kept byte-identical.

| Module | Cell | What it does |
|---|---|---|
| 1 | — | Frame extraction, masking, monocular depth |
| 2 | — | Deformable 4D Gaussian reconstruction |
| 3 | — | Time-consistent trajectory extraction, identity preserved per Gaussian |
| 4 | 34 | Self-supervised windowed dataset, displacement-equalised across videos |
| 5 | 36 | Conditional diffusion predictor |
| 6 | 42 | Inference, calibration, uncertainty, quality tests |
| 7 | 44 | Comparison against five classical and five learned baselines |
| 8 | 46 | Hyperparameter and ablation studies |
| 9 | 47 | Export for the interactive demonstrator |

Correspondence is preserved end to end, so error is reported with **Mean Point Error**
— each point against its own future position — alongside the correspondence-free
Chamfer Distance the point-cloud forecasting literature uses.

## What the work found

Three results, stated as measured rather than as hoped:

1. **A horizon crossover.** Constant-velocity extrapolation beats every learned method
   one frame ahead by a wide margin, and is worse than assuming nothing moves by three
   frames ahead. Where the learned prior pays is a property of the horizon, not of the
   architecture.
2. **A scale-induced failure mode, diagnosed.** An encoder given raw normalised
   coordinates cannot learn a target that is 0.74% of its input magnitude; it
   degenerates to the conditional mean, which for tissue motion is approximately zero.
   Feeding motion directly removes it. This is the most transferable result here.
3. **Calibrated uncertainty.** Spread across sampled futures correlates with realised
   error, and no baseline in the comparison provides any confidence estimate at all.

The published method the predictor is built on, PointLSTM, is outperformed under this
protocol by a 136k-parameter multilayer perceptron that trains in 35 seconds.

## Running it

The pipeline runs in Google Colab against a Google Drive workspace; a T4 is sufficient.
Follow [RUNBOOK.md](RUNBOOK.md) rather than running cells ad hoc — several of them
overwrite checkpoints that other modules read.

Before spending GPU time:

```bash
python3 tools/preflight.py module5_diffusion.py module6_prediction.py \
    module7_baselines.py module8_hpo.py module9_demo_export.py \
    "FYP_MultiVideo_Pipeline_(11).ipynb"
```

Static check for names read but never bound. It catches the typo class that otherwise
surfaces forty minutes into a run. See [tools/README.md](tools/README.md) for what it
does not catch.

To build the manuscript (fetches a self-contained LaTeX engine on first run; tables are
generated from whichever result files exist, and print `[pending]` otherwise):

```bash
./paper/build.sh /content/drive/MyDrive/EndoGaussian
```

To open the demonstrator:

```bash
python3 -m http.server -d demo 8000
```

## Layout

```
module{4..9}_*.py            pipeline modules, mirrored from the notebook cells
FYP_MultiVideo_Pipeline_(11).ipynb
demo/                        browser viewer (index.html is self-contained)
paper/                       manuscript, figures, bibliography, build script
presentation/                mid-evaluation deck and speaking script
tools/preflight.py           static check before a GPU run
fyp-1/                       FYP-1 reconstruction notebook, kept for provenance
RUNBOOK.md  ROADMAP.md
```

## Requirements

Python 3.10+, a CUDA-capable GPU (T4 or better), PyTorch, and a Google Drive workspace
laid out as `DRIVE_BASE=/content/drive/MyDrive/EndoGaussian`. The modules re-derive
`DRIVE_BASE` and mount Drive themselves if run first in a fresh runtime.
