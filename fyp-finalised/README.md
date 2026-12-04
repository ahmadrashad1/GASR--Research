# S26-017-R-GASR — finalised project

**4D Surgical Scene Reconstruction and Deformation Prediction**

FAST NUCES Islamabad · Ahmad Rashad (22i-1175), Shehroz Kashif (22i-0771),
Humair Khan (22i-2632) · Supervisor: Dr Akhtar Jamil
Assembled 2 December 2026.

---

## What this project does

It reconstructs a monocular laparoscopic recording as a deforming 3D Gaussian field,
tracks 512 tissue points through it, and then predicts **where those points will be one
to three frames into the future** — from geometry alone, with no instrument, action or
clinical annotation, and with a calibrated estimate of how sure it is.

Every system in this literature is retrospective: it describes deformation that has
already been observed. The contribution here is the step after that, and the honest
measurement of how far it gets.

## Where to start

| If you have | Open |
|---|---|
| you are the examiner | `0-final-report/` — the submitted FYP-2 final report, 27 pp |
| 2 minutes | `2-presentation/FYP2_Final_Eval_Deck.pdf` |
| 10 minutes | `1-paper/GASR_LNCS.pdf` — 18 pages, LNCS format |
| a laptop and curiosity | `3-demonstrator/index.html` — **double-click it.** No server, no install, no network |
| 3 minutes and headphones | `4-viva-film/` — the argument as a silent film |
| doubts about any number | `5-evidence/` — every figure traces to a file in `results/` |

## What the result actually is

**It works, it is statistically significant, and it is small.** All three clauses matter.

| | |
|---|---|
| Prediction accuracy | **0.00746** mean point error — **first of 11 methods** |
| Against assuming no motion | **20.6%** better (0.00940) |
| Against constant velocity | **9.1%** better (0.00821) |
| Against the next best method, a 157k-parameter MLP | **7.3%** better (0.00805) |
| Significance | Paired across all ten recordings, exact Wilcoxon **p = 0.010**, every comparison surviving Holm correction at worst **p = 0.014** |
| Does it survive rendering? | Yes. Predicted geometry rendered to image: **+0.65 dB** median inside the tissue mask, **9 of 10** recordings, **p = 0.004** |

**And where it does not win:**

- **Constant velocity beats it at one frame ahead** (0.00300 against 0.00311). We say so
  first, in the paper and in the deck. A straight line is hard to improve on over one
  frame; it diverges later, and we do not. The useful horizon is one to three frames.
- **Reconstruction is 26.37 dB and takes 16.9 minutes per scene.** That is not state of
  the art and it is not real time. Published work reports two minutes. This is the
  single largest obstacle between the system and live use, and it is configuration work
  rather than research — see `6-record/ROADMAP.md` §4.
- **Model selection and reporting share the held-out windows**, so the figures are mildly
  optimistic. The leave-one-recording-out study that would quantify it is written and
  runnable (`7-code/module10_reviewer_gaps.py`, study B) and has not been run.
- **Ten recordings, one procedure type, one institution.** This is a feasibility study on
  recorded video. It is not a clinical evaluation and supports no decision about a
  patient.

## The folders

```
0-final-report/    The FYP-2 final report submitted to the department, 27 pp,
                   and the LaTeX that builds it. Numbers are injected from
                   results/ by the same generator the manuscript uses.

1-paper/           The manuscript, 18 pp LNCS, and the LaTeX that builds it.
                   Every number is injected from results/ by make_tables.py, so the
                   paper cannot print a figure that was not measured.

2-presentation/    The final-evaluation deck (16 slides) as PDF and as a single
                   self-contained HTML file. The mid-evaluation deck is kept for
                   continuity. Both built by the scripts in source/.

3-demonstrator/    The clinical demonstrator. Seven scenes, from what the endoscope
                   sees to what the system is not yet good enough to do. Opens from
                   the filesystem by double-click and works with the wifi off.

4-viva-film/       A 3 min 16 s silent explainer that follows one tracked tissue
                   point from the camera to the claim, with the spec and review that
                   produced it.

5-evidence/        The test documentation — 215 automated cases across three runners,
                   plus a manual dry run of the demonstrator — and results/, the JSON
                   files every number in the paper is computed from.

6-record/          How the project was run and assessed: the system overview, the
                   long-range roadmap, the execution runbook, and the FYP-1 report.

7-code/            The pipeline. Modules 4 to 10 as the Colab cells they are, the
                   local inference server, the test suite and the static-analysis tool.
```

## What is deliberately not here

**No patient imagery leaves the controlled environment.** The endoscopic stills in
`3-demonstrator/frames/`, the rendered film in `4-viva-film/`, two qualitative figures
in the paper and the demonstrator's geometry payload are all derived from real surgical
recordings. They are present in this assembled folder but are **not in the project's
repository**, and they should not be redistributed further without the same care.

Also absent: the trained checkpoint (261 MB), the inference server's credentials, and
the Google Drive workspaces holding the reconstructions. `6-record/RUNBOOK.md` says how
each is regenerated.

## Rebuilding this folder

Every file here is a copy of something in the repository. To rebuild it:

```
./fyp-finalised/assemble.sh
```

It copies what it finds, lists what it cannot, and names the source of each gap.
