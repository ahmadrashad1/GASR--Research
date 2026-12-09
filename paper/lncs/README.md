# LNCS conference manuscript

The Springer Nature *Lecture Notes in Computer Science* version of the paper.
The IEEE version lives one directory up and is a separate document; the two share
`refs.bib` by copy, not by symlink, so a submission archive from this directory is
self-contained.

## Build

```bash
./build.sh            # regenerates tables, then compiles -> GASR_LNCS.pdf
```

`build.sh` uses the `tectonic` binary already fetched for the parent build. If it is
not there, run `../build.sh` once to download it.

## Where the numbers come from

**No measured value is typed into `main.tex`.** `make_tables.py` reads the JSON that
the pipeline itself writes, defines one LaTeX macro per quantity, and emits one file
per table:

| Source (`../../results/`)   | Written by | Feeds |
|-----------------------------|-----------|-------|
| `video01_metrics.json`, `multi_video_summary.json`, `videos7_10_summary.json` | Module 2 | Table `tab:recon` |
| `module4_metadata.json`     | Module 4  | dataset sizes, window, horizons |
| `module5_quality_tests.json`| Module 5  | the pre-release gate |
| `module6_metrics.json`      | Module 6  | `tab:direction`, `tab:rollout`, uncertainty, failure localisation |
| `module7_comparison.json`   | Module 7  | `tab:comparison` |
| `module8_hpo.json`          | Module 8  | `tab:inference`, `tab:context` |
| `../measured.json`          | transcription log | `tab:earlier` only — the superseded formulation, which no current run reproduces because that code no longer exists |

The paired statistics in Table 1 (median per-recording gain, exact two-sided Wilcoxon
signed-rank $p$, Holm--Bonferroni correction over the ten comparisons) are computed in
`make_tables.py` from the per-recording numbers in `module7_comparison.json`. The test
is written out rather than imported from scipy, so the paper never needs a package
installed to state its own p-values.

A missing source file does not break the build: the macro resolves to *[pending]* and
the gap is visible in the PDF. That is deliberate. A stale hard-coded number is worse
than an obvious hole.

To regenerate after a pipeline re-run, copy the new JSON into `../../results/` and run
`./build.sh`. Nothing else has to change.

## Figures

Three of the figures are **redrawn locally** by `make_figures.py` from the same JSON
the tables come from, and committed as vector PDF:

| Figure | Panels |
|--------|--------|
| `analysis.pdf`   | rollout with the crossover marked; per-recording gain; uncertainty against horizon |
| `comparison.pdf` | accuracy against horizon over all 11 methods; accuracy against model size |
| `timeline.pdf`   | error drift away from the training split; burstiness per recording |

This is not cosmetic. The pipeline writes those plots on a 22-inch canvas for viewing
in a notebook; scaled into a 12.2 cm LNCS column, their axis labels land at about
2 pt and are unreadable in print. Redrawing them at the printed size fixes that, and
because the drawing code reads `results/*.json`, the figures cannot drift from the
tables.

`build.sh` reruns `make_figures.py` when matplotlib is importable and otherwise keeps
the committed PDFs.

`architecture_m5.png` and `architecture_m6.png` are a diagram, not a result: the two
halves of the network schematic, written by `presentation/arch_svg.py --plates`, and
stacked on a float page of their own. `architecture.png` is the same drawing as a
single plate; this manuscript no longer uses it (the IEEE version keeps its own copy). The **pipeline
schematic is drawn in TikZ inside `main.tex`**, not as an image file, so it needs no
matplotlib and no external asset — edit the figure where it is used.

## Length

Three builds from one source. Check the call for papers: some venues count references
in the limit, some do not.

```latex
\compacttrue    % default — 19 pages = 15 body + 4 references.  The submission
\compactfalse   % 21 pages = 17 + 4.  Adds cost-of-inference and failure-localisation
\fulltrue       % 24 pages (23 without the endoscopic-frame figures).  Everything
```

**These grew on 30 November 2026** when the paper was re-balanced to cover all nine
modules: 24 references became 44, the pipeline schematic was promoted out of the
`\iffull` gate, reconstruction got a real results subsection, and the demonstrator got
a paragraph. **On 9 December 2026** the corrected architecture figure was promoted out
of the gate as well, on a page of its own, which added exactly one page. The default
build is now **15 pages of body plus 4 of references**, with the body ending about
two-thirds of the way down page 16.

That is about 0.7 page **over** a 15-page limit that excludes references, which is
what MIUA appears to count — its abstract track is specified as "up to 3 pages
excluding references", so exclusion is the house convention. The cheapest cuts that
bring it back, in order, are §5.3 (errors in pixels, ~0.6 pp) and the per-recording
reconstruction table (~0.35 pp). If a venue counts references in the limit, roughly
four pages have to go. **Confirm the rule before trimming
anything.**

`\iffull` only ever adds **evidence**: each item it restores is a table or figure
whose numbers the shorter builds already state in their text — the positioning table,
the rollout table, the before/after representation table, the two Module 8 study
tables, and the two figures drawn over real endoscopic frames. The **pipeline
schematic, the architecture figure and the per-recording reconstruction table are not
gated**: a paper about nine modules needs its schematic and its network in every
build, and the reconstruction spread is evidence for a claim the text makes.

`\ifcompact` is the one that removes **argument**, which is why it is a separate
switch: it drops the cost-of-inference and failure-localisation sections and
substitutes a one-paragraph form of the root-cause analysis. All three builds compile
with no overfull boxes and no unresolved references; both are checked before every
handover, because gating floats is exactly how `Table ??` reaches a submitted PDF.

## Filling the reviewer gaps

`../../module10_reviewer_gaps.py` holds the three measurements this paper names as
missing. Paste the whole file into a Colab cell below the Module 6 setup cells; it
prints a menu, then `run("A")` in the next cell executes a study in that runtime.
`python3 module10_reviewer_gaps.py A` prints one to paste by hand instead.

**Study A is wired to Module 6's real API** (`load_scene`, `scene_at`, `render_rgb`,
`propagate_motion`, `predict_direct`, `psnr_u8`, `videos`) and checks all of them are
present before it runs. **B and C are scaffolds**: the protocol and output schema are
right, but Module 5 and Module 7 do their training and evaluation inline rather than
in callable functions, so those two need wiring first. Each says so at the top.

| Study | Cost | Closes |
|---|---|---|
| **A** image-space evaluation | **done** (1163 s, 28 Nov 2026) | that the supervision target is the reconstruction's own output. Result in `../../results/module10_imagespace.json` |
| **B** leave-one-recording-out *(scaffold)* | ~3 h | that selection and reporting use the same windows |
| **C** EndoNeRF public benchmark *(scaffold)* | ~4 h | that no number here is comparable with a published one |

Study A's outcome, so nobody has to re-derive it: 240 renders over 80 held-out
origins. Full frame 23.60 dB against 23.30 dB static and 27.26 dB reconstructed —
**7.7 % of the headroom recovered**; inside the tissue mask, 11.6 %. Paired over the
ten recordings (not over the correlated renders), the tissue-mask gain holds on 9 of
10, median +0.65 dB, exact two-sided *p* = 0.004. It is concentrated at short horizon:
20 % recovered at *k*=1, −0.3 % at *k*=3. Section "What the supervision target is, and
is not" reports all of it, including what it does not support.

If `run("A")` raises `OSError: File '(A).py' not found`, `run` is not defined in that
runtime — Colab's automagic silently rewrote the call as the `%run` magic. The Module
10 cell has not executed in the session (usually because the runtime restarted, or the
runtime type was switched to GPU, after it did). Re-run it, and call it as
`globals()["run"]("A")`, which fails loudly instead.

Each writes `module10_*.json` to Drive. Copy it into `results/` and rebuild: the
manuscript already carries `\ifhaveimagespace`, `\ifhavelovo` and `\ifhavebenchmark`,
so the image-space paragraph in Section "What the supervision target is, and is not"
switches from naming the measurement as absent to reporting it, with no prose edited
by hand.

## Figures and patient data

`figures/qualitative.png` and `figures/denoising.png` draw the predicted motion field
over real endoscopic frames. They are **not committed**, for the same reason
`demo/clinical/frames/` is not. Fetch them before building a submission copy:

```bash
./fetch_figures.sh gdrive:EndoGaussian        # or a path to a Drive mount
```

Without them the paper still compiles; under `\fullfalse` it does not reference them
at all.
