# Test plan, test cases and test results

**Project S26-017-R-GASR — 4D Surgical Scene Reconstruction and Deformation Prediction**
FAST NUCES Islamabad · Ahmad Rashad (22i-1175), Shehroz Kashif (22i-0771),
Humair Khan (22i-2623) · Supervisor: Dr Akhtar Jamil

Last executed **30 November 2026**; the automated suites were re-run unchanged on
**2 December 2026**. Every figure in Section 5 is the output of a run performed on
that date on the machine described in Section 3; none is quoted from memory.
Section 6 states what is *not* covered, in the same detail as what is. Section 7 is
the manual dry run of the demonstrator, performed on 2 December 2026, which is the
only layer that tests what the room will see.

---

## 1. What this document covers

The system is nine modules (`README.md`). They do not all admit the same kind of
testing, and pretending otherwise would be the dishonest way to write this document.

Modules 1–3 reconstruct a 4D Gaussian scene; they need a GPU, a Google Drive
workspace and roughly seventeen minutes per recording, and their output is a
photometric fit whose correctness is a *measurement*, not an assertion. Modules 5–7
train and evaluate models over hours. Neither class of work can be put behind a
unit test that runs in seconds on a laptop.

So verification is layered, and each layer answers a different question:

| Layer | Question it answers | Where |
|---|---|---|
| **1. Static analysis** | Does any module read a name nothing binds? | `tools/preflight.py` |
| **2. Automated tests** | Do the pure, portable parts behave as specified? | `tests/`, `demo/clinical-src/src/` |
| **3. Quality gates** | Did the trained model clear its release bar? | `module5_quality_tests.py` → `results/module5_quality_tests.json` |
| **4. Measured evaluation** | How good is it, against what? | Modules 6–8, reported in `paper/lncs/` |
| **5. Manual dry run** | Does the thing a person drives actually behave in the room? | §7, recorded by hand |

Layer 4 is the research result and is reported in the manuscript. This document
covers layers 1–3 and 5. Layer 5 exists because the other four cannot reach it: a
suite that passes under happy-dom says nothing about whether the page opens by
double-click on a machine with the wifi off, which is the only way it will ever be
shown.

---

## 2. Test strategy

Three principles decided what got a test and what did not.

**Test what ships, not what trains.** A training run is not reproducible in a test
suite, but the artefacts it produces are. The suites therefore target the exported
demonstrator, the inference server, the paper's table generator and the notebook-cell
contracts — every piece that an examiner, a reader or a clinician would actually
touch.

**Test the properties that failed before.** Several suites exist because a specific
defect reached a deliverable. `tests/app.test.js` checks that the built page carries
no `<script type="module">`, because that exact tag made the demonstrator render a
blank page from `file://` on a real browser while passing every unit test under a
headless DOM. The comment in each such test names the failure it is guarding.

**Make the untestable parts loud instead.** Where a property cannot be asserted
offline, the code is required to *declare* it. The export cell must state when its
camera intrinsics are assumed rather than measured; the demonstrator must say so on
screen; and there are tests for those declarations. This converts an unverifiable
claim into a verifiable disclosure.

---

## 3. Test environment

| | |
|---|---|
| OS | Linux 7.3.4 (Fedora 44) |
| Python | 3.14.10 |
| pytest | 9.2.0 |
| Node.js | v22.23.2 |
| Vitest | 5.1.1, `happy-dom` environment |
| Hardware | CPU only — **no GPU, no Drive mount, no network** |

That last row is the point. The whole of layers 1–2 runs on an ordinary laptop with
no access to the pipeline's infrastructure, which is what makes it runnable by a
marker rather than only by us.

### Reproducing the run

```bash
pip3 install pytest                                   # the only test dependency
python3 -m pytest tests/ -q                           # layer 2, Python
node --test tests/app.test.js                         # layer 2, shipped artefact
cd demo/clinical-src && npm test                      # layer 2, demonstrator source

python3 tools/preflight.py "FYP_MultiVideo_Pipeline_(11).ipynb" \
    module5_diffusion.py module6_prediction.py \
    module7_baselines.py module8_hpo.py module9_demo_export.py   # layer 1
```

Three Python tests are gated behind `GASR_SLOW=1` because they run a sampler
thirteen times slower than the cached path; one is gated behind `GASR_RESULTS`
pointing at a downloaded result tree. Both gates are deliberate: the default run
reports them as skips rather than silently passing. To run everything:

```bash
GASR_SLOW=1 GASR_RESULTS="$PWD/results" python3 -m pytest tests/ -q
```

Section 5 reports both runs, because the fast one is what a marker will execute and
the complete one is what actually clears the suite.

---

## 4. Test cases

215 automated cases in 11 files under three runners — pytest, `node --test`, and
Vitest. Grouped below by the property each group establishes; the test function names in the repository are full sentences, so the
tables give the group and the count, and the source is the authoritative list.

### 4.1 `tests/test_make_tables.py` — the paper cannot print a number it did not measure

10 cases. This suite exists because a partially-written result file is the realistic
failure, not a missing one: Module 6 writes its metrics before the rollout section
runs, so an interrupted run leaves one key absent and every other key present.

| ID | Group | Cases | Property |
|---|---|---|---|
| MT-1 | `TestIncompleteModule6` | 4 | A present-but-incomplete file falls back per *field*, never emits a literal `nan`, prefers the live value, and reports the provenance of every macro |
| MT-2 | `TestNoModule6` | 1 | With no result file at all, the transcription log is used |
| MT-3 | `TestStaleComparisonIsBypassed` | 1 | A superseded comparison can never override a live one |
| MT-4 | `TestEveryProseMacroIsDefined` | 3 | With *no* result files, every macro the prose references is still defined — the paper compiles showing `[pending]` rather than failing |
| MT-5 | `TestDuplicateGuardFires` | 1 | A macro defined twice is rejected |

### 4.2 `tests/test_module8_cell.py` — one study can run without the others

12 cases. Studies A and B cost 14.3 GPU-hours and are finished; running Study C alone
must not invalidate them.

| ID | Group | Cases | Property |
|---|---|---|---|
| M8-1 | `TestTheCellIsTheFile` | 2 | Exactly one notebook cell holds Module 8, and it is self-contained |
| M8-2 | `TestOneStudyCanRunAlone` | 5 | Previous results reload, results save after every study, run-flags are independent, a disabled study still appears in the figure, and Study C states that its numbers are not comparable |
| M8-3 | `TestTheStudyCCell` | 5 | The generated Study C cell matches the generator, carries A and B through, is self-contained, and declares itself generated |

### 4.3 `tests/test_module9_export.py` — the demonstrator's payload is honest

25 cases. The export cell imports torch and reads `DRIVE_BASE` at import time, so it
cannot be imported in a test at all; the helpers under test are lifted out by AST,
which is itself enforced.

| ID | Group | Cases | Property |
|---|---|---|---|
| M9E-1 | `TestHelpers` | 7 | Index selection, zero-padded frame mapping, motion-by-horizon (including a static window reported as zero, not null), and a browser-loadable JS payload |
| M9E-2 | `TestExportContract` | 4 | No authored verdict survives in the payload; spread is exported per horizon; the demo uses the same calibration as the headline figure; a missing dependency is named rather than raising `NameError` |
| M9E-3 | `TestNotebookSync` | 4 | The `.py` mirror and the notebook cell are byte-identical, for the module and both generated cells |
| M9E-4 | `TestOverlayProjection` | 6 | A point on the optical axis lands at the principal point; projection is resolution-independent; a point behind the camera does not blow up; real intrinsics are marked calibrated and absent ones are marked uncalibrated |
| M9E-5 | `TestCalibrationIsNotAssumed` | 4 | A nominal field of view is never reported as measured, even when the FOV field is missing entirely |

### 4.4 `tests/test_module9_smoke.py` — the export cell runs end to end

17 cases. A fake Module 6 is placed in globals and the real cell is executed against a
temporary Drive tree, because the two runtime errors this suite was written for
survived both `compile()` and the name checker — nothing had ever executed the cell.

Covers: every required payload field present; span is twice the radius; each horizon
has its own geometry and its own spread; spreads differ across horizons and are real
positive radii; frame indices follow the stated convention and every referenced frame
was written; frames are downscaled JPEGs; every origin lies in the held-out tail; the
JS and JSON payloads are identical; and timing, calibration and a missing frames
directory all degrade with a stated reason rather than failing.

### 4.5 `tests/test_module9_standalone.py` — the one-hour-saving cell is not a liability

16 cases. A complete Drive tree is fabricated — including a real, tiny diffusion
checkpoint built from the cell's own `ConditionalDenoiser` — and the cell is executed
on CPU. This exercises the chain static checking cannot see: bundle loading feeding
`arch_cfg` into the model, anchor replay, Savitzky–Golay smoothing, the calibration
fit, DDIM sampling and the payload write.

The two cases that matter most for integrity: **calibration is fitted on training
origins only**, and the cell **writes nothing back over the checkpoint or the
dataset**.

### 4.6 `tests/test_serve_auth.py` — the clinical server's gate

27 cases, the largest single suite, covering password hashing (the password is never
stored, salts differ per hash, a corrupt record fails closed, the iteration count is
not quietly weak), account handling (first-run seeding, file permissions, lockout
after repeated failures, lockout cleared on reset), sessions (unguessable tokens,
expiry, unknown-token refusal), the HTTP gate (unauthenticated `/predict` refused,
forged cookie rejected, `HttpOnly` and `SameSite` set, sign-out closes the gate), and
three repository-level checks that **no password hash and no account store is ever
committed** and the built page carries no credential.

### 4.7 `tests/test_serve_engine.py` — the server runs the paper's model, not a copy

18 cases (3 slow-gated). Establishes that `serve/` defines no model classes of its own
and extracts them from the module instead, failing loudly on a rename; that the
parameter count and checkpoint epoch are the ones the paper reports; that window
slicing matches Module 9; that training origins are refused and the two refusal
messages differ; that a prediction is constant velocity plus the calibrated
correction; and that the server binds loopback only and needs no third-party web
framework.

### 4.8 `tests/app.test.js` — the shipped artefact still opens by double-click

9 cases, run under `node --test`. This is a repository-level guard on the *built*
file, duplicating the build's own check on purpose: the build check stops a bad
artefact being produced, and this stops a bad one being committed, which is the
failure that would actually reach the viva. It asserts the page loads no module
script, the bundle runs after its mount element exists, no network origin is
referenced, and the build source is not inside the folder that goes on a USB stick.

### 4.9 `demo/clinical-src/src/*.test.ts` — the demonstrator's logic and claims

81 cases under Vitest with `happy-dom`.

| File | Cases | Property |
|---|---|---|
| `core.test.ts` | 28 | The metrics (mean point error, motion travelled, skill and span percentages, ranking) and — importantly — the **claim discipline**: a baseline that wins is named honestly, an exact tie is reported as indistinguishable rather than a win, no scene hard-codes a comparative claim, no scene states an absolute physical unit, a nominal field of view is not treated as measured, and placeholder mode never yields a verdict |
| `live.test.ts` | 28 | Live inference against the server: no request is attempted from `file://`; every way a server can be absent is survived; a server serving another video or a different point count is refused with a reason; sign-in, lockout and mid-demo death are all handled |
| `App.test.tsx` | 25 | Every scene renders in placeholder mode and against a real payload at both horizons; walking the whole deck in placeholder mode never states a verdict; a degenerate horizon is stated; a server that dies mid-demo falls back to the exported data; the sign-in gate appears only when the server asks for one |

**Why so many tests about what the demonstrator may claim.** The demonstrator is the
artefact an examiner or a clinician sees. A UI that overstates a result is a worse
failure than one that crashes, because it is not visible. These cases make the
honesty of the display a tested property rather than an intention.

---

## 5. Test results

### 5.1 Summary — runs of 30 November 2026

**Complete run**, every gate enabled (`GASR_SLOW=1`, `GASR_RESULTS` set):

| Suite | Cases | Passed | Failed | Skipped | Duration |
|---|---:|---:|---:|---:|---:|
| `tests/` (pytest) | 125 | **125** | **0** | **0** | 283.6 s |
| `tests/app.test.js` (node) | 9 | **9** | **0** | 0 | 0.11 s |
| `demo/clinical-src` (Vitest) | 81 | **81** | **0** | 0 | 4.3 s |
| **Total** | **215** | **215** | **0** | **0** | **≈4 min 48 s** |

**Default run**, as a marker would execute it with no environment set — identical
except that the four gated cases report as skips:

| Suite | Cases | Passed | Failed | Skipped | Duration |
|---|---:|---:|---:|---:|---:|
| `tests/` (pytest) | 125 | 121 | **0** | 4 | 36.4 s |
| **Total** | **215** | **211** | **0** | **4** | **≈41 s** |

**No test fails in either configuration.**

### 5.2 Python suite, per file (default run)

| File | Passed | Skipped | Duration |
|---|---:|---:|---:|
| `test_make_tables.py` | 9 | 1 | 0.69 s |
| `test_module8_cell.py` | 12 | 0 | 0.19 s |
| `test_module9_export.py` | 25 | 0 | 0.43 s |
| `test_module9_smoke.py` | 17 | 0 | 1.97 s |
| `test_module9_standalone.py` | 16 | 0 | 21.58 s |
| `test_serve_auth.py` | 27 | 0 | 6.69 s |
| `test_serve_engine.py` | 15 | 3 | 5.89 s |

### 5.3 The four gated cases — skipped by default, passing when enabled

All four **pass** in the complete run above. They are gated out of the default run
for cost, not because they are unreliable.

| Test | Gate | Reason |
|---|---|---|
| `test_make_tables.py:121` | `GASR_RESULTS` | Needs a downloaded close-out result tree; the default run has no Drive mount |
| `test_serve_engine.py:160` | `GASR_SLOW=1` | Hoisting the context encoder is exact — runs the uncached sampler |
| `test_serve_engine.py:175` | `GASR_SLOW=1` | Expanding one encoded context is arithmetic, not a shortcut |
| `test_serve_engine.py:212` | `GASR_SLOW=1` | The cached sampler is bit-identical with `eta` |

The three slow tests verify that the server's caching optimisations are *exact* — that
the fast path returns what the slow path would. Running them takes the Python suite
from 36 seconds to 4 minutes 43, which is why they are opt-in. They are the right
kind of test to gate: the property is a guarantee about an optimisation, and the
optimisation changes rarely. They were run for this document and they pass.

### 5.4 Static analysis — layer 1

```
python3 tools/preflight.py "FYP_MultiVideo_Pipeline_(11).ipynb" \
    module5_diffusion.py module6_prediction.py module7_baselines.py \
    module8_hpo.py module9_demo_export.py

→ PASS: 0 suspect name(s)
```

A clean report here is weak evidence and the tool's own documentation says so: it
catches names read but never bound, not shape mismatches, missing Drive files or OOM.
It is run before every GPU session because a `NameError` forty minutes into a Colab
run is expensive and entirely avoidable.

### 5.5 Model quality gates — layer 3

Six release gates applied to the trained predictor over the **full 1,298-window
held-out set**, at the checkpoint reported throughout the paper (epoch 100,
`cv_residual` target, window 32, 20 DDIM steps, 4 samples). Recorded in
`results/module5_quality_tests.json`.

| Gate | Checks | Result |
|---|---|---|
| QT1 | Loss converged by at least 30 % | **PASS** |
| QT2 | Chamfer Distance beats the naive no-motion baseline | **PASS** |
| QT3 | Stochastic samples are genuinely diverse | **PASS** |
| QT4 | The chosen DDIM step count is sufficient | **PASS** |
| QT5 | Beats naive **at every horizon**, not only on average | **PASS** |
| QT6 | There is signal in displacement space, not just position space | **PASS** |

**All six pass.** Chamfer Distance 0.01307 against 0.01623 naive (**19.5 % better**)
and 0.01426 constant velocity (**8.3 % better**).

---

## 6. Coverage, and what it does not reach

Stated plainly, because an examiner will find it faster than we could hide it.

**Not covered by automated tests:**

- **Modules 1–3** (preprocessing, 4D Gaussian reconstruction, trajectory extraction).
  These require a GPU and a Drive workspace and produce a photometric fit. They are
  verified by measurement — PSNR and SSIM per recording, reported in the manuscript —
  not by assertion.
- **Modules 5–7** (training, inference, baseline comparison) have no unit tests. Module
  5 is covered by the six quality gates above; Modules 6 and 7 are verified by their
  measured output, including a paired exact Wilcoxon test with Holm–Bonferroni
  correction across ten recordings.
- **Rendering correctness** of gsplat itself, which is a third-party dependency.

**The honest summary of the shape of this suite:** coverage is deep on the parts that
ship to a reader or a user — the demonstrator, the server, the paper's number
pipeline, the notebook-cell contracts — and absent on the parts that run on a GPU,
where verification is by measurement instead. That is a defensible split for a
research project, but it is a split, and we are not claiming 215 tests mean the
research pipeline is unit-tested.

**What we would add next, in order:** a CPU-sized integration test for Module 4's
windowing (pure NumPy, no GPU needed, and currently untested); a fixed-seed
regression test pinning Module 7's baseline ranking so a refactor cannot silently
reorder it; and a Module 1 test on frame-timing recovery, which `ROADMAP.md` §1.4
records as a known correctness defect.

---

## 7. Manual dry run of the demonstrator — 2 December 2026

The automated suite checks the demonstrator's logic and its built artefact. It cannot
check what the room sees. This is the record of driving the shipped page the way it
will be driven at the viva: opened from `file://` by double-click, in real Chrome, at
projector resolution, with no server and no network.

**Method.** `demo/clinical/index.html` opened as `file:///…/demo/clinical/index.html`,
window set to 1920 × 1080, every scene visited, every control exercised, console and
network recorded throughout.

### 7.1 What passed

| Check | Result |
|---|---|
| Opens from `file://`, no server | Yes |
| Console errors or warnings, whole session | **None** |
| `demo_data.js` actually requested | Yes — 200 |
| Network requests | 5, all `file://`, all 200, no failures |
| External dependencies | **None.** Two inline `<script>` blocks, no `src`, no CDN, no webfont fetch — works with the wifi off |
| Header integrity flag | Reads `MEASURED` |
| All seven scenes render | Yes |
| `next` / `back` buttons | One scene per click |
| Arrow keys | One scene per press, wraps at both ends |
| `play` / `pause` | Frames advance ~9 fps and loop (00246 → 00298 → 00246) |
| `1 frame` / `3 frames` | Recomputes the comparison table and the claim line |
| `reset view` | Returns the 3D camera |
| `degenerate_horizons` | `[]` — empty, so no panel is showing a degenerate horizon |

Total payload 4.1 MB: `index.html` 236 KB, `demo_data.js` 3.3 MB, 53 frames 584 KB.

### 7.2 What the dry run found

**1. The demonstrator wins at one frame ahead; the paper says constant velocity wins.**
At the `1 frame` setting the page states *"GASR (ours) is the closest prediction 1 frame
ahead"* — 53% of distance moved against straight-line motion's 55%. The manuscript
concedes the opposite at k = 1 (constant velocity 0.00300, ours 0.00311, pooled over ten
recordings). Both are true: the page computes from *one* sequence, as its own body text
says, and the paper pools. Nothing here is wrong, but the two statements sit one slide
apart and an examiner who has read §5 will notice. **Have the answer ready rather than
discovering it at the podium.**

**2. The sequence on screen is one of the two the image-space study scores negative.**
`demo_data.js` carries `workspace_video4`. In `results/module10_imagespace.json`,
video4 recovers **−3.9%** of the rendering headroom — one of only two negative
recordings out of ten. The demonstrator is therefore running on a recording that the
paper's own image-space test says prediction makes *worse* to render, while the page
shows it winning on geometry. That is a real and defensible distinction — MPE measures
geometry, PSNR headroom measures the rendered image, and the paper reports both — but
it is only defensible if said out loud. The manuscript does not name which recordings
were negative, so this is not visible to a reader; it becomes visible the moment anyone
asks which recording the demo is.

*Recommendation: keep video4 and own it.* "This is one of our two worst recordings by
the rendering metric and it still wins on geometry" is a stronger sentence than
anything a cherry-picked recording buys, and switching now would invite the question
of why.

**3. Rapid repeated presses advance only one scene.** `App.tsx:139` calls `go(si + 1)`
with `si` read from the closure rather than a functional updater, so several events
dispatched inside one React commit all compute the same destination. Six synchronous
clicks advance one scene. At any human pace — including a presentation clicker — it is
correct, which is why the keyboard walk above passes. It matters only if someone taps
twice quickly and reads the missing second step as a frozen page.

**4. Scene navigation wraps.** `go()` takes the index modulo seven, so pressing → on
scene 7 lands on scene 1. Overshooting the end restarts the demonstration rather than
stopping on the closing slide.

**5. The header's leading number is unlabelled and disagrees with the data.**
`App.tsx:233` prints `data.video`, which is the string `"3"`, with no caption — the top
of the screen reads "3 · 256 points · 50 held-out moments". Beside a page whose controls
are labelled "1 frame" and "3 frames", a bare "3" invites the reading "three frames
ahead". The underlying workspace is `workspace_video4`, so the two identifiers do not
even agree.

### 7.3 Verdict

The demonstrator is sound: it opens the way the spec promises, on its own, offline, with
no errors, and every control does what it says. Findings 3–5 are cosmetic or
pace-dependent and none of them will stop a demonstration. Findings 1 and 2 are not
defects at all — they are places where the demonstrator and the manuscript are each
correct about different things, and the only risk is being asked to reconcile them
without having thought it through first.

---

## 8. Defects found by this suite

Four, each of which had reached or would have reached a deliverable:

1. **A blank demonstrator on `file://`.** The built page carried a
   `<script type="module">` tag, blocked on the file origin. It passed every unit test
   under a headless DOM and rendered nothing in a real browser. Now guarded by
   `tests/app.test.js`.
2. **Two runtime errors in the Module 9 export cell** that `compile()` and the name
   checker both missed, because the cell had never been executed. Found by
   `test_module9_smoke.py`, which executes it.
3. **A literal `nan` reaching the PDF.** A per-file fallback treated an incomplete
   result file as authoritative, and `nan` is valid LaTeX, so nothing downstream
   complained. Now a per-field fallback, guarded by `test_make_tables.py`.
4. **Assumed camera intrinsics presented as measured.** Caught by
   `TestCalibrationIsNotAssumed`, and the demonstrator now declares the assumption on
   screen.
