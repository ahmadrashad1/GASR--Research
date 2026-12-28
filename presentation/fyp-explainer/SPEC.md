# SPEC — "Ten Modules": the S26-017-R-GASR explainer

A narrated walkthrough of the whole FYP, for a viewer who has not seen the project:
the idea, then every module, then the defects we hit and how we cleared them, then
the numbers — ending in a rehearsal of the demo and the four questions the panel
will ask.

**Audience.** Two readings at once. A panel member who has read nothing, and the
three of us the night before the viva. Everything the second audience needs — the
attack and the answer — is said out loud rather than implied, because that is the
part a slide cannot carry.

**Length** ~11 min · 1920×1080 · 30 fps · narrated throughout.

---

## The one idea

> Every system in this literature describes deformation that has already happened.
> This one predicts deformation that has not — from geometry alone, with no clinical
> label, and it reports how far to trust itself.

---

## Design: inherited, not invented

The deck, the report, the demonstrator and the viva film already share one visual
system. This film uses the same one so that a panel sees one project and not four.
Nothing below is a new decision.

| | |
|---|---|
| Ground | `#ffffff` — paper, not a dark deck. The project's documents are white. |
| Ink | `#2a1412` oxblood |
| Accent | `#d62828` — **the claim, our number, one word a shot.** Nowhere else. |
| Flesh | `#a85a4a` — only what we are measured *against* |
| Dim | `#6f5b58` — provenance, sources, units |
| Type | IBM Plex Sans / IBM Plex Mono, embedded in `assets/fonts/surgical.css` |

**Banned by name**, because they are the defaults this subject attracts:
a dark "AI" background; a neon cyan or electric-blue accent; a rotating 3-D point
cloud used as wallpaper; a hex-grid or circuit-board motif; a "brain" icon; three
cards in a row; an icon in a circle beside each heading; numbered chips (01 / 02 /
03) on anything that is not genuinely a sequence; a bar that fills as a progress
meter; a generic stock-surgery photograph.

**Reading floor.** 28 px is the smallest type in the film. The deck's 19 px label
does not survive a projector, and this will be played in a room.

---

## The spine

Not a tour of ten modules. One tracked point of tissue, followed from the camera to
the claim, and the modules are what happen to it on the way. The point is on screen
within the first ten seconds and is still on screen at the end.

Each module scene therefore answers three questions in this order, and only these:
**what arrives, what the module does to it, what leaves.** A module that only exists
to produce a number gets the number, and one line on what the number licenses.

---

## Shots

Voice is the clock throughout: every reveal lands on the word that names it, and no
on-screen line is read aloud verbatim.

| # | Scene | Shape | What is on screen |
|---|---|---|---|
| 1 | `s01-open` | A situation, then a question | The real endoscopic frame, held. A timestamp ticks. The frame dims to say "this is the past"; the question prints over it. |
| 2 | `s02-idea` | The claim, once | Three facts arriving as the voice names them: 10 recordings, 512 points, 1–3 frames. No labels anywhere — stated as an absence, struck through. |
| 3 | `s03-pipeline` | Steps in order | The ten modules drawn once, as a spine with four bands. This is the only full diagram in the film; every later scene lights its own node on it. |
| 4 | `s04-m1` | Before / after | A frame kept, a blurred frame rejected, an instrument masked. Depth arrives as a surface under the frame. |
| 5 | `s05-m2` | A field that bends | Static Gaussians, then the deformation network displacing them. 26.37 dB lands; the honest gloss ("stable enough to track") lands with it. |
| 6 | `s06-m3` | One chosen out of many | Farthest-point sampling spreads 512 anchors. Then **identity**: anchor 41 highlighted across two frames, the same colour both times. |
| 7 | `s07-m4` | A window sliding | 32 frames of context, k = 1,2,3 beyond it. The time split drawn as a cut, with the reason ("a shuffle leaks the answer"). |
| 8 | `s08-m5` | The object is the explanation | The denoiser drawn as a machine: two encoders, time-attention, two cross-attention stages, horizon embedding. Built part by part as each is named. |
| 9 | `s09-residual` | A myth turned over | What the model predicts. "Position" struck through; "the correction to constant velocity" printed over it, with the degenerate solution shown moving up a bar. |
| 10 | `s10-defect` | The failure, in four beats | 8th of 11. Direction right, magnitude zero. The scale argument drawn to scale — the displacement bar genuinely invisible beside the coordinate bar. |
| 11 | `s11-repair` | Before / after | The formula, then the recovery: cosine 0.707 **and** magnitude 0.963. Rank slides 8 → 1. |
| 12 | `s12-gates` | Six gates | Six rows, each opening as its gate is read, each with the measured value that opened it. The sixth is the one that explains the other five. |
| 13 | `s13-m6` | Three outputs | Rollout to 10 steps; five futures drawn as five faint paths; the calibration factor per horizon. |
| 14 | `s14-trust` | A number that lands | r = 0.76. The spread against realised error, as a scatter that resolves into a line. |
| 15 | `s15-m7` | The comparison | Eleven methods as a ranked column, ours arriving last and landing first. **The slide the viva needs.** Real MPE values, mono, right-aligned. |
| 16 | `s16-sig` | Significance | Ten recordings paired, ten wins. p = 0.010, worst Holm-corrected 0.014. |
| 17 | `s17-m8` | A knee in a curve | Steps × samples. The cheaper-and-better point marked; 5× marked beside it. |
| 18 | `s18-m9` | A real screenshot | The demonstrator, with the thing you click circled. "Double-click. Wifi off." |
| 19 | `s19-m10` | The attack answered | Geometry leaves the frame; image space replaces it. +0.65 dB, 9 of 10, p = 0.004. |
| 20 | `s20-defence` | Four questions | Question in red italic, answer in ink beneath. One pair at a time, held long enough to be memorised. |
| 21 | `s21-close` | One line | The claim, alone. The tracked point still there. |

---

## Sound

A sparse, slow underscore — low strings and soft piano, no drums, no build — held at
0.14 under the voice throughout, because the film is ten minutes long and a bed that
develops would fight 50 narration lines. It opens at s02 (s01 is the voice and the
room) and ends on a bar under s21.

Effects only where there is a cause: a low tick as each measured number lands, and
one riser into s15, the ranking — the single payoff of the film.

---

## Honesty rules this film is held to

The brief asks for the results to be put optimistically. That is done by **ordering
and framing**, never by omission:

- Every number on screen traces to a file in `results/`. Nothing is typed by hand.
- Where we lose, we say it before the panel can: constant velocity at k = 1 is
  stated in s20 with the margin named.
- Reconstruction at 26.37 dB is said out loud in s05, with why it does not weaken
  the claim, rather than left for an examiner to find.
- The FYP-1 reconstruction comparison table is **not** used anywhere in this film.
  Its published figures are wrong by about 8 dB.
- No clinical claim. The film says, in s20, that this supports no decision about a
  patient.
