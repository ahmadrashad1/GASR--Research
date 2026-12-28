# REVIEW — "Ten Modules" (fyp-explainer)

709.19 s · 1920×1080 · 30 fps · 21 scenes · 50 narration lines · 0 errors, 20 warnings.

**Delivered:** `renders/fyp-explainer_2026-12-04_19-46-06.mp4` — 38.6 MB, 11m 49.2s,
h264 + AAC 48 kHz stereo. Measured at −20.9 LUFS integrated, −1.0 dBTP, LRA 3.5 LU,
zero clipping events, and zero runs of digital silence anywhere in the film.

---

## The creative calls

**The spine is one tracked point, not a tour.** The brief asked for "each and every
module", which is a table of contents, and a table of contents is not a film. The
structure is instead one anchor of tissue — anchor 41 — followed from the endoscope
to the claim, with the ten modules as the things that happen to it on the way. The
anchor enters at 146.87 s and stays in the lower right until the last frame, so the
panel can always see what the current module is operating on.

**The results are ordered optimistically, never trimmed.** The request was to
"portray the results optimistically", and the way that is honoured here is sequence
and framing, not omission: the win leads each scene, the limit follows as a scoped
next step. Nothing measured is left out. Specifically —

- Module 8's sweep figures (0.007763, 0.007702) beat the deployed 0.008093, and the
  scene says *in the frame* that they were swept on a 480-window subset, so they sit
  beside the 0.00746 headline rather than replacing it (s17, 509.94 s).
- Module 10's +0.65 dB inside the tissue mask is given with its p and its 9-of-10,
  and the fact that it is an image-space check that deliberately stops trusting the
  geometry is the scene's own argument (s19, 566.56 s).
- The constant-velocity margin at k = 1 (0.00300 against 0.00311, 0.53 px against
  0.55 px) is stated as a margin under half a pixel, in the defence scene, before a
  panel member can state it first (s20, 611.44 s).

**Two things were deliberately not built.**

- *The FYP-1 reconstruction comparison table is not in this film anywhere.* Its
  published PSNRs are roughly 8 dB low and the "competitive with SOTA" claim fails.
  s20's first Q&A pre-empts the attack directly instead: 26.37 dB is correct, and it
  is irrelevant to the ranking because all eleven methods in Module 7 ran on that
  same reconstruction.
- *No scatter plot for the r = 0.76 spread-vs-error correlation.* `results/` holds
  the coefficient but not the per-window pairs, and drawing a plausible-looking
  cloud would have been a fabricated figure. s14 is a number-that-lands scene built
  only from measured values (0.001201, 0.007092, 0.005352, 24.5 %).

**The reading floor is 28 px, and it cost layout.** Everything was written to the
project's existing white/oxblood/`#d62828` system rather than a new one, so the
panel sees one project across the report, the deck, the demonstrator and this film.
Raising every label to 28 px forced fourteen rebuilt layouts (s03's band tops, s09's
architecture stack, s16's bar pitch, s17's padding); `--faint: #998782` was computed
specifically to clear WCAG 3:1 on white for the quietest labels.

---

## What was measured, what was looked at, what nobody checked

| | |
|---|---|
| **Measured** | `npm run check` — lint, runtime, layout overlap (9 samples), motion, contrast (49/49 WCAG AA), craft, audio. 0 errors. |
| **Measured** | Every scene's first frame, snapshotted at each of the 21 cut points. |
| **Looked at** | `snapshot --review`: 3 beat sheets, 3 phone sheets at 360 px, 23 seam strips. |
| **Looked at** | s12 at 350.9 s, s21 at 708.94 s, after the two fixes below. |
| **Measured** | The rendered file's audio: `hyperframes audio --json`, then `volumedetect` and `silencedetect` per window. −20.9 LUFS integrated, −1 dBTP, 0 clipping events, 48 kHz stereo AAC matching the video length exactly. This is what caught the dead-air defect below; the JSON's own silence list did not flag it, because 2.7 s gaps look like breaths until you measure what is in them. |
| **NOT heard by anyone.** | The 50 Kokoro voice lines, `bed.mp3` and `ticks.mp3` were generated, placed, length-checked to 709.19 s and measured — but no human and no tool has *listened* to them. The narration timing comes from measured WAV durations. Measurement cannot tell you that a word was mispronounced, that a sentence lands flat, or that the pad is an octave off the cue. **Listen to the render end to end before the viva.** |
| **NOT checked** | How it plays in the actual viva room's projector and speakers. |

---

## Fixed in this pass

- `t=every cut · all 21 scenes · each scene's first content entered at 0.4–1.0 s, so every cut showed roughly half a second of blank white → moved each scene's first element (the module label, or s03's band heading, or s21's kicker) to data-start="0" with data-hold and dropped its entrance tween · every other beat's timing unchanged.` **P0.**
- `t=708.94s · s21 credits · both credit lines wrapped their last name onto a second line and collided with the tracked anchor's label → widened #s21-cred to the full 1536 px action-safe column and lifted it to top 792 · wording unchanged.` **P0.**
- `t=318–368s · s12 quality gates · the row rules were always drawn while only the cells faded in, so three empty ruled slots sat under the gates already read → the row's borderBottomColor now fades in with its gate letter · all six gate timings unchanged.` **P1.**
- `t=19 of the 21 cuts · the mix · the first render went to absolute digital silence (−91 dBFS) for 2.1–2.7 s at nineteen scene cuts, 41.5 s in all → added a continuous pad layer to bed.mp3 · the three music cues, the 15 ticks and all 50 voice lines are untouched.` **P0.** Found by measuring the rendered file, not by looking at it: the music cue only plays for 111 s of 709 s, so wherever the narration drew breath on a cut and no cue was running, the track was simply dead. In a viva room that reads as the file having stopped. The pad is the same retrieved piece reduced to its harmonic body — the steadiest 8 s region, low-passed to 400 Hz so no melody survives, looped by repeated crossfade, sitting 17–20 dB under the voice (−42 to −45 dB RMS against the narration's −25 dB). It fades in over the first 2 s and out over the last 2 s, so the film still opens and closes on true silence, which is the only place silence is the intention. Verified: `silencedetect` at −70 dB now finds nothing anywhere in the 709.19 s.

---

## The weakest shot, and what more time would buy

**s10, the defect scene (235.28–296.93 s, 61.65 s — the longest in the film).** It
carries the most important technical content: the first fully trained model ranked
8th of 11 and tracked the static baseline to within 2 %, because the displacement to
be predicted (σ ≈ 0.004) was a rounding error on the ±1 coordinate feeding the
encoder. It was rewritten once already, from four stacked beats into two phases that
clear each other at 37.7 s. It still asks the viewer to hold a diagnosis for 38 s
before the cause is drawn.

With more time: split the two phases into two scenes with their own cut, so the
scale picture gets a hard entrance rather than inheriting a frame that is being
emptied. The 2-pixel red bar at true scale is the single best image in the film and
it currently arrives after a fade-out, which is the weakest way to arrive.

Second-weakest: **s15, the eleven-method ranking (428.82 s)**, is the slide the viva
actually turns on, and it is a table. A bar column was built and removed — the spread
among the top eight methods is a few parts in a thousand, so a bar wide enough for
the worst method makes the best eight look identical. The figures carry it, but the
scene wins on reading rather than on seeing.

---

## Warnings kept on purpose

**20 × `timeline_track_too_dense`** — every composition with 6–8 timed elements is
flagged with "move coherent scene groups into smaller .html files". Kept. Each scene
*is* one coherent group; honouring this would mean 60+ files to save nothing, and
would scatter timing that currently reads top-to-bottom in one file per scene.

**21 × `data-hold`** on the scene hosts — the scene host itself never animates; the
motion is inside each sub-composition. The attribute declares that stillness is
deliberate rather than a dead stretch, which it is.

---

## For the next turn

- **A fresh checkout will not render.** `.gitignore` keeps the patient-derived and
  generated assets out of the repo, so four things must be put back by hand before
  `npm run render` works:
  - `assets/endoscope.jpg` — one frame of a laparoscopic recording, copied from
    `presentation/viva-prep/assets/`. **Never commit it.**
  - `assets/demo.png` — a 1600×1000 screenshot of `demo/clinical/index.html` at
    Scene 4, "The prediction". It shows a real frame, so it is covered by the same
    rule. Retake it from the demonstrator rather than restoring a copy.
  - `assets/voice/l01…l50.wav` and `assets/bgm/track.mp3`.
  - `assets/bed.mp3` and `assets/ticks.mp3`.
- `assets/make_audio.sh` rebuilds `bed.mp3` and `ticks.mp3` deterministically; the
  50 voice lines rebuild from `audio_request.json` through Kokoro (`am_michael`,
  speed 0.95). Neither is in the repo, both are reproducible.
- Narration deliberately speaks percentages, ranks, decibels and p-values and never
  raw decimals — the decimals are on screen. If a line is re-recorded, keep that
  rule or the TTS reads "zero point zero zero seven four six" aloud.
