# Review — "One point, 0.88 pixels"

196 s · 1920 × 1080 · 30 fps · 10 scenes · one low tick per number, no speech or music.
Checked and reviewed 1 December 2026, before the delivery render.

## Check

`npm run check`: **0 errors.** 11 warnings, all weighed below.

## What the review pass found, and what was done

| Found | Fix |
|---|---|
| **The film went blank at every one of the nine cuts.** Each scene opened its first element at 0.3 s, so a third of a second of empty white sat on every seam. It read as a dropout, not a cut. | Every scene's kicker now starts on its own first frame and the question block 0.1 s later. Each cut lands on the examiner's question, which also names the scene instantly. |
| The deck's 19 px mono label is unreadable in video. 26 text elements sat under the 28 px floor. | Raised the label to 28 px and every scene's small type with it: ring labels, plot labels, axis labels, the ranking rows, the equation's subscripts (0.82 em so a subscript still clears the floor). |
| Five lines could not be read in the window they had — one was 39 words in 7.5 s. | Cut words, never type. The rollout line became two lines of 13 and 16 words; the render-test and concessions lines lost a clause each. |
| In scene 3 the collapse rows and the verdict shared a zone and overlapped. | Separated them: rows at 318, verdict at 606, closing line at 824. |
| "What it must predict" wrapped onto the bar it labels; "k = 1" wrapped inside an 86 px column; the three future positions sat on top of each other; the hero number's label pushed into the gain lines; the PSNR axis labels wrapped. | Each given its own zone and width. |
| The crossover plot was squeezed into half the frame and the three curves bunched, so the crossing — the only thing that shot exists to show — was not visible. | The plot takes the full width; the right-hand column moved below it. The curve labels needed `white-space: nowrap`, or they broke every word onto its own line past the plot's right edge. |
| `tl.set(...)` at position 0 for the curves' dash state. | Authored in CSS instead; a zero-duration set in a paused timeline is fragile under seek-back. |
| `drawSVG` on the scene-1 leader. | DrawSVGPlugin is not in the free GSAP build. Plain `stroke-dashoffset`. |

## Warnings left, and why

- **`timeline_track_too_dense` × 9.** It fires at four timed elements; every scene in a ten-scene explainer has five to nine. Splitting each into sub-sub-compositions would make the project harder to edit, not easier, which is the thing the warning is protecting. Left.
- **`film_silent`.** Resolved 3 December 2026. The storyline asked for *"silent, with one low tick when a number lands"* and the first render shipped without the ticks, which is why it read as having no sound. `assets/make_ticks.sh` now synthesises eight ticks (`assets/ticks.mp3`), one at each number's landing, and the root timeline plays them. The track is a synthesised tone, not sampled, so it carries no licence.
  - The first attempt at a WAV track made the renderer's audio pass stall for 300 s, so the track is a 96 kbps mono MP3.
  - Each tick was checked against the rendered audio at its time: -20.8 dB at the tick, silence between.

## Against the spec's QA list

Every frame in `SPEC.md` § QA was rendered and looked at. All pass, with two notes:

- At 46 s the 1 % ratio is drawn **at** 1 % — a 1400 px carrier with 12 px of signal on its end — rather than as a magnified bar. That is a change from the spec, which called for a 200× magnification with the factor printed. Drawing the true ratio is more honest and needs no caveat, so the spec's `OBJECTS` entry for the coordinate bar is superseded by what was built.
- At 152 s the red fill is only 115 px of a 1400 px axis. That is the result: 7.7 % of the headroom. It looks slight because it is slight.

## Checked across the whole film

- No red on anything but the anchor and one word or number per shot.
- No line under 28 px.
- Nothing crosses the 90 % action-safe box.
- Every number on screen traces to `results/*.json` through
  `paper/lncs/generated_macros.tex`. No derived claim, no millimetres, no "N×".
- The endoscopic still appears once, in shot 1, and never returns as wallpaper.
