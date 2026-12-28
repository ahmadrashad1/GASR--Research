# SPEC — "One point, 0.88 pixels"

Viva-preparation film for S26-017-R-GASR. Storyline A from `STORYLINES.md`.

```
GOAL:    After watching, you can trace one real quantity from the camera to the
         claim, and you are not surprised by any question the panel asks,
         because each one arrives in the film before it arrives in the room.
OUTPUT:  HyperFrames, 1920 x 1080, 30 fps
TIME:    196 s x 30 fps = 5880 frames. No music, so no BPM; the clock is the
         read-time rule below.
```

## LOOK

The project's own design system, the one the deck and the demonstrator already
use. It is not chosen here; it is inherited, and that is the point — the film,
the slides and the page should look like one thing.

| | |
|---|---|
| Ground | `#FFFFFF`, flat. No texture, no grain, no vignette. |
| Panel | `#F7F3F2` for a raised block; `#FBF1F0` for a question block |
| Ink | `#2A1412` oxblood-black |
| Accent | `#D62828` blood red — **on the dot, and on one word or one number per shot. Nowhere else.** |
| Second | `#A85A4A` tissue — only ever the thing we are measured against |
| Muted | `#6F5B58` secondary copy |
| Rule | `#E3DAD8` hairlines at 1 px |
| Display | IBM Plex Sans 600, 76 px, tracking −1.5 % |
| Hero number | IBM Plex Sans 600, 150 px, tracking −3 % |
| Body | IBM Plex Sans 400, 32 px, line-height 1.45 |
| Label | IBM Plex Mono 500, 19 px, tracking 0.18 em, uppercase, `#A85A4A` |
| Question | IBM Plex Sans 500 italic, 34 px, `#D62828` |
| Margins | 120 px left and right, 90 px top and bottom; content inside the 90 % safe box, read-text inside 80 % |

Fonts come from `assets/fonts/surgical.css`, copied from `presentation/fonts/`,
so the weights are byte-identical to the deck's.

**The medium is a clinical worksheet**, not a presentation: white paper, one
hairline grid, no cards with shadows, no rounded chips, nothing floating. The
only object with depth is the dot, which carries a 2 px `#D62828` ring at 35 %
opacity.

## OBJECTS

- **The dot.** 14 px solid `#D62828`, 2 px ring. It holds one screen position
  from frame 60 to the end — centre-right, x = 1310, y = 505 — and every piece
  of apparatus is built around it. It is the one tracked Gaussian anchor.
- **The frame.** One real endoscopic still, `assets/endoscope.jpg`, copied from
  `presentation/images/crop/titlebg.jpg`, which the deck already uses. Shown
  full-bleed in shot 1 at 100 % and thereafter never again: it fades to white
  so the dot is all that is left.

  **It is not in the repository.** It is patient imagery, and a byte-identical
  copy is already tracked one directory up, so a second copy here buys nothing.
  Restore it before rendering:

  ```
  cd presentation/viva-prep && cp ../images/crop/titlebg.jpg assets/endoscope.jpg
  ```

  Without it shot 1 opens on white with the dot, and the rest of the film is
  unaffected — but render it with the frame, because the first fourteen seconds
  are the only place the film shows what the measurement is made of.
- **The ratio bar.** *(Revised after review — see `REVIEW.md`.)* A 1400 px
  `#E3DAD8` bar for the tensor the encoder reads, with the 12 px of `#D62828`
  at its end that is the quantity to be predicted. One per cent, drawn at one
  per cent. The first draft magnified the motion 200× and printed the factor;
  drawing the true ratio says the same thing and needs no caveat, so it
  replaced that.
- **The ladder.** Eleven stacked hairline rows, one per method, ours in
  `#D62828`. Not a chart — a ranking, read top to bottom.
- **The five futures.** Five `#D62828` dots at 30 % opacity scattered around
  the true position, their bounding circle drawn as the spread.

## MOTION

| Role | Curve | Duration |
|---|---|---|
| Enter (text) | `power2.out`, y from +18 px, opacity 0→1 | 14 frames |
| Enter (number) | `power3.out`, scale 0.94→1 | 18 frames |
| Bar growth | `power2.inOut`, scaleX 0→1 from left | 24 frames |
| Exit | `power1.in`, opacity 1→0, no movement | 10 frames |
| Camera push | `power2.inOut`, scale 1→1.06 | 90 frames |
| Stagger | 6 frames between siblings |

No springs. Nothing drifts after it lands. Text never moves while it is being
read: every line is static from the frame it finishes entering.

**Read-time rule.** Every line holds at least `0.5 s + 0.3 s per word`. If a
line does not fit its shot, cut words — never shrink the type.

## SHOTS

Each shot: `ASKED AS` is the examiner's question in the words a panel would
use. Every value traces to `results/*.json` via
`paper/lncs/generated_macros.tex`.

| # | Frames | Shot | Hero move | What is read | Hands off by |
|---|---|---|---|---|---|
| 1 | 0–420 | **The dot.** Endoscopic still full-bleed; dot pulses once; the still desaturates to white over 90 frames, leaving the dot. | still → white, dot held | `0.88 px / frame` · "The whole project is about this dot." | the dot is the only thing left on screen |
| 2 | 420–960 | **What we predict.** Dot, then its position 1, 2, 3 frames later as hollow rings. 512 anchors flicker in and out once. | three rings appear in sequence | ASKED AS *"What exactly does your model output?"* · "Where this point will be, 1–3 frames ahead." · `512 anchors · identity preserved across every frame` · "Identity is why we can score each point against its own future — Mean Point Error, not Chamfer." | the dot's own motion bar is drawn, 0.88 px |
| 3 | 960–1740 | **The defect.** The motion bar (0.88 px) sits beside the coordinate bar, which runs off the right edge. Then the collapse: two numbers that are the same number. | coordinate bar overruns frame | ASKED AS *"Why did the first version fail?"* · `displacement σ ≈ 4×10⁻³ in a [−1,1] space` · "The quantity to be predicted is under 1 % of the magnitude of the tensor carrying it." · "A pointwise encoder spends its capacity on where the point is. The transformer is left differencing tokens that agree to three significant figures." · `0.0093 vs 0.0093 · 0.0165 vs 0.0165` · "It scored the static baseline to the fourth decimal. Not a capacity limit — the deficit was flat in k." | the two identical numbers hold, then one is struck through |
| 4 | 1740–2280 | **The fix.** The equation types in; the coordinate bar shrinks to unit variance and the motion bar becomes the signal. | bar swap | ASKED AS *"What did you change, and why is it the right change?"* · `c_w = [ (G_{t−W+w} − G_t)·s_c ‖ G_t ]` · "Motion relative to the latest frame, at unit variance, with the absolute position kept as an anchor so spatially varying deformation stays representable." · `cos 0.707 direction · 0.963 magnitude` · "Both components recovered. The earlier formulation recovered only one." | the recovered numbers slide left into the ranking |
| 5 | 2280–2940 | **The ranking.** Eleven rows build top-down, ours in red at the top. | rows stagger in | ASKED AS *"How do you know this is not noise?"* · `0.00746 — first of 11` · `+20.6 % over assuming no motion · +7.3 % over the next best` · "Paired across the ten recordings, not pooled: 9 of 10, exact two-sided Wilcoxon p = 0.010, every comparison surviving Holm correction at worst adjusted p = 0.014." | the row for constant velocity lifts out of the ladder |
| 6 | 2940–3540 | **The crossover.** CV's row and ours cross as the horizon advances. | the two lines cross | ASKED AS *"Constant velocity beats you at one frame. Why is that not fatal?"* · `k = 1 — CV 0.00300 · ours 0.00311` · "It does beat us, and we say so first." · `by step 5, doing nothing beats constant velocity` · "Straight-line extrapolation diverges; we do not. Where a learned prior pays is a property of the horizon." · `useful horizon: 1–3 frames` | the dot splits into five |
| 7 | 3540–4080 | **The spread.** Five faint dots around the truth; their circle is drawn and labelled. | circle grows | ASKED AS *"Why a diffusion model and not a regressor?"* · `5 futures from one context window` · `spread vs realised error: r = 0.76` · `0 of 11 baselines offer any confidence estimate` · "The margin over a 157 k MLP is 7.3 %. The confidence estimate has no substitute at any margin." | the circle collapses back to one dot, which lands on a rendered frame |
| 8 | 4080–4800 | **The render test.** Three thin horizontal PSNR scales; ours sits between static and reconstruction. | the ours marker slides into place | ASKED AS *"You trained it against the reconstruction's own output. What have you actually learned?"* · `static 23.30 dB → ours 23.60 → reconstruction 27.26` · `7.7 % of the headroom recovered · 11.6 % inside the tissue mask` · `9 of 10 recordings, median +0.65 dB, p = 0.004` · "It survives rendering, which the target cannot explain. And it is confined to short horizon: 20 % recovered at k = 1, −0.3 % at k = 3." | the three bars dim; three red lines replace them |
| 9 | 4800–5460 | **Three concessions.** Three lines, each conceded before it is asked. | lines enter one at a time, 90 frames apart | ASKED AS *"What is wrong with this work?"* · `Reconstruction 26.37 dB against a published 34–38. Not state of the art, and not comparable — different sequences, mostly stereo supervision.` · `Selection and reporting share the held-out windows. The figures are mildly optimistic. Leave-one-recording-out is written and not run.` · `16.9 minutes per scene. Structurally incompatible with live use; no faster GPU fixes it.` | all three hold, then fade, leaving the dot |
| 10 | 5460–5880 | **One line.** Back to the dot and its two numbers. | final hold, 120 frames | `0.88 px moved · 0.55 px wrong` · "A measurable and statistically significant part of a sub-pixel quantity. Not a solved problem." | end |

## BANNED

From the default list: a dark void with floating elements; glow, bloom, neon,
flares, orbs, particles; purple or blue gradients, mesh gradients, glass cards;
everything centred; everything fading in at once; text that moves while it is
read; corner brackets and HUD chrome; three cards in a row; KPI grids; a logo
docked in a corner.

Taken back from the list on purpose, because the project's own design system
uses them and this film must match the deck: a white ground, small uppercase
mono labels, IBM Plex. They are used as the deck uses them, not as decoration.

Specific to this film:

- No number that is not in `results/*.json`. No derived claim the paper does
  not make (no "N× faster", no millimetres).
- No neural-network diagrams, no brain imagery, no "AI" iconography.
- No progress bars, no fake UI chrome, no terminal windows.
- No second accent colour. Red is the dot and one word per shot.
- No magnification without its factor printed beside it.
- The endoscopic still appears once, in shot 1, and never returns as wallpaper.

## QA

Snapshot and read these frames before rendering:

| At | Must show |
|---|---|
| 2 s | the still, the dot, `0.88 px / frame` — and nothing else |
| 13 s | white ground, the dot alone, no residue of the still |
| 24 s | three hollow rings, the MPE-not-Chamfer line fully readable |
| 46 s | the coordinate bar leaving the right edge; the magnification factor printed |
| 55 s | `0.0093 vs 0.0093` with the struck-through copy legible |
| 70 s | the equation set without clipping, `cos 0.707` and `0.963` both landed |
| 92 s | eleven rows, ours red at the top, the Holm line readable |
| 112 s | the two lines crossed, `useful horizon: 1–3 frames` landed |
| 130 s | five dots and the spread circle, `r = 0.76` |
| 152 s | three PSNR scales, ours between static and reconstruction, `p = 0.004` |
| 175 s | all three concessions on screen at once, each fully readable |
| 194 s | `0.88 px moved · 0.55 px wrong` and the closing line |

Also check: no frame has red on anything but the dot and one word; no line is
under 28 px; nothing crosses the 90 % safe box.
