# Three storylines — viva preparation film, S26-017-R-GASR

The job: you have to prove in-depth understanding of the paper. That is not
reciting the results. It is being able to say *why* each decision was made, and
answering the questions that attack the weak points, without being surprised by
any of them.

All three draw every number from `paper/lncs/generated_macros.tex`, which the
pipeline writes. Nothing is invented for the film.

---

## A — "One point, 0.88 pixels" ← recommended

**Device** the worked example · **Form** one frame that rebuilds

The whole film follows a single tracked tissue point. It appears in the first
frame as a dot on an endoscopic image with one number beside it — **0.88 px**,
how far it moves between frames — and it never leaves the screen. Everything
else is built around it and taken away again: the reconstruction that produced
it, the window that feeds it to the model, the denoiser, the forecast, the
spread, the render. At each stop the examiner's question arrives as a red line
of type, and the point answers it with its own number.

Why this one: in-depth understanding *is* the causal chain, and this film is the
causal chain. A panel question is answered best by someone who can trace one
real quantity from the camera to the claim, and that is literally the spine.

- **First two seconds** Black-to-white wipe on a single endoscopic frame, one
  red dot pulsing at tissue centre, mono label `0.88 px / frame`. Then, large:
  *"The whole project is about this dot."*
- **Beats** the dot and its 0.88 px → the dot's coordinates are 300× bigger than
  its motion, so the encoder cannot see it (the collapse: scored the static
  baseline, +0.0%) → the fix, motion not position → the ranking, 1st of 11 →
  the crossover, constant velocity wins at k=1 and loses by k=5 → the spread,
  r = 0.76, the thing no baseline has → the render test, 9/10, p = 0.004 →
  the three things you must concede before you are asked → one closing line.
- **Look** White ground, blood red for the dot and only the dot, tissue tone for
  what it is measured against, IBM Plex Sans and Mono. The deck's palette, so
  the film and the slides are one thing.
- **Sound** Silent, with one low tick when a number lands. It is a study aid you
  will replay; a music bed gets tiring by the fourth pass.

---

## B — "Twelve questions"

**Device** a question with the input · **Form** split screen to one

A rehearsal rig rather than an explainer. The frame is split: on the left, an
examiner's question typed out in red, in the words a panel would actually use;
on the right, the answer assembling out of the paper's own figures while the
question is still on screen. Twelve questions, hardest first. At the end the
twelve panes collapse into one card: the three concessions and the one claim.

Honest about what it is not: it teaches the answers, not the reasoning behind
them. Strongest if you already understand the paper and want to drill.

- **First two seconds** Left pane, cursor typing: *"You trained it against the
  reconstruction's own output. What have you actually learned?"* Right pane
  still empty. The empty pane is the hook.
- **Beats** circularity → why not a regressor → the MLP with 104× fewer
  parameters → constant velocity at k=1 → reconstruction below the published
  range → MPE versus Chamfer → what is 0.00746 in millimetres → why the windows
  are shared → why ten recordings → the useful horizon → what would change your
  mind → the one claim.
- **Look** White ground, red question type, evidence in the paper's own figures
  on the right. Hard vertical rule down the middle.
- **Sound** Silent; a typewriter tick on the question only.

---

## C — "The bench" ← the bold one

**Device** the object is the explanation · **Form** a flight through one world

The nine modules are built as one physical machine on a lab bench: a
laparoscope clamped at one end, nine stations along the length, a forecast
plate at the far end with a confidence gauge on it. The camera is never cut; it
flies the length of the bench, stopping at each station long enough for its job,
its number, and the question a panel would ask *about that station*. Light is
the operating-theatre red, so the machine reads as surgical.

Why it might win: it is the only one of the three that makes the whole system
hold together in your head as one object, which is what "explain your pipeline"
really asks for. Why it might not: it spends its length on the system and has
less room for the defences.

- **First two seconds** Extreme close on the laparoscope lens; a single frame of
  real tissue appears inside it; the camera pulls back and the bench keeps going
  past the edge of the screen.
- **Beats** lens → depth and masks → the Gaussian field → the trajectory, where
  identity is kept → windows → the denoiser, seen working → calibration →
  the comparison rack of eleven → the ablation dials → the forecast plate and
  its gauge → pull back to the whole bench → the one line.
- **Look** Near-black bench under red light, brushed metal, the deck's blood red
  as the only saturated colour, mono station plates.
- **Sound** A low room tone and one mechanical click per station.

---

## Assumptions, unless you say otherwise

3–5 minutes · 1920×1080 · silent with large on-screen type, no voiceover and no
music · every number read from the committed result files · nothing paid: no
HeyGen avatar, no catalog music, no cloned voice. If you want it narrated, say
so — a synthetic voice is free, a cloned one is not.
