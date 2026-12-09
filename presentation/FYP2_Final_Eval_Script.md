# FYP-2 Final Evaluation — Speaking Script

S26-017-R-GASR · From Reconstruction to Anticipation · 11 slides · 10 minutes

## The 10 minutes, as the guidelines set them

| Guideline section | Slides | Speaker | Time |
|---|---|---|---|
| Goals and objectives (1–2 min) | 1–2 | Ahmad | 1:00 |
| Faculty feedback from the mid evaluation (1–2 min) | 3–4 | Humair | 1:30 |
| Work since the mid evaluation (2–4 min) | 5–7 | Shehroz | 2:00 |
| Results, in graphs and tables | 8–9 | Ahmad | 1:50 |
| Demonstration | 10–11 | Ahmad | 3:15 |

Ahmad speaks for about 6 minutes, half of it over the demo recording; Humair for about 1½ and Shehroz for about 2. Times are at a steady 135 words per minute, which leaves about 15 seconds of spare time for handovers and slide changes.

**Backup slides.** `FYP2_Final_Eval_Backup.pdf` holds nine slides that are not presented: the diagnosis, the horizon, confidence, the image-space test, the reconstruction, testing, limitations and the FYP-1 feedback. Open it only if a question needs one. The answers at the end say which slide.

## How to use this script

1. **Learn the ideas, not every word.** If you remember the first sentence of each paragraph, the rest follows.
2. **Let the slide carry the numbers.** Say the numbers written here; the panel can read the rest.
3. **Keep to time.** If you run long, drop a sentence rather than speed up.

Lines in *italics* are cues, not words to say.

---

## Ahmad Rashad — Slides 1 and 2

### Slide 1 — Title · 20 seconds

*Face the panel. Take a breath before you start.*

Good morning. I'm Ahmad Rashad, with Shehroz Kashif and Humair Khan, supervised by Dr Akhtar Jamil. Our project, From Reconstruction to Anticipation, rebuilds a surgical scene in 3D from ordinary endoscope video, and then predicts how the tissue will move over the next few frames.

### Slide 2 — Goals and objectives · 40 seconds

In keyhole surgery the surgeon works from one flat camera that only shows what has already happened. A robot, or guidance on the screen, needs to know where the tissue is going.

*Run down the rows.*

At the end of FYP-1 we set five objectives. Four are met: the preprocessing pipeline, a trajectory that tracks 512 points through every recording, a self-supervised dataset of over five thousand training windows, and a predictor that ranks first of eleven methods. The one we only partly met is reconstruction quality: about twenty-six decibels, against thirty-four to thirty-eight published.

**Handover:** Humair will cover the mid-evaluation feedback.

---

## Humair Khan — Slides 3 and 4

### Slide 3 — Feedback from the mid evaluation · 45 seconds

Thank you, Ahmad. At the mid evaluation, the panel gave us four comments.

*Point down the rows.*

The slides were hard to read, so we rebuilt them with larger type and redrawn diagrams. They asked for one complete architecture with every module; that's slides five and six. They asked for a deeper literature review and analysis; the literature is the next slide, and the analysis is in the results. And they asked us to evaluate against the state of the art. For prediction, we now compare eleven methods, including our base paper. For reconstruction, we compare with published results, and the run on the public EndoNeRF benchmark is set up, not yet run.

*Say EndoNeRF as "Endo-nerf".*

### Slide 4 — Literature review · 40 seconds

Six lines of research come close to ours, and each one is missing something.

*Point down the table.*

Surgical reconstruction rebuilds the past but doesn't predict. Video anticipation predicts, but in pixels, and it needs the instrument actions. Point cloud forecasting, including PointRNN, our base paper, predicts in 3D, but for rigid outdoor scenes. Medical point cloud diffusion estimates the present, not the future. And two preprints from this year need a teacher model or the planned tool path.

*Point at the red row.*

None of them combines what we do: future 3D tissue shape, from one camera, with no labels, and a measured confidence.

**Handover:** Shehroz will cover our work since then.

---

## Shehroz Kashif — Slides 5 to 7

### Slide 5 — The complete pipeline · 45 seconds

Thank you, Humair. Here is the complete system, in three stages.

*Point at the top lane.*

Stage one reconstructs what already happened. Module 1 prepares the frames, masks the instruments and estimates depth. Module 2 builds a 4D reconstruction, and Module 3 extracts a trajectory in which every point of tissue keeps its identity. That's what makes prediction possible.

*Point at the middle lane.*

Stage two is our contribution. Module 4 builds training windows with no labels, Module 5 trains the diffusion predictor, and Module 6 predicts one to three frames ahead, with five sampled futures.

*Point at the bottom lane.*

Stage three evaluates and delivers: the comparison, the tuning studies, the demonstrator and the extra tests.

### Slide 6 — Inside the prediction model · 40 seconds

This opens up Modules 5 and 6.

*Point at the top row.*

The model sees the last 32 frames of 512 tissue points, each given as its motion since the latest frame plus its position. A transformer looks across those 32 frames.

*Point at the bottom row, then the two cards.*

The bottom row is a noisy guess of the next motion, which the model cleans up over twenty steps. It only has to learn what constant velocity gets wrong. We sample it five times, and the spread between the answers is the confidence.

### Slide 7 — What we promised, and what happened · 40 seconds

At the mid evaluation we set out what we would do next. Here is what we've done since.

*Point down the ticks.*

We re-ran everything on the final model, and we finished the tuning studies. We tested the two corrections we had planned for the model's near-zero motion, and found the real cause instead, which Ahmad will show in the results. And all the results are in the paper.

*Point at the bar.*

We also added an image-space test, and a test plan with 215 automated tests, all passing.

**Handover:** Back to Ahmad for the results and the demo.

---

## Ahmad Rashad — Slides 8 to 11, and the demo

### Slide 8 — Against state of the art · 50 seconds

Thank you, Shehroz. First, how we compare.

*Point at the red line on the left chart.*

This is prediction error for eleven methods: five classical, and five learned, including PointRNN, our base paper. Lower is better. Ours has the lowest error, about twenty percent below assuming nothing moves, and eleven percent below the base paper.

To check that this isn't one lucky recording, we compared video by video, with paired tests. We beat the next best method on nine of the ten videos, and every comparison stays significant after correcting for multiple testing.

*Point at the right chart.*

Two honest points. Ours is the largest model here, and it trained for a hundred epochs against sixty for the learned baselines, so part of the margin may come from that.

### Slide 9 — Five findings behind the ranking · 60 seconds

Beyond the ranking, five findings.

*Point at each row as you go.*

First, the diagnosis. At the mid evaluation, our predictions pointed the right way but had almost no size. We were feeding the model absolute coordinates, and one frame of motion is under one percent of them. Feeding it the motion fixed it.

Second, the horizon. One frame ahead, constant velocity is slightly better than us, so our useful range is one to three frames.

Third, the confidence. The spread of the five futures tracks the real error, with a correlation of 0.76.

Fourth, against real video frames instead of our reconstruction, we still beat no motion on nine of ten recordings. The gain is real, but small.

And fifth, the reconstruction is below the published state of the art, but good enough to predict from.


### Slide 10 — Demonstration · 15 seconds, then the recording

Now the demonstration. What you'll see is a held-out part of a surgical video that the model never trained on. It's a screen recording of our demonstrator, a single page that runs offline.

*Play demo/GASR_demo_recording.mp4 full screen (2 min 49 s, silent). Speak over it; the times below are when each scene appears. If you fall behind, pause the video — don't rush.*

### The recording · 2 minutes 49 seconds

*Scene 1 — What the endoscope sees. · 0:00*

This is the raw endoscope footage. Notice that nothing is still: the tissue moves with breathing, with the pulse, and every time an instrument touches it.

*Scene 2 — What the system reconstructs. · 0:19 — the view is rotated, then reset*

From that single video, the pipeline rebuilds the scene as a moving 3D surface and follows the same patches of tissue over time. We track 512 points per frame; this view shows an evenly spaced subset of them.

*Scene 3 — Why prediction matters. · 0:43*

Everything so far is motion that has already happened. A robot, or an overlay on the surgeon's screen, has to act on where the tissue will be — and that's the gap prediction closes.

*Scene 4 — The prediction. · 1:03*

Here the model has only seen the frames before this moment. White is where the tissue actually went, and red is our prediction.

*At about 1:12 it switches to 1 frame ahead.*

Now it's one frame ahead. The motion is drawn magnified, the same for every method, because at true scale it's about a pixel.

*At about 1:21 it switches back to 3 frames.*

And back to three frames ahead, which the rest of the demo uses.

*Scene 5 — Against the obvious guesses. · 1:33*

Now we add the two obvious guesses: keep moving at the same speed, or stay where it is. The page computes these figures from this sequence as it runs, so they show whichever method actually came closest here — not whichever we'd prefer.

*Scene 6 — How sure it is. · 2:01*

This is the confidence. The halo around each point shows how much the sampled futures disagreed. A wide halo is the model telling you it isn't sure — and neither simple guess can tell you that.

*Scene 7 — Where it stands. · 2:26*

Finally, the error for this one sequence. The paper's table averages all ten videos, so its numbers are different. It's in the reconstruction's own units, not millimetres, and this is a feasibility study, not a clinical tool.

*If the video will not play:* double-click demo/clinical/index.html and step through the scenes with the right arrow key, pressing 1 then 3 in Scene 4. It needs nothing else to run.

### Slide 11 — Thank you · 10 seconds

*Close the video and show slide 11.*

To sum up: future 3D tissue shape from one camera, with no labels, and a confidence for every prediction. Thank you — we're happy to take your questions.

*Leave slide 11 up during the questions.*

---

## If the panel asks

The person named answers first. Keep answers short and direct. "Backup N" is slide N of the backup deck.

**"What did you change after the mid evaluation?"** — *Humair*

Four things, all on slide three: we rebuilt the slides for readability, added a complete architecture and a module-level diagram, added a literature review that positions the work against six lines of research, and evaluated prediction against eleven methods, including our base paper.

**"Why didn't you compare against SurgGMF or the tool-driven method?"** — *Humair*

Both appeared as preprints this year, and they solve a different setting. SurgGMF learns from a teacher reconstruction and is scored on how the image looks; the tool-driven method needs the planned tool path, which we don't have. A direct comparison wouldn't be on equal terms. PointRNN is the closest published formulation of our exact task, which is why it's our base paper.

**"Is PointRNN really state of the art?"** — *Humair*

It's the founding method for point cloud sequence prediction and the closest formulation to ours. Newer methods like PCPNet target outdoor LiDAR, where points don't keep their identity between frames, so they would need re-engineering for our data. That's a fair gap.

**"Is your reconstruction good enough?"** — *Ahmad* · backup 6, then backup 5

It's below the published state of the art, and we say so. But its job in our pipeline is to be good enough to predict from, and the image-space test shows that predictions built on it improve the rendered frame on nine of ten recordings.

**"Your model trained longer than the baselines. Is that fair?"** — *Ahmad*

It's a fair point. Our model trained for a hundred epochs and the learned baselines for sixty, so part of our margin may come from that. Retraining the baselines at a hundred epochs is the next run we'd do.

**"Explain the diagnosis again."** — *Ahmad* · backup 2

Before the fix, the predictions had the right direction but almost zero size. One frame of motion is under one percent of the absolute coordinates we were feeding in, so the signal sat below the scale of the input. Feeding motion relative to the latest frame fixed it: the size ratio went from about zero to 0.963.

**"Have you tested on a video the model has never seen?"** — *Shehroz*

Not a whole unseen video yet. Our held-out set is the last twenty percent of each recording in time, which the model never trained on. The full leave-one-video-out test is written and takes about three hours to run, so that's next.

**"How far ahead can it predict?"** — *Ahmad* · backup 3

One to three frames. Beyond that, both constant velocity and our own rollout degrade, so we don't claim anything past three frames.

**"How did you test the software?"** — *Shehroz* · backup 7

There are 215 automated tests, all passing, covering the demonstrator, the inference server and the pipeline that produces the paper's numbers, and the model passes all six quality gates. The modules that need a GPU have no unit tests; we verify them by measuring their output. The test plan, test cases and results are in docs/TESTING.md.

**"Could this run live during surgery?"** — *Shehroz*

Not yet. Reconstruction alone takes about seventeen minutes per video, so real-time use would need a much faster reconstruction stage. That's future work.

**"Why is your model so large?"** — *Shehroz*

It's the largest model on the chart. A small MLP gets within about seven percent of our accuracy, but it can't give a confidence estimate — and that's the main reason we use a generative model.

**"Doesn't a Kalman filter also give uncertainty?"** — *Ahmad* · backup 4

In principle, yes. But our Kalman baseline uses hand-set noise settings, and nobody has checked whether its uncertainty actually tracks its error. We measured ours.

**"Why only ten videos?"** — *Shehroz* · backup 8

That's the data we had: ten recordings of one type of procedure. Adding a second procedure type is one of our next steps, along with the public EndoNeRF benchmark.

**"Why pixels and not millimetres?"** — *Ahmad* · backup 8

A single camera has no physical scale, so any millimetre figure would be a guess. Pixels are measured, and they're what the surgeon sees.

**"Scene 7 doesn't match the numbers in the paper."** — *Ahmad*

Scene 7 shows a single recording. The paper's table averages over all ten recordings, so the numbers differ.

**"Is this demo live?"** — *Ahmad*

It's a screen recording of the real page, made so the demo runs smoothly in the room. It is one continuous take, with no cuts. The page itself is on this laptop and opens with a double-click, so we can open it now if you'd like to try it.

**"What about the feedback from FYP-1?"** — *Humair* · backup 9

All four are done: we implemented PointRNN as the base paper, compared eleven methods, finished the tuning studies, and wrote a Springer LNCS paper.
