# FYP-2 Final Evaluation — Speaking Script

S26-017-R-GASR · From Reconstruction to Anticipation · 19 slides

## Who presents what

| Speaker | Slides | Part | About |
|---|---|---|---|
| Ahmad Rashad (main) | 1–9 and 19 | Opening, goals, both rounds of feedback, architecture, model, literature, progress, closing | about 8½ minutes |
| Shehroz Kashif | 10–15 | The results: comparison, diagnosis, horizon, confidence, image-space test, reconstruction | about 6 minutes |
| Humair Khan | 16–18 | Testing, the live demo, next steps | about 2½ minutes + demo |

Total: about 17 minutes of talking, plus about 3 minutes of live demo. Times are at a steady 135 words per minute. Against the committee's guide: goals (slides 1–3) under 2 minutes, faculty feedback (slides 4–5) under 2 minutes, work since the last evaluation (slides 6–9) about 4 minutes, then results and the demo.

## How to use this script

1. **Learn the ideas, not every word.** Each slide is two or three short paragraphs. If you remember the opening sentence of each paragraph, the rest follows naturally.
2. **Let the slide carry the numbers.** Say the numbers written here; the panel can read the rest on screen.
3. **Talk to the panel, not the screen.** Turn to point, then turn back.

Lines in *italics* are cues, not words to say.

---

## Ahmad Rashad — Slides 1 to 9, and 19

### Slide 1 — Title · 25 seconds

*Face the panel. Take a breath before you start.*

Good morning. I'm Ahmad Rashad, and with me are Shehroz Kashif and Humair Khan. Our project was supervised by Dr Akhtar Jamil.

Our project is called From Reconstruction to Anticipation. In short, we rebuild a surgical scene in 3D from ordinary endoscope video, and then predict how the tissue will move over the next few frames.

### Slide 2 — Goals and objectives · 55 seconds

In keyhole surgery, the surgeon works from a single camera. The image is flat, and it only shows what has already happened. But a robot, or guidance drawn on the screen, needs to know where the tissue is going, not just where it was.

*Point across the four objective cards.*

So we set four objectives: reconstruct the scene in 3D from one camera, learn how the tissue deforms without manual labels, predict one to three frames ahead with a confidence for each prediction, and evaluate it properly against other methods. The first three are complete, and the evaluation is mostly done, with one tuning study still outstanding.

*Point at the research question.*

That gives us our research question: can we predict future tissue shape from ordinary surgical video, and can we say how far to trust each prediction?

### Slide 3 — The five objectives from FYP-1 · 40 seconds

At the end of FYP-1 we committed to five objectives.

*Run down the rows.*

The data preparation pipeline is in place, and we track 512 points through every recording over time. The self-supervised dataset is built, with just over five thousand training windows. And against the no-motion baseline, we finished first of eleven methods, about twenty percent ahead.

*Point at the second row.*

The one objective we only partly met is reconstruction quality. We reached about twenty-six decibels, where published methods report thirty-four to thirty-eight. Shehroz will explain later why that isn't a like-for-like comparison.

### Slide 4 — Feedback from the FYP-1 final · 35 seconds

First, briefly, the feedback from the FYP-1 final.

*Point down the rows.*

We were asked to implement a base paper, and we implemented PointRNN, which our model beats by about eleven percent. We were asked to compare against state-of-the-art methods, and we now compare eleven. The tuning analysis is partly done, with two of the four studies run. And we've written an eighteen-page paper in Springer's LNCS format.

### Slide 5 — Feedback from the mid evaluation · 65 seconds

The more important feedback is from the mid evaluation, and we took it seriously.

*Point at the first row.*

The panel said our slides were hard to read. So we rebuilt the deck from scratch: short points, larger type, and every diagram redrawn.

*Point at the second row.*

They asked for one complete architecture that brings all the modules together. That's the next two slides.

*Point at the third row.*

They asked us to deepen the literature review and the analysis. The literature is on slide eight, and the analysis runs through the results, on slides eleven to fourteen.

*Point at the last two rows.*

And they asked us to evaluate against state-of-the-art methods. For prediction, we compare eleven methods under one protocol, including our base paper. For reconstruction, we compare with published results, and the like-for-like run on the public EndoNeRF benchmark is set up as our next step.

*Say EndoNeRF as "Endo-nerf".*

### Slide 6 — The complete pipeline · 70 seconds

Here is the complete system on one page. It runs in three stages.

*Point at the top lane.*

The first stage reconstructs what has already happened. The endoscope video goes into Module 1, which extracts frames, masks out the instruments and estimates depth from the single camera. Module 2 builds a 4D reconstruction of the scene using deformable Gaussian splatting. And Module 3 extracts a trajectory in which every point of tissue keeps its identity over time — that's what makes prediction possible.

*Point at the middle lane.*

The second stage is our contribution. Module 4 turns that trajectory into training windows of 512 points and 32 frames, with no manual labels. Module 5 trains the diffusion predictor. And Module 6 runs it, to predict where the tissue goes next and how sure it is.

*Point at the bottom lane.*

The third stage evaluates and delivers: the comparison against ten other methods, the tuning studies, the demonstrator, and our extra tests.

### Slide 7 — Inside the prediction model · 70 seconds

This slide opens up Modules 5 and 6.

*Point at the top row.*

The model looks at the last 32 frames of 512 tissue points. Each point is described by how it has moved relative to the latest frame, plus where it is. A shared encoder processes every point, and a transformer then looks across the 32 frames.

*Point at the bottom row.*

The bottom row is the guess being refined — a noisy version of the next motion. The horizon, one to three frames ahead, is added to both rows.

*Point at the cross-attention box.*

Cross-attention lets the history and the guess inform each other, and a small decoder outputs the cleaned-up motion.

*Point at the two cards.*

In training, the model learns to remove noise from real tissue motion, and it only has to learn what constant velocity gets wrong. When predicting, it starts from pure noise, takes twenty denoising steps, and adds the constant-velocity estimate back. We run it five times, and the spread between the answers is the confidence.

### Slide 8 — Literature review · 70 seconds

To place this work in the literature, we looked at six lines of related research.

*Point down the first column.*

Surgical reconstruction methods, such as EndoNeRF and EndoGaussian, rebuild the past but don't predict. Surgical video anticipation does predict, but in pixels, and it needs the instrument actions as input. Point cloud forecasting, which includes our base paper PointRNN, predicts in 3D, but for rigid outdoor scenes, and with no confidence. Medical point cloud diffusion estimates the present shape, not the future. And two preprints from this year move in our direction, but one is scored on how the image looks, and the other needs the planned tool path.

*Point at the red row.*

What none of them combines is the last row: future 3D tissue shape, from one camera, with no labels, and a measured confidence. We don't claim to be the first to forecast in surgery. We claim that combination.

### Slide 9 — Work since the last evaluation · 50 seconds

Finally, at the mid evaluation we listed six things we would do next.

*Point at the three ticks.*

Three are done. We re-ran the prediction module on the final checkpoint. We tested the two corrections we had planned, and that led us to the real cause of the problem, which Shehroz will show you. And all of the results are now in the paper.

*Point at the three crosses.*

Three are not done yet: the last tuning study, the leave-one-video-out test, and submitting the paper with more recordings.

*Point at the bar at the bottom.*

We also added two things that weren't planned: an image-space test, and a full test plan for the software.

**Handover:** Shehroz will now take you through the results.

---

## Shehroz Kashif — Slides 10 to 15

### Slide 10 — Against state of the art · 60 seconds

Thank you, Ahmad. Our first result is how we compare with other methods.

*Point at the red line on the left chart.*

This chart shows prediction error for eleven methods: five classical, and five learned, including PointRNN, our base paper — that's the PointLSTM point on the right. Lower is better. Our model has the lowest error overall, about twenty percent below assuming nothing moves.

To check this isn't one lucky recording, we compared every method video by video, with paired tests. We beat the next best method on nine of the ten videos, and all ten comparisons stay significant after correcting for multiple testing.

*Point at the right chart.*

Two honest points. Ours is the largest model on the chart. And it trained for a hundred epochs, while the learned baselines trained for sixty, so part of the margin may come from that. Retraining them to match is our next run.

### Slide 11 — The diagnosis · 60 seconds

This is the result we learned the most from.

*Point at the left card.*

Before the fix, the model was getting the direction of motion right, but its predictions were almost zero in size. It scored exactly the same as assuming nothing moves, and at first we treated it as a tuning problem.

*Point at the right card.*

It wasn't. We were feeding the model absolute coordinates, and one frame of motion is less than one percent of those values. The signal we wanted it to learn was smaller than the scale of its own input, so predicting the average was almost as good as anything else.

*Point at the red bar.*

The fix was to give the model the motion itself, instead of the position — the input you saw on slide seven. After that, both the direction and the size came out right.

*Point at the last number.*

In pixels: one frame ahead, the tissue moves just under a pixel, and our error is about half a pixel.

### Slide 12 — How far ahead it works · 60 seconds

The next question is how far ahead the prediction is actually useful.

*Point at the first number.*

One frame ahead, a constant-velocity formula — which just assumes the tissue keeps moving the way it was — is slightly better than our model. The gap is small, but it's real, and we report it.

*Point at the left chart.*

Further ahead, the picture changes. At two frames our model is the best of all eleven, and at three it's essentially tied with a small neural network. Constant velocity falls apart quickly: by step ten it's about 1.7 times worse than assuming nothing moves. Our own model has a limit too — if we keep feeding its predictions back in, doing nothing catches up with it at around step five.

So our claim is a useful range of one to three frames, and we don't claim anything beyond that.

### Slide 13 — Confidence · 55 seconds

The fourth result is about trust. Our model doesn't produce a single answer. Because it's a generative model, we can sample it five times from the same input and get five plausible futures.

*Point at the left card.*

The spread between those five futures is our confidence estimate. When they agree, the prediction tends to be reliable; when they disagree, it's less reliable. And it comes for free — no extra training and no extra labels.

*Point at the first number.*

We checked whether this actually works. On held-out data, the spread and the real error have a correlation of 0.76, and nothing was fitted to get that number.

*Point at the right card.*

In surgery this matters, because a system that is confidently wrong is worse than one that admits it isn't sure. None of the other ten methods can offer this.

### Slide 14 — The hardest objection · 60 seconds

This is the strongest objection anyone can raise against our work.

*Point at the red bar at the top.*

Our model is scored against our own reconstruction. So in principle, it could have learned the reconstruction's mistakes rather than real tissue motion, and still score well.

*Point at the left card.*

To test this, we took eighty held-out moments across all ten videos. We rendered our prediction and the no-motion guess back into images, and compared both against the real video frame. So here the target is the actual camera image, not our reconstruction.

*Point at the right card.*

Our prediction came out closer to the real frame. The difference is small — about a third of a decibel on average — but inside the tissue it held on nine of the ten recordings, and the gain is statistically significant.

*Point at the verdict.*

So the gain is real and it survives rendering, but it's modest, and it's strongest one frame ahead.

### Slide 15 — The reconstruction · 55 seconds

That brings us to the reconstruction itself.

*Point at the left card.*

Across all ten recordings we average about twenty-six decibels, from around thirty-one on the best video down to around twenty-three on the worst. The two weakest videos are the ones where instruments block the view the most. Each video takes about seventeen minutes on a single GPU.

*Point at the right card.*

Published methods report thirty-four to thirty-eight decibels on the EndoNeRF benchmark, so we don't claim state of the art. It also isn't a like-for-like comparison: those methods use stereo depth while we use one camera, and their clips are shorter and less occluded than ours.

*Point at the note at the bottom.*

For us, reconstruction is a means to an end. What it has to do is be good enough to predict from — and the previous slide showed that it is.

**Handover:** Humair will now cover how we tested the software, and then show you the system running live.

---

## Humair Khan — Slides 16 to 18, and the demo

### Slide 16 — Code quality and testing · 70 seconds

Thank you, Shehroz. This slide is about how we know the software does what we say it does.

*Point at the three numbers.*

We have 215 automated tests, and all of them pass. The trained model also passes all six of our quality gates — for example, it has to beat the no-motion baseline at every horizon, not just on average. And along the way we found and fixed four real defects.

*Point at the left card.*

The tests cover everything a user or a reader touches: the demonstrator, the inference server, and the pipeline that produces the numbers in the paper. They run on an ordinary laptop, with no GPU and no network.

*Point at the middle card.*

To be clear about the gaps: the modules that need a GPU don't have unit tests. We verify those by measuring their output instead, and through the quality gates.

*Point at the bottom note.*

One rule we kept throughout: no number is typed by hand. The paper and these slides both read directly from the result files.

### Slide 17 — Demonstration · 30 seconds, then the demo

Now for the demonstration.

*Point at the four steps.*

Everything you'll see comes from a held-out part of a recording that the model never trained on. You'll see the prediction laid over what actually happened, and the confidence drawn for each point. And when one of the simple baselines does better, the screen says so rather than hiding it.

It's a single page that opens with a double-click — no server and no internet connection needed.

*Double-click demo/clinical/index.html. Use the right arrow key to move between scenes.*

### The live demo · about 3 minutes

*Scene 1 — What the endoscope sees.*

This is the raw endoscope footage. Notice that nothing is still: the tissue moves with breathing, with the pulse, and every time an instrument touches it.

*Scene 2 — What the system reconstructs.*

From that single video, the pipeline rebuilds the scene as a moving 3D surface and follows the same patches of tissue over time. We track 512 points per frame; this view shows an evenly spaced subset of them.

*Scene 3 — Why prediction matters.*

Everything so far is motion that has already happened. A robot, or an overlay on the surgeon's screen, has to act on where the tissue will be — and that's the gap prediction closes.

*Scene 4 — The prediction.*

Here the model has only seen the frames before this moment. White is where the tissue actually went, and red is our prediction.

*Press 1 for one frame ahead, then 3 for three frames ahead.*

*Scene 5 — Against the obvious guesses.*

Now we add the two obvious guesses: keep moving at the same speed, or stay where it is. These figures are computed live from this recording, so they show whichever method actually came closest here — not whichever we'd prefer.

*Scene 6 — How sure it is.*

This is the confidence. The halo around each point shows how much the sampled futures disagreed. A wide halo is the model telling you it isn't sure — and neither simple guess can tell you that.

*Scene 7 — Where it stands.*

Finally, the error for this one recording. It's in the reconstruction's own units, not millimetres, and this is a feasibility study, not a clinical tool.

*If anything goes wrong:* close the tab and open the file again. The demo needs nothing else to run.

*Only if live mode has been set up and tested, and there is time:* open localhost:8765, sign in, and run one live prediction. It takes about ten seconds.

### Slide 18 — Two gaps we are closing next · 40 seconds

Before we close, there are two gaps we're working on next.

*Point at the left card.*

The first is that our recordings aren't a public benchmark, which makes our reconstruction numbers hard to compare directly with other papers. The next step is to run the pipeline on EndoNeRF, which is public, and that run is already set up.

*Point at the right card.*

The second is scale. A single camera can't measure real-world size, so we report errors in pixels rather than millimetres. Pixels are what the surgeon actually sees on screen, so they remain a meaningful unit.

**Handover:** I'll hand back to Ahmad to close.

---

## Ahmad Rashad — Closing

### Slide 19 — What we contributed · 55 seconds

To sum up.

*Point at the top-left card.*

We've built a system that predicts the future 3D shape of tissue from a single camera, with no manual labels, and attaches a confidence to every prediction.

*Point at the top-right card.*

Along the way we found something that applies well beyond surgery: if the signal you want a network to learn is under one percent of its input, the network will simply ignore it — and changing what you feed it fixes that.

*Point at the bottom-left card.*

What we're delivering is a ten-module pipeline, an eighteen-page LNCS paper, an offline demonstrator, and a suite of 215 automated tests.

*Point at the bottom-right card.*

And to be clear about the limits: we don't claim state-of-the-art reconstruction, and we don't claim this is ready for clinical use.

*Pause. Look at the panel.*

Thank you. We're happy to take your questions.

---

## If the panel asks

The person named answers first. Keep answers short and direct.

**"What did you change after the mid evaluation?"** — *Ahmad*

Four things, all on slide five: we rebuilt the slides for readability, added a complete architecture and a module-level diagram, added a literature review that positions the work against six lines of research, and evaluated prediction against eleven methods including our base paper.

**"Why didn't you compare against SurgGMF or the tool-driven method?"** — *Ahmad*

Both appeared as preprints this year, and they solve a different setting. SurgGMF learns from a teacher reconstruction and is scored on how the image looks; the tool-driven method needs the planned tool path, which we don't have. A direct comparison wouldn't be on equal terms. PointRNN is the closest published formulation of our exact task, which is why it's our base paper.

**"Is PointRNN really state of the art?"** — *Shehroz*

It's the founding method for point cloud sequence prediction and the closest formulation to ours. Newer methods like PCPNet target outdoor LiDAR, where points don't keep their identity between frames, so they would need re-engineering for our data. That's a fair gap.

**"Is your reconstruction good enough?"** — *Shehroz*

It's below the published state of the art, and we say so. But its job in our pipeline is to be good enough to predict from, and the image-space test on slide fourteen shows that predictions built on it improve the rendered frame on nine of ten recordings.

**"Your model trained longer than the baselines. Is that fair?"** — *Shehroz*

It's a fair point. Our model trained for a hundred epochs and the learned baselines for sixty, so part of our margin may come from that. Retraining the baselines at a hundred epochs is the next run we'd do.

**"Have you tested on a video the model has never seen?"** — *Ahmad*

Not a whole unseen video yet. Our held-out set is the last twenty percent of each recording in time, which the model never trained on. The full leave-one-video-out test is written and takes about three hours to run, so that's next.

**"Why didn't you finish the tuning studies?"** — *Ahmad*

The remaining study needs about three hours of GPU time, and we put that time into the image-space test first, because it answered a more fundamental question about whether the results hold up. The tuning study is the next one we run.

**"How far ahead can it predict?"** — *Shehroz*

One to three frames. Beyond that, both constant velocity and our own rollout degrade, so we don't claim anything past three frames.

**"Could this run live during surgery?"** — *Humair*

Not yet. Reconstruction alone takes about seventeen minutes per video, so real-time use would need a much faster reconstruction stage. That's future work.

**"Why is your model so large?"** — *Ahmad*

It's the largest model on the chart. A small MLP gets within about seven percent of our accuracy, but it can't give a confidence estimate — and that's the main reason we use a generative model.

**"Doesn't a Kalman filter also give uncertainty?"** — *Shehroz*

In principle, yes. But our Kalman baseline uses hand-set noise settings, and nobody has checked whether its uncertainty actually tracks its error. We measured ours.

**"Why only ten videos?"** — *Ahmad*

That's the data we had: ten recordings of one type of procedure. Adding a second procedure type is one of our next steps, along with the public EndoNeRF benchmark.

**"Why pixels and not millimetres?"** — *Humair*

A single camera has no physical scale, so any millimetre figure would be a guess. Pixels are measured, and they're what the surgeon sees.

**"Scene 7 doesn't match the numbers in the paper."** — *Humair*

Scene 7 shows a single recording. The paper's table averages over all ten recordings, so the numbers differ.
