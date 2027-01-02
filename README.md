## G1 | Learning recovery from successful and failed attempts

Start [SimLab](START_SIMLAB.cmd) and choose [Learned recovery](http://127.0.0.1:8781/learned.html). See the [seed 6003 video](simlab/desktop/learned.mp4), [all paired runs](simlab/desktop/paired.json) and [settling diagnostic](simlab/desktop/settling.json).

**Keep the baseline.** On 20 matched, held-out MuJoCo layouts the compact learned controller passed 16/20 versus 17/20 for the baseline. There were no new passes. This small test does not establish a general performance difference.

| Full task | Baseline | Learned |
|---|---:|---:|
| Undisturbed | 4/4 | 4/4 |
| Syringe slip | 6/8 | 6/8 |
| Catheter slip | 7/8 | 6/8 |

Both controllers detected all 16 injected drops. Both failed seeds 6002 (catheter placement), 6009 (11.106 N peak) and 6012 (pinch or alignment). Only seed 6018 regressed. A diagnostic replay confirmed release, tray contact and positive clearance for both controllers. The maximum segment motion score at the deadline was 7.47 mm/s for the learned controller and 3.02 mm/s for the baseline. The threshold is 5 mm/s. The score uses the larger of linear speed and angular speed scaled by 0.01 m. Scoring stayed fixed. The previous 200 trials used different layouts and a fixed catheter start.

### Training and deployment

Seeds 5000-5039 vary syringe and catheter starting positions, disturbance timing and syringe impulse. Catheter offsets are uniform within +/-5 mm in x and +/-4 mm in y. Some training attempts probe +/-9 mm aim errors. [Training data](simlab/recovery_data.zip) contains 32 retries with a left camera image, depth-derived offset, one of two prompts and 165 samples of two touch readings and nominal finger closure. Missing scans cannot supply a retry trace. Each positive requires regrasp, placement of that item and peak pressure below 10 N. The data include 10 successful syringe and 12 successful catheter deliveries, plus six syringe and four catheter failures.

[Recovery-T4.ipynb](simlab/Recovery-T4.ipynb) expects the previous Masked-T4 output joint.pt attached as Kaggle input, Internet on and GPU T4 x2. The recorded run resumed version 6 and updated SigLIP vision and text adapters, the action classifier and a proposal layer for eight epochs. Both GPU ranks reported nonzero gradients. Training cross-entropy fell from 2.17288 to 0.53837 with different tactile time points sampled across epochs. This is training loss. The teacher checkpoint recovery.pt is stored in the Kaggle notebook output.

The deployed [student](simlab/student.json) fits 17 coefficients to an equal blend of teacher scores and item outcomes. It uses RGB contrast, measured depth offset, two fixed task phrases, candidate shift and live touch. The score ranks bounded wrist offsets and modulates a scripted grip correction every 10 ms. It ran for 3,135 steps across 19 retries. Walking, slip detection, inverse kinematics and delivery remain scripted. The full SigLIP teacher has not been evaluated directly in the physics loop.

### Reproduce from simlab

With the G1/Inspire assets and dependencies installed, use fresh output files for a new run. Existing JSONL paths resume by seed. The packaged notebook downloads its pinned training archive. To train on a different archive, update its revision and digest.

~~~sh
python recovery_lab.py collect 5000 40 runs/rec5000.jsonl
python recovery_pack.py
python recovery_lab.py baseline 6000 20 runs/paired6000.jsonl
python recovery_lab.py student.json 6000 20 runs/learned6000.jsonl
python recovery_report.py
python recovery_replay.py
python -m unittest discover -s tests -v
~~~

Local checks with SIMLAB_RENDER=1 ran 60 tests, 57 passed and three optional transfer tests skipped. FFmpeg decoded the 782-frame replay. The laptop dashboard uses runs/dashboard when present. Copy updated desktop report assets there after regenerating.

Next, investigate the consistent negative x corrections, collect additional failed catheter releases and test a settling-aware release policy on fresh seeds at the same deadline.

## G1 | Syringe and catheter recovery

Start [SimLab](START_SIMLAB.cmd) and open the [laptop report](http://127.0.0.1:8781/dual.html). [Replay](simlab/desktop/catheter.mp4) the catheter slip at 19.5 seconds or inspect [all 200 trials](simlab/desktop/dual.json).

**185/200 full tasks passed (92.5%)** using MuJoCo, inverse kinematics, camera rescans and tactile feedback. Seeds 4000-4199 cover 38/40 undisturbed passes, 69/80 syringe disturbance passes and 78/80 catheter disturbance passes. All 160 verified drops triggered alarms 30-40 ms after disturbance onset. Seven trials stopped for loss of pinch or alignment, six missed catheter placement and three exceeded 10 N. One failed both placement and force. The earlier series used different seeds and disturbances, so the two scores are not a paired comparison.

The test varies syringe position, drop timing and syringe impulse. The flexible catheter starts in a fixed pose. Friction falls for 220 ms. To dislodge the hooked tube the test also partially opens the hand for 150 ms. A drop requires an initial pinch, more than 15 mm descent and loss of two-pad contact at 170 ms. The detector only uses planned closure and touch. After four firm samples, three weak samples on either pad for the syringe or both for the catheter trigger a retry. The catheter retry waits at least 170 ms after detection and turns the waist for a fresh camera view. Success requires a retry lift over 75 mm, 200 ms of elevated two-pad contact, stable walking, both items in the green box and forces below 10 N.

Two controls and 21 syringe tests triggered additional catheter alarms. Both pads still touched the catheter at 19 of those 21 alarms. Next, check pressure loss against camera motion before opening, randomize catheter pose and reduce syringe transport failures.

### Reproduce

From simlab with G1 and Inspire assets installed, use fresh output paths for a new run. Existing JSONL files resume by seed. The report builder validates both shards and replaces desktop/dual.json. The laptop dashboard uses runs/dashboard when present, so copy the new dual.json there after reviewing it.

~~~sh
python dual_sort.py 4000 100 runs/dual4000.jsonl
python dual_sort.py 4100 100 runs/dual4100.jsonl
python dual_report.py
python -c "from replay_retry import catheter; catheter()"
python -m unittest discover -s tests -v
~~~

Local suite ran 54 tests with 49 passes and 5 skips. FFmpeg decoded all 782 video frames.

### Separate Kaggle experiment

[Dual T4 notebook](simlab/Masked-T4.ipynb) trains SigLIP vision and language adapters with a 10% touch masking probability and fits 13 arm and finger outputs. The selected checkpoint classified 10/10 validation examples correctly. Eight layouts trained the continuous readout. On layouts 6408 and 6409 mean absolute errors were 1.375 mrad for the arm and 0.103 mrad for the fingers. These small offline measurements still need independent closed-loop evaluation. The above task scores belong to the feedback controller.

### Isaac Sim preparation

Run python export_isaac.py under simlab to rebuild runs/isaac. MuJoCo reloaded 91 bodies, 88 joints, 59 meshes, 289 geoms, two cameras, six sensors and 53 actuators. On an eligible free Linux GPU image run python rtx_check.py with vulkaninfo installed, then the [NVIDIA compatibility checker](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html). The untested isaac_probe.py targets the Isaac Sim 5.1 Python environment and checks import and timeline advancement only. Graphics access, collision fidelity, sensing and task transfer remain unverified.

## Earlier syringe-only disturbance benchmark

## G1 | Autonomous grip loss detection on a laptop

Run [START_SIMLAB.cmd](START_SIMLAB.cmd) on Windows or run `python simlab/local_lab.py --open`. The dashboard binds to [127.0.0.1](http://127.0.0.1:8781/) only. A fresh checkout contains the [replay](simlab/desktop/retry.mp4), [200 records](simlab/autonomous.json) and [timing audit](simlab/desktop/audit.json). The laptop copy also links to the older SimLab pages in simlab/runs/dashboard. Stop the foreground server with Ctrl+C.

**156/200 full tasks passed (78%).** All 40 undisturbed controls passed without false alarms. All 160 injected syringe drops triggered alarms 30–40 ms after friction changed (median 40 ms). Of these, 116/160 (72.5%) completed the full task. The 33 early stops count as failures. Nine finished episodes exceeded the force limit.

At 100 Hz, four consecutive thumb and index readings above 0.2 N establish a grasp. Three consecutive samples with the weaker reading below 0.05 N trigger a retry while closing pressure is commanded. The detector receives no fault schedule. Above 850 mm finger height the hand opens, rescans depth and retries once before resuming transport. Success requires the original walking, stability, force and two-item box checks plus a retry lift over 75 mm with at least 200 ms of elevated two-pad contact.

The experiment varies syringe position, friction-loss timing during lift and the direction and speed of a post-drop impulse. Catheter placement is required but catheter slips are untested. This is a tactile controller with inverse kinematics in MuJoCo. Planned leg commands are cached across trials while dynamics run from the start. Both arms of the comparison use three wrist IK iterations and rim observations every 300 ms.

**Timing limitation.** The original fault timer paused during retries, prolonging low friction for some late drops. The default now restores friction after 220 ms of simulated time. Rerunning all 41 seeds with injection tick 1265 or later changed passes from 23 to 28 (nine gained, four lost). The dashboard keeps the original scores separate. A fresh full evaluation with the corrected timer remains to be done.

From simlab with MuJoCo, G1 and Inspire assets, use a fresh output name to run a new experiment. Existing JSONL files resume completed seeds. Run sequentially on memory-constrained laptops. For example, `python auto_sort.py 2000 10 runs/new.jsonl` uses the corrected timer. The original protocol and paired audit are reproduced with these commands.

```sh
python auto_sort.py 1000 100 runs/auto_a.jsonl legacy
python auto_sort.py 1100 100 runs/auto_b.jsonl legacy
python auto_sort.py 1000 200 runs/auto_late.jsonl late
python audit_auto.py
```

## G1 | Walking, syringe recovery and two-item delivery

[Recorded trials](simlab/sort_results.json) · [Full routine](simlab/sort_retry.py) · [Matched comparison](simlab/roll_place.py)

In one MuJoCo episode the G1 walks 0.538 m, lifts a syringe, loses grip when pad friction drops, then reacquires it from a depth scan after an imposed rolling disturbance. The retry returns to the original carry path without resetting physics. The G1 releases the syringe and picks up and places the flexible catheter in the same 150 × 150 × 50 mm green box. The slip is injected and checked at scheduled times. Recovery uses inverse kinematics and tactile feedback. No VLA weights were trained or evaluated here.

| Full task, seed 12, approach raised 2 mm | Peak force | Both settled | Overall |
|---|---:|---|---|
| +74.54 mm | 6.35 N | Yes | Pass |
| +85.27 mm | 6.71 N | Yes | Pass |
| −96.21 mm | 9.31 N | Yes | Pass |
| +115.43 mm stress test | 10.77 N | Yes | Fail |

These are development checks on one layout. The reverse case previously reached 19.65 N. The stress case exceeds both the travel range and the force limit. Full success requires 25–100 mm travel, at least 50 ms rolling, a two-pad regrasp and lift, walking and balance checks, under 10 N and both items released and settled inside. Only the syringe is disturbed.

Separately, 32 matched 75–100 mm syringe trials per controller started from a common post-drop state. Adding waist rotation for distant reaches and pressure-dependent opening together reduced mean peak force from 10.22 to 8.18 N and worst peak from 27.71 to 19.37 N. Passes rose from 24 to 25. Seven still exceeded the limit. These runs exclude walking, catheter pickup and the later 2 mm offset. Force was checked every 2 ms through placement. Next, test the raised approach across more layouts and detect unscheduled slips.

Run from simlab with the G1 and Inspire assets installed and rendering available. The final optional argument to sort_retry is height adjustment in mm (default 2). Use 0 for comparison.

```sh
python roll_place.py 70000 32 0
python roll_place.py 70000 32 .04
python sort_retry.py 12 .59
python sort_retry.py 12 .61
python sort_retry.py 12 -.64
python sort_retry.py 12 .85
```

## G1 | Regrasp after 25–100 mm of travel

**217/240 fresh recoveries (90.4%)** in MuJoCo. Run the three cells in [Reach-Kaggle](simlab/Reach-Kaggle.ipynb) in order with internet and two T4s. See [aggregate results](simlab/reach_summary.json), [physics](simlab/long_roll.py) and [training](simlab/reach_train.py). Private Kaggle version 5 retains the run outputs. GitHub includes the teacher data and reproduction code.

| Net travel | Fresh successes | Rate |
|---|---:|---:|
| 25 to <50 mm | 28/28 | 100% |
| 50 to <75 mm | 87/90 | 96.7% |
| 75 to 100 mm | 102/122 | 83.6% |

Each trial branches from a common simulated syringe drop. Randomize momentum, damping and fingertip friction. Before scoring, require at least 50 ms of rolling and travel in range after one second. Travel can include sliding. Each set has 120 trials per direction. Fresh travel spanned 25.02–97.99 mm. The longest successful recovery was 97.49 mm.

Each T4 trained one network for 500 epochs on 58 demonstrations, reserving 10 for validation. CPU simulation tested the averaged predictions. On 240 development seeds direct targets passed 95 times. Adding wrist inverse kinematics and pressure-dependent finger control together raised that to 226, preserving all 95 successes. Freezing the controller before testing 240 new seeds gives 720 runs across 480 distinct cases.

Two simulated depth views locate the syringe once. Joint and fingertip feedback drive a phased reach and lift at 100 Hz. Success requires final lift above 75 mm, at least 200 ms accumulated two-finger contact above that height, sampled peak below 10 N and final base height above 680 mm. Of 23 fresh failures, 21 reached the force limit and 16 missed the contact duration. These counts overlap.

Next, reduce peak force at long reaches and retest on new seeds. This task-specific controller isolates recovery. Walking, catheter handling, box delivery and end-to-end VLA training are outside this score.

## G1 | Direct arm and finger targets during grasp and lift

[Dual-T4 notebook](simlab/Direct-Kaggle.ipynb) · [Data](simlab/direct.zip) · [Training and evaluation](simlab/direct.py) · [Measurements](simlab/direct_summary.json)

### How to reproduce

Run the two cells in order on Kaggle with internet and two T4s. The first
downloads pinned sources and trains the existing SigLIP adapters on discrete
grip labels. The continuous controller then uses those frozen features.
Keep joint.pt and direct.pt together. The second cell reruns the same weights
with rail contact detection and updated visual tracking. See direct_results.json
and tracking_results.json in Kaggle output for the full trajectories.

To regenerate synchronized data with the G1 and Inspire assets installed, run
`python simlab/direct_data.py 6400 6401 6402 6403 6404 6405 6406 6407 6408 6409`.
Each folder under simlab/runs/direct contains rows.npy and left-camera JPEGs.
Each row holds the item index, physics tick, two forces, 13 measured joint angles
and 13 teacher targets. Frame names contain the item index and tick. The archive
preserves the ten seed directories at its root. Only successful episodes are used.

### What the policy controls

The script walks to the table and approaches a source identified by stereo
vision. At closure the model measures the starting joint angles. For the next
1.10 s it replaces all seven right arm and six thumb/index targets every 10 ms.
It predicts offsets from the measured starting pose, using a 5 Hz image stream,
one of two fixed prompts, live 100 Hz fingertip forces and starting arm angles.
The script controls the remaining joints, gravity compensation, task order,
retry timing, transport and release. A pressure check triggers one re-approach.

We recorded 3,000 rows and 160 images. Each of the 110 phase-specific ridge
regressions uses 16 examples from eight layouts. That gives 1,760 training
steps and 440 validation steps across two untouched layouts. Each GPU fit
55 alternating time steps. Mean absolute error was 1.383 mrad for the arm
and 0.105 mrad for the fingers. Replacing vision, language or touch individually
with its training mean changed predicted angles by 1.200, 57.522 and 0.854 mrad
respectively. This sensitivity check does not measure success without an input.

### Rolling test

After a friction-induced drop, the simulator adds linear and angular velocity
to the syringe at a fixed time without changing its pose. The camera estimates
the new position. Rolling requires a post-impulse sample with surface contact,
lateral speed above 5 mm/s and barrel surface speed within 50% of lateral speed
using a 10 mm radius. Durations are counts at 10 ms intervals. Net horizontal
displacement can include slip and flight. The coiled catheter is the second
pick in each routine and receives no rolling disturbance.

The original detector only recognized the floor. The first sweep completed
4/5 routines including the undisturbed one, with a missed grasp on seed 6502.
The second sweep includes the raised rails, two more camera checks during
re-approach, four repeated layouts and two new ones. The changes share one
comparison, so differences cannot be attributed to either change alone.

| Seed | Signed travel (mm) | Rolling contact (ms) | Retry lift (mm) | Full routine |
|---|---:|---:|---:|---|
| 6501 | +2.50 | 50 | 98.65 | Pass |
| 6502 | -51.45 | 140 | 0 | Pinch lost |
| 6503 | +4.44 | 90 | 99.56 | Pass |
| 6504 | -4.46 | 60 | 96.47 | Pass |
| 6510 | -25.66 | 140 | 0 | Pinch lost |
| 6511 | +7.54 | 90 | 92.93 | Pass |

Four of six rolling trials ended with both items settled in the green box.
The extra observations did not change pass/fail on the repeated layouts.
Both longer rolls went in the same direction. Test both directions across a
larger distance grid before inferring a recovery threshold. Next collect
large-displacement re-approach examples and measure position error at pinch.

## G1 | Regrasp after a physical drop

[Run both experiments](simlab/Drop-Kaggle.ipynb) · [Results](simlab/drop_summary.json) · [Joint training](simlab/joint.py) · [Disturbance and scoring](simlab/drop.py)

### What learned

Two Kaggle Tesla T4s trained a SigLIP-based grip policy with PyTorch DDP.
The action loss updates rank-8 query and value adapters in the last two blocks of
both encoders and a classifier that also reads the two fingertip forces.
Both workers reported nonzero gradients in both encoders. 449,539 parameters
were trainable. The input is a left-camera JPEG, one of two fixed prompts and
two touch readings. The output is syringe grip, catheter grip or open.
Training used 60 decisions. Epoch 16 scored 10/10 on the single sequence used
for checkpoint selection. That is validation performance, not an independent test.

End-to-end fine-tuning here covers the grip decision only. A separate tactile
network supplies 100 Hz joint corrections. Walking, task order, approach,
transport, retry timing and the optional release guard are scripted.

### How to reproduce

Run both cells in order on a fresh internet-enabled Kaggle T4 x2 session.
The notebook pins code and data by commit. It writes joint.pt, selection.json,
tactile.npz, drop_results.json and guard_results.json. The second cell uses
the same trained weights. The full traces record trajectory tick, object height
in mm, two-pad object contact and minimum fingertip force in N.

Both starting XY positions vary. The syringe spans ±11 and ±6 mm and the
coiled catheter spans ±2 mm per axis. During the first lift we reduce pad
friction for 340 ms. For catheter trials we also open the fingers over 80 ms.
MuJoCo computes the fall. No object state is reset. Five low-pressure samples
at the lift checkpoint trigger one retry per item. If the camera cannot
localize the item again, the previous visual estimate is reused. Both catheter
drops needed that fallback. Both syringe drops used fresh positions.

A recovery needs a measured fall greater than 20 mm with contact loss,
a new two-pad lift greater than 75 mm and a successful full routine with both
objects settled in the 15 × 15 × 5 cm green box. The two development seeds
5100 and 5101 also served for local controller debugging.

### Same weights and layouts, two release rules

| Seed | Disturbance | Fall / re-lift (mm) | Model release only | With guard |
|---|---|---|---|---|
| 5100 | Syringe slip | 47.56 / 98.88 | Pass | Pass |
| 5101 | Catheter drop | 48.05 / 101.43 | Pass | Pass |
| 5142 | None | — | No catheter release | Pass with override |
| 5143 | Syringe slip | 47.80 / 100.01 | No catheter release | Pass with override |
| 5144 | Catheter drop | 49.20 / 100.81 | Pass | Pass |

The model authorized all required releases in 3/5 tasks. After inspecting the
failures, we added an optional scripted fallback at the release decision.
It requires over ten rim updates, XY error under 10 mm relative to the estimated
destination and both fingertip readings between 0.001 and 10 N. The two
overrides measured 0.350 and 0.344 mm XY error. All five guarded runs passed.
This paired regression test reuses the same layouts. Next evaluate new seeds,
larger lateral displacement, drops during transport and unseen instructions.

## G1 | Camera, language and touch in one control loop

[Dual-T4 notebook](simlab/Fusion-Kaggle.ipynb) · [Control logic](simlab/fusion.py) · [Test summary](simlab/fusion_results.json)

Run the notebook in a fresh Kaggle session with internet and two T4s. The cell
fetches the exact source and demonstration revision, trains both stages with
PyTorch DDP and evaluates them together in MuJoCo. Keep grip.pt, tactile.npz
and fusion.json from the output. Evaluation uses one GPU for vision inference.
Kaggle's preinstalled Gradio and Diffusers reported dependency conflicts with
the pinned Transformers stack. Neither is used in this experiment.

### How the signals interact

1. At five decision points per item, a left-camera frame (320 × 240, JPEG quality 91)
   and the prompt `place syringe` or `place catheter` enter pretrained SigLIP.
   We fine-tune its vision pooling layer and a grip classifier for ten epochs.
   It scored 10/10 on one held-out sequence.
2. The predicted grasp selects both a finger pose and the item context for
   the 100 Hz tactile network. That network trained separately for 60 epochs
   on 208 short demonstrations. It corrects 13 arm and finger targets using
   joint errors, velocities and simulated thumb/index pressure.
3. At the end of closure, both sensors must exceed 0.001 N. A miss requests
   a fresh camera prediction and repeats 400 ms of closure once. MuJoCo
   advances continuously. Nothing teleports or resets. A second miss aborts.

This is a hierarchical policy. The script supplies the prompt, item order,
walking, reach, transport and release timing. The learned model must authorize
release. This experiment does not establish free-form language understanding
or end-to-end learned locomotion.

### Closed-loop evaluation

Syringe XY is sampled within ±11 and ±6 mm. Catheter placement starts fixed.
A fault holds the thumb and index open for the first closure only. The paired
control aborts on missing pressure. It measures detection, not spontaneous
recovery. A successful routine requires both objects settled inside the green
box plus balance, walking, contact, force, vision and tubing checks.

| Seed | Interruption | Retry disabled | Retry enabled | Learned updates with retry enabled |
|---|---|---|---|---|
| 4201 | None | Untested | Both placed | 300 |
| 4202 | None | Untested | Both placed | 300 |
| 4203 | Syringe | Stopped | Both placed | 340 |
| 4204 | Catheter | Stopped | Both placed | 340 |

Each completion covered 0.5383 m. Both fault pairs measured zero force on both
pads at first closure. These four layouts are a pilot. Next test post-lift slips,
random catheter poses and swapped instructions before claiming generalization.

## G1 | Continuous arm and fingertip feedback

[Run on Kaggle](simlab/Servo-Kaggle.ipynb) | [Training data](simlab/servo.npz) | [Teacher trials](simlab/servo_trials.json) | [Measured results](simlab/servo_results.json)

The scripted controller supplies a nominal motion. Every 10 ms during grasp and lift,
a network reads the item ID, 13 joint errors, 13 joint velocities and two simulated
touch forces. It adds corrections capped at 0.006 rad to seven right arm and six
thumb/index targets. MuJoCo takes five steps before the next prediction. Walking,
approach, timing, transport and release remain scripted. This is a small feedback
controller trained by imitation, separate from the vision-language experiment below.

### Reproduce

1. With the G1 and Inspire assets installed, run `python simlab/servo_capture.py`
   then `python simlab/servo_data.py 260`. These branch from two post-approach
   states in seed 12. Each 1.5 s trial varies XY by up to 1.2 and 1 mm and
   fingertip friction from 1.15 to 1.65. All 130 syringe and 130 coiled catheter
   trials passed. They share two reference motions. They are short demonstrations.
2. Run the linked notebook with internet and two free T4s. It downloads the pinned
   dataset and code. To use regenerated data, replace the downloaded servo.npz
   with simlab/runs/servo/servo.npz before torchrun. We trained 60 epochs with
   distributed PyTorch. Splitting by trial keeps adjacent frames together.
   208 training trials supplied 31,200 samples and 52 validation trials supplied 7,800.
3. The second cell runs closed-loop physics with tactile.npz and writes servo_eval.json.
   Seeds 1000–1019 test both configurations. Passing requires over 75 mm lift,
   over 200 ms accumulated two-finger contact above 0.811 m and final base height
   over 0.68 m. Seeds 3031 and 3032 test the whole routine with touch enabled.

### Results

Held-out mean absolute correction error was 0.0107 mrad with touch, 0.3264 mrad
with both forces zeroed and 0.6480 mrad with no correction. This measures how
closely the policy copied a rule-based teacher that itself uses force.

Both configurations passed 20/20 lifts. Mean lift was 100.091 mm with touch
and 100.078 mm masked. Contact averaged 542.6 ms in both. The tactile controller
also completed 2/2 full routines, walking 0.5383 m and placing both objects in
the green box each time with 300 learned updates per routine. Only the short
trials were paired. Next, test larger offsets, slipping objects and a scripted
baseline before claiming touch improves success. Simulation only.

## G1 | Dual-T4 grip policy experiment

[Notebook](simlab/Coil-Kaggle.ipynb) | [Data](simlab/coil_data.zip) | [Closed-loop results](simlab/grip_evaluation.json)

**10/10 recorded decisions. Raw live RGB failed both episodes.**
With the same weights and JPEG quality 91 matching the demonstrations,
both diagnostic replays passed and two fresh trials also passed.
[Matched results](simlab/grip_matched.json) summarize the notebook logs.
The two fresh seeds are the independent check. This sensitivity to image
encoding warrants more testing before deployment. The raw failure was
a missing release command before reaching the catheter.

Seven successful demonstrations produced 420 RGB frames with instructions,
finger state, commands and touch readings. Only the syringe starting position
varied. Seed 103 exhausted local memory and was excluded. The classifier
uses five images per item and their task text per episode, predicting
the grip class 400 ms ahead. It trained on 60 decisions from seeds 12,
19, 31, 41, 59 and 77. Seed 91 supplied ten validation decisions.
The two phrases identify the item directly. The experiment does not
establish language generalization or visual reliance.

Two free Kaggle Tesla T4 workers synchronized gradients for ten epochs.
The 877,960,498-parameter SigLIP backbone supplied frozen image and text
features. A copy of its pretrained attention pooling layer and a new
three-class action head were optimized. The policy chooses a pinch or
authorizes release at scheduled checkpoints. Balance, approach, motion
timing, finger trajectories and safety checks remain scripted.

Reproduce with the notebook on T4 x2 with internet enabled. It pins the
training revision, saves grip.pt and reloads it in a separate process
for evaluation with OSMesa. The checkpoint is stored locally outside Git.
SHA-256 `37d32da0d03c7bf500b4ce89d3bb62df19d92b7653147c45b6b7b48b98f7b2bf`.

Next collect more release transitions with varied lighting and camera
poses and compare against a language-only baseline on fresh seeds.

## G1 | Coiled catheter, randomized syringe and touch feedback

[Watch SimLab](https://simlab-robotics.samarthp2411.chatgpt.site/?v=coil#latest) | [Trial records](simlab/coil_results.json) | [Implementation](simlab/g1_coil.py)

Six placements passed in three seeded MuJoCo simulations. The open-finger
control produced no lifts. Each trial uses the same preformed catheter and
a syringe translated uniformly within +/-11 mm across and +/-6 mm along
its tray. Orientation, tray identity, contact coefficients and lighting
are fixed. This is a narrow simulation benchmark.

Run from the root with the dependencies and assets in [G1.md](simlab/G1.md).

```powershell
$py = 'simlab/runs/ops-env/Scripts/python.exe'
& $py simlab/g1_coil.py --check
& $py simlab/g1_coil.py --video
# Optional CPU path-traced still in an environment with mitsuba==3.10.0
& $py simlab/coil_still.py --width 960 --samples 128
```

The nominal 40 cm tube has 396 mm of flexible centreline, a connector,
6 mm diameter and 32 spring-damped joints. It rests in a double coil.
Both fingertips use named collision pads with sliding, torsional and
rolling friction. Touch sensors log normal forces in newtons. A 10 N
simulation regression threshold flags large impacts after the run.
This threshold is not a hardware safety limit.

Two RGB-D cameras localize each pickup once and refresh the green rim at
5 Hz during approach and transport. A 9 mm innovation gate rejects large
changes. Joint and pad contact checks control the grasp. Continuous
tracking of occluded objects, full-hand collision meshes, calibrated
friction, force regulation, rotated syringes and Isaac Sim validation
remain open. The path-traced still is separate from the MuJoCo video.

## G1 | Single-hand medical supply sorting

[Watch the 23 s replay](https://simlab-robotics.samarthp2411.chatgpt.site/?v=pinch#latest) | [Reproduce](simlab/G1.md) | [Trial records](simlab/pinch_results.json)

After seven unassisted steps, the right Inspire thumb and index finger
picked up an unmarked capped syringe model and flexible catheter segment.
Six of six placements passed in a green box with a 15 x 15 x 5 cm interior.
With open fingers neither object lifted. Both regression tests passed locally.
The MuJoCo experiment uses known tray assignments, simulated RGB-D,
simplified fingertip pads and scripted timing. Remaining work includes
unknown layouts, longer tubing, calibrated materials and physical validation.

## Earlier two-hand experiment

[Watch the simulation](https://simlab-robotics.samarthp2411.chatgpt.site/?v=stride#latest) | [Reproduce](simlab/G1.md) | [Trial records](simlab/stride_results.json) | [SmolVLA](simlab/TRANSFER.md)

The free-base G1 walked 53.4 cm in seven steps without external balance
forces. Its Inspire DFQ fingers lifted a capped syringe model and a rigid
catheter pack into a 15 x 15 x 5 cm green box. All three layouts passed
(nominal and opposite 6 mm shifts). Disabling finger curl yielded zero
placements. This scripted simulation uses calibrated RGB-D views, colored
tags, simulator proprioception and simplified finger contacts.  All 30 existing tests passed locally across the base, OpenGL and VLA runs.

# Compact Continual Vision-Language Policy Benchmark

**Status: locally complete benchmark; remote CI and release pending.**

This repository measures catastrophic forgetting in a small, CPU-compatible policy
that consumes a generated RGB tabletop observation and a natural-language command,
then predicts one of five discrete actions. It compares sequential low-rank adaptation
with and without bounded Experience Replay.

> Scope: this is a compact synthetic benchmark. It is **not** a pretrained VLA, robot
> simulator, humanoid controller, speech system, or physical-robot project. See
> [scope change](docs/scope_change.md).

## Reproduce

```powershell
python -m pip install -e ".[dev]"
python scripts/system_report.py --output docs/system_report.json
python -m ruff check lifelong_vla scripts tests
python -m unittest discover -s tests -v
python scripts/run_benchmark.py --config configs/benchmark.yaml
python scripts/make_report.py --results results
```

The benchmark uses fixed train seeds `7`, `21`, and `42`, three sequential task stages,
and 30 held-out examples per action. Each run receives a unique directory with an
immutable config hash, raw JSONL evaluation records, metrics, plot, and `COMPLETE`
marker. The report script rejects missing seed coverage and regenerates the compact
summary files from raw records.

## Verified local result

Across the three fixed seeds, sequential PEFT has mean final accuracy 0.2074 and mean
forgetting 0.1981. PEFT with replay has mean final accuracy 0.1722 and mean forgetting
0.1296. Thus replay reduced mean forgetting in this run set but did not improve final
average accuracy. Full values, cell-level 95% normal-approximation intervals, and
latency are in [results/summary.json](results/summary.json).

## Components

- `lifelong_vla/data.py`: deterministic synthetic images and language commands.
- `lifelong_vla/model.py`: frozen compact multimodal backbone and trainable LoRA head.
- `lifelong_vla/replay.py`: bounded reservoir-sampling replay.
- `lifelong_vla/train.py`: sequential training, held-out evaluation, and raw records.
- `scripts/run_benchmark.py`: frozen three-seed benchmark runner.
- `scripts/make_report.py`: raw-record summary/plot generator.

## Limitations

This benchmark’s data, action space, and model are intentionally small. Its results do
not transfer automatically to pretrained VLAs, simulators, or robotic systems.

## Local simulation exercises

The [simulation lab](simlab/README.md) includes a continual learning experiment
with a two-joint arm and a separate MuJoCo exercise on fixed-foot humanoid
balance. Both run on CPU. The lab guide walks through training, evaluation,
release checks and visual replay.

### Completed work and local test results

The arm pipeline trains six models, evaluates them and registers a candidate
after it passes a separate holdout check. Checkpoint writes now retry temporary
Windows file locks. The MuJoCo exercise tunes a balance controller and verifies
the saved results by replaying the holdout trials.

On Windows with Python 3.11 and CPU execution, all 11 benchmark tests and
all 18 simulation and MLOps tests passed. The arm experiment used seeds 7, 21 and 42,
45 epochs per task and 512 training samples per task.

| Arm training method | Mean final success | Mean forgetting |
| --- | ---: | ---: |
| Sequential | 40.28% | 59.72 percentage points |
| Experience replay | 99.48% | 0.52 percentage points |

The preselected replay model (seed 7) passed all 288 independent holdout
episodes, 96 per color. In the separate balance experiment, the tuned
controller recovered from 4 of 4 held-out tilts versus 0 of 4 with the motor
off. This model has fixed feet and one shared ankle hinge.

The [articulated standing exercise](simlab/README.md#humanoid-lesson-2---standing-on-movable-feet) adds independent hip, knee, ankle and waist control. It recovered from 8/8 scripted pushes versus 0/8 without actuation.

### Humanoid manipulation and tracking

[Lesson 3](simlab/PUSH.md) connects articulated standing to a shoulder-driven
push, a local replay, MLflow evidence and an Argo verification job. The
scripted arm moved the slider 15.7 to 27.7 cm in four deterministic trials.
The stationary arm produced zero displacement. These are regression tests
for the simulator and controller. At 42 cm the block moved only 5.7 cm,
below the 8 cm threshold. The MLflow retry reused the original run ID.
The new Argo stage was checked statically and awaits cluster execution.

### Imitation learning

[Lesson 4](simlab/IMITATION.md) trains a small neural network to imitate
shoulder commands on CPU. On 12 held-out rail positions it achieved 12
accurate pushes versus 2 for the fixed controller. The goal was 10 cm
with a 2 cm tolerance. This tests single-action interpolation in simulation.

### Camera-based perception

[Lesson 5](simlab/CAMERA.md) uses rendered RGB frames to drive the frozen
shoulder policy. Moving the camera 2 cm reduced accurate pushes from 12 to
7 out of 12. Recalibration restored all 12 without retraining.

### Closed-loop control, adaptation and walking

[Run the seven-stage CPU lab](simlab/CLOSED_LOOP.md) or inspect the
[private Humanoid lab](https://simlab-robotics.samarthp2411.chatgpt.site/#latest).
With a 0.10 radian motor offset, camera feedback reached 12 of 12 goals
versus 1 of 12 from one image. A separate reward-based gait search produced
six upright six-second walks. The release audit and command runner operate
locally. All 11 benchmark and 25 simulation tests passed with rendering enabled.

The language parser supports three distances on a single slider. Full-model training,
unconstrained manipulation and real-world deployment remain outside the verified results.

## Experiment dashboard

Generate a local read-only report over completed arm, balance, and registry artifacts. See [Dashboard and monitoring lab](simlab/DASHBOARD.md) for commands, integrity checks and matched-run comparison.

## MLflow and Argo Workflows

The [mandatory MLOps lab](simlab/mlops/README.md) connects the CPU benchmark to a real MLflow tracking server, native model registry and Argo Kubernetes DAG. Read the guide before running the free local cluster.

## Pretrained transfer

[Lesson 7](simlab/TRANSFER.md) adapts one SmolVLA action channel for the shoulder. The CPU experiment improved from 3 to 9 accurate pushes out of 12. The adapter remains experimental.
