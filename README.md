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
