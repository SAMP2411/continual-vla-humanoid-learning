## Unitree G1 medical supply simulation

[Watch the replay](https://simlab-robotics.samarthp2411.chatgpt.site/?v=supplies#latest) · [Run the experiment](simlab/G1.md) · [Trial data](simlab/medical_results.json) · [SmolVLA and Kaggle](simlab/TRANSFER.md)

The G1 takes seven balance-assisted steps, grasps two sealed supply cartons
with simulated Inspire DFQ hands and releases them into a green box with a
15 × 15 × 5 cm interior. Five assisted trials passed. The unassisted trial
failed. The feedback loop reads simulator state. Camera-only control,
independent balance and hardware evaluation remain open.

Local verification passed 27 simulation tests plus 3 transfer tests in the VLA
environment. The G1 smoke test uses pinned models. The full six-run sweep
includes the unassisted control. See [the workbench notes](simlab/G1.md) and
[the free GPU notebook](simlab/SmolVLA-Kaggle.ipynb).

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

This benchmarkâ€™s data, action space, and model are intentionally small. Its results do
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
