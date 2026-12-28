# Simulation-first Robotics MLOps Lab

This is a new, isolated track in the existing continual-VLA repository. The original benchmark remains unchanged. **This lab is an educational planar, two-joint reaching simulator, not a physical humanoid, MuJoCo, or pretrained VLA.** It runs fully offline after installing NumPy. Its portable contracts are designed for later replacement by a physics simulator and a genuine robotics policy.

## Architecture

```mermaid
flowchart LR
  A[Seeded simulation scenes] --> B[RGB camera + language task]
  B --> C[Deterministic target encoder]
  A --> D[Expert joint targets]
  C --> E[Imitation training]
  D --> E
  E --> F[Checkpoint + optimizer state]
  F --> G[Held-out closed-loop joint servo evaluation]
  G --> H[Per-task release gate]
  H --> I[Checksum model registry]
  I --> J[Simulation inference / rollback]
  K[Local CPU / cloud CUDA / HPC] --> E
  L[Run manifests + metrics] --- E
  L --- G
```

The simulator moves a planar arm using clipped joint servo commands. RGB images contain three colored targets; the language command selects a color using a fixed vocabulary. A deterministic image encoder extracts the selected marker centroid. A 5→48→2 neural network learns absolute joint setpoints via supervised imitation, with explicit MSE gradients and Adam updates. It is not end-to-end language understanding or a full VLA. During evaluation a prediction is computed once per episode, and the closed-loop joint servo approaches it over 60 steps. No collision, balance, gravity, or locomotion is simulated.

## Run now (PowerShell from repo root)

```powershell
python -m pip install -r simlab/requirements.txt
python -m unittest discover -s simlab/tests -v
python simlab/pipeline.py --out my-first-pipeline
Get-Content my-first-pipeline/pipeline.json
```

The pipeline trains six models, checks three tasks per stage and promotes a predeclared candidate only if every independent holdout task reaches 85% success and forgetting is at most 15 percentage points. Use a new output directory for each pipeline. Outputs are local; no cloud account or fee is needed.

## Learn in 60 minutes

| Time | Run or read | Concept |
|---|---|---|
| 0–10 | `lab.py`: scene, camera, fk, Arm | Observation, action, inverse vs forward kinematics, simulation vs real physics |
| 10–20 | `Model.update` | Forward pass, loss, gradient, Adam, batch, epoch, imitation learning |
| 20–30 | `train` and `evaluate` | Data splits, seed, continual learning, catastrophic forgetting, replay |
| 30–40 | recovery commands below | Spot/preemption, persistent storage, reproducibility, optimizer checkpoints |
| 40–50 | `pipeline.py`, `ops.py` | Orchestration, quality gates, model registry, immutable artifact, rollback |
| 50–60 | CPU/CUDA commands, Dockerfile, CI | Cloud GPU, GPU backend, container vs VM, continuous integration |

### Experiment tracking
Every run contains a manifest (code hash, environment, seed, device, hyperparameters), metrics (loss per epoch, stage evaluations, success, forgetting and dataset hash), checkpoint (weights, Adam moments and step, stage/epoch, metrics history) and a completion marker. Local JSON is the default tracker. To try MLflow using an isolated optional environment, install MLflow and set a local tracking URI, then import the completed runs:

```powershell
python -m pip install mlflow
$env:MLFLOW_TRACKING_URI = "sqlite:///simlab-mlflow.db"
python simlab/ops.py track my-first-pipeline/runs
mlflow ui --backend-store-uri sqlite:///simlab-mlflow.db
```

Open the local address reported by MLflow. The optional exporter has not been exercised in the restricted build environment. Running the importer twice creates duplicate MLflow runs; use it once per experiment or build idempotent imports as an exercise. No hosted tracker is required.

### Recovery lab
```powershell
python simlab/lab.py train --out recovery-demo --interrupt-after 20
$LASTEXITCODE
python simlab/lab.py train --out recovery-demo --resume
Get-Content recovery-demo/metrics.json
```
Exit code 75 is deliberate. The checkpoint is written atomically after each epoch. Resume reconstructs datasets and bounded replay samples from their seeds and restores weights, optimizer state and progress. Source or hyperparameter changes are rejected. The same-backend deterministic resume is tested; cross-device bitwise equality is not promised.

### GPU/cloud lab (no provider lock-in)
- Local NumPy is the zero-cost reference; `--device cpu` uses installed PyTorch and `--device cuda` uses CUDA PyTorch. The math is intentionally tiny and usually slower on cloud GPUs due to overhead; use it only to verify setup. Real VLA fine-tuning is the future GPU-heavy workload.
- Free GPU notebook route: choose an available GPU on Kaggle or Colab, upload or clone this branch, install requirements, check `torch.cuda.is_available()`, and run the cell below. Save the run directory to persistent storage before a session ends. Do not paste credentials into notebooks; for private repos upload an archive or use notebook secret storage.
- University HPC: obtain permission for LiDO before submitting `cloud/slurm.sh`. Adjust site-specific partition, account and environment. The script is a template, not submitted. Slurm schedules jobs; Kubernetes schedules containers; they solve related but distinct infrastructure problems.
- Paid instance: compare total cost per finished run, GPU VRAM, storage, reliability and quota. A cheap spot machine can be interrupted. Start with a short on-demand smoke test; checkpoint on persistent storage, resume, download results, and stop/delete billed resources. No automatic provisioning or charges are implemented.
- Azure/GitHub student credits can be useful for cloud storage, VM infrastructure and CI, but do not assume eligibility for GPU quotas. Check actual account terms before spending.

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
python simlab/lab.py train --device cuda --out /your/persistent/path/first-gpu --epochs 3 --samples 64
```

### Containers and orchestration
```powershell
docker build -f simlab/Dockerfile -t robotics-simlab .
docker run --rm -v "${PWD}/docker-runs:/runs" robotics-simlab compare --out /runs
```
CPU Dockerfile only; install a compatible CUDA PyTorch build in a GPU-specific image for a GPU container. Container build is not verified here. GitHub Actions workflow runs tests and a reduced benchmark (subject to repository Actions permissions/availability). The Python orchestrator is the default; Prefect and Argo are later transport layers for these same tasks, not replacements for the model. Argo requires Kubernetes and a built image; an ordinary GPU VM is not automatically an Argo worker.

### Registry and rollback
```powershell
python simlab/ops.py promote my-first-pipeline/runs/replay-7 --registry another-registry
Get-Content another-registry/active.json
python simlab/ops.py rollback another-registry --key SHA256_FROM_PREVIOUS_RELEASE
```
Registry entries are addressed by checkpoint SHA-256. A gate failure leaves the active pointer unchanged. Rollback selects a previous verified local release. This is a local, single-writer educational registry, not a distributed production model registry.

## What to learn next (in order)
1. Replace color-target encoder with an actual image encoder and tokenize instructions; compare validation metrics.
2. Add a MuJoCo fixed-base arm environment, collect expert joint-position trajectories, and validate contact/grasp success.
3. Replace the arm with a simulated Unitree G1 upper-body controller. Keep balance/controller separate from policy. Evaluate safety constraints and task success.
4. Use a supported LeRobot dataset/env and pretrained small robotics policy; fine-tune with a real cloud GPU and measure VRAM + time + cost.
5. Formalize data storage with DVC/object storage; experiment with MLflow versus alternatives; then wrap pipeline steps in Prefect or Argo/Kubernetes.
6. Monitor success drift across simulation scenes and version data and model releases; promote only after regression tests.

No physical robot or company data is necessary. A live cloud run, genuine physics integration, pretrained VLA and production multi-user services remain unverified future work, not features of this baseline.

### Visualize the released model

```powershell
python simlab/visualize.py --registry my-first-pipeline/registry --out simulation-replay.html
Start-Process .\simulation-replay.html
```

The generated offline HTML depicts actual trained-policy commands, target locations, joint movement and errors across 12 illustrative episodes. It is not a recorded or generated video.

## Humanoid lesson 1 � recovering balance

From the repository root in PowerShell, use the same virtual environment as the arm lab.

```powershell
.\.venv\Scripts\python -m pip install -r simlab/requirements.txt -r simlab/physics.txt
.\.venv\Scripts\python simlab/balance.py train simlab/runs/lesson1
.\.venv\Scripts\python simlab/balance.py verify simlab/runs/lesson1
.\.venv\Scripts\python simlab/balance.py watch simlab/runs/lesson1
.\.venv\Scripts\python -m unittest discover -s simlab/tests
```

Only watch needs a desktop. Each training run requires a fresh directory.
The physics exercise is independent of the arm model and runs locally on CPU.

1. Open balance.xml. The feet stay fixed. A single hinge represents the two ankles together. The legs, torso, arms and head move as one rigid body. This isolates forward and backward balance and excludes stepping and lateral falls.
2. Follow episode() in balance.py. Every 5 ms the controller reads lean and angular speed. The proportional gain pushes toward vertical. The derivative gain resists motion to reduce overshoot. MuJoCo limits torque to 150 Nm. Crossing 0.6 radians ends a trial as a fall.
3. Inspect metrics.json. Twelve gain pairs compete on four starting angles. Recovery count comes first, then mean squared lean plus a small torque penalty. Compare trials with the same proportional gain to see what damping changes.
4. The winner must recover from all four unseen starting angles in two seconds, ending within 0.01 radians of upright and below 0.03 radians/s. The zero-torque baseline shows whether the task needs active control. These deterministic cases measure a narrow range of starting conditions.
5. A passing run gets release.json. Verification checks the metrics checksum, model XML, controller source and MuJoCo version before repeating the holdout. Keep the same environment for exact replay. Local checksums detect accidental changes and provide no authentication.

## Humanoid lesson 2 - standing on movable feet

Run from the repository root. Use a fresh directory for each evaluation.

```powershell
.\.venv\Scripts\python simlab/standing.py evaluate simlab/runs/standing-lesson
.\.venv\Scripts\python simlab/standing.py verify simlab/runs/standing-lesson
(Get-Content simlab/runs/standing-lesson/metrics.json -Raw | ConvertFrom-Json).controlled | Format-Table
```

Open standing.xml. The free joint lets the pelvis translate and rotate. Ground
contact supports the feet. Seven position servos hold the waist and each hip,
knee and ankle at zero radians. Joint stiffness restores posture and damping
slows the return. The arms are rigid and the hinges allow pitch only.

In standing.py each trial settles for 0.5 seconds, then receives a 0.1 second
torso push along the forward axis. A 120 N push supplies 12 N s of impulse.
Compare the peak horizontal pelvis displacement after opposite pushes.
During three seconds of recovery, sampled pelvis height must stay above
0.75 m. At the end both feet must touch the ground, torso tilt must be under
3 degrees, pelvis speed under 0.02 m/s and angular rates under 0.05 rad/s.

Local CPU results were 8/8 recoveries with control and 0/8 with actuation
disabled. These are fixed regression cases, including forces used during
development. They do not measure walking or generalization to new pushes.
The release check requires eight controlled recoveries and a lower passive
score. Failed gates retain metrics. Verification checks the saved checksum
and repeats the experiment in the same environment.
