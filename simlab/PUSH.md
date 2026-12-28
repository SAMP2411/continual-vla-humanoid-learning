# Lesson 3 — Push a block while standing

**Question.** Does commanded shoulder motion move an object through contact
while the humanoid stays upright? Keep the seven standing servos active and
change only the shoulder command. The idle arm is the control group.

## Run locally

From the repository root in PowerShell, create the isolated environment once.
Skip setup if you already have the ops-env environment.

```powershell
.\.venv\Scripts\python -m venv simlab/runs/ops-env
$py = 'simlab\runs\ops-env\Scripts\python.exe'
& $py -m pip install -r simlab/mlops/requirements.txt -r simlab/physics.txt
```

Run the experiment with CPU physics and local SQLite tracking.

```powershell
$py = 'simlab\runs\ops-env\Scripts\python.exe'
$env:MLFLOW_DISABLE_TELEMETRY = 'true'
& $py simlab/push.py
& $py simlab/track_humanoid.py --local simlab/runs/robotics --workflow lesson-3
& $py -m unittest discover -s simlab/tests
```

Open MLflow in a separate terminal from the same directory.

```powershell
$env:MLFLOW_DISABLE_TELEMETRY = 'true'
simlab\runs\ops-env\Scripts\mlflow.exe server --host 127.0.0.1 --port 5000 --workers 1 --backend-store-uri sqlite:///simlab/runs/robotics/tracking.db
```

At http://127.0.0.1:5000 open **simlab-humanoid**, then **standing-and-push**.
The metric history for displacement_m has four points. Step is the starting
position index, not training time. Inspect push.json to see the mapping.
Artifacts use absolute local paths. Keep the store and artifacts together on this machine.

## Watch the contact

The original project environment supplies MuJoCo, Pillow and desktop graphics.
The optional replay requires an OpenGL context. The tracking job runs headlessly.

```powershell
.\.venv\Scripts\python simlab/replay_push.py simlab/runs/push.html
Start-Process simlab/runs/push.html
```

Pause at first contact and switch to the idle arm at the same time.
The orange block slides along a simulated horizontal rail. Gravity cannot
drop it. Only the shoulder receives a changing target. The rail is unpowered.

| Initial rail coordinate | Active displacement | Idle displacement |
| --- | ---: | ---: |
| 20 cm | 27.7 cm | 0 cm |
| 24 cm | 23.7 cm | 0 cm |
| 28 cm | 19.7 cm | 0 cm |
| 32 cm | 15.7 cm | 0 cm |

All four final positions are near 47.7 cm. A fixed shoulder angle produces
nearly the same endpoint. That explains why displacement decreases as the
starting coordinate increases. Try 42 cm in a separate trial and predict
whether the block can move 8 cm before running it.

<details><summary>Check your prediction</summary>

At 42 cm the measured displacement was 5.7 cm. The arm made contact and
the robot stayed upright, yet the task failed. This additional negative test
guards against rewarding mere contact. It is separate from the four gate cases.

</details>

## What makes the result trustworthy?

- The controller ramps to 0.85 radians over one second. A trial requires
  observed contact, at least 8 cm of movement, final slider speed below
  2 cm/s, sampled pelvis height above 75 cm and final torso tilt below 5 degrees.
- The tracking job first verifies the eight standing cases. It requires four
  successful pushes and less than 1 mm of idle drift. A completed MLflow
  upload can contain a failed gate. Check the passed metric.
- Retry the same workflow ID. The tracker reuses the saved run for identical
  evidence. Change the ID for a new experiment. This avoids counting a
  retried job as another independent result.
- In [Argo](mlops/workflow.yaml), verify-humanoid follows verify-balance.
  Both share the workflow UID with the arm experiment. The independent arm
  release can finish even if the humanoid fails. The full workflow then fails.

## Learning path

1. Reproduce the original continual learning benchmark and inspect forgetting.
2. Compare replay and sequential arm policies across seeds. Resume a stopped
   training job locally to understand interrupted spot compute without renting a GPU.
3. Compare fixed ankles, free feet, and object contact. Inspect trial evidence
   in MLflow and trace the job dependencies in Argo.
4. Next, vary the target and learn a shoulder command from demonstrations.
   Compare it against this scripted baseline on unseen starts. Then add camera
   observations, language goals, walking and deployment monitoring.

The current robot has a single moving shoulder and no grasping hand. It does
not represent a specific commercial humanoid. No GPU or physical robot is needed.
