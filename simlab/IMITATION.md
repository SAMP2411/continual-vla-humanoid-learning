# Lesson 4 — Imitating a shoulder command

Can the humanoid move a block **10 cm** from several starting positions?
The older test required at least 8 cm. A 25 cm shove passed that check.
For precision, keep the same contact, stability and settling checks and
require a final displacement between 8 and 12 cm.

## From demonstration to action

1. **Teacher.** At each odd starting coordinate from 19 to 43 cm, run 41
   MuJoCo simulations with commands from 0.40 to 1.20 radians in steps of
   0.02. Retain the successful command closest to 10 cm of displacement.
   The 533 simulations produce 13 labeled examples.
2. **Behavior cloning.** A neural network with one input, 16 tanh units
   and one output predicts the shoulder angle from the initial rail
   coordinate. Read fit in imitate.py. Each gradient step updates the
   weights to reduce squared error against the teacher's angles.
3. **Evaluation.** Reload the saved weights and run the robot at even
   starting positions from 20 to 42 cm. The network never trains on
   those coordinates. Score displacement in meters. A small angle error
   alone cannot tell you whether the robot moved the block.
4. **Tracking.** MLflow stores demos.json, policy.json, comparison.json,
   scene.xml and source files in simlab-imitation. Argo schedules
   clone-shoulder after verify-humanoid. The job requires at least 10
   accurate trials and lower mean absolute error than the fixed arm.

## Run on CPU

Use the environments in [Lesson 3](PUSH.md) from the repository root.
Use a fresh workflow ID if you change the experiment. Retries with identical
evidence can reuse the same ID.

```powershell
$py = 'simlab\runs\ops-env\Scripts\python.exe'
$env:MLFLOW_DISABLE_TELEMETRY = 'true'
$env:OPENBLAS_NUM_THREADS = '1'
& $py simlab/imitate.py --local simlab/runs/robotics --workflow lesson-4
& $py -m unittest discover -s simlab/tests
```

For the replay, use the run ID printed above. The original environment
provides MuJoCo, Pillow and OpenGL rendering.

```powershell
$run = '254653d8994b402abb03617177db22d1'
$policy = Get-ChildItem simlab/runs/robotics/artifacts -Filter policy.json -Recurse |
    Where-Object { $_.FullName.Contains($run) }
.\.venv\Scripts\python simlab/replay_push.py simlab/runs/imitation.html --policy $policy.FullName
Start-Process simlab/runs/imitation.html
```

## Local results

| Controller | Original success | Accurate pushes | Mean absolute distance error |
| --- | ---: | ---: | ---: |
| Fixed at 0.85 radians | 10/12 | 2/12 | 7.83 cm |
| Cloned shoulder command | 12/12 | 12/12 | 0.40 cm |

Pause at 2.4 seconds and switch controllers. At 42 cm the original arm
moves the slider 5.67 cm. The learned angle of 1.037 radians moves it
9.996 cm. Both arms made contact. The difference is where the arm stopped.

These trials measure interpolation in one deterministic scene with one
training seed. The network receives the exact starting coordinate and
chooses a single action. The existing servos execute it. There is no
camera input, online correction or language understanding. A useful next
experiment is to perturb the observed start and measure loss of precision.
