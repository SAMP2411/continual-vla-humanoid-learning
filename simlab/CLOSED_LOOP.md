# Closed-loop simulation lab

[Explore recorded trials on SimLab Robotics](https://simlab-robotics.samarthp2411.chatgpt.site/#latest).
The private dashboard is a snapshot. To run new commands use the local simulator.

## Reproduce the full CPU run

From the repository root in PowerShell, use Python 3.11 and a working local OpenGL context.
Skip environment setup if ops-env already exists. The local pipeline uses SQLite and
MuJoCo. No API key, cloud account or GPU rental is needed.

```powershell
python -m venv simlab/runs/ops-env
$py = 'simlab\runs\ops-env\Scripts\python.exe'
& $py -m pip install -r simlab/mlops/requirements.txt -r simlab/physics.txt Pillow
$env:MLFLOW_DISABLE_TELEMETRY='true'
$env:OPENBLAS_NUM_THREADS='1'
$env:SIMLAB_RENDER='1'
& $py -m unittest discover -s simlab/tests
$run = 'simlab/runs/practice'
& $py simlab/finish.py $run
Get-Content "$run/pipeline.json"
```

Use a new directory each time. The verified local run is simlab/runs/complete-v1.
The pipeline records the active step, failure reason or completion. It recreates the
imitation policy, RGB calibration, feedback controller evaluation, adaptation,
gait search, walking replay and release audit. The original continual learning and
Argo exercises are documented separately in [the MLflow lab](mlops/README.md).
The Argo image disables rendering. The camera and subsequent exercises run locally.

## Give the robot an instruction

```powershell
& $py simlab/command.py $run "Push the orange block 10 cm" --start-cm 29
& $py simlab/command.py $run "Slide the orange slider by fourteen centimetres" --adapted-offset
```

Try 6, 10 or 14 cm with push, move or slide and a start between 24 and 38 cm.
The parser rejects unsupported commands. The offset flag pairs a simulated
0.10 radian motor shortfall with the adapted output layer. Add --single-image
to turn off corrections. The simulator checks the saved audit and input hashes,
then saves each result in robotics/commands. A failed trial exits with code 1.

Inspect walk.webp, robotics/camera/lesson-5/index.html and robotics/release-1-audit.json.
To view the four experiment groups, run the following and open http://127.0.0.1:5000.

```powershell
simlab\runs\ops-env\Scripts\mlflow.exe server --host 127.0.0.1 --port 5000 --workers 1 --backend-store-uri "sqlite:///$run/robotics/tracking.db"
```

## Lessons and limits

1. **Feedback.** The goal is the initial RGB estimate plus the requested distance.
   After a one-second shoulder ramp, take 40 more images at 20 Hz. Allow half
   a second of settling before applying bounded increments. Only positive
   remaining errors can be corrected. A premature correction caused overshoot
   and just 1/12 accurate pushes in each condition. The revised controller
   reached 12/12 with and without the motor offset. At the offset, the single
   image controller scored 1/12. Accuracy requires contact, stability, settling
   and absolute displacement error within 2 cm. These are development cases.
2. **Transfer.** A compact policy uses a calibrated RGB coordinate and a
   one-hot distance token. Fit a ridge regression head on fixed random tanh
   features using 24 teacher labels. Learn a regularized head correction from
   12 successful feedback examples. On four additional starts times three goals
   under the same offset, the base scored 1/12, the adapted model 12/12 and
   the adapted model with feedback 12/12. This is local task-specific training.
   No external general-purpose pretrained VLA was fine-tuned.
3. **Walking.** The cross-entropy method searches 24 periodic joint policies
   per generation for ten generations, retaining six elites. Optimize the worse
   return of two initial velocities. The policy corrects pitch every 20 ms.
   All six evaluation starts finished six seconds on level ground with 20
   alternating support changes and about 4.73 m travel. The slip penalty
   uses horizontal foot-body speed during contact as a proxy. The controller
   has no lateral stepping or obstacle avoidance.
4. **Monitoring.** The audit checks saved camera inputs, replays walking and
   applies thresholds to accuracy, calibration, distance and support changes.
   A failed check blocks local command execution. Monitoring is per run,
   without a continuously deployed service. A checksum detects accidental
   changes but does not authenticate a release.

The language and walking evaluations are separate tasks. No real robot is controlled.
