# Lesson 5 — From an RGB frame to a shoulder command

The network from [Lesson 4](IMITATION.md) expects a position in meters.
Keep those weights fixed. Can we recover the same input from a camera?

1. Render the starting pose from a fixed side camera. Find orange pixels by
   comparing their red, green and blue intensities. Take the average column.
2. Fit a straight line from pixel column to meters using the 13 training
   positions. This works here because the rail stays parallel to the image
   plane at constant depth. The slope converts pixels to meters. The
   intercept sets the origin.
3. At each of the 12 held-out positions, pass only the RGB frame, calibration
   coefficients and saved weights to command(). The exact coordinate is
   used to set up the simulation and score its outcome. The controller
   receives one observation before movement.
4. Compare against the same network with exact coordinates. Track both
   position error and push error. A push must retain contact evidence,
   balance and settling and move the block 8 to 12 cm.

## Reproduce locally

Use the ops-env environment from Lesson 3 with OpenGL rendering enabled.
Use the run ID from your Lesson 4 output. The example uses the existing
local model. Pick a fresh camera workflow ID to preserve earlier results.

```powershell
$py = 'simlab\runs\ops-env\Scripts\python.exe'
$env:MLFLOW_DISABLE_TELEMETRY = 'true'
$env:SIMLAB_RENDER = '1'
$run = '254653d8994b402abb03617177db22d1'
$store = 'simlab/runs/robotics'
$policy = "$store/artifacts/$run/artifacts/policy.json"
$id = 'camera-practice'
& $py simlab/perception.py --policy $policy --local $store --workflow $id
& $py simlab/camera_report.py "$store/camera/$id"
& $py simlab/camera_shift.py "$store/camera/$id"
& $py -m unittest discover -s simlab/tests
```

Open index.html in that camera directory. Move the slider to inspect every
frame. The dashed line marks the detected column. Compare the estimated
position with the known start. In MLflow, simlab-camera contains the
baseline frames, calibration, policy, source and per-trial comparison.
The separate shift exercise prints its results to the terminal.

## Why calibration matters

| Camera | Mean position error | Accurate pushes | Rejected inputs |
| --- | ---: | ---: | ---: |
| Original | 0.49 mm | 12/12 | 0 |
| Shifted 2 cm with original calibration | 20.08 mm | 7/12 | 1 |
| Shifted 2 cm and recalibrated | 0.53 mm | 12/12 | 0 |

A camera shift changes which pixel corresponds to a physical location.
One estimate left the training range, so the policy declined to act.
Recalibration restored accuracy without any weight updates. This is a
reason to check sensor alignment before retraining a model.

The baseline mean push error was 4.02 mm with either input to two decimal
places. These results apply to the orange slider under fixed lighting.
Color thresholds can fail with occlusion or similar distractors. Missing
or widely separated targets raise an error. The camera experiment runs
locally because the existing Argo container disables rendering.
