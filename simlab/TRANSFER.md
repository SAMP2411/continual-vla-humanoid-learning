# Lesson 7 — Pretrained SmolVLA transfer

[Open the GPU notebook in Colab](https://colab.research.google.com/github/SAMP2411/continual-vla-humanoid-learning/blob/integration/standing-mlflow-argo/simlab/SmolVLA.ipynb).
Use a free T4 when available. The notebook checks CUDA twice and fails if there
is no GPU. Download the result archive before the runtime is reclaimed.
The Git checkout, weights and isolated environment are temporary.

## What changes

The [SmolVLA checkpoint](https://huggingface.co/lerobot/smolvla_base/tree/5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6)
is checked against its SHA-256 digest. The official LeRobot flow model loads
500 tensors strictly. Its visual and language layers stay frozen.
Use one RGB camera and a text instruction, zero initial state and one
action token. At time 1 with zero noise the flow target is the negative
normalized shoulder angle. This is a deterministic one-step adaptation,
different from the stock multistep sampler. It does not evaluate the original
robot embodiment or fine-tune the entire backbone.

The teacher scans 43 shoulder angles for each training pair. Fit a ridge
update around the pretrained first action row on 24 pairs (8 starts by 3
commands). Its 720 coefficients and bias are saved, then reloaded. Test
positions are 25, 29, 33 and 37 cm. Ground truth sets up the simulator and
scores movement. It is not a policy input. A hit requires contact, upright
posture and absolute displacement error no more than 2 cm. This isolates
the single-image policy without the earlier feedback controller.

## Local reproduction

From the repository root with Python 3.11 and uv, choose a fresh output directory.

```powershell
$py = 'simlab/runs/vla/env/Scripts/python.exe'
uv venv --python 3.11 simlab/runs/vla/env
uv pip install --python $py --torch-backend cpu -r simlab/transfer-requirements.txt
& $py -m unittest discover -s simlab/tests -p test_transfer.py
& $py simlab/smol_transfer.py --device cpu --cache simlab/runs/vla --out simlab/runs/transfer-01
simlab/runs/ops-env/Scripts/python.exe simlab/track_transfer.py simlab/runs/transfer-01 --store simlab/runs/robotics --workflow transfer-01
```

The last command uses the MLflow environment from Lesson 3. Look for
simlab-smolvla. The CPU run improved from 3/12 hits (7.12 cm mean absolute
error) to 9/12 (2.06 cm). All three misses were at the 25 cm start.
The earlier imitation baseline used different starts and scoring checks.
Do not promote this row or infer a GPU result from the local numbers.
The JSON evidence includes each trial and actual hardware. The Argo run
verifies the existing four CPU experiments separately from GPU training.

## Kaggle T4 and camera feedback

The free Kaggle run used revision 7006cc4 and one Tesla T4 with Torch 2.8.0+cu126.
The original 12 trials improved from 3 hits (7.095 cm MAE) to 8 (1.629 cm).
The CPU baseline scored 9 with a higher mean error. Keep both experimental.
The action row SHA-256 is e821bd9ae9ee8a6635ad0edb6d164a55d7f433aa44e867d54aa5308ab636423f.
The local MLflow run is 5f4b99cdd15d4f4e9baae3e7e5eaef41.

Use the extracted archive and the existing lesson 5 camera calibration.
Choose new output names on repeat runs. The holdout uses local CPU inference,
a disk-backed FP32 copy and previously unseen starts of 25.5, 27, 31 and 35 cm.

```powershell
$g = 'simlab/runs/kaggle-1798565670'
$v = 'simlab/runs/robotics/camera/lesson-5/vision.json'
$ops = 'simlab/runs/ops-env/Scripts/python.exe'
simlab/runs/vla/env/Scripts/python.exe simlab/smol_holdout.py simlab/runs/vla "$g/shoulder.safetensors" "$g/new-plans.json"
& $ops simlab/smol_feedback.py "$g/metrics.json" $v "$g/replay-original.json"
& $ops simlab/smol_feedback.py "$g/new-plans.json" $v "$g/replay-new.json" --fresh
```

Local MuJoCo replay uses the same three-second motion schedule across controllers.
The model plans once. A separate visual controller corrects shortfalls and cannot undo overshoot.
The shorter approach subtracts 0.1 rad from the plan before feedback starts.

| Set | Motor offset (rad) | Plan only | Camera | Shorter + camera |
| --- | ---: | ---: | ---: | ---: |
| Original | 0 | 8 | 9 | 12 |
| Original | 0.1 | 3 | 12 | 11 |
| Additional | 0 | 6 | 6 | 12 |
| Additional | 0.1 | 6 | 12 | 12 |

Each cell counts 12 trials. The 47/48 result includes the original cases used to
design the shorter approach. The additional split alone scored 24/24.
The miss at 33 cm under offset had contact and balance but failed the settling check.
These are deterministic simulated pushes with one slider and three command distances.
Next evaluate retention after learning a second task and test camera shifts before promotion.
