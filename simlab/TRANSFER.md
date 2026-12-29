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
