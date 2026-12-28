# Experiment dashboard and monitoring lab

This extends the local MuJoCo balance branch with a dependency-free,
offline experiment explorer. It reads completed **actual local artifacts**;
it does not train models, launch simulation, provision GPUs, send telemetry,
or modify checkpoints.

## Run on your Windows computer

From the repository root, using the active virtual environment:

```powershell
python simlab/dashboard.py --root my-first-pipeline simlab/runs/lesson1 --out experiment-dashboard.html
Start-Process .\experiment-dashboard.html
```

Use the actual run directory names on your machine. If you have not run
the balance exercise yet, omit its directory. If no arm results exist,
first execute:

```powershell
python simlab/pipeline.py --out my-first-pipeline
python simlab/dashboard.py --root my-first-pipeline --out experiment-dashboard.html
```

The report shows:
- Experiment count by artifact status; incomplete or inconsistent records
  are excluded from comparisons.
- Matched-seed continual-learning comparisons, separately grouped by training
  configuration (including source hash, backend, and sample count).
- Drill-down training loss by epoch and task retention matrices.
- Balance controller holdout recovery, motor-off baseline and controller gains,
  when the stored balance artifacts are provided.
- Active registered checkpoint, holdout metrics, and release thresholds.
- Search, experiment-type and integrity-status filters.

## Why these features matter

A raw percentage is not enough: compare the same tasks, same seeds and same
training settings. Duplicate-seed results are excluded rather than selecting
the best-looking one. An incomplete run may have useful checkpoint data but
must not be treated as a finished experiment.

A model registry is different from experiment tracking: the tracker records
what happened; the registry identifies the exact artifact approved for use.
The active model is checked against its stored SHA-256 and stored quality gate.
This is inspection of local files, **not an authenticity signature, inference
evaluation or independent physics replay**. The report cannot establish that
metrics were honestly produced. Run the existing independent verification
scripts when evaluation evidence matters.

The balance and arm benchmarks are unrelated tasks with different definitions
of success. They are displayed separately, not merged into a single score.
The balance controller has one shared ankle hinge and fixed feet, not walking.

## Next engineering milestones
1. Add more joints and a realistic independently actuated humanoid simulator;
   validate stable standing, then walking with disturbances.
2. Connect a trainable vision encoder, language instructions and continuous
   actions to a physics environment, then move to supported pretrained policies.
3. Exercise the PyTorch CUDA backend on a free GPU session; benchmark
   actual GPU-heavy workloads rather than this toy model.
4. Add artifact storage, run tracking and a repeatable remote job lifecycle.
5. Exercise Docker and orchestrators separately, after each underlying
   workload works locally.

The existing scripts, original benchmark and balance branch are unchanged.
