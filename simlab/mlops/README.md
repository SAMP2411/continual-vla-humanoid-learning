# Mandatory MLflow + Argo Workflows milestone

This is a real CPU MLOps workflow, not a mock of the dashboards. Existing
arm and balance exercises are preserved; orchestration here trains the
small planar reaching policy, not the humanoid balance controller or a
pretrained VLA.

## What you are learning

- **MLflow 3.19.0** is the tracking server, artifact API and model registry.
  Six experiment runs record config, per-epoch loss, per-stage task success,
  forgetting, data hash and original checkpoint. The release evidence contains
  an offline dashboard and independent holdout results.
- **Argo Workflows 4.1.8** runs a Kubernetes DAG. Each training item is a
  container Pod, six jobs fan out with at most two concurrent, and the tracking
  and release jobs depend on all preceding jobs succeeding.
- **Persistent volumes** keep checkpoints across training Pod retries and
  persist the SQLite MLflow database and proxied artifacts across restarts.
  The workflow UID isolates each run directory. This is a single-node local
  cluster design; do not assume ReadWriteOnce storage is shared across nodes.
- **Quality gate** chooses replay seed 7 before assessing the independent
  288-episode holdout. Every task must meet 85% success and forgetting must
  be at most 15 percentage points. MLflow registration only happens after
  that gate and verified tracking for all six candidates.
- The approved NumPy policy is logged as a real MLflow PyFunc model with
  checkpoint artifacts, input example, dependencies and inference code.
  It is loaded back both from the logged-model URI and the registered
  model version, and predictions must match the original checkpoint.

## First: use real MLflow on Windows (no Docker required)

From the repository root in an activated virtual environment:

```powershell
python -m pip install -r simlab/mlops/requirements.txt
New-Item -ItemType Directory -Force mlflow-state | Out-Null
mlflow server --host 127.0.0.1 --port 5000 --workers 1 --backend-store-uri sqlite:///mlflow-state/tracking.db --serve-artifacts --artifacts-destination ./mlflow-state/artifacts
```

Leave this terminal running. In a second terminal:

```powershell
$env:MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
python simlab/mlops.py all --root mlops-local-01 --workflow local-01
Start-Process "http://127.0.0.1:5000"
```

Experiment: **simlab-continual-learning**. Select the six candidate runs,
compare final_success and forgetting, then inspect each run's loss history,
parameters and checkpoint. Select **Models → simlab-reaching-policy** to see
the approved version. A separate release-evidence run records holdout values.

The mandatory tracking stage fails if MLflow is unavailable; it never
silently replaces MLflow with JSON. Restart the server and rerun the same
command to reuse completed jobs and already imported runs. Use a fresh
root and unique workflow ID for a different experiment. Tracking identities
are stable for serialized retries; a partial failed upload may repeat metric
points on the same run. Model-registration retries are not automatic:
if a release fails after creating a model version, inspect the registry
before retrying. No global champion alias is set.

## Second: real Argo Workflows on your Windows computer

Start Docker Desktop with its Linux engine, install kind and kubectl,
and verify that they run before proceeding. No paid cloud is needed.
Docker Desktop personal/education licensing and hardware requirements
must be checked for your situation; on Linux, Docker Engine is an alternative.
Use a dedicated local development cluster, not a work or production cluster.

```powershell
docker version
kind create cluster --name simlab
kubectl config use-context kind-simlab
kubectl create namespace argo
kubectl apply --server-side -n argo -f https://github.com/argoproj/argo-workflows/releases/download/v4.1.8/quick-start-minimal.yaml
kubectl -n argo rollout status deployment/workflow-controller --timeout=300s
docker build -f simlab/mlops/Dockerfile -t simlab-mlops:dev .
kind load docker-image simlab-mlops:dev --name simlab
kubectl apply -f simlab/mlops/services.yaml
kubectl -n argo rollout status deployment/simlab-mlflow --timeout=300s
kubectl create -f simlab/mlops/workflow.yaml
kubectl -n argo get workflows -w
```

Open two additional terminals to view the actual UIs:

```powershell
kubectl -n argo port-forward service/argo-server 2746:2746
```

Open https://localhost:2746 in the browser. The development Argo server
may use its own self-signed certificate. Only use this local port-forward
for the isolated lab cluster.

```powershell
kubectl -n argo port-forward service/simlab-mlflow 5000:5000
```

Open http://127.0.0.1:5000. If your standalone local MLflow server is still
running, stop it first or forward a different local port (5001:5000).

In Argo, select the newly created simlab-learning workflow and click the
individual training Pods, mlflow-track, and quality-gate-and-register.
Look at the DAG, node status and logs. In MLflow, filter runs using their
workflow_id tag to connect the two tools. The CI job also installs kind and
Argo and checks the actual workflow and registry via REST; its evidence is
attached to the GitHub Actions run.

## Inspect failures and clean up

```powershell
kubectl -n argo get workflows,pods,pvc
kubectl -n argo get workflow WORKFLOW_NAME -o yaml
kubectl -n argo logs POD_NAME -c main
```

Stop the port-forward terminals after use. Deleting the kind cluster
deletes its local persistent volumes; export important artifacts first
(via MLflow artifact downloads or by copying data from the volumes).
Only when you are ready to remove this lab: `kind delete cluster --name simlab`.
This configuration has no ingress, cloud provisioning, GPU costs or public
service exposure. It is not production security: use authentication, TLS,
network policies, secret management and durable backing storage before any
shared deployment.

## References
- https://mlflow.org/docs/latest/tracking/server/
- https://mlflow.org/docs/latest/self-hosting/security/network/
- https://argo-workflows.readthedocs.io/en/latest/quick-start/
- https://argo-workflows.readthedocs.io/en/latest/service-accounts/

## Compare the two simulations

After tracking the six arm policies, Argo starts two jobs in parallel.
The arm release checks only the arm policy. The independent verify-balance
job runs a headless fixed-foot MuJoCo experiment and checks the chosen gains
on four unseen tilts. Both must finish for the whole workflow to succeed.
The arm can already be registered if balance fails. The balance job never
publishes an arm model. A retry regenerates its small sweep and reuses
completed MLflow records under the same workflow ID and evidence hash.

With the previous standalone MLflow terminal running, in the second terminal:

```powershell
python -m pip install -r simlab/physics.txt
python simlab/track_balance.py --workflow local-01
```

Open **simlab-ankle-balance**. Compare kp-800-kd-100 and kp-1600-kd-100.
Kp controls the restoring torque for a given tilt. Kd brakes motion. Rank
training runs by train_recovered first, then by lower train_loss. Only
balance-verification shows holdout_recovered and baseline_recovered.
Open its Artifacts to inspect the XML, controller, metrics and release receipt.
This is a deterministic one-hinge controller sweep. It cannot measure walking
or lateral balance. The check is separate from the arm's learning metrics.

### Reopen an exact Argo run after CI ends

Download the mlflow-argo-evidence artifact from a successful integration run
and extract it into an empty folder. It contains only the ephemeral simulation
cluster's tracking store and job diagnostics. From that folder, in a Python
3.12 environment with MLflow 3.19.0 installed, run

```powershell
$env:MLFLOW_DISABLE_TELEMETRY = "true"
mlflow server --host 127.0.0.1 --port 5001 --workers 1 --backend-store-uri sqlite:///tracking.db --serve-artifacts --artifacts-destination ./artifacts
```

Open http://127.0.0.1:5001 and match the workflow_id tag to metadata.uid
in workflow.json. The server opens a local snapshot. The CI cluster has
already shut down. Only load Python models from sources you trust.
