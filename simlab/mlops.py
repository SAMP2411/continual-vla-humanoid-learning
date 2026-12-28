"""Mandatory MLflow tracking and Argo-friendly workflow stages for the CPU benchmark."""
import argparse
import hashlib
import json
import os
import re
import time
from pathlib import Path
from statistics import mean

from dashboard import arm_run, collect, report
from lab import Model, atomic_json, dataset, train
from ops import promote, sha

SEEDS = (7, 21, 42)
STRATEGIES = ("sequential", "replay")
EXPERIMENT = "simlab-continual-learning"
MODEL_NAME = "simlab-reaching-policy"


def train_one(root, strategy, seed, epochs, samples, device):
    folder = Path(root) / "runs" / f"{strategy}-{seed}"
    checkpoint = folder / "checkpoint.npz"
    if (folder / "COMPLETE").exists():
        info = arm_run(folder)
        c = info["config"]
        if (c["seed"], c["strategy"], c["epochs"], c["samples"], c["device"]) != (
            seed, strategy, epochs, samples, device
        ):
            raise ValueError("Completed run configuration differs")
        from lab import code_hash
        if c["code_hash"] != code_hash():
            raise ValueError("Completed run source differs")
        return
    if not train(folder, strategy, seed, epochs, samples, device, resume=checkpoint.exists()):
        raise RuntimeError("Training interrupted")


def completed_runs(root):
    root = Path(root)
    rows = []
    config = None
    for seed in SEEDS:
        for strategy in STRATEGIES:
            folder = root / "runs" / f"{strategy}-{seed}"
            entry = arm_run(folder)
            if entry["status"] != "complete":
                raise ValueError(f"Incomplete run: {folder}")
            m, c = entry["metrics"], entry["config"]
            if (m["strategy"], m["seed"]) != (strategy, seed):
                raise ValueError("Unexpected strategy or seed")
            normalized = {k:v for k,v in c.items() if k not in ("strategy", "seed")}
            if config is not None and config != normalized:
                raise ValueError("Run configurations differ")
            config = normalized
            rows.append((folder, entry))
    return rows


def get_client(uri):
    if not uri:
        raise ValueError("MLFLOW_TRACKING_URI is required; tracking is mandatory")
    from mlflow import MlflowClient
    return MlflowClient(tracking_uri=uri)


def exp_id(client, artifact_location=None, *, name=EXPERIMENT):
    e = client.get_experiment_by_name(name)
    if e is not None:
        return e.experiment_id
    try:
        return client.create_experiment(name, artifact_location=artifact_location)
    except Exception:
        e = client.get_experiment_by_name(name)
        if e is None:
            raise
        return e.experiment_id


def validate_id(workflow):
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,100}", workflow):
        raise ValueError("Invalid workflow identifier")


def log_once(client, experiment, workflow, name, params, metrics, files):
    """Retry-safe for serialized imports: reuse a run's stable identity, not its name."""
    from mlflow.entities import Metric, Param
    validate_id(workflow)
    key = hashlib.sha256(f"{workflow}:{name}".encode()).hexdigest()
    found = client.search_runs([experiment], filter_string=f"tags.simlab_key = '{key}'")
    if len(found) > 1:
        raise ValueError("Duplicate MLflow run identities")
    if found:
        run = found[0]
        if run.data.tags.get("simlab_import_complete") == "true" and run.info.status == "FINISHED":
            # Never silently reuse an identity for changed artifacts.
            if run.data.params.get("source_sha256") != str(params["source_sha256"]):
                raise ValueError("Existing MLflow run refers to different artifacts")
            return run.info.run_id
        run_id = run.info.run_id
    else:
        run_id = client.create_run(experiment, tags={"simlab_key":key,"workflow_id":workflow,
                                    "mlflow.runName":name}).info.run_id
    try:
        now = int(time.time()*1000)
        client.log_batch(run_id,
            metrics=[Metric(k,float(v),now,int(step)) for k,v,step in metrics],
            params=[Param(k,str(v)) for k,v in params.items()])
        for path in files:
            client.log_artifact(run_id,str(path))
        client.set_tag(run_id,"simlab_import_complete","true")
        client.set_terminated(run_id,"FINISHED")
    except Exception:
        client.set_terminated(run_id,"FAILED")
        raise
    return run_id


def track(root, workflow, uri, artifact_location=None):
    root = Path(root)
    validate_id(workflow)
    records = completed_runs(root)
    client = get_client(uri)
    experiment = exp_id(client, artifact_location)
    runs = []
    for folder, entry in records:
        m, c = entry["metrics"], entry["config"]
        metrics = [("final_success",m["final_success"],0),("forgetting",m["forgetting"],0)]
        metrics += [("loss",h["loss"],h["epoch"]) for h in m["history"]]
        for stage, tasks in enumerate(m["stage_evaluations"],1):
            for t in tasks:
                metrics.extend([(f'{t["task"]}_success',t["success"],stage),
                                (f'{t["task"]}_error_m',t["mean_error_m"],stage)])
        files = [folder/n for n in ("manifest.json","metrics.json","checkpoint.npz")]
        fingerprint = hashlib.sha256("".join(sha(f) for f in files).encode()).hexdigest()
        run_id = log_once(client,experiment,workflow,folder.name,
            dict(c,dataset_sha256=m["dataset_sha256"],source_sha256=fingerprint),
            metrics,files)
        runs.append({"strategy":m["strategy"],"seed":m["seed"],"run_id":run_id,
                     "final_success":m["final_success"],"forgetting":m["forgetting"]})
    atomic_json(root/"tracking.json",{"workflow_id":workflow,"experiment_id":experiment,"runs":runs})
    summary = {"runs":runs,"means":{s:{k:mean(r[k] for r in runs if r["strategy"]==s)
                       for k in ("final_success","forgetting")} for s in STRATEGIES}}
    atomic_json(root/"summary.json",summary)
    return runs


def release(root, workflow, uri):
    """Quality gate first; log the approved model as a genuine loadable MLflow PyFunc."""
    import mlflow
    import numpy as np
    root = Path(root)
    validate_id(workflow)
    client = get_client(uri)
    tracking = json.loads((root/"tracking.json").read_text())
    if tracking["workflow_id"] != workflow or len(tracking["runs"]) != 6:
        raise ValueError("Tracking receipt does not cover this workflow")
    identities = {(r["strategy"],r["seed"]) for r in tracking["runs"]}
    if identities != {(s,k) for s in STRATEGIES for k in SEEDS}:
        raise ValueError("Unexpected tracked runs")
    records = completed_runs(root)
    for r in tracking["runs"]:
        found = client.get_run(r["run_id"])
        folder = root/"runs"/f'{r["strategy"]}-{r["seed"]}'
        expected = hashlib.sha256("".join(sha(folder/n) for n in
                           ("manifest.json","metrics.json","checkpoint.npz")).encode()).hexdigest()
        if (found.info.status != "FINISHED" or found.data.tags.get("workflow_id") != workflow
            or found.data.tags.get("simlab_import_complete") != "true"
            or found.data.params.get("source_sha256") != expected):
            raise ValueError("MLflow tracking run is missing, mismatched or unfinished")
    receipt = root/"mlflow-release.json"
    if receipt.exists():
        saved = json.loads(receipt.read_text())
        if saved["workflow_id"] != workflow:
            raise ValueError("Existing release belongs to different workflow")
        registered = client.get_model_version(MODEL_NAME,saved["version"])
        if registered.run_id != saved["run_id"]:
            raise ValueError("Registered model does not match receipt")
        return saved
    # Candidate is fixed ahead of time; don't select using the independent holdout.
    heldout = promote(root/"runs"/"replay-7",root/"registry")
    key = json.loads((root/"registry"/"active.json").read_text())["model"]
    checkpoint = root/"registry"/key/"checkpoint.npz"
    dashboard = root/"experiment-dashboard.html"
    report(collect([root]),dashboard)
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    experiment = tracking["experiment_id"]

    class ReachingPolicy(mlflow.pyfunc.PythonModel):
        def load_context(self, context):
            from lab import Model
            self.policy = Model(0)
            self.policy.load(Path(context.artifacts["checkpoint"]))
        def predict(self, context, model_input, params=None):
            return self.policy.predict(np.asarray(model_input,dtype=np.float32))

    release_metrics = [(f'{item["task"]}_holdout_success',item["success"],0) for item in heldout]
    release_params = {"source_sha256":key,"candidate":"replay-7","heldout_episodes":sum(x["episodes"] for x in heldout)}
    # Tracking retries reuse this release-evidence run. Do not retry model registration
    # automatically after a partial network failure: review existing model versions first.
    run_id = log_once(client,experiment,workflow,"release-evidence",release_params,release_metrics,
                       [dashboard,root/"registry"/key/"release.json",root/"summary.json",root/"tracking.json"])
    with mlflow.start_run(run_id=run_id):
        sample = dataset(1800007,0,8)[0].astype(np.float32)
        logged = mlflow.pyfunc.log_model(name="reaching-policy",python_model=ReachingPolicy(),
            artifacts={"checkpoint":str(checkpoint)},code_paths=[str(Path(__file__).with_name("lab.py"))],
            input_example=sample,pip_requirements=[f"mlflow=={mlflow.__version__}",f"numpy=={np.__version__}"])
        loaded = mlflow.pyfunc.load_model(logged.model_uri)
        original = Model(0)
        original.load(checkpoint)
        np.testing.assert_allclose(loaded.predict(sample),original.predict(sample),rtol=1e-5,atol=1e-6)
        model_version = mlflow.register_model(logged.model_uri,MODEL_NAME)
        # Compare the registered model, not just the temporary logging URI.
        registered_model = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}/{model_version.version}")
        np.testing.assert_allclose(registered_model.predict(sample),original.predict(sample),rtol=1e-5,atol=1e-6)
        client.set_model_version_tag(MODEL_NAME,model_version.version,"workflow_id",workflow)
        client.set_model_version_tag(MODEL_NAME,model_version.version,"checkpoint_sha256",key)
    output = {"workflow_id":workflow,"run_id":run_id,"model_name":MODEL_NAME,
              "version":str(model_version.version),"checkpoint_sha256":key,"heldout":heldout}
    atomic_json(receipt,output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["train","track","release","all"])
    parser.add_argument("--root",required=True,type=Path)
    parser.add_argument("--workflow",default="local-learning-run")
    parser.add_argument("--tracking-uri",default=os.environ.get("MLFLOW_TRACKING_URI"))
    parser.add_argument("--strategy",choices=STRATEGIES,default="replay")
    parser.add_argument("--seed",type=int,choices=SEEDS,default=7)
    parser.add_argument("--epochs",type=int,default=45)
    parser.add_argument("--samples",type=int,default=512)
    parser.add_argument("--device",choices=["numpy","cpu","cuda"],default="numpy")
    a=parser.parse_args()
    validate_id(a.workflow)
    if a.epochs<1 or a.samples<32:
        parser.error("epochs >= 1 and samples >= 32 required")
    if a.stage=="train":
        train_one(a.root,a.strategy,a.seed,a.epochs,a.samples,a.device)
        return
    if not a.tracking_uri:
        parser.error("MLFLOW_TRACKING_URI is required for tracking and release")
    if a.stage=="all":
        for seed in SEEDS:
            for strategy in STRATEGIES:
                train_one(a.root,strategy,seed,a.epochs,a.samples,a.device)
    if a.stage in ("track","all"):
        track(a.root,a.workflow,a.tracking_uri)
    if a.stage in ("release","all"):
        print(json.dumps(release(a.root,a.workflow,a.tracking_uri),indent=2))


if __name__=="__main__":
    main()
