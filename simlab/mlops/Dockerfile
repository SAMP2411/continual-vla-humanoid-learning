FROM python:3.12-slim
WORKDIR /app
COPY simlab/mlops/requirements.txt simlab/physics.txt /tmp/
RUN pip install --no-cache-dir -r /tmp/requirements.txt -r /tmp/physics.txt
COPY simlab/lab.py simlab/ops.py simlab/dashboard.py simlab/mlops.py /app/simlab/
COPY simlab/balance.py simlab/balance.xml simlab/track_balance.py /app/simlab/
COPY simlab/standing.py simlab/standing.xml simlab/push.py simlab/track_humanoid.py simlab/imitate.py /app/simlab/
ENV MUJOCO_GL=disable MLFLOW_DISABLE_TELEMETRY=true PYTHONUNBUFFERED=1 MLFLOW_DISABLE_AGENT_HINT=1 OPENBLAS_NUM_THREADS=1
