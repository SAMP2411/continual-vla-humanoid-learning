FROM python:3.12-slim
WORKDIR /app
COPY simlab/mlops/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt
COPY simlab/lab.py simlab/ops.py simlab/dashboard.py simlab/mlops.py /app/simlab/
ENV PYTHONUNBUFFERED=1 MLFLOW_DISABLE_AGENT_HINT=1 OPENBLAS_NUM_THREADS=1
