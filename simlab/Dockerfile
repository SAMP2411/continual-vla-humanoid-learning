FROM python:3.12-slim
WORKDIR /app
COPY simlab/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt
COPY simlab /app/simlab
ENTRYPOINT ["python","simlab/lab.py"]
