FROM python:3.12-slim
WORKDIR /work
ENV PYTHONPATH=/work PYTHONUNBUFFERED=1
RUN pip install --no-cache-dir numpy==1.26.4 redis==5.2.1 prometheus-client==0.21.1
COPY lab5/app/drift.py /work/app/drift.py
COPY lab5/flink/models/model_metrics.json /work/fixtures/model_metrics.json
COPY lab5/flink/models/replay.jsonl /work/fixtures/replay.jsonl
COPY lab6/monitoring/monitor.py /work/app/lab6_monitor.py
ENTRYPOINT ["python3", "/work/app/lab6_monitor.py"]
