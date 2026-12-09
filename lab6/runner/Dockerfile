FROM python:3.12-slim
WORKDIR /work
RUN pip install --no-cache-dir kafka-python-ng==2.2.3 redis==5.2.1
COPY lab5/flink/models/replay.jsonl /work/replay.jsonl
COPY lab5/flink/models/model_metrics.json /work/model_metrics.json
COPY lab6/runner/run.py /work/run.py
ENTRYPOINT ["python", "/work/run.py"]
