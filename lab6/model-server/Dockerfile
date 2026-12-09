FROM python:3.12-slim

WORKDIR /lab6
RUN pip install --no-cache-dir --no-compile onnxruntime==1.20.1 numpy==1.26.4

COPY lab6/model-server/server.py /lab6/model_server.py
COPY lab5/flink/models/fraud.onnx /lab6/fraud.onnx
COPY lab5/flink/models/model_metrics.json /work/fixtures/model_metrics.json
COPY lab5/flink/models/replay.jsonl /work/fixtures/replay.jsonl

EXPOSE 8080
HEALTHCHECK --interval=5s --timeout=3s --start-period=10s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=2)"

ENTRYPOINT ["python3", "/lab6/model_server.py"]
