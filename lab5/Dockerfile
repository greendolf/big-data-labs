FROM apache/spark:3.5.5
USER root
RUN pip3 install --no-cache-dir numpy==1.24.4 pandas==2.0.3 pyarrow==15.0.2 scikit-learn==1.3.2 onnx==1.16.1 onnxruntime==1.16.3 skl2onnx==1.16.0 kafka-python-ng==2.2.3 redis==5.2.1 prometheus-client==0.21.1
WORKDIR /work
COPY app /work/app
COPY tests /work/tests
COPY flink/models/replay.jsonl flink/models/model_metrics.json /work/fixtures/
ENV PYTHONPATH=/work PYTHONUNBUFFERED=1
