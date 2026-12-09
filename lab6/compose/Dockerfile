FROM alpine:3.20
RUN apk add --no-cache bash curl docker-cli helm kubectl
WORKDIR /workspace
COPY lab5/Dockerfile /workspace/lab5/Dockerfile
COPY lab5/.dockerignore /workspace/lab5/.dockerignore
COPY lab5/app /workspace/lab5/app
COPY lab5/tests /workspace/lab5/tests
COPY lab5/flink/Dockerfile /workspace/lab5/flink/Dockerfile
COPY lab5/flink/.dockerignore /workspace/lab5/flink/.dockerignore
COPY lab5/flink/pom.xml /workspace/lab5/flink/pom.xml
COPY lab5/flink/src /workspace/lab5/flink/src
COPY lab5/flink/redis-dns.security /workspace/lab5/flink/redis-dns.security
COPY lab5/flink/models/replay.jsonl /workspace/lab5/flink/models/replay.jsonl
COPY lab5/flink/models/model_metrics.json /workspace/lab5/flink/models/model_metrics.json
COPY lab5/flink/models/fraud.onnx /workspace/lab5/flink/models/fraud.onnx
COPY lab6/compose/bootstrap.sh /workspace/lab6/compose/bootstrap.sh
COPY lab6/k8s /workspace/lab6/k8s
COPY lab6/runner/Dockerfile /workspace/lab6/runner/Dockerfile
COPY lab6/runner/run.py /workspace/lab6/runner/run.py
COPY lab6/model-server/Dockerfile /workspace/lab6/model-server/Dockerfile
COPY lab6/model-server/Dockerfile.dockerignore /workspace/lab6/model-server/Dockerfile.dockerignore
COPY lab6/model-server/server.py /workspace/lab6/model-server/server.py
COPY lab6/monitoring/monitor.py /workspace/lab6/monitoring/monitor.py
