"""Standalone ONNX model server used by Lab 6 canary and image-size experiments.

It serves the Lab 5 fraud model over HTTP. The main Kafka/Flink stream keeps
ONNX inference inside the Flink operator for latency; this container is the
componentized model-serving path used by the canary demo and by external
clients. It is not a production gateway.
"""
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import onnxruntime as ort

FIXTURES = "/work/fixtures"
features = json.load(open(f"{FIXTURES}/model_metrics.json", encoding="utf8"))["features"]
sample = json.loads(open(f"{FIXTURES}/replay.jsonl", encoding="utf8").readline())
vector = np.array([[sample[name] for name in features]], dtype=np.float32)

options = ort.SessionOptions()
options.intra_op_num_threads = 1
options.inter_op_num_threads = 1
model = ort.InferenceSession("/lab6/fraud.onnx", sess_options=options, providers=["CPUExecutionProvider"])
version = os.environ.get("MODEL_VERSION", "unknown")
fail = os.environ.get("FAIL_PREDICTION", "false").lower() == "true"


class Handler(BaseHTTPRequestHandler):
    def _json(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            return self._json(200, {"healthy": True, "version": version})
        if self.path.startswith("/predict"):
            if fail:
                return self._json(503, {"error": "intentional negative control", "version": version})
            value = model.run(None, {"input": vector})
            return self._json(200, {"version": version, "score": float(value[1][0][1])})
        return self._json(404, {"error": "not found"})


if __name__ == "__main__":
    ThreadingHTTPServer(("0.0.0.0", 8080), Handler).serve_forever()
