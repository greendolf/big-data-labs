"""Tiny Lab 6 canary test server running the actual Lab 5 ONNX model."""
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import numpy as np
import onnxruntime as ort

features = json.load(open('/work/fixtures/model_metrics.json', encoding='utf8'))['features']
sample = json.loads(open('/work/fixtures/replay.jsonl', encoding='utf8').readline())
vector = np.array([[sample[name] for name in features]], dtype=np.float32)
options = ort.SessionOptions()
options.intra_op_num_threads = 1
options.inter_op_num_threads = 1
model = ort.InferenceSession('/lab6/fraud.onnx', sess_options=options, providers=['CPUExecutionProvider'])
version = os.environ.get('MODEL_VERSION', 'unknown')
fail = os.environ.get('FAIL_PREDICTION', 'false') == 'true'

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == '/health':
            code, result = 200, {'healthy': True, 'version': version}
        elif self.path.startswith('/predict') and fail:
            code, result = 503, {'error': 'intentional negative control', 'version': version}
        elif self.path.startswith('/predict'):
            value = model.run(None, {'input': vector})
            code, result = 200, {'version': version, 'score': float(value[1][0][1])}
        else:
            code, result = 404, {'error': 'not found'}
        payload = json.dumps(result).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.end_headers()
        self.wfile.write(payload)

ThreadingHTTPServer(('0.0.0.0', 8080), Handler).serve_forever()
