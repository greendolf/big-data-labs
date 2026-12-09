"""Measure in-process ONNX Runtime only; excludes Kafka, Redis and network."""
import hashlib,json,time
import numpy as np
import onnxruntime as ort
from pathlib import Path
model=Path('/work/model.onnx').read_bytes()
ref=Path('/work/fixtures/replay.jsonl'); features=json.load(open('/work/fixtures/model_metrics.json'))['features']; data=[json.loads(line) for line in ref.open()][:1000]
opts=ort.SessionOptions();opts.intra_op_num_threads=1;opts.inter_op_num_threads=1
sess=ort.InferenceSession(model,sess_options=opts,providers=['CPUExecutionProvider'])
vectors=[np.array([[row[f] for f in features]],dtype=np.float32) for row in data]
for x in vectors:sess.run(None,{'input':x})
lat=[]
for i in range(10000):
 start=time.perf_counter_ns();sess.run(None,{'input':vectors[i%len(vectors)]});lat.append((time.perf_counter_ns()-start)/1e6)
print(json.dumps({'metric':'onnxruntime_only_ms','n':len(lat),'p50_ms':float(np.percentile(lat,50)),'p95_ms':float(np.percentile(lat,95)),'p99_ms':float(np.percentile(lat,99)),'model_sha256':hashlib.sha256(model).hexdigest(),'scope':'single-process model inference only; not Flink stage or end-to-end'},indent=2))

