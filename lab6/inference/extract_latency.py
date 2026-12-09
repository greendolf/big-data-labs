"""Summarize model execution times recorded inside the Flink Infer operator."""
import json
import math
import sys
import redis

run, count = sys.argv[1], int(sys.argv[2])
r = redis.Redis(host='redis', decode_responses=True, socket_timeout=5)
pipe = r.pipeline(transaction=False)
for i in range(count):
    pipe.hget(f'lab5:v2:prediction:{run}-{i}', 'inference_ns')
values = pipe.execute()
missing = sum(v is None for v in values)
times = sorted(int(v) / 1e6 for v in values if v is not None)
def pct(q):
    return times[math.ceil(q * len(times)) - 1]
if missing or not times:
    raise SystemExit(f'Missing inference measurements: {missing}/{count}')
print(json.dumps({'run_id': run, 'count': count, 'missing': missing,
                  'p50_ms': pct(.50), 'p95_ms': pct(.95), 'p99_ms': pct(.99), 'max_ms': times[-1],
                  'definition': 'System.nanoTime around ONNX tensor creation, model.run, result extraction and close inside Flink; excludes Kafka and Redis'}, indent=2))
