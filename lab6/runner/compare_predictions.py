"""Compare saved Redis outputs for two replays of the same input sequence."""
import json
import sys
import redis

baseline, trial, count = sys.argv[1], sys.argv[2], int(sys.argv[3])
r = redis.Redis(host='redis', decode_responses=True, socket_timeout=5)
pipe = r.pipeline(transaction=False)
for i in range(count):
    for run in (baseline, trial):
        pipe.hmget(f'lab5:v2:prediction:{run}-{i}', 'score', 'label', 'device')
rows = pipe.execute()
missing = mismatches = 0
for i in range(count):
    a, b = rows[2*i:2*i+2]
    if any(v is None for v in a + b):
        missing += 1
    elif a != b:
        mismatches += 1
result = {'count': count, 'missing_pairs': missing, 'mismatched_predictions': mismatches,
          'compared_fields': ['score', 'label', 'device'], 'baseline_run': baseline, 'trial_run': trial}
print(json.dumps(result))
if missing or mismatches:
    raise SystemExit(1)
