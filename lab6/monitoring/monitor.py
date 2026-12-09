"""Export measured streaming quality and latency from Redis for Prometheus."""
import json,time,logging,os
from pathlib import Path
import numpy as np
import redis
from prometheus_client import Gauge,start_http_server
from app.drift import psi
logging.basicConfig(level=logging.INFO)
G={n:Gauge('lab5_'+n,help) for n,help in [('drift_psi','PSI against fixed reference'),('e2e_p99_ms','P99 of latest 1000 results, ms'),('late_records','Unique events beyond allowed lateness'),('invalid_records','Unique invalid records'),('recent_count','Number of results in current observation window'),('cost_per_job_vcpu_seconds','Requested vCPU-seconds for the current observation batch; a proxy, not a bill')]}
root=Path('/work/fixtures'); info=json.loads((root/'model_metrics.json').read_text()); name=info['features'][0]
reference=[json.loads(line)[name] for line in (root/'replay.jsonl').open()][:1000]
r=redis.Redis(host=os.environ.get('REDIS_HOST','redis'),decode_responses=True,socket_timeout=2);start_http_server(8000)
while True:
 try:
    ids=r.zrevrange('lab5:v2:recent',0,999)
    pipe=r.pipeline(transaction=False)
    for key in ids: pipe.hmget('lab5:v2:prediction:'+key,'sent_ms','saved_ms','feature0')
    vals=[v for v in pipe.execute() if all(x is not None for x in v)]
    G['recent_count'].set(len(vals));G['late_records'].set(r.hlen('lab5:v2:late:unique'));G['invalid_records'].set(r.hlen('lab5:v2:dlq:unique'))
    if len(vals)>=2:
      sent=[int(v[0]) for v in vals]; saved=[int(v[1]) for v in vals]
      batch_seconds=(max(saved)-min(sent))/1000.0
      # JobManager and TaskManager each request 1 CPU in this stand.
      G['cost_per_job_vcpu_seconds'].set(2.0*batch_seconds)
    if len(vals)>=100:
      G['drift_psi'].set(psi(reference,[float(v[2]) for v in vals])); G['e2e_p99_ms'].set(float(np.percentile([int(v[1])-int(v[0]) for v in vals],99)))
 except Exception: logging.exception('monitor sample failed')
 time.sleep(5)
