"""Measure Kafka publication -> Flink inference -> atomic Redis result."""
import argparse,json,time
import numpy as np
import redis
p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--expected',type=int,required=True);p.add_argument('--timeout',type=int,default=120);a=p.parse_args()
r=redis.Redis(host='redis',decode_responses=True)
keys=['lab5:v2:prediction:'+a.run+'-'+str(i) for i in range(a.expected)]
deadline=time.monotonic()+a.timeout
while True:
    pipe=r.pipeline(transaction=False)
    for key in keys: pipe.hmget(key,'sent_ms','saved_ms','label','score')
    vals=pipe.execute(); present=[v for v in vals if v[0] is not None]
    if len(present)==len(keys) or time.monotonic()>=deadline: break
    time.sleep(.2)
if not present: raise SystemExit('No predictions')
lat=np.array([int(v[1])-int(v[0]) for v in present]);y=np.array([int(v[2]) for v in present]);score=np.array([float(v[3]) for v in present]);neg=y==0
if np.any(lat<0): raise ValueError('Clock mismatch: negative latency')
res={'run_id':a.run,'expected':a.expected,'received_unique':len(present),'missing':a.expected-len(present),'p50_ms':float(np.percentile(lat,50)),'p95_ms':float(np.percentile(lat,95)),'p99_ms':float(np.percentile(lat,99)),'required_p99_ms':25,'latency_gate_passed':bool(np.percentile(lat,99)<25),'fpr':float((score[neg]>=.5).mean()) if neg.any() else None,'measurement':'producer timestamp before send to Redis server TIME in atomic result write; same host clock','late_output_total':r.hlen('lab5:v2:late:unique'),'dlq_total':r.hlen('lab5:v2:dlq:unique')}
print('## METRICS ##');print(json.dumps(res,indent=2));open('/work/runtime/flink_'+a.run+'.json','w').write(json.dumps(res,indent=2))
if len(present)!=len(keys): raise SystemExit('Missing results')
