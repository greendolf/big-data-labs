"""Send fixed paced replay workload and measure end-to-end result times."""
import argparse,json,math,statistics,time,uuid
from kafka import KafkaProducer
import redis
p=argparse.ArgumentParser();p.add_argument('--count',type=int,default=2000);p.add_argument('--rate',type=float,default=500);p.add_argument('--timeout',type=int,default=120);p.add_argument('--duplicate',action='store_true');p.add_argument('--feature-scale',type=float,default=1.0);a=p.parse_args()
features=json.load(open('/work/model_metrics.json'))['features']
items=[json.loads(line) for line in open('/work/replay.jsonl',encoding='utf8')]
producer=KafkaProducer(bootstrap_servers='kafka:9092',value_serializer=lambda v:json.dumps(v).encode(),acks='all',request_timeout_ms=30000)
r=redis.Redis(host='redis',decode_responses=True,socket_timeout=10)
run=uuid.uuid4().hex;start=time.monotonic(); sent=[]
for i in range(a.count):
    sample=items[i%len(items)];ts=time.time_ns()//1000000;sent.append(ts)
    event={'id':f'{run}-{i}','device':sample['Device_Name'],'features':{k:sample[k] for k in features},'label':sample['label'],'sent_ms':ts,'event_ms':ts}
    event['features'][features[0]] *= a.feature_scale
    producer.send('lab5-fast-v1',event)
    if a.duplicate: producer.send('lab5-fast-v1',event)
    delay=start+(i+1)/a.rate-time.monotonic()
    if delay>0:time.sleep(delay)
producer.flush(); produced_sec=time.monotonic()-start
keys=[f'lab5:v2:prediction:{run}-{i}' for i in range(a.count)];deadline=time.monotonic()+a.timeout
while True:
    pipe=r.pipeline(transaction=False)
    for key in keys:pipe.hmget(key,'sent_ms','saved_ms','label','score')
    result=pipe.execute();present=[v for v in result if v[0] is not None]
    if len(present)==a.count or time.monotonic()>=deadline:break
    time.sleep(.2)
if not present:raise SystemExit('No results arrived')
lat=sorted(int(v[1])-int(v[0]) for v in present)
if lat[0]<0:raise ValueError('negative latency: clock mismatch')
percentile=lambda q:lat[math.ceil(q*len(lat))-1]
first=min(int(v[0]) for v in present);last=max(int(v[1]) for v in present)
actual=(last-first)/1000; ideal=(a.count-1)/a.rate
neg=[v for v in present if int(v[2])==0];fpr=sum(float(v[3])>=.5 for v in neg)/len(neg) if neg else None
summary={'run_id':run,'count':a.count,'unique_results':len(present),'missing':a.count-len(present),'rate_per_second':a.rate,'duplicates':a.duplicate,'producer_wall_seconds':round(produced_sec,4),'ideal_paced_seconds':round(ideal,4),'actual_completion_seconds':round(actual,4),'timing_efficiency_percent':round(100*ideal/actual,4),'p50_ms':percentile(.5),'p95_ms':percentile(.95),'p99_ms':percentile(.99),'fpr':fpr,'definition':'ideal = time from first to last scheduled send at requested rate; actual = first send timestamp to last committed Redis result; timing efficiency is assignment proxy, not monetary cost'}
print('## METRICS ##',flush=True);print(json.dumps(summary,ensure_ascii=False),flush=True)
if len(present)!=a.count:raise SystemExit('Missing results')
