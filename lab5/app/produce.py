import json,time,uuid,argparse,os
from kafka import KafkaProducer
p=argparse.ArgumentParser(); p.add_argument('--count',type=int,default=1000); p.add_argument('--rate',type=float,default=500); p.add_argument('--late',type=int,default=10); p.add_argument('--invalid',type=int,default=2); p.add_argument('--duplicate',action='store_true'); p.add_argument('--topic',default='lab5-events'); p.add_argument('--feature-scale',type=float,default=1.0); args=p.parse_args()
producer=KafkaProducer(bootstrap_servers='kafka:9092',value_serializer=lambda x:json.dumps(x).encode(),acks='all')
fixture='/work/runtime' if os.path.exists('/work/runtime/model_metrics.json') else '/work/fixtures'
features=json.load(open(fixture+'/model_metrics.json'))['features']
examples=[json.loads(line) for line in open(fixture+'/replay.jsonl',encoding='utf8')]
run=uuid.uuid4().hex; start=time.monotonic()
for i in range(args.count):
    sample=examples[i%len(examples)]; now=int(time.time()*1000)
    item={'id':f'{run}-{i}','device':sample['Device_Name'],'features':{k:sample[k] for k in features},'label':sample['label'],'sent_ms':now,'event_ms':now-(600000 if i>=args.count-args.late else 0)}
    item['features'][features[0]] *= args.feature_scale
    producer.send(args.topic,item)
    if args.duplicate: producer.send(args.topic,item)
    delay=start+(i+1)/args.rate-time.monotonic()
    if delay>0: time.sleep(delay)
for i in range(args.invalid): producer.send(args.topic,{'id':f'{run}-invalid-{i}'})
producer.flush(); print(json.dumps({'run_id':run,'count':args.count,'late':args.late,'invalid':args.invalid,'wall_seconds':time.monotonic()-start}))
