"""Live end-to-end acceptance against a running lab5 Flink stack."""
import argparse,json,subprocess,sys,time
import redis
p=argparse.ArgumentParser();p.add_argument('--count',type=int,default=1000);p.add_argument('--rate',type=int,default=500);a=p.parse_args()
r=redis.Redis(host='redis',decode_responses=True)
before_late=r.hlen('lab5:v2:late:unique');before_dlq=r.hlen('lab5:v2:dlq:unique')
cmd=[sys.executable,'/work/app/produce.py','--topic','lab5-fast-v1','--count',str(a.count),'--rate',str(a.rate),'--late','10','--invalid','2','--duplicate']
run=json.loads(subprocess.check_output(cmd,text=True).strip().splitlines()[-1]);print('producer:',run,flush=True)
result=subprocess.run([sys.executable,'/work/app/measure_flink.py','--run',run['run_id'],'--expected',str(a.count),'--timeout','90'],capture_output=True,text=True,check=True)
print(result.stdout,flush=True);metrics=json.loads(result.stdout[result.stdout.find('{'):])
for _ in range(50):
 if r.hlen('lab5:v2:late:unique')>=before_late+10 and r.hlen('lab5:v2:dlq:unique')>=before_dlq+2: break
 time.sleep(.2)
late=r.hlen('lab5:v2:late:unique')-before_late; dlq=r.hlen('lab5:v2:dlq:unique')-before_dlq
assert metrics['received_unique']==a.count and metrics['missing']==0
assert late==10,(late,'expected exactly 10 late events')
assert dlq==2,(dlq,'expected exactly 2 invalid events')
assert metrics['latency_gate_passed'],metrics['p99_ms']
print('ACCEPTANCE PASSED: unique results, 10 late, 2 DLQ, p99 < 25 ms')
