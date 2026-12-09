"""Probe observed job availability once per second; not a long-term SLA proof."""
import argparse,json,time,urllib.request
p=argparse.ArgumentParser();p.add_argument('--seconds',type=int,default=60);a=p.parse_args()
start=time.monotonic();samples=[]
for i in range(a.seconds):
 ok=False; state='unreachable'
 try:
  d=json.load(urllib.request.urlopen('http://fraud-stream-rest:8081/jobs/overview',timeout=0.8))
  jobs=d.get('jobs',[]);state=jobs[0]['state'] if jobs else 'no_job';ok=bool(jobs and state=='RUNNING' and jobs[0]['tasks']['running']==jobs[0]['tasks']['total'])
 except Exception as e:state=type(e).__name__
 samples.append({'second':i,'ok':ok,'state':state})
 wait=start+i+1-time.monotonic()
 if wait>0:time.sleep(wait)
result={'samples':len(samples),'successful':sum(x['ok'] for x in samples),'unavailable':sum(not x['ok'] for x in samples),'observed_availability_percent':100*sum(x['ok'] for x in samples)/len(samples),'interval_seconds':1,'definition':'fraction of 1-second Flink REST job-state probes; not a measured long-term availability SLA','details':samples}
print(json.dumps(result,ensure_ascii=False),flush=True)
