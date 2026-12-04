import json,time,urllib.request,sys,subprocess
url='http://jobmanager:8081/jobs/overview'
for _ in range(120):
 try:
  data=json.load(urllib.request.urlopen(url,timeout=2))
  if any(j['state']=='RUNNING' and j['tasks']['running']==j['tasks']['total'] for j in data.get('jobs',[])): break
 except Exception: pass
 time.sleep(2)
else: raise SystemExit('Flink job did not become ready')
subprocess.check_call([sys.executable,'/work/app/produce.py','--topic','lab5-fast-v1','--count','1000','--rate','500','--late','10','--invalid','2'])
