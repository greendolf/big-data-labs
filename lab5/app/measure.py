"""Summarize measured results, including unsuccessful SLA gate."""
import argparse,json,sqlite3,time
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--expected',type=int,required=True);a=p.parse_args()
c=sqlite3.connect('/work/runtime/results.sqlite')
for attempt in range(120):
    r=c.execute('SELECT sent_ms,saved_ms,label,score,is_late,first_feature FROM predictions WHERE id LIKE ?', (a.run+'-%',)).fetchall()
    if len(r)>=a.expected: break
    time.sleep(1)
if not r: raise SystemExit('No predictions observed')
lat=np.array([saved-sent for sent,saved,*_ in r]); y=np.array([x[2] for x in r]); pred=np.array([x[3]>=.5 for x in r]); neg=(y==0)
result={'run_id':a.run,'expected':a.expected,'received_unique':len(r),'missing':a.expected-len(r),'p50_ms':float(np.percentile(lat,50)),'p95_ms':float(np.percentile(lat,95)),'p99_ms':float(np.percentile(lat,99)),'required_p99_ms':25,'latency_gate_passed':bool(np.percentile(lat,99)<25),'late_records':sum(x[4] for x in r),'fpr':float(pred[neg].mean()) if neg.any() else None,'dlq_total':c.execute('select count(*) from dlq').fetchone()[0]}
print('## METRICS ##');print(json.dumps(result,indent=2));open('/work/runtime/run_'+a.run+'.json','w').write(json.dumps(result,indent=2))
if len(r)!=a.expected: raise SystemExit('Missing results')
