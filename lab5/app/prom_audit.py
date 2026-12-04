import json,urllib.parse,urllib.request
for q in ['max_over_time(ALERTS{alertname="Lab5DataDrift",alertstate="firing"}[15m])','lab5_drift_psi','lab5_e2e_p99_ms']:
 d=json.load(urllib.request.urlopen('http://prometheus:9090/api/v1/query?'+urllib.parse.urlencode({'query':q})))
 print(q,d['data']['result'])
