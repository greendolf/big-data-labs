"""Spark Structured Streaming -> ONNX -> transactional SQLite sink."""
import json, os, sqlite3, time
import numpy as np
import redis
from app.drift import psi
import onnxruntime as ort
from prometheus_client import Counter, Gauge, start_http_server
from pyspark.sql import SparkSession, functions as F, types as T

ROOT='/work/runtime'
features=json.load(open(ROOT+'/model_metrics.json'))['features']
session=ort.InferenceSession(ROOT+'/fraud.onnx', providers=['CPUExecutionProvider'])
cache=redis.Redis(host='redis', port=6379, decode_responses=True)
start_http_server(8000)
processed=Counter('lab5_processed','Valid events')
invalid=Counter('lab5_invalid','Invalid events')
late=Counter('lab5_late','Late events')
drift=Gauge('lab5_drift_psi','PSI of first feature')
reference=[json.loads(line)[features[0]] for line in open(ROOT+'/replay.jsonl')][:1000]
latency=Gauge('lab5_batch_duration_seconds','Last batch duration')
rows=Gauge('lab5_sink_rows','Number of unique predictions')
con=sqlite3.connect(ROOT+'/results.sqlite', timeout=30, check_same_thread=False)
con.executescript('''PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS predictions(id TEXT PRIMARY KEY, device TEXT, event_ms INTEGER, sent_ms INTEGER, saved_ms INTEGER, score REAL, label INTEGER, first_feature REAL, is_late INTEGER);
CREATE TABLE IF NOT EXISTS dlq(id TEXT PRIMARY KEY, payload TEXT, reason TEXT);
CREATE TABLE IF NOT EXISTS windows(device TEXT, minute INTEGER, n INTEGER, score_sum REAL, PRIMARY KEY(device,minute));
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value INTEGER);''')
con.commit()
def batch(df, batch_id):
    started=time.perf_counter(); records=df.select('value').collect()
    if not records: return
    valid=[]; bad=[]
    for r in records:
        raw=r.value
        try:
            x=json.loads(raw); values=[float(x['features'][f]) for f in features]
            if not all(np.isfinite(values)): raise ValueError('non-finite feature')
            if not x.get('id') or not x.get('device'): raise ValueError('missing id or device')
            x['event_ms']=int(x['event_ms']); x['sent_ms']=int(x['sent_ms']); valid.append((x,values))
        except (ValueError,TypeError,KeyError,json.JSONDecodeError) as e:
            import hashlib
            bad.append((hashlib.sha256(raw.encode()).hexdigest(),raw,str(e)))
    if valid:
        # Redis is a transient online feature cache. The input event remains authoritative.
        pipe=cache.pipeline(transaction=False)
        for x,v in valid: pipe.setex('lab5:features:'+x['id'],3600,json.dumps(v))
        pipe.execute()
        cached=cache.mget(['lab5:features:'+x['id'] for x,_ in valid])
        if any(v is None for v in cached): raise RuntimeError('Feature cache miss')
        array=np.asarray([json.loads(v) for v in cached], dtype=np.float32)
        if not np.allclose(array,np.asarray([v for _,v in valid],dtype=np.float32)):
            raise RuntimeError('Online feature mismatch')
        scores=session.run(None, {'input':array})[1][:,1]
    else: scores=[]
    with con:
        maxrow=con.execute("SELECT value FROM meta WHERE key='max_event_ms'").fetchone()
        maximum=maxrow[0] if maxrow else 0
        for (x,v),score in zip(valid,scores):
            # Watermark is computed from previously observed event time, not wall clock.
            is_late=int(x['event_ms'] < maximum - 300000)
            saved=int(time.time()*1000)
            c=con.execute('INSERT OR IGNORE INTO predictions VALUES (?,?,?,?,?,?,?,?,?)',(x['id'],x['device'],x['event_ms'],x['sent_ms'],saved,float(score),int(x.get('label',-1)),v[0],is_late))
            if c.rowcount:
                con.execute('INSERT INTO windows VALUES (?,?,1,?) ON CONFLICT(device,minute) DO UPDATE SET n=n+1,score_sum=score_sum+excluded.score_sum',(x['device'],x['event_ms']//60000,float(score)))
                processed.inc(); late.inc(is_late)
            maximum=max(maximum,x['event_ms'])
        con.executemany('INSERT OR IGNORE INTO dlq VALUES (?,?,?)',bad)
        invalid.inc(len(bad))
        con.execute("INSERT INTO meta VALUES ('max_event_ms',?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",(maximum,))
    rows.set(con.execute('SELECT count(*) FROM predictions').fetchone()[0]); latency.set(time.perf_counter()-started)
    recent=[r[0] for r in con.execute('SELECT first_feature FROM predictions ORDER BY rowid DESC LIMIT 1000')]
    if len(recent)>=100:
        drift.set(psi(reference,recent))
    print('BATCH', batch_id, 'received',len(records),'valid',len(valid),'invalid',len(bad),'seconds',time.perf_counter()-started,flush=True)

spark=SparkSession.builder.appName('lab5-stream').config('spark.sql.shuffle.partitions','4').getOrCreate()
spark.sparkContext.setLogLevel('WARN')
stream=(spark.readStream.format('kafka').option('kafka.bootstrap.servers','kafka:9092').option('subscribe','lab5-events').option('startingOffsets','earliest').load().selectExpr('CAST(value AS STRING) value'))
query=(stream.writeStream.foreachBatch(batch).option('checkpointLocation',ROOT+'/checkpoint').trigger(processingTime=os.environ.get('LAB5_TRIGGER','500 milliseconds')).start())
query.awaitTermination()
