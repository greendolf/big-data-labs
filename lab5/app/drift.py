"""Population Stability Index with inclusive tails and fixed reference bins."""
import numpy as np

def psi(reference, current, bins=10):
    ref=np.asarray(reference,dtype=float); cur=np.asarray(current,dtype=float)
    if len(ref)==0 or len(cur)==0 or not np.isfinite(ref).all() or not np.isfinite(cur).all():
        raise ValueError('finite nonempty arrays required')
    edges=np.unique(np.quantile(ref, np.linspace(0,1,bins+1)))
    if len(edges)<2: raise ValueError('constant reference')
    edges[0]=-np.inf; edges[-1]=np.inf
    expected=np.histogram(ref,edges)[0]/len(ref); actual=np.histogram(cur,edges)[0]/len(cur)
    expected=np.clip(expected,1e-6,None); actual=np.clip(actual,1e-6,None)
    return float(np.sum((actual-expected)*np.log(actual/expected)))

if __name__=='__main__':
    import json
    key=json.load(open('/work/runtime/model_metrics.json'))['features'][0]
    values=np.asarray([json.loads(s)[key] for s in open('/work/runtime/replay.jsonl')],dtype=float)
    split=len(values)//2; result={'feature':key,'reference_n':split,'current_n':len(values)-split,'psi_clean':psi(values[:split],values[split:]),'psi_scaled_3x':psi(values[:split],values[split:]*3),'threshold':0.2}
    print(json.dumps(result,indent=2)); open('/work/runtime/drift.json','w').write(json.dumps(result,indent=2))
