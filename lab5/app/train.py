"""Train a small reproducible model on the previous lab's replay dataset."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, confusion_matrix
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

OUT = Path('/work/runtime')
FEATURES = ['MI_dir_L0.1_weight', 'MI_dir_L0.1_mean', 'MI_dir_L0.1_variance', 'H_L0.1_weight', 'H_L0.1_mean', 'H_L0.1_variance']
# Fixed random selection within each parquet row group; split uses original replay time.
pf = pq.ParquetFile('/input/events.parquet')
rng = np.random.default_rng(42)
parts = []
for i in range(pf.num_row_groups):
    p = pf.read_row_group(i, columns=FEATURES + ['label', 'event_time', 'Device_Name']).to_pandas()
    parts.append(p.iloc[rng.choice(len(p), min(2500, len(p)), replace=False)])
df = pd.concat(parts, ignore_index=True).replace([np.inf, -np.inf], np.nan).dropna()
train = df[df.event_time < '2026-11-01 18:00:00']
test = df[df.event_time >= '2026-11-01 18:00:00']
if train.label.nunique() != 2 or test.label.nunique() != 2:
    raise RuntimeError('Both temporal splits must contain both classes')
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, random_state=42))
model.fit(train[FEATURES].to_numpy(dtype=np.float32), train.label)
y = test.label.to_numpy(); prob = model.predict_proba(test[FEATURES].to_numpy(dtype=np.float32))[:, 1]
tn, fp, fn, tp = confusion_matrix(y, prob >= .5, labels=[0,1]).ravel()
onnx = convert_sklearn(model, initial_types=[('input', FloatTensorType([None, len(FEATURES)]))], options={id(model[-1]): {'zipmap': False}}, target_opset=15)
model_bytes=onnx.SerializeToString()
(OUT / 'fraud.onnx').write_bytes(model_bytes)
import onnxruntime as ort
session=ort.InferenceSession(model_bytes, providers=['CPUExecutionProvider'])
parity_x=test[FEATURES].iloc[:min(1000,len(test))].to_numpy(dtype=np.float32)
ort_prob=session.run(None,{'input':parity_x})[1][:,1]
max_diff=float(np.max(np.abs(ort_prob-model.predict_proba(parity_x)[:,1])))
if max_diff>1e-5: raise AssertionError('ONNX probability parity failed')
(OUT/'onnx_parity.json').write_text(json.dumps({'sample_rows':len(parity_x),'max_abs_probability_difference':max_diff,'tolerance':1e-5,'passed':True},indent=2),encoding='utf8')
report = {'model_version':'logistic-v1', 'features':FEATURES, 'train_rows':len(train), 'test_rows':len(test), 'auc':float(roc_auc_score(y,prob)), 'fpr':float(fp/(fp+tn)), 'fp':int(fp), 'tn':int(tn), 'fn':int(fn), 'tp':int(tp), 'source':'lab4/events.parquet', 'split':'replay event_time 2026-11-01 18:00:00'}
(OUT / 'model_metrics.json').write_text(json.dumps(report, indent=2), encoding='utf8')
# Producer replays held-out real feature vectors, while timestamps are synthetic.
test.sample(min(5000, len(test)), random_state=42).to_json(OUT / 'replay.jsonl', orient='records', lines=True, date_format='iso')
print(json.dumps(report), flush=True)
