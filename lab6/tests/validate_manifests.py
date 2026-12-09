"""Validate key Kubernetes manifests without requiring a cluster."""
from pathlib import Path
import yaml
root=Path(__file__).resolve().parents[1]
files=['dependencies.yaml','flink-deployment.yaml','flink-optimized.yaml','benchmark.yaml','gpu-job.yaml','spark-smoke.yaml','spark-dynamic.yaml','spark-spot-profile.yaml','keda-demo.yaml','model-canary.yaml','headlamp.yaml','load-generator.yaml']
for filename in files:
 docs=list(yaml.safe_load_all((root/'k8s'/filename).read_text(encoding='utf-8-sig')))
 assert docs and all(isinstance(d,dict) and d.get('apiVersion') and d.get('kind') for d in docs), filename
 print(filename,':',len(docs),'Kubernetes objects')
gpu=yaml.safe_load((root/'k8s'/'gpu-job.yaml').read_text(encoding='utf-8-sig'))
container=gpu['spec']['template']['spec']['containers'][0]
assert container['resources']['limits']['nvidia.com/gpu']=='1'
assert 'spark.plugins=com.nvidia.spark.SQLPlugin' in container['args']
assert any('spark.task.resource.gpu.amount' in a for a in container['args'])
print('GPU profile configuration: OK (configuration only)')
