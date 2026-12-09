# Isolated example: both versions use the same Lab 5 ONNX model and fixed sample.
# This does not route the Flink Kafka stream or provide a production gateway.
$ErrorActionPreference='Stop'
$root=Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
Set-Location $root
$kube='lab6\runtime\kubeconfig.yaml'
function Check-Exit($step) { if ($LASTEXITCODE -ne 0) { throw "$step failed: $LASTEXITCODE" } }
kubectl --kubeconfig $kube -n lab6 create configmap lab6-model-canary-files --from-file=lab6/cicd/model_server.py --from-file=lab6/cicd/canary_router.py --from-file=lab5/flink/models/fraud.onnx --dry-run=client -o yaml | kubectl --kubeconfig $kube apply -f -
Check-Exit 'create canary config'
kubectl --kubeconfig $kube apply -f lab6/k8s/model-canary.yaml
Check-Exit 'deploy canary'
kubectl --kubeconfig $kube -n lab6 rollout restart deployment/lab6-model-router
Check-Exit 'reset canary router'
foreach ($name in @('lab6-model-stable','lab6-model-candidate','lab6-model-router')) {
  kubectl --kubeconfig $kube -n lab6 rollout status "deployment/$name" --timeout=120s
  Check-Exit "wait $name"
}
$router=kubectl --kubeconfig $kube -n lab6 get pod -l app=lab6-model-router -o jsonpath='{.items[0].metadata.name}'
Check-Exit 'find router'
kubectl --kubeconfig $kube -n lab6 cp lab6/cicd/canary_probe.py "${router}:/tmp/canary_probe.py"
Check-Exit 'copy probe'
try {
  kubectl --kubeconfig $kube -n lab6 exec $router -- python /tmp/canary_probe.py smoke | Out-File -Encoding utf8 lab6/results/model-canary-smoke.json
  Check-Exit 'direct model smoke tests'
  kubectl --kubeconfig $kube -n lab6 exec $router -- python /tmp/canary_probe.py baseline | Out-File -Encoding utf8 lab6/results/model-canary-baseline.json
  Check-Exit 'baseline smoke test'
  kubectl --kubeconfig $kube -n lab6 set env deployment/lab6-model-candidate FAIL_PREDICTION=true
  Check-Exit 'introduce negative control'
  kubectl --kubeconfig $kube -n lab6 rollout status deployment/lab6-model-candidate --timeout=120s
  Check-Exit 'wait negative control'
  kubectl --kubeconfig $kube -n lab6 exec $router -- python /tmp/canary_probe.py failure | Out-File -Encoding utf8 lab6/results/model-canary-failure.json
  Check-Exit 'check automatic routing rollback'
} finally {
  kubectl --kubeconfig $kube -n lab6 set env deployment/lab6-model-candidate FAIL_PREDICTION=false | Out-Null
  if ($LASTEXITCODE -ne 0) { Write-Warning 'Restore candidate configuration manually.' }
}
