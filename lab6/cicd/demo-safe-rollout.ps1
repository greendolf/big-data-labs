# Local-only rollout and rollback demonstration; never targets Flink itself.
$ErrorActionPreference='Stop'
$root=Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
Set-Location $root
$kube='lab6\runtime\kubeconfig.yaml'
kubectl --kubeconfig $kube apply -f lab6\k8s\canary-demo.yaml
if ($LASTEXITCODE -ne 0) { throw 'Baseline apply failed' }
kubectl --kubeconfig $kube -n lab6 rollout status deployment/lab6-canary-demo --timeout=90s
if ($LASTEXITCODE -ne 0) { throw 'Baseline rollout failed' }
kubectl --kubeconfig $kube apply -f lab6\k8s\canary-demo-failing.yaml
if ($LASTEXITCODE -ne 0) { throw 'Candidate apply failed' }
# Candidate is intentionally unhealthy. Roll back only this isolated deployment.
kubectl --kubeconfig $kube -n lab6 rollout status deployment/lab6-canary-demo --timeout=35s
if ($LASTEXITCODE -eq 0) { throw 'Negative control unexpectedly passed' }
kubectl --kubeconfig $kube -n lab6 rollout undo deployment/lab6-canary-demo
if ($LASTEXITCODE -ne 0) { throw 'Rollback failed' }
kubectl --kubeconfig $kube -n lab6 rollout status deployment/lab6-canary-demo --timeout=90s
if ($LASTEXITCODE -ne 0) { throw 'Rollback verification failed' }
Write-Host 'Negative control failed as expected; baseline restored.'
