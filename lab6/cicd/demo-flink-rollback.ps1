# Disruptive negative-control experiment for the isolated Lab 6 Flink job.
# It saves state, deploys an invalid JAR, waits for automatic rollback, and
# always restores the declared working spec. Do not use against production.
$ErrorActionPreference='Stop'
$root=Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
Set-Location $root
$kube='lab6\runtime\kubeconfig.yaml'
$baseline=kubectl --kubeconfig $kube -n lab6 get flinkdeployment fraud-stream -o json | ConvertFrom-Json
if ($LASTEXITCODE -ne 0 -or $baseline.status.jobStatus.state -ne 'RUNNING' -or $baseline.status.lifecycleState -ne 'STABLE') { throw 'Flink must be RUNNING and STABLE before the experiment.' }
if ($baseline.spec.job.jarURI -ne 'local:///opt/flink/usrlib/streaming-fraud.jar' -or $baseline.spec.job.upgradeMode -ne 'savepoint') { throw 'Unexpected baseline; refusing to alter it.' }
try {
  '{"spec":{"job":{"jarURI":"local:///opt/flink/usrlib/not-a-real-job.jar"}}}' | Set-Content -Encoding ascii -NoNewline lab6\runtime\bad-jar-patch.json
  kubectl --kubeconfig $kube -n lab6 patch flinkdeployment fraud-stream --type merge --patch-file lab6\runtime\bad-jar-patch.json
  if ($LASTEXITCODE -ne 0) { throw 'Cannot deploy negative control' }
  $rolledBack=$false
  for ($i=0; $i -lt 100; $i++) {
    Start-Sleep 3
    $job=kubectl --kubeconfig $kube -n lab6 get flinkdeployment fraud-stream -o json | ConvertFrom-Json
    if ($LASTEXITCODE -eq 0 -and $job.status.reconciliationStatus.state -eq 'ROLLED_BACK' -and $job.status.jobStatus.state -eq 'RUNNING') { $rolledBack=$true; break }
  }
  kubectl --kubeconfig $kube -n lab6 get flinkdeployment fraud-stream -o yaml | Out-File -Encoding utf8 lab6\results\flink-rollback-status.yaml
  kubectl --kubeconfig $kube -n lab6 logs deploy/flink-kubernetes-operator --since=15m | Out-File -Encoding utf8 lab6\results\flink-rollback-operator.log
  if (-not $rolledBack) { throw 'Automatic rollback did not reach RUNNING before timeout.' }
  Write-Host 'Automatic rollback restored a RUNNING job after the invalid JAR.'
} finally {
  kubectl --kubeconfig $kube apply -f lab6\k8s\flink-deployment.yaml
  if ($LASTEXITCODE -ne 0) { Write-Error 'Failed to restore the desired Flink spec; inspect immediately.' }
}
