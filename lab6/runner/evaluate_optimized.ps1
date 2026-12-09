# Experimental candidate only. Always return the isolated cluster to baseline.
$ErrorActionPreference='Stop'
$root=Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
Set-Location $root
$kube='lab6\runtime\kubeconfig.yaml'
$suffix=[guid]::NewGuid().ToString('N').Substring(0,6)
function Wait-Flink([string]$image) {
  for ($i=0; $i -lt 100; $i++) {
    Start-Sleep 2
    $job=kubectl --kubeconfig $kube -n lab6 get flinkdeployment fraud-stream -o json | ConvertFrom-Json
    if ($LASTEXITCODE -ne 0) { continue }
    if ($image -eq 'lab6-flink:atomic-cache' -and $job.status.reconciliationStatus.state -eq 'ROLLED_BACK') { throw 'Candidate deployment automatically rolled back before becoming stable.' }
    $spec=$job.status.reconciliationStatus.lastReconciledSpec | ConvertFrom-Json
    if ($job.status.jobStatus.state -eq 'RUNNING' -and $job.status.lifecycleState -eq 'STABLE' -and $spec.spec.image -eq $image) { return }
  }
  throw "Flink did not stabilise with image $image"
}
function Invoke-Load([string]$label, [int]$count, [int]$rate, [bool]$duplicate=$false) {
  $name="opt-$label-$suffix"
  $runnerArgs="--count, '$count', --rate, '$rate'"
  if ($duplicate) { $runnerArgs+=', --duplicate' }
  @"
apiVersion: batch/v1
kind: Job
metadata: {name: $name, namespace: lab6}
spec:
  backoffLimit: 0
  template:
    spec:
      restartPolicy: Never
      containers:
        - name: runner
          image: lab6-runner:2
          imagePullPolicy: IfNotPresent
          args: [$runnerArgs]
          resources:
            requests: {cpu: 100m, memory: 96Mi}
            limits: {cpu: '1', memory: 256Mi}
"@ | kubectl --kubeconfig $kube apply -f - | Out-Null
  if ($LASTEXITCODE -ne 0) { throw "Could not create $name" }
  kubectl --kubeconfig $kube -n lab6 wait --for=condition=complete "job/$name" --timeout=150s | Out-Null
  if ($LASTEXITCODE -ne 0) { throw "Job $name did not complete" }
  kubectl --kubeconfig $kube -n lab6 logs "job/$name" | Out-File -Encoding utf8 "lab6\results\candidate-$label.log"
  if ($LASTEXITCODE -ne 0) { throw "Cannot collect $name logs" }
  Get-Content "lab6\results\candidate-$label.log" -Tail 1
}
$patch='{"spec":{"image":"lab6-flink:atomic-cache","jobManager":{"resource":{"cpu":0.5}},"taskManager":{"resource":{"cpu":0.65}}}}'
$patch | Set-Content -Encoding ascii -NoNewline lab6\runtime\candidate-patch.json
try {
  kubectl --kubeconfig $kube -n lab6 patch flinkdeployment fraud-stream --type merge --patch-file lab6\runtime\candidate-patch.json | Out-Null
  if ($LASTEXITCODE -ne 0) { throw 'Candidate deployment failed' }
  Wait-Flink 'lab6-flink:atomic-cache'
  Invoke-Load 'warm' 1000 250
  Invoke-Load 'normal' 5000 500
  Invoke-Load 'peak' 5000 1000
  Invoke-Load 'duplicates' 1000 250 $true
} finally {
  kubectl --kubeconfig $kube apply -f lab6\k8s\flink-deployment.yaml | Out-Null
  if ($LASTEXITCODE -ne 0) { throw 'Could not restore baseline Flink spec' }
  Wait-Flink 'lab5-flink:latest'
}
