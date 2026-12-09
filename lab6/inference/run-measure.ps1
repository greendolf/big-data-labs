# Measure the original Lab 5 ONNX operator inside Flink under controlled load.
# This temporarily deploys an instrumented image and restores the baseline.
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
    if ($image -eq 'lab6-flink:inference-measure' -and $job.status.reconciliationStatus.state -eq 'ROLLED_BACK') { throw 'Instrumented deployment rolled back.' }
    $spec=$job.status.reconciliationStatus.lastReconciledSpec | ConvertFrom-Json
    if ($job.status.jobStatus.state -eq 'RUNNING' -and $job.status.lifecycleState -eq 'STABLE' -and $spec.spec.image -eq $image) { return }
  }
  throw "Flink did not stabilise with image $image"
}
function Invoke-Load([string]$label, [int]$count, [int]$rate) {
  $name="infer-$label-$suffix"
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
          args: [--count, '$count', --rate, '$rate']
          resources:
            requests: {cpu: 100m, memory: 96Mi}
            limits: {cpu: '1', memory: 256Mi}
"@ | kubectl --kubeconfig $kube apply -f - | Out-Null
  if ($LASTEXITCODE -ne 0) { throw "Could not create $name" }
  kubectl --kubeconfig $kube -n lab6 wait --for=condition=complete "job/$name" --timeout=150s | Out-Null
  if ($LASTEXITCODE -ne 0) { throw "Job $name did not complete" }
  kubectl --kubeconfig $kube -n lab6 logs "job/$name" | Out-File -Encoding utf8 "lab6\results\inference-$label.log"
  if ($LASTEXITCODE -ne 0) { throw "Cannot collect $name logs" }
}
$patch='{"spec":{"image":"lab6-flink:inference-measure"}}'
$patch | Set-Content -Encoding ascii -NoNewline lab6\runtime\inference-patch.json
$probe="infer-probe-$suffix"
try {
  kubectl --kubeconfig $kube -n lab6 patch flinkdeployment fraud-stream --type merge --patch-file lab6\runtime\inference-patch.json | Out-Null
  if ($LASTEXITCODE -ne 0) { throw 'Instrumented deployment failed' }
  Wait-Flink 'lab6-flink:inference-measure'
  Invoke-Load 'warm' 1000 250
  Invoke-Load 'normal' 5000 500
  Invoke-Load 'peak' 5000 1000
  kubectl --kubeconfig $kube -n lab6 run $probe --image=lab6-runner:2 --restart=Never --command -- sleep 180 | Out-Null
  if ($LASTEXITCODE -ne 0) { throw 'Could not create metrics probe' }
  kubectl --kubeconfig $kube -n lab6 wait --for=condition=Ready "pod/$probe" --timeout=90s | Out-Null
  if ($LASTEXITCODE -ne 0) { throw 'Metrics probe not ready' }
  kubectl --kubeconfig $kube -n lab6 cp lab6/inference/extract_latency.py "${probe}:/tmp/extract_latency.py"
  if ($LASTEXITCODE -ne 0) { throw 'Could not copy metrics probe' }
  foreach ($label in @('normal','peak')) {
    $run=(Get-Content "lab6\results\inference-$label.log" -Tail 1 | ConvertFrom-Json).run_id
    kubectl --kubeconfig $kube -n lab6 exec $probe -- python /tmp/extract_latency.py $run 5000 | Out-File -Encoding utf8 "lab6\results\inference-$label.json"
    if ($LASTEXITCODE -ne 0) { throw "Missing inference metrics for $label" }
  }
} finally {
  kubectl --kubeconfig $kube -n lab6 delete pod $probe --ignore-not-found --wait=false | Out-Null
  kubectl --kubeconfig $kube apply -f lab6\k8s\flink-deployment.yaml | Out-Null
  if ($LASTEXITCODE -ne 0) { throw 'Could not restore baseline Flink spec' }
  Wait-Flink 'lab5-flink:latest'
}
