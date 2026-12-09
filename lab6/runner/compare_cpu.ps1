# Controlled resource comparison; temporarily changes only the Lab 6 TaskManager.
$ErrorActionPreference='Stop'
$root=Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
Set-Location $root
$kube='lab6\runtime\kubeconfig.yaml'
$suffix=[guid]::NewGuid().ToString('N').Substring(0,6)
function Set-Cpu([string]$cpu) {
  $patch='{"spec":{"taskManager":{"resource":{"cpu":'+$cpu+'}}}}'
  $patch | Set-Content -Encoding ascii -NoNewline lab6\runtime\cpu-patch.json
  kubectl --kubeconfig $kube -n lab6 patch flinkdeployment fraud-stream --type merge --patch-file lab6\runtime\cpu-patch.json | Out-Null
  if ($LASTEXITCODE -ne 0) { throw 'CPU change failed' }
  for ($i=0; $i -lt 100; $i++) {
    Start-Sleep 2
    $job=kubectl --kubeconfig $kube -n lab6 get flinkdeployment fraud-stream -o json | ConvertFrom-Json
    if ($LASTEXITCODE -ne 0) { continue }
    $reconciled=$job.status.reconciliationStatus.lastReconciledSpec | ConvertFrom-Json
    if ($job.status.jobStatus.state -eq 'RUNNING' -and $job.status.lifecycleState -eq 'STABLE' -and [double]$reconciled.spec.taskManager.resource.cpu -eq [double]$cpu) { return }
  }
  throw "Flink did not stabilise with CPU $cpu"
}
function Invoke-Load([string]$label, [int]$count, [int]$rate) {
  $name="cost-$label-$suffix"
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
  kubectl --kubeconfig $kube -n lab6 logs "job/$name" | Out-File -Encoding utf8 "lab6\results\$label.log"
  if ($LASTEXITCODE -ne 0) { throw "Cannot collect $name logs" }
  Get-Content "lab6\results\$label.log" -Tail 1
}
try {
  foreach ($setting in @(@{cpu='1';prefix='cpu100'}, @{cpu='0.65';prefix='cpu65'})) {
    Set-Cpu $setting.cpu
    Invoke-Load "$($setting.prefix)-warm" 1000 250
    Invoke-Load "$($setting.prefix)-normal" 5000 500
    Invoke-Load "$($setting.prefix)-peak" 5000 1000
  }
} finally {
  Set-Cpu '1'
}
