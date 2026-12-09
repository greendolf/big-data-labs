# Local ResourceManager only; no YARN worker or workload is created.
$ErrorActionPreference='Stop'
$root=Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
Set-Location $root
$name='lab6-yarn-rm'
$image='apache/hadoop:3.4.1'
$existing=docker ps -a --filter "name=^/$name`$" --format '{{.Names}}'
if ($existing -eq $name) {
  $actual=docker inspect --format '{{.Config.Image}}' $name
  if ($actual -ne $image) { throw 'Existing ResourceManager has an unexpected image.' }
  docker cp "${name}:/opt/hadoop/etc/hadoop/capacity-scheduler.xml" lab6/runtime/yarn-existing.xml
  if ($LASTEXITCODE -ne 0 -or (Get-FileHash lab6/runtime/yarn-existing.xml).Hash -ne (Get-FileHash lab6/yarn/capacity-scheduler.xml).Hash) { throw 'Existing ResourceManager has unexpected queue configuration.' }
} else {
  docker create --name $name --hostname $name --memory 700m -p 127.0.0.1:18088:8088 -e HADOOP_HEAPSIZE_MAX=384 $image yarn resourcemanager | Out-Null
  if ($LASTEXITCODE -ne 0) { throw 'Could not create ResourceManager' }
  docker cp lab6/yarn/capacity-scheduler.xml "${name}:/opt/hadoop/etc/hadoop/capacity-scheduler.xml"
  if ($LASTEXITCODE -ne 0) { throw 'Could not copy queue configuration' }
}
try {
  docker start $name | Out-Null
  if ($LASTEXITCODE -ne 0) { throw 'Could not start ResourceManager' }
  $response=$null
  for ($i=0; $i -lt 60; $i++) {
    try { $response=Invoke-RestMethod -TimeoutSec 2 'http://127.0.0.1:18088/ws/v1/cluster/scheduler'; break } catch { Start-Sleep 2 }
  }
  if ($null -eq $response) { throw 'ResourceManager API unavailable' }
  $response | ConvertTo-Json -Depth 40 | Out-File -Encoding utf8 lab6/results/yarn-scheduler.json
  $expected=@{default=10; etl=60; ml=30}
  foreach ($queue in $response.scheduler.schedulerInfo.queues.queue) {
    if (-not $expected.ContainsKey($queue.queueName) -or [math]::Abs($queue.capacity-$expected[$queue.queueName]) -gt 0.01 -or $queue.state -ne 'RUNNING') { throw "Unexpected queue: $($queue.queueName)" }
    $expected.Remove($queue.queueName)
  }
  if ($expected.Count -ne 0) { throw 'Some expected queues are missing' }
  Write-Host 'YARN queues verified: default 10%, etl 60%, ml 30%.'
} finally {
  docker stop --timeout 5 $name | Out-Null
}
