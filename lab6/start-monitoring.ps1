# Start the lab-only monitoring stack using already present Lab 5 images.
$ErrorActionPreference='Stop'
$root=Split-Path $PSScriptRoot -Parent
Set-Location $root
$kube='lab6\runtime\kubeconfig.yaml'
function Check-Exit($step) { if ($LASTEXITCODE -ne 0) { throw "$step failed: $LASTEXITCODE" } }
$redisIp = kubectl --kubeconfig $kube -n lab6 get svc redis -o jsonpath='{.spec.clusterIP}'; Check-Exit 'Redis service'
$jmIp = kubectl --kubeconfig $kube -n lab6 get svc flink-jm-metrics -o jsonpath='{.spec.clusterIP}'; Check-Exit 'JobManager metrics service'
$tmIp = kubectl --kubeconfig $kube -n lab6 get svc flink-tm-metrics -o jsonpath='{.spec.clusterIP}'; Check-Exit 'TaskManager metrics service'
$nodeIp = docker inspect --format '{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}' lab6-k3s; Check-Exit 'cluster container'
@"
global:
  scrape_interval: 5s
  evaluation_interval: 5s
rule_files: [/etc/prometheus/lab6-alerts.yml]
scrape_configs:
  - job_name: flink-jobmanager
    static_configs: [{targets: ['$($jmIp):9250']}]
  - job_name: flink-taskmanager
    static_configs: [{targets: ['$($tmIp):9250']}]
  - job_name: lab6-monitor
    static_configs: [{targets: ['127.0.0.1:8000']}]
"@ | Set-Content -Encoding utf8 lab6\runtime\prometheus.yml
# Do not replace containers with these names: they may have been modified by the user.
$names=@('lab6-monitor','lab6-prometheus','lab6-grafana','lab6-monitor-proxy')
$existing=@(docker ps -a --format '{{.Names}}')
$present=@($names | Where-Object { $existing -contains $_ })
if ($present.Count -gt 0) {
 if ($present.Count -ne $names.Count) { throw 'Only some lab6 monitoring containers exist; inspect them before continuing.' }
 $expectedImages=@{'lab6-monitor'='lab5-spark:latest'; 'lab6-prometheus'='prom/prometheus:v2.55.1'; 'lab6-grafana'='grafana/grafana:11.3.1'; 'lab6-monitor-proxy'='lab6-runner:2'}
 foreach ($name in $names) {
   $actualImage=docker inspect --format '{{.Config.Image}}' $name; Check-Exit "inspect $name"
   if ($actualImage -ne $expectedImages[$name] -and -not ($name -eq 'lab6-monitor-proxy' -and $actualImage -eq 'lab6-runner:1')) { throw "Unexpected image for $name; inspect it before continuing." }
 }
 $monitorEnv=@(docker inspect --format '{{range .Config.Env}}{{println .}}{{end}}' lab6-monitor)
 $proxyEnv=@(docker inspect --format '{{range .Config.Env}}{{println .}}{{end}}' lab6-monitor-proxy)
 if ($monitorEnv -notcontains "REDIS_HOST=$redisIp" -or $proxyEnv -notcontains "NODE_IP=$nodeIp") { throw 'Existing monitor or proxy points to an old address; inspect before replacing it.' }
 docker cp lab6-prometheus:/etc/prometheus/lab6.yml lab6/runtime/prometheus-existing.yml; Check-Exit 'inspect Prometheus config'
 $promConfig=Get-Content lab6/runtime/prometheus-existing.yml -Raw
 if (-not $promConfig.Contains("$($jmIp):9250") -or -not $promConfig.Contains("$($tmIp):9250")) { throw 'Existing Prometheus points to old addresses; inspect before replacing it.' }
 foreach ($name in $names) { docker start $name | Out-Null; Check-Exit "start $name" }
 Write-Host 'Existing monitoring containers started. Grafana: http://127.0.0.1:13000/ ; Prometheus: http://127.0.0.1:19090/'
 return
}
docker create --name lab6-monitor --network container:lab6-k3s --env "REDIS_HOST=$redisIp" lab5-spark:latest python3 /work/app/lab6_monitor.py | Out-Null; Check-Exit 'create monitor'
docker cp lab6/monitoring/monitor.py lab6-monitor:/work/app/lab6_monitor.py; Check-Exit 'copy monitor'
docker start lab6-monitor | Out-Null; Check-Exit 'start monitor'
docker create --name lab6-prometheus --network container:lab6-k3s prom/prometheus:v2.55.1 --config.file=/etc/prometheus/lab6.yml --storage.tsdb.path=/prometheus | Out-Null; Check-Exit 'create Prometheus'
docker cp lab6/runtime/prometheus.yml lab6-prometheus:/etc/prometheus/lab6.yml; Check-Exit 'copy Prometheus config'
docker cp lab6/monitoring/alerts.yml lab6-prometheus:/etc/prometheus/lab6-alerts.yml; Check-Exit 'copy alerts'
docker start lab6-prometheus | Out-Null; Check-Exit 'start Prometheus'
docker create --name lab6-grafana --network container:lab6-k3s --env GF_AUTH_ANONYMOUS_ENABLED=true --env GF_AUTH_ANONYMOUS_ORG_ROLE=Viewer grafana/grafana:11.3.1 | Out-Null; Check-Exit 'create Grafana'
docker cp lab6/monitoring/grafana/. lab6-grafana:/etc/grafana/provisioning/; Check-Exit 'copy Grafana config'
docker start lab6-grafana | Out-Null; Check-Exit 'start Grafana'
docker create --name lab6-monitor-proxy -p 127.0.0.1:13000:3000 -p 127.0.0.1:19090:9090 --env "NODE_IP=$nodeIp" --entrypoint python lab6-runner:2 /work/proxy.py | Out-Null; Check-Exit 'create monitoring proxy'
docker cp lab6/monitoring/proxy.py lab6-monitor-proxy:/work/proxy.py; Check-Exit 'copy proxy'
docker start lab6-monitor-proxy | Out-Null; Check-Exit 'start proxy'
Write-Host 'Grafana: http://127.0.0.1:13000/ ; Prometheus: http://127.0.0.1:19090/'
