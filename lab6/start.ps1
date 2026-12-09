# Bootstrap the isolated Lab 6 cluster without changing the default kubeconfig.
param([switch]$SkipMonitoring)
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
New-Item -ItemType Directory -Force lab6\runtime,lab6\tools | Out-Null
function Check-Exit($step) { if ($LASTEXITCODE -ne 0) { throw "$step failed: exit $LASTEXITCODE" } }
$nodeImage = 'rancher/k3s:v1.30.6-k3s1'
$nodeExists = docker ps -a --filter 'name=^/lab6-k3s$' --format '{{.Names}}'
if ($nodeExists -eq 'lab6-k3s') {
    $existingImage = docker inspect --format '{{.Config.Image}}' lab6-k3s
    if ($existingImage -ne $nodeImage) { throw 'Existing lab6-k3s container uses an unexpected image; refusing to alter it.' }
    $state = docker inspect --format '{{.State.Running}}' lab6-k3s
    if ($state -ne 'true') { docker start lab6-k3s | Out-Null; Check-Exit 'docker start lab6-k3s' }
} else {
    docker run -d --name lab6-k3s --hostname lab6-k3s --privileged --memory 3500m -p 127.0.0.1:27681:6443 --tmpfs /run --tmpfs /var/run -v lab6-k3s-data:/var/lib/rancher/k3s $nodeImage server --disable traefik --disable servicelb --tls-san 127.0.0.1 --write-kubeconfig-mode 644 | Out-Null
    Check-Exit 'docker run k3s'
}
$kube='lab6\runtime\kubeconfig.yaml'
$ready=$false
for ($i=0; $i -lt 90; $i++) {
    docker cp lab6-k3s:/etc/rancher/k3s/k3s.yaml $kube 2>$null
    if ($LASTEXITCODE -eq 0) {
        (Get-Content $kube -Raw).Replace('https://127.0.0.1:6443','https://127.0.0.1:27681') | Set-Content -Encoding utf8 $kube
        kubectl --kubeconfig $kube get nodes 2>$null | Out-Null
        if ($LASTEXITCODE -eq 0) { $ready=$true; break }
    }
    Start-Sleep -Seconds 2
}
if (-not $ready) { throw 'Kubernetes API did not become ready in 180 seconds.' }
$helm='lab6\tools\helm.exe'
if (-not (Test-Path $helm)) {
    Invoke-WebRequest 'https://get.helm.sh/helm-v3.16.4-windows-amd64.zip' -OutFile lab6\runtime\helm.zip
    Expand-Archive -LiteralPath lab6\runtime\helm.zip -DestinationPath lab6\runtime\helm -Force
    Copy-Item lab6\runtime\helm\windows-amd64\helm.exe $helm
}
$chart='lab6\runtime\flink-operator.tgz'
if (-not (Test-Path $chart)) { Invoke-WebRequest 'https://archive.apache.org/dist/flink/flink-kubernetes-operator-1.10.0/flink-kubernetes-operator-1.10.0-helm.tgz' -OutFile $chart }
$env:HELM_CONFIG_HOME=(Resolve-Path lab6\runtime).Path+'\helm-config'
$env:HELM_CACHE_HOME=(Resolve-Path lab6\runtime).Path+'\helm-cache'
$env:HELM_DATA_HOME=(Resolve-Path lab6\runtime).Path+'\helm-data'
& $helm upgrade --install lab6-flink-operator $chart --namespace lab6 --create-namespace --kubeconfig $kube -f lab6\k8s\flink-operator-values.yaml --wait --timeout 5m
Check-Exit 'install Flink Operator'
$sparkChart='lab6\runtime\spark-operator-2.2.0.tgz'
if (-not (Test-Path $sparkChart)) {
    & $helm pull spark-operator --repo https://kubeflow.github.io/spark-operator --version 2.2.0 --destination lab6\runtime
    Check-Exit 'download Spark Operator chart'
}
& $helm upgrade --install lab6-spark-operator $sparkChart --namespace lab6 --kubeconfig $kube -f lab6\k8s\spark-operator-values.yaml --wait --timeout 8m
Check-Exit 'install Spark Operator'
$kedaChart='lab6\runtime\keda-2.16.1.tgz'
if (-not (Test-Path $kedaChart)) {
    & $helm pull keda --repo https://kedacore.github.io/charts --version 2.16.1 --destination lab6\runtime
    Check-Exit 'download KEDA chart'
}
& $helm upgrade --install lab6-keda $kedaChart --namespace lab6 --kubeconfig $kube --set prometheus.metricServer.enabled=false --wait --timeout 8m
Check-Exit 'install KEDA'
# Import only images absent from the isolated k3s containerd.
$images=@(
  @{host='lab5-flink:latest'; nested='docker.io/library/lab5-flink:latest'; build='flink'},
  @{host='redis:7.4-alpine'; nested='docker.io/library/redis:7.4-alpine'; build='pull'},
  @{host='redpandadata/redpanda:v24.3.8'; nested='docker.io/redpandadata/redpanda:v24.3.8'; build='pull'},
  @{host='lab6-runner:2'; nested='docker.io/library/lab6-runner:2'; build='runner'},
  @{host='lab5-spark:latest'; nested='docker.io/library/lab5-spark:latest'; build='spark'}
)
foreach ($img in $images) {
    $nestedImages = docker exec lab6-k3s ctr --address /run/k3s/containerd/containerd.sock -n k8s.io images list -q
    if ($nestedImages -contains $img.nested) { continue }
    docker image inspect $img.host *> $null
    if ($LASTEXITCODE -ne 0) {
        if ($img.build -eq 'flink') { docker build -t $img.host lab5/flink }
        elseif ($img.build -eq 'runner') { docker build -f lab6/runner/Dockerfile -t $img.host . }
        elseif ($img.build -eq 'spark') { docker build -t $img.host lab5 }
        else { docker pull $img.host }
        Check-Exit "obtain $($img.host)"
    }
    # The image names are fixed constants above; cmd provides a binary-safe pipe.
    cmd.exe /c "docker image save --platform linux/amd64 $($img.host) | docker exec -i lab6-k3s ctr --address /run/k3s/containerd/containerd.sock -n k8s.io images import --all-platforms -"
    Check-Exit "import $($img.host)"
}
kubectl --kubeconfig $kube apply -f lab6\k8s\dependencies.yaml
Check-Exit 'dependencies'
foreach ($service in @('redis','kafka')) { kubectl --kubeconfig $kube -n lab6 rollout status "statefulset/$service" --timeout=180s; Check-Exit "wait $service" }
kubectl --kubeconfig $kube -n lab6 exec kafka-0 -- rpk topic describe lab5-fast-v1 *> $null
if ($LASTEXITCODE -ne 0) { kubectl --kubeconfig $kube -n lab6 exec kafka-0 -- rpk topic create lab5-fast-v1 --partitions 1 --replicas 1; Check-Exit 'create topic' }
kubectl --kubeconfig $kube apply -f lab6\k8s\metrics-services.yaml
Check-Exit 'metric services'
kubectl --kubeconfig $kube apply -f lab6\k8s\flink-deployment.yaml
Check-Exit 'deploy Flink'
Write-Host 'Cluster installed. Wait for Flink RUNNING with: kubectl --kubeconfig lab6\runtime\kubeconfig.yaml -n lab6 get flinkdeployment'
Write-Host 'Use lab6/k8s/benchmark.yaml to run a controlled load after warmup.'
if (-not $SkipMonitoring) {
    foreach ($image in @('prom/prometheus:v2.55.1','grafana/grafana:11.3.1')) {
        docker image inspect $image *> $null
        if ($LASTEXITCODE -ne 0) { docker pull $image; Check-Exit "pull $image" }
    }
    & powershell -NoProfile -ExecutionPolicy Bypass -File lab6\start-monitoring.ps1
    Check-Exit 'start monitoring'
}
