#!/usr/bin/env bash
set -euo pipefail

cd /workspace
mkdir -p /runtime

# Keep a host-usable kubeconfig and a second one addressed through the Compose network.
docker exec lab6-k3s cat /etc/rancher/k3s/k3s.yaml > /runtime/kubeconfig.yaml
sed -i 's#https://127.0.0.1:6443#https://127.0.0.1:27681#' /runtime/kubeconfig.yaml
cp /runtime/kubeconfig.yaml /runtime/kubeconfig-internal.yaml
sed -i 's#https://127.0.0.1:27681#https://k3s:6443#' /runtime/kubeconfig-internal.yaml
sed -i '/certificate-authority-data:/d' /runtime/kubeconfig-internal.yaml
awk '/server: https:\/\/k3s:6443/ {print; print "    insecure-skip-tls-verify: true"; next} {print}' \
  /runtime/kubeconfig-internal.yaml > /runtime/kubeconfig-internal.yaml.tmp
mv /runtime/kubeconfig-internal.yaml.tmp /runtime/kubeconfig-internal.yaml
export KUBECONFIG=/runtime/kubeconfig-internal.yaml

for _ in $(seq 1 90); do
  if kubectl get nodes >/dev/null 2>&1; then break; fi
  sleep 2
done
kubectl wait --for=condition=Ready node --all --timeout=30s

ensure_image() {
  local host_image="$1" nested_image="$2" build_kind="$3"
  if docker image inspect "$host_image" >/dev/null 2>&1; then :
  elif [[ "$build_kind" == flink ]]; then docker build -t "$host_image" lab5/flink
  elif [[ "$build_kind" == spark ]]; then docker build -t "$host_image" lab5
  elif [[ "$build_kind" == runner ]]; then docker build -f lab6/runner/Dockerfile -t "$host_image" .
  elif [[ "$build_kind" == model ]]; then docker build -f lab6/model-server/Dockerfile -t "$host_image" .
  else docker pull "$host_image"; fi
  if ! docker exec lab6-k3s ctr --address /run/k3s/containerd/containerd.sock -n k8s.io images list -q | grep -Fxq "$nested_image"; then
    docker image save "$host_image" | docker exec -i lab6-k3s ctr --address /run/k3s/containerd/containerd.sock -n k8s.io images import --all-platforms -
  fi
}

ensure_image lab5-flink:latest docker.io/library/lab5-flink:latest flink
ensure_image lab5-spark:latest docker.io/library/lab5-spark:latest spark
ensure_image lab6-runner:2 docker.io/library/lab6-runner:2 runner
ensure_image lab6-model-server:1 docker.io/library/lab6-model-server:1 model

helm_bin=/usr/bin/helm
mkdir -p /runtime/helm-config /runtime/helm-cache /runtime/helm-data
export HELM_CONFIG_HOME=/runtime/helm-config
export HELM_CACHE_HOME=/runtime/helm-cache
export HELM_DATA_HOME=/runtime/helm-data

if [[ ! -s /runtime/flink-operator.tgz ]]; then
  curl -fsSL https://archive.apache.org/dist/flink/flink-kubernetes-operator-1.10.0/flink-kubernetes-operator-1.10.0-helm.tgz -o /runtime/flink-operator.tgz
fi
if [[ ! -s /runtime/spark-operator-2.2.0.tgz ]]; then
  "$helm_bin" pull spark-operator --repo https://kubeflow.github.io/spark-operator --version 2.2.0 --destination /runtime
fi
if [[ ! -s /runtime/keda-2.16.1.tgz ]]; then
  "$helm_bin" pull keda --repo https://kedacore.github.io/charts --version 2.16.1 --destination /runtime
fi

"$helm_bin" upgrade --install lab6-flink-operator /runtime/flink-operator.tgz -n lab6 --create-namespace -f lab6/k8s/flink-operator-values.yaml --wait --timeout 5m
"$helm_bin" upgrade --install lab6-spark-operator /runtime/spark-operator-2.2.0.tgz -n lab6 -f lab6/k8s/spark-operator-values.yaml --wait --timeout 8m
"$helm_bin" upgrade --install lab6-keda /runtime/keda-2.16.1.tgz -n lab6 --set prometheus.metricServer.enabled=false --wait --timeout 8m

kubectl apply -f lab6/k8s/dependencies.yaml
for service in redis kafka; do kubectl -n lab6 rollout status "statefulset/$service" --timeout=180s; done
if ! kubectl -n lab6 exec kafka-0 -- rpk topic describe lab5-fast-v1 >/dev/null 2>&1; then
  kubectl -n lab6 exec kafka-0 -- rpk topic create lab5-fast-v1 --partitions 1 --replicas 1
fi
kubectl apply -f lab6/k8s/metrics-services.yaml
kubectl apply -f lab6/k8s/flink-deployment.yaml
kubectl apply -f lab6/k8s/headlamp.yaml
kubectl -n lab6 rollout status deployment/headlamp --timeout=180s
kubectl -n lab6 rollout status deployment/flink-kubernetes-operator --timeout=180s
kubectl -n lab6 wait --for=jsonpath='{.status.jobStatus.state}'=RUNNING flinkdeployment/fraud-stream --timeout=300s
kubectl apply -f lab6/k8s/load-generator.yaml

redis_ip=$(kubectl -n lab6 get svc redis -o jsonpath='{.spec.clusterIP}')
jm_ip=$(kubectl -n lab6 get svc flink-jm-metrics -o jsonpath='{.spec.clusterIP}')
tm_ip=$(kubectl -n lab6 get svc flink-tm-metrics -o jsonpath='{.spec.clusterIP}')
printf '%s\n' "$redis_ip" > /runtime/redis-ip
cat > /runtime/prometheus.yml <<EOF
global:
  scrape_interval: 5s
  evaluation_interval: 5s
rule_files: [/etc/prometheus/lab6-alerts.yml]
scrape_configs:
  - job_name: flink-jobmanager
    static_configs: [{targets: ['$jm_ip:9250']}]
  - job_name: flink-taskmanager
    static_configs: [{targets: ['$tm_ip:9250']}]
  - job_name: lab6-monitor
    static_configs: [{targets: ['127.0.0.1:8000']}]
  - job_name: node-exporter
    static_configs: [{targets: ['127.0.0.1:9100']}]
EOF

echo 'Lab 6 is ready: Flink http://127.0.0.1:18081, Headlamp http://127.0.0.1:14466, Grafana http://127.0.0.1:13000, Prometheus http://127.0.0.1:19090.'
