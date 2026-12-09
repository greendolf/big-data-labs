"""Compare a transparent resource-time proxy, not real provider bills."""
import json
from pathlib import Path

results = Path(__file__).resolve().parents[1] / 'results'
def load(name):
    lines = (results / (name + '.log')).read_text(encoding='utf-8-sig').splitlines()
    return json.loads(next(line for line in reversed(lines) if line.startswith('{')))

comparisons = []
for workload in ('normal', 'peak'):
    baseline = load('cpu100-' + workload)
    optimized = load('cpu65-' + workload)
    candidate = load('candidate-' + workload)
    # JobManager is fixed at 0.5 requested vCPU; compare its share plus the
    # TaskManager only, over the same paced batch. Redis, broker, operators,
    # memory, storage, network and cloud tariffs are excluded.
    base_vcpu_seconds = 1.5 * baseline['actual_completion_seconds']
    trial_vcpu_seconds = 1.15 * optimized['actual_completion_seconds']
    comparisons.append({'workload': workload, 'baseline_vcpu_seconds': round(base_vcpu_seconds, 4),
                        'trial_vcpu_seconds': round(trial_vcpu_seconds, 4),
                        'proxy_reduction_percent': round(100 * (1 - trial_vcpu_seconds/base_vcpu_seconds), 2),
                        'baseline_p99_ms': baseline['p99_ms'], 'trial_p99_ms': optimized['p99_ms'],
                        'candidate_vcpu_seconds': round(1.15 * candidate['actual_completion_seconds'], 4),
                        'candidate_proxy_reduction_percent': round(100 * (1 - 1.15 * candidate['actual_completion_seconds']/base_vcpu_seconds), 2),
                        'candidate_p99_ms': candidate['p99_ms'],
                        'baseline_missing': baseline['missing'], 'trial_missing': optimized['missing']})
print(json.dumps({'scope': 'requested vCPU-seconds for Flink JobManager and TaskManager over a paced batch; excludes other resources and provider tariffs',
                  'note': 'one run per setting; timing and processing latency differ, not a financial bill or SLA proof',
                  'comparisons': comparisons}, indent=2))
