"""Assess variant 4 measurements without treating end-to-end delay as inference."""
import argparse
import json
import math
from pathlib import Path


def assess(m, *, inference=None, inference_limit_ms=50, efficiency_min=85, fpr_max=0.01):
    n = int(m['count'])
    actual = float(m['actual_completion_seconds'])
    ideal = float(m['ideal_paced_seconds'])
    rate = float(m['rate_per_second'])
    if n <= 1 or not all(math.isfinite(x) and x > 0 for x in (actual, ideal, rate)):
        raise ValueError('invalid workload/timing')
    if abs((n - 1) / rate - ideal) > 0.0011:
        raise ValueError('ideal time differs from configured input schedule')
    efficiency = 100 * ideal / actual
    fpr = m.get('fpr')
    fpr_ok = None if fpr is None else math.isfinite(float(fpr)) and 0 <= float(fpr) < fpr_max
    inference_ok = None
    if inference is not None:
        if inference.get('run_id') != m.get('run_id') or int(inference['count']) != n:
            raise ValueError('inference metrics do not match workload')
        p99 = float(inference['p99_ms'])
        inference_ok = int(inference['missing']) == 0 and math.isfinite(p99) and 0 <= p99 < inference_limit_ms
    return {'loss_free': int(m['unique_results']) == n and int(m['missing']) == 0,
            'inference_ok': inference_ok, 'fpr_ok': fpr_ok,
            'efficiency_ok': efficiency > efficiency_min,
            'timing_efficiency_percent': efficiency, 'end_to_end_p99_ms': float(m['p99_ms']),
            'availability_ok': None,
            'scope': 'local workload only; paced timing ratio is not financial cost; long-term availability is not established'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('path', type=Path)
    parser.add_argument('--inference-file', type=Path)
    args = parser.parse_args()
    lines = args.path.read_text(encoding='utf-8-sig').splitlines()
    measurement = json.loads(next(line for line in reversed(lines) if line.lstrip().startswith('{')))
    inference = json.loads(args.inference_file.read_text(encoding='utf-8-sig')) if args.inference_file else None
    result = assess(measurement, inference=inference)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    gates = [result[k] for k in ('loss_free', 'inference_ok', 'fpr_ok', 'efficiency_ok')]
    # Exit 2 means insufficient measurements, not a passed result.
    raise SystemExit(2 if any(x is None for x in gates) else 0 if all(gates) else 1)


if __name__ == '__main__':
    main()
