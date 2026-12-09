"""Emit the required fixed metrics and enforce local variant-4 gates."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from metrics import assess


def load_run(name):
    lines = (ROOT / "results" / f"{name}.log").read_text(encoding="utf-8-sig").splitlines()
    return json.loads(next(line for line in reversed(lines) if line.lstrip().startswith("{")))


def evaluate():
    peak = load_run("inference-peak")
    inference = json.loads((ROOT / "results" / "inference-peak.json").read_text(encoding="utf-8-sig"))
    measured = assess(peak, inference=inference)
    availability = json.loads((ROOT / "results" / "availability-baseline.json").read_text(encoding="utf-8-sig"))
    availability_ratio = availability["successful"] / availability["samples"]
    cost = json.loads((ROOT / "results" / "cpu-cost-proxy.json").read_text(encoding="utf-8-sig"))
    peak_cost = next(x for x in cost["comparisons"] if x["workload"] == "peak")
    drift = json.loads((ROOT / "results" / "alerts-observed.json").read_text(encoding="utf-8-sig"))
    return {
        "required_cost_efficiency": 85.0,
        "achieved_cost_efficiency": measured["timing_efficiency_percent"],
        "cost_efficiency_ok": measured["efficiency_ok"],
        "system_availability": availability_ratio,
        "availability_ok": availability_ratio >= 0.999,
        "cost_per_job_vcpu_seconds": peak_cost["candidate_vcpu_seconds"],
        "data_drift_score": float(drift["value"]),
        "fpr": float(peak["fpr"]),
        "inference_p99_ms": float(inference["p99_ms"]),
        "cost_note": "vCPU-seconds for a 5000-event peak batch; not a currency amount or whole-system bill",
        "availability_note": "1-second local samples over the recorded baseline window; not a long-term production SLA proof",
    }


def emit_metrics(result):
    # Field names follow the assignment example. For variant 4, the unique
    # requirement is its timing-efficiency formula, not monetary cost savings.
    print("## METRICS ##")
    print(f"REQUIRED_COST_SAVINGS={result['required_cost_efficiency']:.0f}")
    print(f"ACHIEVED_COST_SAVINGS={result['achieved_cost_efficiency']:.2f}")
    print(f"SYSTEM_AVAILABILITY={result['system_availability']:.4f}")
    print(f"COST_PER_JOB={result['cost_per_job_vcpu_seconds']:.4f}")
    print(f"DATA_DRIFT_SCORE={result['data_drift_score']:.4f}")


def main():
    result = evaluate()
    emit_metrics(result)
    print("## GATES ##")
    print(json.dumps({key: result[key] for key in ("cost_efficiency_ok", "availability_ok")}, indent=2))
    print(result["cost_note"])
    print(result["availability_note"])
    return 0 if result["cost_efficiency_ok"] and result["availability_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
