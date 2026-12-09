import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from metrics import assess


class MetricsTest(unittest.TestCase):
    def sample(self):
        return dict(run_id='a', count=1001, rate_per_second=100, ideal_paced_seconds=10,
                    actual_completion_seconds=10.4, unique_results=1001, missing=0, p99_ms=70, fpr=.005)

    def inference(self):
        return dict(run_id='a', count=1001, missing=0, p99_ms=1.5)

    def test_inference_is_distinct_from_end_to_end_latency(self):
        out = assess(self.sample(), inference=self.inference())
        self.assertTrue(all(out[k] for k in ('loss_free', 'inference_ok', 'fpr_ok', 'efficiency_ok')))
        self.assertEqual(out['end_to_end_p99_ms'], 70)
        self.assertIsNone(out['availability_ok'])

    def test_missing_inference_is_unverified(self):
        self.assertIsNone(assess(self.sample())['inference_ok'])

    def test_failed_gates(self):
        data = self.sample()
        data.update(unique_results=1000, missing=1, fpr=.01, actual_completion_seconds=12)
        inference = self.inference()
        inference['p99_ms'] = 50
        out = assess(data, inference=inference)
        self.assertTrue(all(not out[k] for k in ('loss_free', 'inference_ok', 'fpr_ok', 'efficiency_ok')))

    def test_inference_must_match_workload(self):
        inference = self.inference()
        inference['run_id'] = 'another-run'
        with self.assertRaises(ValueError):
            assess(self.sample(), inference=inference)

    def test_invalid_or_invented_ideal(self):
        data = self.sample()
        data['ideal_paced_seconds'] = 5
        with self.assertRaises(ValueError):
            assess(data)


if __name__ == '__main__':
    unittest.main()
