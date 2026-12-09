import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from check_requirements import evaluate


class RequirementGatesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.metrics = evaluate()

    def test_variant_four_cost_efficiency_exceeds_85_percent(self):
        self.assertGreater(self.metrics["achieved_cost_efficiency"], 85)

    def test_observed_availability_meets_99_9_percent(self):
        self.assertGreaterEqual(self.metrics["system_availability"], 0.999)

    def test_measured_model_quality_is_present(self):
        self.assertLess(self.metrics["inference_p99_ms"], 50)
        self.assertLess(self.metrics["fpr"], 0.01)


if __name__ == "__main__":
    unittest.main()
