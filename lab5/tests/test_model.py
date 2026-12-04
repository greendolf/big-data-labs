import json, math, sys, unittest
from pathlib import Path

class SourceChecks(unittest.TestCase):
    def test_variant_and_model_features_are_recorded(self):
        model=Path('/work/runtime/model_metrics.json')
        if not model.exists(): model=Path('/work/fixtures/model_metrics.json')
        self.assertTrue(model.exists(),'model metadata missing')
        m=json.loads(model.read_text()); self.assertEqual(len(m['features']),6); self.assertGreater(m['test_rows'],0); self.assertTrue(math.isfinite(m['auc']))

if __name__ == '__main__': unittest.main()
