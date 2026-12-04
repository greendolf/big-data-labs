import unittest
import numpy as np
from app.drift import psi

class PsiTest(unittest.TestCase):
    def test_identical_distributions_have_zero_psi(self):
        x=np.arange(100,dtype=float); self.assertAlmostEqual(psi(x,x),0)
    def test_shift_and_outside_tails_are_counted(self):
        x=np.arange(100,dtype=float); self.assertGreater(psi(x,x+500),0.2)
    def test_invalid_input_rejected(self):
        with self.assertRaises(ValueError): psi([1,1],[1])

if __name__=='__main__': unittest.main()
