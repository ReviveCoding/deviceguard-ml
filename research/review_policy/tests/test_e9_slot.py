import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
from e9.synthetic import exercise


class SlotValueE9(unittest.TestCase):
    def test_historical_policy_contract_on_synthetic_stream(self):
        self.assertEqual(exercise()['failed'],0)
