import sys
import unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
from e8.runner import main
from e8.synthetic import exercise

class E8Slot(unittest.TestCase):
    def test_dry_run_before_adapter(self):
        with patch('e8.runner.dispatch',side_effect=AssertionError), patch('pathlib.Path.mkdir',side_effect=AssertionError):
            main(['dry-run','--output','/nonexistent/g6-e8-sentinel'])

    def test_arrival_replay_regressions(self):
        self.assertEqual(exercise()['failed'],0)
