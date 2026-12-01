import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"experiments"))


class E10Tests(unittest.TestCase):
    def test_dry_run_before_adapter(self):
        code = """
import runpy, sys
def check(event,args):
    if event=='open' and any(s in str(args[0]) for s in ('/results/','/data/raw/','/data/restricted/','.npz','.joblib')):
        raise AssertionError('unexpected transaction read')
    if event.startswith(('socket.','subprocess.','os.system','os.fork','os.spawn')):
        raise AssertionError('unexpected job or connection')
sys.addaudithook(check)
sys.argv=['e10','dry-run']
runpy.run_module('e10.runner',run_name='__main__')
assert 'numpy' not in sys.modules and 'e8.data' not in sys.modules
"""
        proc = subprocess.run([sys.executable,"-B","-c",code],cwd=ROOT,
                              env=dict(os.environ,PYTHONPATH=str(ROOT/"experiments")),capture_output=True,text=True)
        self.assertEqual(proc.returncode,0,proc.stderr)
        self.assertIn('"transaction_reads": 0',proc.stdout)

    def test_recovery_and_clock(self):
        from e10.synthetic import exercise
        result = exercise()
        self.assertEqual(result["failed"],0)
        self.assertGreaterEqual(result["passed"],24)

    def test_distributed_call_counts_and_policy_comparison(self):
        import json
        from e10.runner import bindings

        for stage in ("freeze", "systems", "verify"):
            self.assertIn("docs/E10_PROTOCOL_KO.md", bindings(stage))
        with (ROOT / "evidence/review-policy-results.json").open() as stream:
            studies = json.load(stream)["studies"]
        study = studies["E10"]
        comparison = study["contrasts"]["R-C"]["pooled"]
        self.assertEqual((comparison["delta_reviews"], comparison["delta_tp"]), (64, 18))
        self.assertLess(comparison["intervals"]["3"][0], 0)
        for window in study["contrasts"]["R-H"].values():
            self.assertEqual((window["added_reviews"], window["displaced_reviews"]), (0, 0))
        eng = study["engineering"]
        self.assertEqual(sum(eng["reference_probability_calls"].values()) - eng["lightweight_probability_calls"], eng["saved_calls"])
        self.assertEqual((eng["rows_with_warmup"], eng["mismatches"], eng["saved_calls"]), (137106, 0, 894))
        recovery = study["recovery"]
        self.assertEqual((recovery["candidates"], recovery["additional_calls"], recovery["approved"]), (302, 604, 0))
