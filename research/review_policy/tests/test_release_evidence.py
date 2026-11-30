"""Check the distributed evidence and source bindings without historical transactions."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from e7.isolation import isolation
from e7.storage import git_revision, source_manifest
from e8.runner import sources


class ReleaseEvidence(unittest.TestCase):
    def test_aggregate_benefits_match_the_policy_decisions(self):
        saved = json.loads((ROOT / "evidence/review-policy-results.json").read_text())
        for code, study in saved["studies"].items():
            if "seven_days" in study:
                groups = [study["seven_days"]]
                self.assertIsNone(study["thirty_days"]["recipe"])
                self.assertEqual(sum(study["thirty_days"]["mature_role_rows"]), 0)
            else:
                groups = study["contrasts"].values()
            for windows in groups:
                with self.subTest(study=code):
                    self.assertEqual(set(windows), {"dev", "final", "pooled"})
                    for name, window in windows.items():
                        baseline = window.get("C", window.get("reference"))
                        candidate = window["candidate"]
                        n = baseline["N"]
                        self.assertEqual(n, 118108 if name == "pooled" else 59054)
                        self.assertEqual(candidate["N"], n)
                        benefit = (baseline["FP"] - candidate["FP"]
                                   + 5 * (baseline["FN"] - candidate["FN"]))
                        self.assertAlmostEqual(window["U"], 1000 * benefit / n)
        self.assertEqual(saved["decision"], "retain_C")
        self.assertEqual(saved["independent_population_rows"], 0)

    def test_protocol_sources_are_present(self):
        for manifest, expected in ((source_manifest(), "docs/E7_PROTOCOL_EN.md"),
                                   (sources(), "docs/SLOT_VALUE.md")):
            self.assertRegex(manifest[expected], r"^[0-9a-f]{64}$")

    def test_offline_outputs_stay_outside_a_source_checkout_under_temp(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            checkout = base / "source" / "review_policy"
            checkout.mkdir(parents=True)
            with patch("e7.isolation.ROOT", checkout):
                for output in (checkout, checkout / "outputs", checkout.parent):
                    with self.subTest(output=output), self.assertRaises(ValueError), isolation(output):
                        pass
                with isolation(base / "synthetic-output"):
                    pass

    def test_nested_and_linked_checkouts_resolve_packed_and_detached_heads(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            common = base / ".git"
            common.mkdir()
            deep = base / "research" / "study"
            deep.mkdir(parents=True)
            ref = "refs/heads/main"
            commit = "a" * 40
            (common / "HEAD").write_text("ref: " + ref)
            (common / "packed-refs").write_text(commit + " " + ref + "\n")
            self.assertEqual(git_revision(deep), (commit, ref))
            work = base / "work"
            work.mkdir()
            private = common / "worktrees" / "test"
            private.mkdir(parents=True)
            (work / ".git").write_text("gitdir: ../.git/worktrees/test\n")
            (private / "commondir").write_text("../..\n")
            (private / "HEAD").write_text("ref: " + ref + "\n")
            self.assertEqual(git_revision(work), (commit, ref))
            (private / "HEAD").write_text(commit + "\n")
            self.assertEqual(git_revision(work), (commit, None))
