"""PASS 2 regressions on fabricated arrivals and local reference fixtures."""
import json
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "experiments"))
import review_routing as review
import review_coreml as parity
import e6


class RoutingTests(unittest.TestCase):
    def test_midnight_prefix_and_call_budget(self):
        clock = json.loads((review.ROUTING / "freeze.json").read_text())["clock"]
        t = np.arange(16) + 86390
        t[9] = 86399
        ids = np.arange(16)
        local = np.zeros(16, bool)
        signal = np.full(16, -1.)
        def run(times, forced=True):
            n = len(times)
            return review.causal_replay(times, ids[:n], local[:n], ~local[:n],
                                        signal[:n], 0., clock, forced)
        before = run(t)
        t[9] = 86400
        after = run(t)
        self.assertEqual(np.flatnonzero(after["event"]).tolist(), [9])
        for key in before:
            np.testing.assert_array_equal(before[key][:9], after[key][:9])
            np.testing.assert_array_equal(run(t[:9])[key], after[key][:9])
        self.assertFalse(run(t, False)["event"].any())
        signal[5:10] = 1
        self.assertEqual(np.flatnonzero(run(t)["event"]).tolist(), [5])

    def test_e4_dispatch_adapter_on_small_window(self):
        clock = json.loads((review.ROUTING / "freeze.json").read_text())["clock"]
        ends = dict(VALIDATION=2, CALIBRATION=4, POLICY=7, CANDIDATE_SELECTION=10)
        times = np.arange(20) + 86381
        data = (None, np.zeros(20), times, np.arange(20), ends, None, {"clock":clock})
        stored = {"training_interval":[2,4], "legacy_threshold":.5, "risk_bin_edges_logit":[0],
                  "value_tables":{"current14":{"values":[-1,-1]}}, "selector_ms":{"p50":0}}
        loaded = data, {"evaluation":{"profile":{}, "routing_ms":{}}}, np.full(20, -2.)
        modules = {"evaluate": SimpleNamespace(get_clock=lambda *args:(clock,0.)),
                   "core": SimpleNamespace(FLOOR=float(np.log(.2)))}
        with tempfile.TemporaryDirectory() as temp, patch.dict(sys.modules, modules), \
             patch.object(review, "e4_inputs", return_value=loaded), \
             patch.object(review, "published_json", return_value=stored):
            path = Path(temp) / "e3_history"
            path.mkdir()
            np.savez(path / "scores.npz", current14=np.ones(20), ova=np.zeros(20))
            for selector, expected in (("existing",1), ("value",1), ("selective",0)):
                report = review.e4_dispatch(Path(temp), "final", selector, "current14", "measured50")
                self.assertEqual((report["arrivals"], report["attempts"]), (10,expected))
                self.assertEqual(sum(report["calls_by_day"].values()), expected)
            stored["value_tables"]["current14"]["values"] = [0., 0.]
            for selector in ("value", "selective"):
                report = review.e4_dispatch(Path(temp), "final", selector, "current14", "measured50", "positive")
                self.assertEqual((report["attempts"], report["used_responses"], report["flag"]), (1,0,0))

    def test_maturity_and_terminal_denominators(self):
        log = dict(observed_label=[0, 0, 0, 1, 1, np.nan, 0],
                   label_observed_at=[7, 8, 7, 7, 7, np.nan, 7],
                   p__action=[1, 1, -1, 0, -1, 1, 0],
                   p__event=[3, 1, 0, 2, 0, 1, 0],
                   p__terminal=["completed", "completed", "held", "completed",
                                "unprocessed", "completed", "completed"])
        result = review.outcomes(log, "p", 7)
        self.assertEqual((result["arrivals"], result["labeled"], result["negative"]), (7, 5, 3))
        self.assertEqual((result["FP"], result["FN"], result["unknown_labels"]), (1, 1, 2))
        self.assertEqual((result["FPR"], result["FPR_bounds"]), (1/3, [1/3, 2/3]))
        self.assertEqual((result["completed"], result["held"], result["unprocessed"]), (5, 1, 1))
        self.assertEqual((result["client_timeouts"], result["fallback_completed"]), (2, 2))
        self.assertEqual(result["final_error"], {"evaluated": 3, "errors": 2})
        fitted = review.risk_sample(np.arange(7), np.arange(7), np.ones(7, bool),
                                    np.zeros(7, bool), log["observed_label"],
                                    log["label_observed_at"], 7)
        self.assertEqual(fitted[0].tolist(), [0, 2, 3, 4, 6])
        self.assertEqual(fitted[-1].sum(axis=0).tolist(), [3, 0, 0, 2])
        with self.assertRaises(ValueError):
            review.outcomes({k:v for k,v in log.items() if k != "label_observed_at"}, "p", 7)
        empty = review.outcomes(log, "p", 6)
        self.assertIsNone(empty["FPR"])
        self.assertEqual(empty["arrivals"], 7)

    def test_legacy_and_invalid_terminals(self):
        log = dict(observed_label=[0, 1], p__action=[True, False], p__event=[3, 2])
        self.assertEqual(review.outcomes(log, "p")["FPR"], 1.)
        for key, value in (("p__action", [-1, 0]), ("p__terminal", ["held", "completed"]),
                           ("p__event", [5, 2]), ("p__action", [True])):
            with self.subTest(key=key), self.assertRaises(ValueError):
                review.outcomes(dict(log, **{key:value}), "p")
        terminal = list(review.TERMINALS[1:])
        unresolved = review.outcomes(dict(observed_label=np.zeros(len(terminal)),
                                    p__action=[-1]*len(terminal), p__event=[0]*len(terminal),
                                    p__terminal=terminal), "p")
        self.assertEqual(unresolved["FPR_bounds"], [0., 1.])
        self.assertEqual(sum(unresolved[k] for k in terminal), unresolved["arrivals"])

    def test_risk_stages_use_their_own_observation_cutoff(self):
        def cohort(start):
            return dict(transaction_dt=np.arange(start, start+4),
                        transaction_id=np.arange(start, start+4),
                        device_score=np.arange(4) / 4, amount=np.ones(4),
                        device_action=[True, False, False, True], server_action=[False]*4,
                        observed_label=[0, 1, np.nan, 1],
                        label_observed_at=[start+1, start+10, np.nan, start+3])
        fit, cal, ev = [cohort(start) for start in (0, 10, 20)]
        with patch("risk.Risk") as factory:
            table = factory.return_value
            table.raw.side_effect = lambda score, amount, action: np.zeros((len(score),4))
            table.calibrated.side_effect = lambda raw: raw
            result = review.risk_diagnostics(fit, cal, ev, 23)
            self.assertEqual(factory.call_args.args[-1].shape, (2,4))
            self.assertEqual(table.calibrate.call_args.args[-1].shape, (2,4))
            self.assertEqual(result["evaluation_mature"], 2)
            self.assertEqual(result["metrics"]["device"]["errors"], 1)
            self.assertEqual(result["evaluation_arrivals"], 4)
            with self.assertRaises(ValueError):
                review.risk_diagnostics(fit, fit, ev, 23)
            fit["label_observed_at"] = np.full(4, np.nan)
            with self.assertRaises(ValueError):
                review.risk_diagnostics(fit, cal, ev, 23)

    def test_calendar_budget_across_models(self):
        rows = [dict(window=w, day=64, lag=7, n=3, fraud=1, cap=2, choices={},
                     arms={"D":[2,1,1]}) for w in ("refit3", "refit4")]
        # Each fragment proposes two reviews; the second fragment loses both.
        dropped = [dict(arm="D", day=64, cap=2, original=4, dropped=2, dropped_fraud=1)]
        result = review.capacity(rows, dropped, 7, "D")
        self.assertEqual((result["arrivals"], result["original_reviews"], result["reviews"],
                          result["tp"], result["cap_rejected"]), (6, 4, 2, 1, 2))
        self.assertEqual(result["days"][0]["accepted_by_fragment"], [2, 0])
        with self.assertRaises(ValueError):
            review.capacity(rows, [], 7, "D")
        t = np.array([1, 2, 3, 4, 5, 6, 86400])
        caps = [2]*6+[1]
        flag = [1, 0, 1, 1, 0, 1, 1]
        np.testing.assert_array_equal(review.capped_actions(t, caps, flag), [1,0,1,0,0,0,1])
        np.testing.assert_array_equal(review.capped_actions(t[:4], caps[:4], flag[:4]), [1,0,1,0])
        with self.assertRaises(ValueError):
            review.capped_actions([1,2], [1,2], [1,1])

    def test_exact_feature_width(self):
        values = list(range(14))
        rules = [0.] * 14
        rules[1] = {"A": 2}
        values[0:2] = [None, "A"]
        expected = np.array([0, 2, *range(2, 14)], np.float32)
        np.testing.assert_array_equal(parity.encode_row(values, rules), expected)
        for v, r in [(values[:-1],rules), (values+[0],rules), (values,rules[:-1]),
                     (values,rules+[0])]:
            with self.assertRaises(ValueError):
                parity.encode_row(v,r)

    def test_parity_checks_decisions_even_within_score_tolerance(self):
        cut = 1/6
        source = np.array([cut-1e-8, cut, cut+1e-8])
        curve = {"x":[0, 1], "y":[0, 1]}
        self.assertEqual(parity.compare(source, source, curve)["flags"], 2)
        with self.assertRaises(ValueError):
            parity.compare(source, source-2e-8, curve)

    @unittest.skipUnless((parity.ROOT / parity.LARGE).exists(), "local frozen export required")
    def test_export_and_checked_in_native_fixture(self):
        with tempfile.TemporaryDirectory() as work:
            forest = parity.Forest(Path(work))
            report = parity.checks(forest)
            self.assertEqual(report["native275_deployed_map"]["rows"], 32)
            self.assertEqual(report["native275_test_map"]["flips"], 0)
            self.assertEqual(report["export_reference_deployed_challenge"]["flags"], 1)
            self.assertIsNone(report["native275_challenge"])

    def test_private_writer_even_with_liberal_umask(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "work"
            old = os.umask(0o022)
            try:
                e6.write_outputs(out, {}, [{"day":1}], [], None)
            finally:
                os.umask(old)
            self.assertEqual(stat.S_IMODE(out.stat().st_mode), 0o700)
            self.assertEqual(stat.S_IMODE((out / "exchanges.csv").stat().st_mode), 0o600)
