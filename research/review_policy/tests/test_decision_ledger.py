import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from decision_ledger import account, verify_boundaries
from e6 import account_window


class DecisionLedgerTests(unittest.TestCase):
    def test_causal_midnight_fixture(self):
        report = verify_boundaries()
        self.assertEqual(report["early"]["unknown_labels"], 7)
        self.assertEqual(report["late"]["unknown_labels"], 6)
        self.assertEqual(report["late"]["TP"], 1)
        self.assertEqual(report["late"]["held"], 1)
        self.assertEqual(report["late"]["rejected"], 1)

    def test_right_at_deadline_uses_the_device_and_late_reply_cannot_change_it(self):
        r = dict(transaction_id=[5], transaction_dt=[0], observed_label=[0],
                 label_observed_at=[12], event=[3], action=[1], device_action=[1],
                 server_used=[False], server_action=[0], called_at=[1], reply_at=[5],
                 deadline_at=[5], decision_at=[5], daily_cap=[1])
        before = account(r, as_of=4)
        self.assertEqual((before["arrivals"], before["held"], before["pending_calls"]), (1, 1, 1))
        self.assertEqual(account(r, as_of=5)["FPR_bounds"], [None, None])
        self.assertEqual(account(r, as_of=12)["FPR_bounds"], [1., 1.])
        with self.assertRaisesRegex(ValueError, "deadline"):
            account(dict(r, event=[1]))
        with self.assertRaisesRegex(ValueError, "availability"):
            account(dict(r, routed_at=[1], feature_available_at=[2]))
        with self.assertRaisesRegex(ValueError, "device action"):
            account(dict(r, action=[0]))
        with self.assertRaisesRegex(ValueError, "server action"):
            account(dict(r, event=[1], reply_at=[4], server_used=[True]))

    def test_duplicate_delivery_and_conflicting_id(self):
        r = dict(transaction_id=[10, 11, 10], transaction_dt=[1, 1, 1],
                 observed_label=[0, 1, 0], event=[0, 0, 0], action=[1, 1, 1],
                 daily_cap=[1, 1, 1])
        result = account(r)
        self.assertEqual((result["arrivals"], result["flag"], result["cap_rejected"]), (2, 1, 1))
        self.assertEqual(result["FPR"], 1.)
        with self.assertRaisesRegex(ValueError, "Conflicting receipts"):
            account(dict(r, action=[1, 1, 0]))

    def test_opening_capacity_on_split_day(self):
        ids = np.arange(4)
        dates = np.array([86399, 86400, 86401, 86402])
        flags = np.array([False, True, True, False])
        selections = {k:flags.copy() for k in ("live", "shared", "candidate")}
        summary = dict(reviews=1, live_tp=1, shared_tp=1, candidate_tp=1)
        r = account_window((2, 4), [0, 1, 1, 0], dates, ids, selections, {1:2}, summary)
        self.assertEqual(r["candidate"]["charged_by_day"], {1:1})
        with self.assertRaisesRegex(ValueError, "reconcile"):
            account_window((2, 4), [0, 1, 1, 0], dates, ids, selections, {1:1}, summary)
