"""Independent reconciliation of terminals, fault events and selection input isolation."""

import argparse
from pathlib import Path

import numpy as np
from assets import digest, read_json
from replay import POLICIES, replay, summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    args = parser.parse_args()
    obj = read_json(args.summary)
    root = args.out
    assert digest(root / "freeze.json") == obj["freeze_sha256"]
    assert digest(root / "final_ledger.npz") == obj["final_ledger_sha256"]
    clock = obj["clock"]
    rows = obj["all_request_policy_results"]
    with np.load(root / "final_ledger.npz") as log:
        y = log["observed_label"]
        ids = log["transaction_id"]
        assert np.unique(ids).size == len(ids) and len(y) == 59054
        for key in POLICIES:
            e = log[key + "__event"]
            a = log[key + "__action"]
            assert set(np.unique(e)) <= set(range(5))
            assert np.issubdtype(a.dtype, np.bool_)
            z = rows[key]
            assert z["completed"] + z["held"] + z["unprocessed"] == len(y)
            assert z["FP"] == np.sum(a & (y == 0)) and z["FN"] == np.sum(~a & (y == 1))
            assert z["negative"] == sum(y == 0) and z["errors"] == sum(a != y)
            assert z["attempts"] == (e != 0).sum() and z["success"] == (e == 1).sum()
            assert np.array_equal(a[e != 1], log["device__action"][e != 1])
            assert z["fallback"] == sum(e >= 2) and z["client_timeouts"] == sum(e >= 2)
            assert z["request_bytes"] == 56 * (e != 0).sum()
            assert z["response_bytes"] == 8 * log[key + "__sent_back"].sum()
            assert np.all(log[key + "__latency_ms"] >= 0)
    n = 57
    t = np.arange(n) * 22
    ids = np.arange(n) + 90
    signal = np.sin(np.arange(n))
    a = signal > 0
    b = ~a
    for policy in POLICIES:

        def run(t, ids, a, b, s, policy=policy):
            return replay(t, ids, a, b, policy, s, 0.2, clock)

        before = run(t, ids, a, b, signal)
        # Swapping all hidden server responses cannot change dispatch or failure observations.
        other = run(t, ids, a, ~b, signal)
        np.testing.assert_array_equal(before["event"], other["event"])
        # Appending or changing the future cannot change earlier actions or resource consumption.
        prefix = run(t[:23], ids[:23], a[:23], b[:23], signal[:23])
        for name, v in prefix.items():
            np.testing.assert_allclose(v, before[name][:23], rtol=0, atol=1e-12)
    local = replay(t, ids, a, b, "device", None, 0, clock)
    labels = np.array([np.nan, 0, 1] + [np.nan] * (n - 3))
    probe = summarize(local, labels, clock)
    assert (
        probe["negative"] == 1
        and probe["labeled"] == 2
        and probe["unknown_labels"] == 55
        and probe["requests"] == 57
    )
    print("PASS: 10 policies; 59054 requests; terminal, resource, causal and unknown-label checks.")


if __name__ == "__main__":
    main()
