#!/usr/bin/env python3
"""Read-only static dashboard server and load smoke."""

from __future__ import annotations

import argparse
import functools
import http.server
import json
import threading
import urllib.request
from pathlib import Path

PAGES = (
    "Executive Operations Overview",
    "Lift / Gains",
    "Review Capacity",
    "Temporal Stability",
    "Threshold Stability",
    "Slice Explorer",
    "False Positives",
    "False Negatives",
    "Champion / Challenger",
    "Calibration",
    "Drift Monitoring",
    "Attribution Drift",
    "Cost-Ratio Scenarios",
    "External Validation",
    "Federated / Privacy",
    "Monitoring Runbook",
    "Evidence / Claim Boundaries",
)


def smoke(repo: Path) -> dict[str, object]:
    index = repo / "dashboard/v7_ops/index.html"
    text = index.read_text()
    missing = [page for page in PAGES if f">{page}<" not in text]
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(repo))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/dashboard/v7_ops/index.html"
        with urllib.request.urlopen(url, timeout=10) as response:
            loaded = response.status == 200 and b"DeviceGuard-ML V7 Operations" in response.read()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)
    return {
        "status": "PASS_DASHBOARD_LOAD_SMOKE" if loaded and not missing else "FAIL",
        "pages": len(PAGES),
        "missing_pages": missing,
        "server_left_running": thread.is_alive(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--write-smoke", action="store_true")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    if args.smoke:
        result = smoke(repo)
        if args.write_smoke:
            target = repo / "evidence/v7_ops/DASHBOARD_LOAD_SMOKE.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        print(json.dumps(result, indent=2))
        return
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(repo))
    http.server.ThreadingHTTPServer(("127.0.0.1", args.port), handler).serve_forever()


if __name__ == "__main__":
    main()
