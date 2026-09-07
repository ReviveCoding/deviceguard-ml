"""License-gated TabPFN-3 benchmark preflight."""

from __future__ import annotations

import argparse
import os


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze-and-run", action="store_true", required=True)
    parser.parse_args()
    if not os.environ.get("TABPFN_TOKEN"):
        raise RuntimeError(
            "BLOCKED_USER_ACTION: accept the official TabPFN-3 weight license "
            "and provide TABPFN_TOKEN"
        )
    raise RuntimeError(
        "Token detected. Install the then-current official `tabpfn` package in an "
        "isolated locked environment and review its documented row-feature limits "
        "before any checkpoint access."
    )


if __name__ == "__main__":
    main()
