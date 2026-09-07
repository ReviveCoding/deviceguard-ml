"""Official TabPFN-3 v3 authorization gate."""

from __future__ import annotations

import argparse
import importlib.metadata
import os


def authorization() -> dict[str, str | bool | None]:
    try:
        version = importlib.metadata.version("tabpfn")
    except importlib.metadata.PackageNotFoundError:
        version = None
    return {
        "package": "tabpfn",
        "package_version": version,
        "token_present": bool(os.environ.get("TABPFN_TOKEN")),
        "token_inspected": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--authorize", action="store_true", required=True)
    parser.parse_args()
    state = authorization()
    if not state["token_present"]:
        raise RuntimeError("BLOCKED_USER_ACTION: explicit TabPFN-3 license token absent")
    if not state["package_version"]:
        raise RuntimeError("install the official Prior Labs tabpfn package in the locked runtime")
    raise RuntimeError(
        "Authorization detected. Record official package/checkpoint licenses and documented "
        "row-feature limits, then freeze the IEEE feature/sample protocol before inference."
    )


if __name__ == "__main__":
    main()
