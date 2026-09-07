"""Command-line entry point."""

from __future__ import annotations

import argparse

from .config import Paths


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(prog="deviceguard")
    subcommands = result.add_subparsers(dest="command", required=True)
    subcommands.add_parser("qualify", help="run E00 hardware/software qualification")
    run = subcommands.add_parser("run", help="execute the Open-Core experiment DAG")
    run.add_argument("--resume", action="store_true")
    subcommands.add_parser("systems", help="run E27 same-machine backend parity")
    subcommands.add_parser("deploy", help="run E28-E29 compression/export/lifecycle work")
    subcommands.add_parser("coreml-tree", help="bounded retry of XGBoost Core ML export")
    subcommands.add_parser("report", help="canonicalize evidence and generate scientific figures")
    subcommands.add_parser(
        "analyze", help="run locked capacity, slice, and explainability analysis"
    )
    return result


def main() -> None:
    args = parser().parse_args()
    paths = Paths.from_environment()
    if args.command == "qualify":
        from .e00 import print_qualification

        print_qualification(paths)
        return
    if args.command == "run":
        from .pipeline import run_open_core

        run_open_core(paths, resume=args.resume)
        return
    if args.command == "systems":
        from .systems import run_systems

        run_systems(paths)
        return
    if args.command == "deploy":
        from .deployment import run_deployment_studies

        run_deployment_studies(paths)
        return
    if args.command == "coreml-tree":
        from .coreml_repair import repair_tree_export

        repair_tree_export(paths)
        return
    if args.command == "report":
        from .reporting import generate_evidence_and_figures

        generate_evidence_and_figures(paths)
        return
    if args.command == "analyze":
        from .analysis_extensions import run_analysis_extensions

        run_analysis_extensions(paths)
