"""Reuse published durations as simulation inputs; all scores and decisions are recalculated."""
import argparse
import inspect
import json
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("e3", "e4"))
    parser.add_argument("--code", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.code.resolve()))
    reference = json.loads(args.reference.read_bytes())
    if args.stage == "e3":
        sys.path.insert(1, str(args.code.resolve().parent))
        import evaluate
        from fit_models import dump

        expected = reference["evaluation"]
        dump(args.out / "cpu_profile4.json", expected["profile"])
        # Each original table is trained and scored in its usual sequence, current14 then history24.
        timings = iter(expected["routing_ms"][key] for key in ("gain14", "gain24"))
        evaluate.score_cost_ms = lambda table, raw, x, base, indices: next(timings)
        evaluate.evaluate(args.source, args.out)
        assert next(timings, None) is None
        return

    import evaluate_routing
    # The archived E4 routine measures the selector internally without an argument.
    # Adapt only the assignment of the two duration statistics in memory.
    original = inspect.getsource(evaluate_routing.main)
    line = "time_select={'p50':float(np.median(times)),'p95':float(np.quantile(times,.95))}"
    if original.count(line) != 1:
        raise RuntimeError("Unexpected E4 timing interface")
    context = dict(vars(evaluate_routing), recorded_duration=reference["selector_ms"])
    exec(compile(original.replace(line, "time_select=recorded_duration"), str(args.code / "evaluate_routing.py"), "exec"), context)
    context["main"]()


if __name__ == "__main__":
    main()
