"""Command line: python -m leak_agent run | benchmark | evaluate"""

import argparse
import sys

from .config import DATA_DIR


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # so the rupee sign prints on Windows
    parser = argparse.ArgumentParser(prog="leak_agent", description="Find shops that buy less.")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run", help="find leaks, investigate, draft messages and save them")
    p.add_argument("--dataset", choices=["simulated", "uk_gifts"], default="simulated")
    p.add_argument("--as-of", help="pretend today is this date, for example 2026-06-30")
    p.add_argument("--ai", type=int, default=0, metavar="N",
                   help="let Gemini or Claude investigate the N biggest leaks (needs a key)")
    p.add_argument("--top", type=int, default=10, help="how many to print")
    p.add_argument("--no-save", action="store_true", help="do not write to the database")
    p = sub.add_parser("benchmark", help="measure the detector on planted leaks")
    p.add_argument("--rounds", type=int, default=5)
    p = sub.add_parser("evaluate", help="score against the answer file (this opens it)")
    p.add_argument("--truth", default=str(DATA_DIR / "truth.csv"))
    args = parser.parse_args(argv)

    if args.command == "run":
        from .investigate import money
        from .pipeline import DATASETS, run
        from .store import Store

        result = run(args.dataset, None if args.no_save else Store(), args.ai, args.as_of)
        currency = DATASETS[args.dataset].currency
        total = sum(c.finding.monthly_loss for c in result.cases)
        print(f"{len(result.cases)} leaking shops, about {money(total, currency)} lost each month "
              f"(as of {result.analysis.grid.as_of.date()})\n")
        for i, case in enumerate(result.cases[: args.top], 1):
            print(f"{i}. {case.finding.party} [{case.finding.kind}] {case.summary}")
        for warning in result.warnings:
            print(f"Note: {warning}", file=sys.stderr)
        if result.saved:
            print("\nSaved:", ", ".join(f"{k} {v}" for k, v in result.saved.items()))
    elif args.command == "benchmark":
        from .data import load_sales
        from .simulate import benchmark

        table = benchmark(load_sales(DATA_DIR / "sales.csv"), range(100, 100 + args.rounds))
        print(table.mean().round(2).to_string())
    else:
        from .evaluate import evaluate

        print(evaluate(args.truth))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
