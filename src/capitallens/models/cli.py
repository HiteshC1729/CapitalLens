"""``capitallens-model {research,train,forecast}``."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="capitallens-model", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("research", help="descriptive research charts and findings")
    sub.add_parser("train", help="backtest, select, fit, save artifacts, forecast and charts")
    sub.add_parser("forecast", help="print forecasts from saved models")
    args = parser.parse_args(argv)

    from capitallens.models import train
    from capitallens.research import report

    if args.command == "research":
        f = report.research_report()
        print(json.dumps({k: f[k] for k in ("sample", "nco", "best_lag_changes")}, indent=2))
        return 0
    if args.command == "train":
        reg = train.train_all()
        fcs = [train.forecast(c) for c, m in reg["configs"].items() if m["status"] == "usable"]
        report.model_report(reg, fcs)
        for c, m in reg["configs"].items():
            print(f"{c:9} selected={m['selected_model']:8} status={m['status']}")
        for f in fcs:
            print(json.dumps(asdict(f)))
        return 0
    reg = train.load_registry()
    for c, m in reg["configs"].items():
        if m["status"] == "usable":
            print(json.dumps(asdict(train.forecast(c))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
