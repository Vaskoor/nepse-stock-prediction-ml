# Command line entry: features, backtest and a metrics report.

import argparse
import json

from .data import load_csv
from .backtest import walk_forward, directional_accuracy


def main():
    parser = argparse.ArgumentParser(description="NEPSE prediction toolkit")
    parser.add_argument("csv", help="daily CSV with Date/Close columns")
    parser.add_argument("--step", type=int, default=5)
    args = parser.parse_args()
    rows = load_csv(args.csv)
    report = {
        "rows": len(rows),
        "walk_forward": walk_forward(rows, step=args.step)[-5:],
        "directional_accuracy": directional_accuracy(rows),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
