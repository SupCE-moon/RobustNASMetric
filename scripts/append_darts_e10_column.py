"""Append the DARTS e10 column to the strict 84-metric leaderboard.

Reads the frozen release table
(``outputs/strict_adv_excess_release_20261024T110422Z/RobustMetric_严格全部指标总表_86项_三位小数.csv``)
and the per-metric summary produced by ``scripts/analyze_darts_e10.py``, inserts
a ``darts_e10`` column between ``darts_e0`` and ``darts_e100``, and adds a
nine-setting mean next to the frozen eight-setting mean. The eight-setting
``all_setting_mean`` is deliberately left untouched so the published ranking
stays comparable; the new column is ``all_setting_mean_9``.

Usage::

    python scripts/append_darts_e10_column.py \
        --e10-summary outputs/e38b/darts_e10_summary.csv \
        --output-dir outputs/e38b
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLE = (
    ROOT
    / "outputs"
    / "strict_adv_excess_release_20261024T110422Z"
    / "RobustMetric_严格全部指标总表_86项_三位小数.csv"
)
SETTING_COLUMNS = [
    "rb40_mature",
    "nb201_e0",
    "nb201_e5",
    "nb201_e10",
    "nb201_e25",
    "nb201_e50",
    "darts_e0",
    "darts_e10",
    "darts_e100",
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--e10-summary", type=Path, default=Path("outputs/e38b/darts_e10_summary.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/e38b"))
    args = parser.parse_args(argv)

    frame = pd.read_csv(args.table, encoding="utf-8-sig")
    summary = pd.read_csv(args.e10_summary, encoding="utf-8-sig")
    if "metric_name" not in summary or "rho" not in summary:
        raise SystemExit(f"{args.e10_summary} must contain metric_name and rho columns")

    lookup = summary.set_index("metric_name")["rho"]
    position = frame.columns.get_loc("darts_e100")
    frame.insert(position, "darts_e10", frame["metric_name"].map(lookup))
    cover = int(frame["darts_e10"].notna().sum())
    print(f"metrics with a darts_e10 value: {cover}/{len(frame)}")

    frame["all_setting_mean_9"] = frame[SETTING_COLUMNS].mean(axis=1).round(3)
    frame["all_setting_mean"] = frame["all_setting_mean"].round(3)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "RobustMetric_严格全部指标总表_86项_含darts_e10_20261204.csv"
    frame.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"wrote {csv_path}")

    ranked = frame[frame["strict_status"] == "ranked"].copy()
    ranked = ranked.sort_values("all_setting_mean_9", ascending=False)
    print("\ntop 15 by nine-setting mean:")
    print(ranked[["metric_name", "darts_e0", "darts_e10", "darts_e100", "all_setting_mean", "all_setting_mean_9"]].head(15).to_string(index=False))

    try:
        xlsx_path = args.output_dir / "RobustMetric_严格全部指标总表_86项_含darts_e10_20261204.xlsx"
        frame.to_excel(xlsx_path, index=False)
        print(f"wrote {xlsx_path}")
    except ImportError:
        print("openpyxl unavailable, skipped xlsx")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
