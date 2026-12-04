"""E38 analysis: does any adv-excess variant beat the frozen baseline on DARTS?

Reads ``outputs/e38/adv_excess_variants_darts_e{0,100}.csv`` produced by
``scripts/e38_adv_excess_variants.py`` and reports, for every variant:

* raw Spearman against ``final_robust_accuracy`` (direction-adjusted so that
  larger = more robust, matching the strict table convention),
* Kendall tau,
* partial Spearman controlling for ``parameter_count`` and
  ``final_clean_accuracy`` (rank-residualised, the same idea as
  ``audit_rq2_confounders.py``),
* the mean value by target quintile, to check monotonicity.

Usage::

    export PYTHONPATH=/workspace/robust_metric_git/src
    python scripts/analyze_e38_adv_excess.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

VARIANTS = ("baseline_l2", "v1_rel_norm", "v2_std_norm", "v5_max_layer")
TARGET = "final_robust_accuracy"


def _partial_spearman(x: np.ndarray, y: np.ndarray, controls: list[np.ndarray]) -> float:
    rx = stats.rankdata(x).astype(float)
    ry = stats.rankdata(y).astype(float)
    columns = [stats.rankdata(c).astype(float) for c in controls] + [np.ones_like(rx)]
    z = np.column_stack(columns)
    ex = rx - z @ np.linalg.lstsq(z, rx, rcond=None)[0]
    ey = ry - z @ np.linalg.lstsq(z, ry, rcond=None)[0]
    denominator = np.linalg.norm(ex) * np.linalg.norm(ey)
    if denominator == 0:
        return float("nan")
    return float(np.dot(ex, ey) / denominator)


def summarise(frame: pd.DataFrame, epoch: int) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for variant in VARIANTS:
        block = frame[frame["variant"] == variant].sort_values("arch_id")
        if len(block) < 3:
            continue
        value = block["value"].to_numpy(dtype=float)
        target = block[TARGET].to_numpy(dtype=float)
        # direction: larger excess means less robust, so flip the sign.
        rho, p_value = stats.spearmanr(value, target)
        tau, _ = stats.kendalltau(value, target)
        partial = _partial_spearman(
            value,
            target,
            [
                block["parameter_count"].to_numpy(dtype=float),
                block["final_clean_accuracy"].to_numpy(dtype=float),
            ],
        )
        quintile = pd.qcut(pd.Series(target).rank(method="first"), 5, labels=False)
        by_quintile = (
            pd.Series(value).groupby(quintile.to_numpy()).mean().round(4).tolist()
        )
        rows.append(
            {
                "epoch": epoch,
                "variant": variant,
                "n": len(block),
                "rho": round(-rho, 4),
                "p": float(f"{p_value:.2e}"),
                "kendall": round(-tau, 4),
                "partial_rho": round(-partial, 4),
                "mean": round(float(value.mean()), 5),
                "std": round(float(value.std(ddof=1)), 5),
                "cv": round(float(value.std(ddof=1) / value.mean()), 3),
                "by_target_quintile": by_quintile,
            }
        )
    return rows


def report_controls(frame: pd.DataFrame, epoch: int) -> None:
    first = frame[frame["variant"] == VARIANTS[0]]
    target = first[TARGET].to_numpy(dtype=float)
    params = first["parameter_count"].to_numpy(dtype=float)
    clean = first["final_clean_accuracy"].to_numpy(dtype=float)
    print(f"\n[control correlations] epoch={epoch}")
    for label, column in (("parameter_count", params), ("final_clean_accuracy", clean)):
        rho, p_value = stats.spearmanr(column, target)
        print(f"  {label:<22} rho={rho:+.4f} p={p_value:.2e}")
    rho, _ = stats.spearmanr(params, clean)
    print(f"  params vs clean        rho={rho:+.4f}")
    print(f"  partial(params|clean)  {_partial_spearman(params, target, [clean]):+.4f}")
    print(f"  partial(clean|params)  {_partial_spearman(clean, target, [params]):+.4f}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/e38"))
    parser.add_argument("--output", type=Path, default=Path("outputs/e38/summary.csv"))
    args = parser.parse_args(argv)

    all_rows: list[dict[str, object]] = []
    for epoch in (0, 100):
        path = args.root / f"adv_excess_variants_darts_e{epoch}.csv"
        if not path.exists():
            print(f"missing {path}")
            continue
        frame = pd.read_csv(path)
        all_rows.extend(summarise(frame, epoch))
        report_controls(frame, epoch)

    summary = pd.DataFrame(all_rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output, index=False)
    with pd.option_context("display.width", 200, "display.max_colwidth", 80):
        print(summary.drop(columns=["by_target_quintile"]).to_string(index=False))
        print()
        for row in all_rows:
            print(f"e{row['epoch']} {row['variant']:<14} quintile_mean={row['by_target_quintile']}")
    print(f"\nwrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
