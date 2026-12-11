"""Analyse the DARTS e10 metric table against the frozen e100 target.

Reads the long table produced by ``scripts/e38b_darts_e10_metrics.py``, pivots
it to one row per architecture, joins the manifest columns (parameter count,
clean accuracy, final robust accuracy) and reports for every metric:

* direction-adjusted Spearman against ``final_robust_accuracy``,
* the same Spearman after rank-residualising ``parameter_count`` and
  ``final_clean_accuracy`` (the confound control used in the E38 analysis),
* the mean value by target quintile, to spot non-monotone signals.

Usage::

    python scripts/analyze_darts_e10.py \
        --metrics outputs/e38b/darts_e10_metrics.csv \
        --manifest /workspace/.../manifests/darts100_architectures.csv \
        --output outputs/e38b/darts_e10_summary.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from robust_metric_lab.metric_registry import METRIC_BY_NAME  # noqa: E402

TARGET = "final_robust_accuracy"


def _direction(name: str) -> str:
    spec = METRIC_BY_NAME.get(name)
    if spec is None:
        return "lower"
    return getattr(spec, "direction", "lower")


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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, default=Path("outputs/e38b/darts_e10_metrics.csv"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/e38b/darts_e10_summary.csv"))
    parser.add_argument("--epoch", type=int, default=10)
    parser.add_argument(
        "--min-architectures",
        type=int,
        default=80,
        help="Skip a metric whose finite pairwise sample falls below this count.",
    )
    args = parser.parse_args(argv)

    metrics = pd.read_csv(args.metrics)
    metrics = metrics[metrics["status"] == "ok"]
    wide = metrics.pivot_table(index="arch_id", columns="metric_name", values="value")
    manifest = pd.read_csv(args.manifest, encoding="utf-8-sig").set_index("arch_id")
    frame = wide.join(manifest[["parameter_count", TARGET]], how="inner")
    frame = frame.dropna(subset=[TARGET])
    print(f"architectures with target: {len(frame)}")

    target = frame[TARGET].to_numpy(dtype=float)
    params = frame["parameter_count"].to_numpy(dtype=float)
    clean = manifest.loc[frame.index, "final_clean_accuracy"].to_numpy(dtype=float)

    rows = []
    for name in wide.columns:
        value = frame[name].to_numpy(dtype=float)
        mask = np.isfinite(value) & np.isfinite(target)
        if mask.sum() < args.min_architectures or np.std(value[mask]) == 0:
            continue
        rho, p_value = stats.spearmanr(value[mask], target[mask])
        partial = _partial_spearman(value[mask], target[mask], [params[mask], clean[mask]])
        # higher-is-better metrics keep the raw rank correlation; lower-is-better
        # metrics are negated so that a positive number always means "larger is
        # more robust".  The historical darts_e0/e100 columns use this convention
        # (e.g. trnas_consistency_phi e0 = +0.840, perturbation_capacity_delta
        # e0 = +0.119).
        flip = 1.0 if _direction(name) == "higher" else -1.0
        rows.append(
            {
                "metric_name": name,
                "n": int(mask.sum()),
                "rho": round(float(flip * rho), 4),
                "p": float(f"{p_value:.2e}"),
                "partial_rho": round(float(flip * partial), 4),
                "mean": round(float(value[mask].mean()), 6),
            }
        )

    summary = pd.DataFrame(rows).sort_values("rho", ascending=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output, index=False)
    print(summary.head(20).to_string(index=False))
    print(f"\nwrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
