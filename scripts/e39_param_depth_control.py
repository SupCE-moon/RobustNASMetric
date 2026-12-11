"""E39: parameter-count and depth control experiment for the metric table.

Two questions the main table cannot answer as-is:

1. Do the metrics only rank architectures because they rank *parameter count*?
   We split the 100 DARTS architectures into parameter-count tertiles and
   recompute the direction-adjusted Spearman inside each tertile.  A metric
   whose ranking power survives inside a tertile is genuinely about the
   architecture, not about its size.

2. Does metric *scale* change with depth?  The depth scan holds one
   architecture fixed and varies layers over 4/8/12/16/20; we report the
   value ratio v(L20)/v(L4) measured at epoch 0, i.e. with the same
   random initialisation, so the ratio isolates the depth effect.

Outputs (written under ``outputs/e39_param_depth/``):

* ``param_depth_control.csv`` -- one row per metric with the tertile rhos,
  the q1-q3 gap, the depth values and the depth ratio.
* ``RobustMetric_严格全部指标总表_86项_含darts_e10_param_depth.csv`` --
  the existing 86-row table with the new columns appended.

The depth column is a single-architecture probe: it measures how much the
*scale* of a metric moves with depth, not how its ranking power changes.
Extending it to a real pool is a separate (expensive) run.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
TARGET = "final_robust_accuracy"
DEFAULT_MANIFEST = Path(
    "/workspace/robust_metric_lab_nas/shared_benchmarks/robust_metric_v1/"
    "manifests/darts100_architectures.csv"
)
DEFAULT_METRICS = Path("outputs/e38b/darts_e10_metrics.csv")
DEFAULT_TABLE = Path(
    "outputs/e38b/RobustMetric_严格全部指标总表_86项_含darts_e10_20261204.csv"
)
DEFAULT_DEPTH = Path("outputs/e38b")
DEPTH_LEVELS = (4, 8, 12, 16, 20)


def load_manifest(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, encoding="utf-8-sig")
    return frame.set_index("arch_id")


def wide_metrics(path: Path) -> pd.DataFrame:
    rows = pd.read_csv(path)
    rows = rows[rows["status"] == "ok"]
    return rows.pivot_table(
        index="arch_id", columns="metric_name", values="value", aggfunc="mean"
    )


def tertile_labels(values: np.ndarray) -> tuple[np.ndarray, float, float]:
    q1, q3 = np.quantile(values, [1.0 / 3.0, 2.0 / 3.0])
    labels = np.where(values <= q1, "q1", np.where(values <= q3, "q2", "q3"))
    return labels, float(q1), float(q3)


def depth_scale_ratio(depth_dir: Path, metric_names: list[str]) -> dict[str, dict[str, float]]:
    """v(L20)/v(L4) at epoch 0 for the single scanned architecture."""

    frames: dict[int, pd.Series] = {}
    for level in (4, 20):
        path = depth_dir / f"depth_L{level}.csv"
        if not path.exists():
            return {}
        table = pd.read_csv(path)
        row = table[table["train_epochs"] == 0]
        if row.empty:
            return {}
        frames[level] = row.iloc[0]
    base, top = frames[4], frames[20]
    out: dict[str, dict[str, float]] = {}
    for name in metric_names:
        if name not in base.index or name not in top.index:
            continue
        try:
            v4 = float(base[name])
            v20 = float(top[name])
        except (TypeError, ValueError):
            continue
        if not (np.isfinite(v4) and np.isfinite(v20)) or v4 == 0:
            continue
        out[name] = {
            "depth_L4_value": v4,
            "depth_L20_value": v20,
            "depth_ratio_L20_over_L4": v20 / v4,
        }
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS)
    parser.add_argument("--table", type=Path, default=DEFAULT_TABLE)
    parser.add_argument("--depth-dir", type=Path, default=DEFAULT_DEPTH)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/e39_param_depth"))
    args = parser.parse_args(argv)

    manifest = load_manifest(args.manifest)
    wide = wide_metrics(args.metrics)
    frame = wide.join(
        manifest[["parameter_count", TARGET, "final_clean_accuracy"]], how="inner"
    )
    frame = frame.dropna(subset=[TARGET])
    print(f"architectures with target: {len(frame)}")
    if len(frame) < 30:
        raise SystemExit("not enough architectures for a tertile split")

    params = frame["parameter_count"].to_numpy(dtype=float)
    labels, q1_cut, q3_cut = tertile_labels(params)
    frame = frame.assign(param_group=labels)
    print(f"params cuts: q1 <= {q1_cut:.0f}, q3 > {q3_cut:.0f}")
    print(frame["param_group"].value_counts().to_dict())

    metric_names = [c for c in wide.columns]
    depth = depth_scale_ratio(args.depth_dir, metric_names)

    rows: list[dict[str, object]] = []
    for name in metric_names:
        row: dict[str, object] = {"metric_name": name}
        for group in ("q1", "q2", "q3"):
            sub = frame[frame["param_group"] == group]
            value = sub[name].to_numpy(dtype=float)
            target = sub[TARGET].to_numpy(dtype=float)
            mask = np.isfinite(value) & np.isfinite(target)
            if mask.sum() < 8 or np.std(value[mask]) == 0:
                row[f"params_{group}_rho"] = np.nan
                row[f"params_{group}_n"] = int(mask.sum())
                continue
            rho, _ = stats.spearmanr(value[mask], target[mask])
            row[f"params_{group}_rho"] = round(float(rho), 4)
            row[f"params_{group}_n"] = int(mask.sum())
        r1 = row.get("params_q1_rho")
        r3 = row.get("params_q3_rho")
        row["params_gap_q1_minus_q3"] = (
            round(float(r1) - float(r3), 4)
            if isinstance(r1, float) and isinstance(r3, float) and np.isfinite(r1) and np.isfinite(r3)
            else np.nan
        )
        row.update(depth.get(name, {}))
        rows.append(row)

    out = pd.DataFrame(rows)
    out = out.sort_values("params_gap_q1_minus_q3", ascending=False)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    control_path = args.output_dir / "param_depth_control.csv"
    out.to_csv(control_path, index=False)
    print(f"wrote {control_path} ({len(out)} rows)")

    table = pd.read_csv(args.table, encoding="utf-8-sig")
    merged = table.merge(out, on="metric_name", how="left")
    table_path = args.output_dir / (
        "RobustMetric_严格全部指标总表_86项_含darts_e10_param_depth.csv"
    )
    merged.to_csv(table_path, index=False, encoding="utf-8-sig")
    print(f"wrote {table_path} ({merged.shape[0]} x {merged.shape[1]})")

    print()
    print("largest q1-q3 gap (metric only works in one size band):")
    print(
        out.dropna(subset=["params_gap_q1_minus_q3"])
        .head(8)[["metric_name", "params_q1_rho", "params_q2_rho", "params_q3_rho", "params_gap_q1_minus_q3"]]
        .to_string(index=False)
    )
    print()
    print("depth scale ratio (v20/v4 at epoch 0):")
    print(
        out.dropna(subset=["depth_ratio_L20_over_L4"])
        .head(6)[["metric_name", "depth_L4_value", "depth_L20_value", "depth_ratio_L20_over_L4"]]
        .to_string(index=False)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
