"""Summarise the ECoM3 expressivity metrics against the DARTS robustness target.

Usage::

    python scripts/analyze_e41_ecom3.py \
        --manifest /workspace/robust_metric_lab_nas/shared_benchmarks/robust_metric_v1/manifests/darts100_architectures.csv \
        --e0 outputs/e41/darts_e0_ecom3.csv \
        --e10 outputs/e41/darts_e10_ecom3.csv \
        --e100 outputs/e41/darts_e100_ecom3.csv \
        --e10-existing outputs/e38b/darts_e10_metrics.csv \
        --out-dir outputs/e41/analysis
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]

# ECoM3 direction: ntk_cond is lower-is-better; every other metric is higher-is-better.
DIRECTIONS = {
    "ecom3_ntk_cond": -1.0,
    "ecom3_lr_count": 1.0,
    "ecom3_relu_logdet": 1.0,
    "ecom3_jacob_cov": 1.0,
    "ecom3_fm_logdet": 1.0,
    "ecom3_gp_logdet": 1.0,
    "ecom3_gf_logdet": 1.0,
}
TRNAS_METRICS = ("trnas_activation_psi", "trnas_consistency_phi", "trnas_r_score")


def load_long(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame = frame[frame["status"] == "ok"].copy()
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
    return frame.dropna(subset=["value"])


def pivot_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.pivot_table(
        index="arch_id", columns="metric_name", values="value", aggfunc="mean"
    )


def spearman_against(frame: pd.DataFrame, target: pd.Series, label: str) -> pd.DataFrame:
    rows = []
    for metric in frame.columns:
        series = frame[metric]
        valid = series.notna() & target.reindex(series.index).notna()
        if int(valid.sum()) < 3:
            continue
        reference = target.reindex(series.index)[valid]
        if series[valid].nunique() < 2 or reference.nunique() < 2:
            rho, p = float("nan"), float("nan")
        else:
            rho, p = spearmanr(series[valid], reference)
        direction = DIRECTIONS.get(metric, 1.0)
        rows.append(
            {
                "epoch": label,
                "metric_name": metric,
                "n": int(valid.sum()),
                "raw_rho": float(rho),
                "directed_rho": float(rho * direction),
                "p": float(p),
                "mean": float(series[valid].mean()),
            }
        )
    return pd.DataFrame(rows)


def trnas_correlation(ecom3: pd.DataFrame, existing: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name in TRNAS_METRICS:
        if name not in existing.columns:
            continue
        trnas = existing[name]
        for metric in ecom3.columns:
            series = ecom3[metric]
            valid = series.notna() & trnas.reindex(series.index).notna()
            if int(valid.sum()) < 3:
                continue
            reference = trnas.reindex(series.index)[valid]
            if series[valid].nunique() < 2 or reference.nunique() < 2:
                rho, p = float("nan"), float("nan")
            else:
                rho, p = spearmanr(series[valid], reference)
            rows.append(
                {
                    "metric_name": metric,
                    "trnas_metric": name,
                    "n": int(valid.sum()),
                    "rho": float(rho),
                    "p": float(p),
                }
            )
    return pd.DataFrame(rows)


def epoch_stability(pivots: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for left, right in (("e0", "e10"), ("e10", "e100"), ("e0", "e100")):
        a, b = pivots[left], pivots[right]
        for metric in sorted(set(a.columns) & set(b.columns)):
            x = a[metric]
            y = b[metric].reindex(x.index)
            valid = x.notna() & y.notna()
            if int(valid.sum()) < 3 or x[valid].nunique() < 2 or y[valid].nunique() < 2:
                rho, p = float("nan"), float("nan")
            else:
                rho, p = spearmanr(x[valid], y[valid])
            rows.append(
                {
                    "left": left,
                    "right": right,
                    "metric_name": metric,
                    "n": int(valid.sum()),
                    "rho": float(rho),
                    "p": float(p),
                }
            )
    return pd.DataFrame(rows)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--e0", type=Path, required=True)
    parser.add_argument("--e10", type=Path, required=True)
    parser.add_argument("--e100", type=Path, required=True)
    parser.add_argument("--e10-existing", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs/e41/analysis")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(args.manifest, encoding="utf-8-sig")
    target = manifest.set_index(manifest["arch_id"].astype(int))["final_robust_accuracy"].astype(float)

    summary_frames = []
    pivots: dict[str, pd.DataFrame] = {}
    for label, path in (("e0", args.e0), ("e10", args.e10), ("e100", args.e100)):
        long_frame = load_long(path)
        pivot = pivot_metrics(long_frame)
        pivots[label] = pivot
        table = spearman_against(pivot, target, label)
        table = table.sort_values("directed_rho", ascending=False)
        summary_frames.append(table)
        print(f"=== {label} vs target ===")
        print(table[["metric_name", "n", "raw_rho", "directed_rho", "p"]].to_string(index=False))

    summary = pd.concat(summary_frames, ignore_index=True)
    summary.to_csv(args.out_dir / "e41_summary.csv", index=False)

    existing = pivot_metrics(load_long(args.e10_existing))
    trnas = trnas_correlation(pivots["e10"], existing)
    trnas.to_csv(args.out_dir / "e41_vs_trnas_e10.csv", index=False)
    print("=== e10 ECoM3 vs TRNAS ===")
    print(trnas.to_string(index=False))

    stability = epoch_stability(pivots)
    stability.to_csv(args.out_dir / "e41_epoch_stability.csv", index=False)
    print("=== ECoM3 rank stability across epochs ===")
    print(stability.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
