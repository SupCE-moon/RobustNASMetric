"""Summarise ECoM3 expressivity metrics for DARTS, NB201 or RB40.

Example::

    python scripts/analyze_e41_ecom3_multispace.py \
        --benchmark nb201 \
        --manifest /workspace/robust_metric_lab_nas/shared_benchmarks/robust_metric_v1/manifests/nb201_64_architectures.csv \
        --data e0=outputs/e41/nb201_e0_ecom3.csv \
               e5=outputs/e41/nb201_e5_ecom3.csv \
               e10=outputs/e41/nb201_e10_ecom3.csv \
               e25=outputs/e41/nb201_e25_ecom3.csv \
               e50=outputs/e41/nb201_e50_ecom3.csv \
        --out-dir outputs/e41/analysis_nb201
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]

TARGET_COLUMNS = {
    "darts": "final_robust_accuracy",
    "nb201": "official_final_robust_accuracy",
    "rb40": "robust_accuracy",
}
ID_COLUMNS = {
    "darts": "arch_id",
    "nb201": "arch_id",
    "rb40": "model_name",
}
DIRECTIONS = {
    "ecom3_ntk_cond": -1.0,
    "ecom3_lr_count": 1.0,
    "ecom3_relu_logdet": 1.0,
    "ecom3_jacob_cov": 1.0,
    "ecom3_fm_logdet": 1.0,
    "ecom3_gp_logdet": 1.0,
    "ecom3_gf_logdet": 1.0,
}


def load_long(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame = frame[frame["status"] == "ok"].copy()
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
    frame["arch_id"] = frame["arch_id"].astype(str)
    return frame.dropna(subset=["value"])


def pivot_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.pivot_table(
        index="arch_id", columns="metric_name", values="value", aggfunc="mean"
    )


def spearman_against(frame: pd.DataFrame, target: pd.Series, label: str) -> pd.DataFrame:
    rows = []
    for metric in frame.columns:
        series = frame[metric]
        reference = target.reindex(series.index)
        valid = series.notna() & reference.notna()
        if int(valid.sum()) < 3:
            continue
        if series[valid].nunique() < 2 or reference[valid].nunique() < 2:
            rho, p = float("nan"), float("nan")
        else:
            rho, p = spearmanr(series[valid], reference[valid])
        rows.append(
            {
                "label": label,
                "metric_name": metric,
                "n": int(valid.sum()),
                "raw_rho": float(rho),
                "directed_rho": float(rho * DIRECTIONS.get(metric, 1.0)),
                "p": float(p),
                "mean": float(series[valid].mean()),
            }
        )
    return pd.DataFrame(rows)


def epoch_stability(pivots: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    labels = list(pivots)
    for i, left in enumerate(labels):
        for right in labels[i + 1 :]:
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
    parser.add_argument("--benchmark", choices=("darts", "nb201", "rb40"), required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--data",
        nargs="+",
        required=True,
        metavar="LABEL=PATH",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(args.manifest, encoding="utf-8-sig")
    id_column = ID_COLUMNS[args.benchmark]
    target = manifest.assign(**{id_column: manifest[id_column].astype(str)})
    target = target.set_index(id_column)[TARGET_COLUMNS[args.benchmark]].astype(float)

    summary_frames = []
    pivots: dict[str, pd.DataFrame] = {}
    for entry in args.data:
        label, _, path = entry.partition("=")
        if not path:
            raise ValueError(f"expected LABEL=PATH, got {entry!r}")
        pivot = pivot_metrics(load_long(Path(path)))
        pivots[label] = pivot
        table = spearman_against(pivot, target, label)
        summary_frames.append(table)
        print(f"=== {args.benchmark} {label} vs target ===")
        print(table[["metric_name", "n", "raw_rho", "directed_rho", "p"]].to_string(index=False))

    summary = pd.concat(summary_frames, ignore_index=True)
    summary.to_csv(args.out_dir / f"{args.benchmark}_ecom3_correlations.csv", index=False)

    if len(pivots) > 1:
        stability = epoch_stability(pivots)
        stability.to_csv(args.out_dir / f"{args.benchmark}_ecom3_stability.csv", index=False)
        print("=== epoch stability ===")
        print(stability.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
