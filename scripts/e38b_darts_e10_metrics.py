"""Compute the full registered metric set on DARTS checkpoints (e.g. e10).

Unlike ``scripts/evaluate_darts100_student.py`` this script does not go through
``SETTING_BY_KEY`` (which only knows the eight frozen settings), so it can
score intermediate checkpoints such as ``epoch 10`` that are produced by
``scripts/run_darts_metric_trajectory.py``.

Usage::

    export PYTHONPATH=/workspace/robust_metric_git/src
    python scripts/e38b_darts_e10_metrics.py \
        --manifest /workspace/robust_metric_lab_nas/shared_benchmarks/robust_metric_v1/manifests/darts100_architectures.csv \
        --checkpoint-dir outputs/e38b/checkpoints \
        --epoch 10 \
        --data-root /workspace/robust_metric_lab_nas/data/cifar10 \
        --output outputs/e38b/darts_e10_metrics.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from robust_metric_lab.adv_excess_batched import compute_adv_excess_batched  # noqa: E402
from robust_metric_lab.metric_registry import METRIC_BY_NAME  # noqa: E402
from robust_metric_lab.student_benchmark import (  # noqa: E402
    BenchmarkManifestItem,
    EPSILON,
)
from robust_metric_lab.student_runner import (  # noqa: E402
    _DefaultMetricComputer,
    load_cifar10_samples,
)

ADV_EXCESS = "feature_adv_excess_centered_unit_l2"
FIELDS = ("arch_id", "epoch", "metric_name", "value", "status", "error", "runtime_sec")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--epoch", type=int, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint-pattern", default="arch_{arch_id}_epoch_{epoch}_seed_0.pt")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args(argv)


def _is_finite_value(value: object) -> bool:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(parsed)


def load_rows(path: Path) -> dict[tuple[str, str], dict[str, object]]:
    """Return the (arch_id, metric_name) pairs that already succeeded.

    Failed rows and ``ok`` rows carrying NaN/blank values are deliberately
    excluded so a retry re-attempts them instead of silently keeping the
    failure.
    """
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as handle:
        return {
            (row["arch_id"], row["metric_name"]): row
            for row in csv.DictReader(handle)
            if row.get("status") == "ok" and _is_finite_value(row.get("value"))
        }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    from evaluate_darts100_student import make_model_loader

    frame = pd.read_csv(args.manifest, encoding="utf-8-sig")
    if args.limit is not None:
        frame = frame.head(args.limit)
    samples = load_cifar10_samples(args.data_root, args.device)
    loader = make_model_loader(args.device)
    names = [name for name in METRIC_BY_NAME if name != ADV_EXCESS] + [ADV_EXCESS]

    done = load_rows(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_header = not args.output.exists()

    with args.output.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(FIELDS))
        if write_header:
            writer.writeheader()
        for position, row in enumerate(frame.itertuples(index=False), start=1):
            arch_id = str(int(row.arch_id))
            pending = [n for n in names if (arch_id, n) not in done]
            if not pending:
                continue
            checkpoint = args.checkpoint_dir / args.checkpoint_pattern.format(
                arch_id=arch_id, epoch=args.epoch
            )
            item = BenchmarkManifestItem(
                benchmark="darts",
                model_or_arch_id=arch_id,
                checkpoint_epoch=args.epoch,
                checkpoint_path=checkpoint,
                target_value=float(row.final_robust_accuracy),
                metadata={
                    "genotype": json.loads(row.genotype_json),
                    "signature": row.signature,
                    "parameter_count": int(row.parameter_count),
                    "final_clean_accuracy": float(row.final_clean_accuracy),
                },
            )
            model = loader(item)
            model.eval()
            computer = _DefaultMetricComputer(samples)
            clean, labels = computer._inputs()
            for name in pending:
                started = time.monotonic()
                status, error, value = "ok", "", ""
                try:
                    if name == ADV_EXCESS:
                        value = compute_adv_excess_batched(
                            model, clean, labels, epsilon=EPSILON, batch_size=args.batch_size
                        ).value
                    else:
                        value = computer(name, model, samples, item)
                except Exception as exc:  # noqa: BLE001 - recorded per metric
                    status, error = "failed", f"{type(exc).__name__}: {exc}"
                writer.writerow(
                    {
                        "arch_id": arch_id,
                        "epoch": args.epoch,
                        "metric_name": name,
                        "value": value,
                        "status": status,
                        "error": error,
                        "runtime_sec": round(time.monotonic() - started, 3),
                    }
                )
            handle.flush()
            print(f"[{position}/{len(frame)}] arch={arch_id} metrics={len(pending)}", flush=True)
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
