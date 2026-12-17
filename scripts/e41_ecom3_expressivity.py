"""Compute the seven ECoM3 zero-cost expressivity metrics on DARTS checkpoints.

Usage::

    export PYTHONPATH=/workspace/robust_metric_git/src
    python scripts/e41_ecom3_expressivity.py \
        --manifest /workspace/robust_metric_lab_nas/shared_benchmarks/robust_metric_v1/manifests/darts100_architectures.csv \
        --checkpoint-dir /workspace/robust_metric_lab_nas/shared_benchmarks/robust_metric_v1/checkpoints/darts100 \
        --epoch 0 \
        --data-root /workspace/robust_metric_lab_nas/data/cifar10 \
        --output outputs/e41/darts_e0_ecom3.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from robust_metric_lab.expressivity_metrics import (  # noqa: E402
    ECOM3_METRIC_NAMES,
    compute_ecom3_metrics,
)
from robust_metric_lab.student_benchmark import BenchmarkManifestItem  # noqa: E402
from robust_metric_lab.student_runner import (  # noqa: E402
    _DefaultMetricComputer,
    load_cifar10_samples,
)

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
    parser.add_argument("--device", default="cuda")
    return parser.parse_args(argv)


def load_rows(path: Path) -> dict[tuple[str, str], dict[str, object]]:
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as handle:
        return {
            (row["arch_id"], row["metric_name"]): row
            for row in csv.DictReader(handle)
            if row.get("status") == "ok"
        }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    from evaluate_darts100_student import make_model_loader

    frame = pd.read_csv(args.manifest, encoding="utf-8-sig")
    if args.limit is not None:
        frame = frame.head(args.limit)
    samples = load_cifar10_samples(args.data_root, args.device)
    computer = _DefaultMetricComputer(samples)
    clean, labels = computer._inputs()
    loader = make_model_loader(args.device)

    done = load_rows(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_header = not args.output.exists()

    with args.output.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(FIELDS))
        if write_header:
            writer.writeheader()
        for position, row in enumerate(frame.itertuples(index=False), start=1):
            arch_id = str(int(row.arch_id))
            pending = [n for n in ECOM3_METRIC_NAMES if (arch_id, n) not in done]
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
            started = time.monotonic()
            status, error = "ok", ""
            values: dict[str, float] = {}
            try:
                values = compute_ecom3_metrics(model, clean, labels).to_metric_map()
            except Exception as exc:  # noqa: BLE001 - recorded per architecture
                status, error = "failed", f"{type(exc).__name__}: {exc}"
            elapsed = round(time.monotonic() - started, 3)
            for name in pending:
                writer.writerow(
                    {
                        "arch_id": arch_id,
                        "epoch": args.epoch,
                        "metric_name": name,
                        "value": values.get(name, "") if status == "ok" else "",
                        "status": status,
                        "error": error,
                        "runtime_sec": elapsed,
                    }
                )
            handle.flush()
            print(f"[{position}/{len(frame)}] arch={arch_id} pending={len(pending)}", flush=True)
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
