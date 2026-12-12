"""Compute the registered metric set using only one DARTS cell's features.

The stock ``compute_feature_metrics`` records every 4-D activation of the
whole network and aggregates the four evenly spaced anchors.  This script
restricts the recorder to a single cell (default: ``model.cells[0]``) so the
metrics describe the first cell only, while the model (and therefore the
adversarial perturbation and the logits) still runs as the full 8-cell net.

Metrics that need neighbouring layer pairs (flow correlations, consistency,
FSP, E36 spectrum drift) cannot be defined from a single feature map and will
come out as NaN by construction.

Usage::

    export PYTHONPATH=/workspace/robust_metric_git/src
    python scripts/e40_first_cell_metrics.py \
        --manifest .../darts100_architectures.csv \
        --checkpoint-dir outputs/e38b/checkpoints \
        --epoch 10 \
        --data-root /workspace/robust_metric_lab_nas/data/cifar10 \
        --output outputs/e40/first_cell_metrics.csv \
        --cell 0
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from robust_metric_lab import metrics as metrics_module  # noqa: E402
from robust_metric_lab.adv_excess_batched import compute_adv_excess_batched  # noqa: E402
from robust_metric_lab.darts_space import DartsCell  # noqa: E402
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
FIELDS = ("arch_id", "cell", "metric_name", "value", "status", "error", "runtime_sec")


class SingleCellRecorder:
    """Drop-in replacement for ``ActivationRecorder`` that records one cell.

    The cell final output alone would leave only one anchor, which makes every
    layer-pair metric (flow correlation, consistency, FSP, E36 drift) and
    adv_excess undefined.  Recording the two preprocess outputs and the four
    intermediate node outputs gives six anchors inside the same cell, so the
    full metric set stays computable while still describing only cell 0.
    """

    def __init__(self, model: torch.nn.Module, activation_mode: str = "all_leaf"):
        self.model = model
        self.outputs: list[torch.Tensor] = []
        self._restore = None
        self._cell_index = int(getattr(model, "_probe_cell_index", 0))

    def _resolve_cells(self):
        if hasattr(self.model, "cells"):
            return self.model.cells
        for module in self.model.modules():
            if hasattr(module, "cells"):
                return module.cells
        raise AttributeError("no module with a .cells attribute found on the model")

    def __enter__(self) -> "SingleCellRecorder":
        target = self._resolve_cells()[self._cell_index]
        outputs = self.outputs
        original = DartsCell.forward

        def probing_forward(cell, s0, s1):
            if cell is not target:
                return original(cell, s0, s1)
            states = [cell.preprocess0(s0), cell.preprocess1(s1)]
            for node in range(cell._steps):
                left = cell._ops[2 * node](states[cell._indices[2 * node]])
                right = cell._ops[2 * node + 1](states[cell._indices[2 * node + 1]])
                states.append(left + right)
            for state in states:
                if torch.is_tensor(state) and state.dim() == 4:
                    outputs.append(state.detach())
            return torch.cat([states[index] for index in cell._concat], dim=1)

        DartsCell.forward = probing_forward
        self._restore = lambda: setattr(DartsCell, "forward", original)
        return self

    def __exit__(self, *exc) -> bool:
        if self._restore is not None:
            self._restore()
            self._restore = None
        return False


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--epoch", type=int, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cell", type=int, default=0)
    parser.add_argument("--checkpoint-pattern", default="arch_{arch_id}_epoch_{epoch}_seed_0.pt")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args(argv)


def load_done(path: Path) -> dict[tuple[str, str], dict[str, object]]:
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
    loader = make_model_loader(args.device)

    # Route every metric computer through the single-cell recorder.
    metrics_module.ActivationRecorder = SingleCellRecorder
    try:
        from robust_metric_lab import adv_excess_batched as _ae

        if hasattr(_ae, "ActivationRecorder"):
            _ae.ActivationRecorder = SingleCellRecorder
    except Exception:  # noqa: BLE001 - optional module
        pass

    names = list(METRIC_BY_NAME)
    done = load_done(args.output)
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
            model._probe_cell_index = args.cell  # type: ignore[attr-defined]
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
                except Exception as exc:  # noqa: BLE001 - keep per-metric failures
                    status, error = "failed", f"{type(exc).__name__}: {exc}"
                writer.writerow(
                    {
                        "arch_id": arch_id,
                        "cell": args.cell,
                        "metric_name": name,
                        "value": value,
                        "status": status,
                        "error": error,
                        "runtime_sec": round(time.monotonic() - started, 3),
                    }
                )
                handle.flush()
            print(
                f"[{position}/{len(frame)}] arch {arch_id} done ({len(pending)} metrics)",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
