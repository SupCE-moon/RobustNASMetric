"""Compute E43 adversarial-excess + expressivity metrics on frozen checkpoints.

Supports the same three spaces as E42:
  * darts  (100 architectures, epochs 0/10/100)
  * nb201  (64 architectures, epochs 0/5/10/25/50)
  * rb40   (40 mature models, single setting rb40_mature)

Output: one long-format CSV per setting in ``--output-dir`` named
``<setting>_adv_expressivity.csv`` with columns
``setting, arch_id, epoch, metric_name, value, status, error, runtime_sec``.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from robust_metric_lab.adv_expressivity_metrics import (  # noqa: E402
    ADV_EXPRESSIVITY_METRIC_NAMES,
    compute_adv_expressivity_metrics,
)
from robust_metric_lab.student_benchmark import (  # noqa: E402
    BenchmarkManifestItem,
    EPSILON,
    load_darts_items,
    load_nb201_items,
    load_rb40_items,
    resolve_under_root,
)
from robust_metric_lab.student_runner import (  # noqa: E402
    _DefaultMetricComputer,
    load_cifar10_samples,
)

FIELDS = (
    "setting",
    "arch_id",
    "epoch",
    "metric_name",
    "value",
    "status",
    "error",
    "runtime_sec",
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=("darts", "nb201", "rb40"), required=True)
    parser.add_argument("--bundle-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, nargs="+")
    parser.add_argument(
        "--e10-checkpoint-dir",
        type=Path,
        help="Checkpoint directory for the project-trained DARTS e10 checkpoints.",
    )
    parser.add_argument("--nb201-library-root", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    return parser.parse_args(argv)


def setting_label(benchmark: str, epoch: int | None) -> str:
    if epoch is None:
        return "rb40_mature"
    return f"{benchmark}_e{epoch}"


def build_items(args: argparse.Namespace) -> list[BenchmarkManifestItem]:
    root = args.bundle_root.resolve()
    if args.benchmark == "darts":
        manifest = resolve_under_root(root, "manifests/darts100_architectures.csv")
        items = load_darts_items(manifest, root)
        epochs = list(args.epochs) if args.epochs else [0, 10, 100]
        base = [item for item in items if item.checkpoint_epoch == 0]
        selected: list[BenchmarkManifestItem] = []
        for epoch in epochs:
            if epoch == 0:
                selected.extend(item for item in items if item.checkpoint_epoch == 0)
            elif epoch == 100:
                selected.extend(item for item in items if item.checkpoint_epoch == 100)
            elif epoch == 10:
                if args.e10_checkpoint_dir is None:
                    raise ValueError("--e10-checkpoint-dir is required for DARTS e10")
                selected.extend(
                    replace(
                        item,
                        checkpoint_epoch=10,
                        checkpoint_path=args.e10_checkpoint_dir
                        / f"arch_{item.model_or_arch_id}_epoch_10_seed_0.pt",
                    )
                    for item in base
                )
            else:
                raise ValueError(f"unsupported DARTS epoch: {epoch}")
        return selected
    if args.benchmark == "nb201":
        manifest = resolve_under_root(root, "manifests/nb201_64_architectures.csv")
        items = load_nb201_items(manifest, root)
        epochs = set(args.epochs) if args.epochs else {0, 5, 10, 25, 50}
        return [item for item in items if item.checkpoint_epoch in epochs]
    manifest = resolve_under_root(root, "manifests/rb40_models.csv")
    return load_rb40_items(manifest, root)


def make_loader(args: argparse.Namespace):
    if args.benchmark == "darts":
        from evaluate_darts100_student import make_model_loader

        return make_model_loader(args.device)
    if args.benchmark == "nb201":
        import functools

        from evaluate_nb201_student import build_nb201_model, make_model_loader

        library_root = args.nb201_library_root
        if library_root is None:
            for ancestor in (args.bundle_root.resolve(), *args.bundle_root.resolve().parents):
                candidate = ancestor / "third_party" / "nasrobbench201" / "libnas" / "lib"
                if candidate.is_dir():
                    library_root = candidate
                    break
        if library_root is not None:
            return make_model_loader(
                args.device,
                build_model_fn=functools.partial(build_nb201_model, library_root=library_root),
            )
        return make_model_loader(args.device)
    from evaluate_rb40_student import make_model_loader

    return make_model_loader(args.bundle_root.resolve(), args.device)


def _is_finite_value(value: object) -> bool:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(parsed)


def load_rows(path: Path) -> dict[tuple[str, str], dict[str, object]]:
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
    items = build_items(args)
    if args.limit is not None:
        items = items[: args.limit]
    if not items:
        raise ValueError("no manifest items selected")
    if args.batch_size <= 0:
        raise ValueError("batch_size must be positive")

    samples = load_cifar10_samples(args.data_root, args.device)
    clean, labels = _DefaultMetricComputer(samples)._inputs()
    loader = make_loader(args)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    by_setting: dict[str, list[BenchmarkManifestItem]] = {}
    for item in items:
        by_setting.setdefault(setting_label(args.benchmark, item.checkpoint_epoch), []).append(item)

    for setting, setting_items in sorted(by_setting.items()):
        output = args.output_dir / f"{setting}_adv_expressivity.csv"
        done = load_rows(output)
        write_header = not output.exists()
        with output.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(FIELDS))
            if write_header:
                writer.writeheader()
            for position, item in enumerate(setting_items, start=1):
                arch_id = item.model_or_arch_id
                pending = [n for n in ADV_EXPRESSIVITY_METRIC_NAMES if (arch_id, n) not in done]
                if not pending:
                    continue
                started = time.monotonic()
                status, error = "ok", ""
                values: dict[str, float] = {}
                model = None
                try:
                    model = loader(item)
                    model.eval()
                    values = compute_adv_expressivity_metrics(
                        model,
                        clean,
                        labels,
                        epsilon=EPSILON,
                        batch_size=args.batch_size,
                    ).to_metric_map()
                except Exception as exc:  # noqa: BLE001 - recorded per architecture
                    status, error = "failed", f"{type(exc).__name__}: {exc}"
                finally:
                    model = None
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                elapsed = round(time.monotonic() - started, 3)
                for name in pending:
                    writer.writerow(
                        {
                            "setting": setting,
                            "arch_id": arch_id,
                            "epoch": "" if item.checkpoint_epoch is None else item.checkpoint_epoch,
                            "metric_name": name,
                            "value": values.get(name, "") if status == "ok" else "",
                            "status": status,
                            "error": error,
                            "runtime_sec": elapsed,
                        }
                    )
                handle.flush()
                print(
                    f"[{setting} {position}/{len(setting_items)}] arch={arch_id} pending={len(pending)}",
                    flush=True,
                )
        print(f"wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
