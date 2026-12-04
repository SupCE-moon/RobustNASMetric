"""E38: DARTS adv-excess variants.

Rebuilds the frozen adv-excess metric (``feature_adv_excess_centered_unit_l2``)
and three proposed variants on the darts100 manifest, at epoch 0 or 100.
Writes a long CSV so the ranking analysis can be done offline:

    arch_id, epoch, variant, value, adv_drift_mean, random_drift_mean

Variants
--------
baseline_l2   # 0.5 * || unit(f_adv) - unit(f_clean) ||, minus the same for a
              # fixed random sign perturbation; median over anchor layers.
v1_rel_norm   # || f_adv - f_clean || / || f_clean ||  (keeps magnitude)
v2_std_norm   # || f_adv - f_clean || / std(f_clean)   (scale-normalised)
v5_max_layer  # baseline per-layer excess, aggregated with max instead of median

Usage on the server (inside the wangjiahao container):

    export PYTHONPATH=/workspace/robust_metric_git/src
    python scripts/e38_adv_excess_variants.py --epoch 0 \
        --output outputs/e38/adv_excess_variants_darts_e0.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import torch

from robust_metric_lab.adv_excess_metric import _unit_centered, fixed_random_linf
from robust_metric_lab.attacks import make_adversarial
from robust_metric_lab.metrics import ActivationRecorder, _anchor_indices
from robust_metric_lab.student_benchmark import (
    EPSILON,
    SAMPLE_OFFSET,
    load_darts_items,
    resolve_under_root,
)
from robust_metric_lab.student_runner import load_cifar10_samples
from evaluate_darts100_student import make_model_loader

VARIANTS = ("baseline_l2", "v1_rel_norm", "v2_std_norm", "v5_max_layer")


def record_features(model, inputs):
    with torch.no_grad():
        with ActivationRecorder(model, activation_mode="all_leaf") as recorder:
            model(inputs)
        return recorder.outputs


def layer_drift(clean, other, variant):
    c = clean.double().flatten(1)
    o = other.double().flatten(1)
    if variant in ("baseline_l2", "v5_max_layer"):
        return 0.5 * (_unit_centered(c) - _unit_centered(o)).norm(p=2, dim=1)
    if variant == "v1_rel_norm":
        return (o - c).norm(p=2, dim=1) / (c.norm(p=2, dim=1) + 1e-12)
    if variant == "v2_std_norm":
        return (o - c).norm(p=2, dim=1) / (c.std(dim=1) + 1e-12)
    raise ValueError(f"unknown variant: {variant}")


def compute_variant(model, clean, labels, variant, max_layers=4):
    adversarial = make_adversarial(model, clean, labels, "fgsm", EPSILON, pgd_steps=1)
    random_input = fixed_random_linf(
        clean, EPSILON, range(SAMPLE_OFFSET, SAMPLE_OFFSET + int(clean.shape[0]))
    )
    clean_features = record_features(model, clean)
    adversarial_features = record_features(model, adversarial)
    random_features = record_features(model, random_input)

    indices = _anchor_indices(len(clean_features), max_layers=max_layers)
    adv = torch.stack(
        [layer_drift(clean_features[h], adversarial_features[h], variant) for h in indices]
    )
    rnd = torch.stack(
        [layer_drift(clean_features[h], random_features[h], variant) for h in indices]
    )
    excess = adv - rnd
    per_sample = excess.max(dim=0).values if variant == "v5_max_layer" else excess.median(dim=0).values
    return {
        "value": float(per_sample.mean()),
        "adv_drift_mean": float(adv.mean()),
        "random_drift_mean": float(rnd.mean()),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--epoch", type=int, choices=(0, 100), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--variants", default=",".join(VARIANTS))
    args = parser.parse_args(argv)

    variants = [item.strip() for item in args.variants.split(",") if item.strip()]
    unknown = [item for item in variants if item not in VARIANTS]
    if unknown:
        parser.error(f"unknown variants: {', '.join(unknown)}")

    bundle_root = args.bundle_root.resolve()
    manifest = resolve_under_root(bundle_root, "manifests/darts100_architectures.csv")
    items = [item for item in load_darts_items(manifest, bundle_root) if item.checkpoint_epoch == args.epoch]
    if args.limit is not None:
        items = items[: args.limit]

    clean, labels = load_cifar10_samples(args.data_root, args.device)
    loader = make_model_loader(args.device)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for position, item in enumerate(items, start=1):
        model = loader(item)
        try:
            for variant in variants:
                metrics = compute_variant(model, clean, labels, variant)
                rows.append(
                    {
                        "arch_id": item.model_or_arch_id,
                        "epoch": args.epoch,
                        "variant": variant,
                        "value": metrics["value"],
                        "adv_drift_mean": metrics["adv_drift_mean"],
                        "random_drift_mean": metrics["random_drift_mean"],
                        "parameter_count": item.metadata.get("parameter_count", ""),
                        "final_clean_accuracy": item.metadata.get("final_clean_accuracy", ""),
                        "final_robust_accuracy": item.metadata.get("final_robust_accuracy", ""),
                    }
                )
        finally:
            del model
            if args.device.startswith("cuda"):
                torch.cuda.empty_cache()
        if position % 10 == 0 or position == len(items):
            print(f"[{position}/{len(items)}] arch={item.model_or_arch_id}", flush=True)

    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()) if rows else [])
        if rows:
            writer.writeheader()
            writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
