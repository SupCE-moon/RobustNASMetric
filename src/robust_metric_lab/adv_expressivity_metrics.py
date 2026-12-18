"""E43: combine adversarial-excess drift with expressivity boundaries.

All metrics here are lower-is-better and use the same frozen protocol as the
other E-series metrics: clean CIFAR-10 sample batch, FGSM(epsilon=8/255,
pgd_steps=1) adversarial perturbation, and a deterministic PCG64 random-sign
L-infinity control baseline.

The representation geometry is the one used by the expanded expressivity
metrics (E42): spatially mean-pooled Conv2d feature maps, layer-wise centring
with respect to the clean batch mean and per-sample L2 normalisation.  The
adversarial-excess drift is still the half-Euclidean distance between
unit-centred vectors, evaluated on the same layer geometry, so that the
drift and the expressivity boundary live in one coordinate system.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn as nn

from .adv_excess_metric import fixed_random_linf, _sample_median
from .attacks import make_adversarial
from .expanded_expressivity_metrics import (
    _label_cka,
    _linear_probe_loo,
    _nearest_class_margin,
)
from .metrics import _anchor_indices


ADV_EXPRESSIVITY_METRIC_NAMES = (
    "feature_adv_excess_rel_margin",
    "feature_adv_excess_gap_margin",
    "feature_adv_excess_gap_probe",
    "feature_adv_excess_gap_cka",
    "feature_adv_excess_discriminative",
)

_EPS = 1e-12


@dataclass(frozen=True)
class AdvExpressivityResult:
    adv_excess_rel_margin: float
    adv_excess_gap_margin: float
    adv_excess_gap_probe: float
    adv_excess_gap_cka: float
    adv_excess_discriminative: float
    num_samples: int
    num_anchors: int

    def to_metric_map(self) -> dict[str, float]:
        return {
            "feature_adv_excess_rel_margin": float(self.adv_excess_rel_margin),
            "feature_adv_excess_gap_margin": float(self.adv_excess_gap_margin),
            "feature_adv_excess_gap_probe": float(self.adv_excess_gap_probe),
            "feature_adv_excess_gap_cka": float(self.adv_excess_gap_cka),
            "feature_adv_excess_discriminative": float(self.adv_excess_discriminative),
        }


def _capture_pooled_conv_layers(
    model: nn.Module,
    inputs: torch.Tensor,
    batch_size: int = 8,
) -> list[torch.Tensor]:
    """Capture spatially mean-pooled Conv2d outputs as CPU float32 [N, C]."""
    model.eval()
    n = int(inputs.shape[0])
    conv_layers = [module for module in model.modules() if isinstance(module, nn.Conv2d)]
    chunks: list[list[torch.Tensor]] = [[] for _ in conv_layers]
    handles: list[torch.utils.hooks.RemovableHandle] = []

    def make_hook(index: int):
        def hook(_module, _inputs, output):
            if not torch.is_tensor(output) or output.ndim != 4:
                return
            pooled = output.detach().mean(dim=(2, 3)).to(torch.float32).cpu()
            if pooled.numel() > 0:
                chunks[index].append(pooled)

        return hook

    for index, module in enumerate(conv_layers):
        handles.append(module.register_forward_hook(make_hook(index)))

    try:
        with torch.no_grad():
            for start in range(0, n, batch_size):
                model(inputs[start : start + batch_size])
    finally:
        for handle in handles:
            handle.remove()

    layers: list[torch.Tensor] = []
    for layer_chunks in chunks:
        if not layer_chunks:
            continue
        joined = torch.cat(layer_chunks, dim=0)
        if joined.shape[0] != n or joined.shape[1] == 0:
            continue
        if not torch.isfinite(joined).all():
            raise ValueError("nonfinite pooled conv feature")
        layers.append(joined)
    return layers


def _normalise_rows(values: torch.Tensor) -> torch.Tensor:
    norms = values.norm(dim=1, keepdim=True).clamp_min(_EPS)
    return values / norms


def _align_views(
    clean_layers: list[torch.Tensor],
    adversarial_layers: list[torch.Tensor],
    random_layers: list[torch.Tensor],
    n: int,
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Build clean-centred, row-normalised feature triples per layer."""
    if not (len(clean_layers) == len(adversarial_layers) == len(random_layers)):
        raise ValueError("conv layer count changed between clean, adversarial and random views")
    aligned: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for clean, adversarial, random in zip(clean_layers, adversarial_layers, random_layers):
        if clean.shape != adversarial.shape or clean.shape != random.shape:
            raise ValueError("conv layer shapes changed between clean, adversarial and random views")
        if clean.shape[0] != n or clean.shape[1] == 0:
            continue
        c = clean.to(torch.float64)
        a = adversarial.to(torch.float64) - c.mean(dim=0, keepdim=True)
        r = random.to(torch.float64) - c.mean(dim=0, keepdim=True)
        c = c - c.mean(dim=0, keepdim=True)
        c = _normalise_rows(c)
        a = _normalise_rows(a)
        r = _normalise_rows(r)
        if float(c.norm(dim=1).max()) < _EPS:
            continue
        aligned.append((c, a, r))
    return aligned


def _distance(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    return 0.5 * (left - right).norm(p=2, dim=1)


def _class_centroid_margin(
    features: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
) -> torch.Tensor:
    """Per-sample normalised cosine margin to clean class centroids."""
    n = int(features.shape[0])
    centroids = []
    for class_index in range(num_classes):
        mask = targets == class_index
        if bool(mask.any()):
            centroid = features[mask].mean(dim=0)
            norm = centroid.norm().clamp_min(_EPS)
            centroids.append(centroid / norm)
        else:
            centroids.append(torch.zeros(features.shape[1], dtype=torch.float64))
    matrix = torch.stack(centroids, dim=0)
    distances = (1.0 - features @ matrix.T).clamp_min(0.0)
    rows = torch.arange(n, device=distances.device)
    same = distances[rows, targets]
    other = distances.clone()
    other[rows, targets] = float("inf")
    other_min = other.min(dim=1).values
    return (other_min - same) / (other_min + same + _EPS)


def _class_means(features: torch.Tensor, targets: torch.Tensor, num_classes: int) -> torch.Tensor:
    means = []
    for class_index in range(num_classes):
        mask = targets == class_index
        if bool(mask.any()):
            means.append(features[mask].mean(dim=0))
        else:
            means.append(torch.zeros(features.shape[1], dtype=torch.float64))
    return torch.stack(means, dim=0)


def compute_adv_expressivity_metrics(
    model: nn.Module,
    inputs: torch.Tensor,
    labels: torch.Tensor,
    *,
    epsilon: float,
    max_layers: int = 4,
    batch_size: int = 8,
) -> AdvExpressivityResult:
    """Compute the five E43 metrics on one model and a fixed clean batch."""
    if inputs.ndim != 4 or inputs.shape[0] == 0 or labels.shape[0] != inputs.shape[0]:
        raise ValueError("inputs must be NCHW with matching labels")
    if not (math.isfinite(epsilon) and epsilon >= 0):
        raise ValueError("epsilon must be finite and nonnegative")
    n = int(inputs.shape[0])
    model.eval()
    clean = inputs.detach()
    adversarial = make_adversarial(
        model, clean, labels, "fgsm", epsilon, pgd_steps=1
    ).detach()
    random_input = fixed_random_linf(clean, epsilon, range(n)).detach()

    clean_layers = _capture_pooled_conv_layers(model, clean, batch_size=batch_size)
    adv_layers = _capture_pooled_conv_layers(model, adversarial, batch_size=batch_size)
    rand_layers = _capture_pooled_conv_layers(model, random_input, batch_size=batch_size)
    layers = _align_views(clean_layers, adv_layers, rand_layers, n)
    if len(layers) < 2:
        raise ValueError("E43 metrics require at least two valid conv layers")

    labels_cpu = labels.reshape(-1).to(torch.long).cpu()
    classes = torch.unique(labels_cpu, sorted=True)
    if int(classes.numel()) < 2:
        raise ValueError("E43 metrics require at least two classes")
    targets = torch.searchsorted(classes, labels_cpu)
    num_classes = int(classes.numel())

    indices = tuple(_anchor_indices(len(layers), max_layers=max_layers))
    if len(indices) < 2:
        raise ValueError("E43 metrics require at least two anchor layers")
    anchors = [layers[index] for index in indices]

    excess_columns: list[torch.Tensor] = []
    margin_columns: list[torch.Tensor] = []
    gap_margin_columns: list[torch.Tensor] = []
    gap_probe_columns: list[torch.Tensor] = []
    gap_cka_columns: list[torch.Tensor] = []
    discriminative_columns: list[torch.Tensor] = []

    for clean_l, adv_l, rand_l in anchors:
        d_adv = _distance(clean_l, adv_l)
        d_rand = _distance(clean_l, rand_l)
        excess_columns.append(d_adv - d_rand)

        margin_columns.append(_class_centroid_margin(clean_l, targets, num_classes))

        # Expressivity gap: adversarial perturbation should hurt an
        # expressivity proxy more than the matched random-sign control does.
        gap_margin_columns.append(
            torch.tensor(
                _nearest_class_margin([rand_l], targets, num_classes),
                dtype=torch.float64,
            )
            - torch.tensor(
                _nearest_class_margin([adv_l], targets, num_classes),
                dtype=torch.float64,
            )
        )
        gap_probe_columns.append(
            torch.tensor(
                _linear_probe_loo(rand_l, targets, num_classes),
                dtype=torch.float64,
            )
            - torch.tensor(
                _linear_probe_loo(adv_l, targets, num_classes),
                dtype=torch.float64,
            )
        )
        gap_cka_columns.append(
            torch.tensor(
                _label_cka(rand_l, targets, num_classes),
                dtype=torch.float64,
            )
            - torch.tensor(
                _label_cka(adv_l, targets, num_classes),
                dtype=torch.float64,
            )
        )

        clean_means = _class_means(clean_l, targets, num_classes)
        centered_means = clean_means - clean_means.mean(dim=0, keepdim=True)
        try:
            _, singular_values, vh = torch.linalg.svd(centered_means, full_matrices=False)
        except RuntimeError:
            singular_values = torch.zeros(1, dtype=torch.float64)
            vh = torch.zeros((1, clean_l.shape[1]), dtype=torch.float64)
        if singular_values.numel() > 0 and float(singular_values[0]) > _EPS:
            rank = int((singular_values > (singular_values[0] * 1e-8)).sum().item())
            basis = vh[: max(1, rank)].T
            pc = clean_l @ basis
            pa = adv_l @ basis
            pr = rand_l @ basis
            # unit-centre each projected sample before the angular distance
            pc = pc - pc.mean(dim=1, keepdim=True)
            pa = pa - pa.mean(dim=1, keepdim=True)
            pr = pr - pr.mean(dim=1, keepdim=True)
            pc_norm = pc.norm(dim=1, keepdim=True).clamp_min(_EPS)
            pa_norm = pa.norm(dim=1, keepdim=True).clamp_min(_EPS)
            pr_norm = pr.norm(dim=1, keepdim=True).clamp_min(_EPS)
            pc, pa, pr = pc / pc_norm, pa / pa_norm, pr / pr_norm
            disc = _distance(pc, pa) - _distance(pc, pr)
        else:
            disc = torch.full((n,), float("nan"), dtype=torch.float64)
        discriminative_columns.append(disc)

    excess = _sample_median(torch.stack(excess_columns, dim=1))
    margin = _sample_median(torch.stack(margin_columns, dim=1))
    gap_margin = _median_scalar(gap_margin_columns)
    gap_probe = _median_scalar(gap_probe_columns)
    gap_cka = _median_scalar(gap_cka_columns)
    discriminative = _sample_median(torch.stack(discriminative_columns, dim=1))

    capacity = 0.5 * (1.0 + margin.clamp(min=-1.0, max=1.0))
    denominator = capacity.clamp_min(0.05) + 1e-6
    rel_margin = (excess / denominator).mean()

    values = [
        float(rel_margin.item()),
        float(gap_margin.item()),
        float(gap_probe.item()),
        float(gap_cka.item()),
        float(discriminative.mean().item()),
    ]
    if any(not math.isfinite(value) for value in values):
        raise ValueError("E43 metrics produced a nonfinite value")

    return AdvExpressivityResult(
        adv_excess_rel_margin=values[0],
        adv_excess_gap_margin=values[1],
        adv_excess_gap_probe=values[2],
        adv_excess_gap_cka=values[3],
        adv_excess_discriminative=values[4],
        num_samples=n,
        num_anchors=len(anchors),
    )


def _median_scalar(values: list[torch.Tensor]) -> torch.Tensor:
    ordered = torch.sort(torch.stack(values)).values
    count = int(ordered.numel())
    if count % 2:
        return ordered[count // 2]
    return (ordered[count // 2 - 1] + ordered[count // 2]) / 2.0
