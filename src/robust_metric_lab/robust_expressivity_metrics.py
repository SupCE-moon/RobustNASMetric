"""Seventh-generation robust-expressivity probes (E49), self-designed.

The family couples two quantities computed on the same 64 CIFAR-10 probe
images:

* an activation-pattern class margin (nearest-other-class Hamming distance in
  normalised binary activation-pattern space), measuring whether the
  architecture realises class-separating expressive structure;
* a first-order L_inf robustness margin and its input-gradient sensitivity of
  the standardised logit margin, measuring whether that structure survives a
  small adversarial perturbation.

All seven metrics are probes only: no weight update and no adversarial
training is performed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .expanded_expressivity_metrics import _extract_logits
from .expanded_expressivity_v5_metrics import (
    _dot_matrix,
    _finite_mean,
    _layer_patterns,
)
from .expanded_expressivity_v6_metrics import _hamming_distances
from .expressivity_metrics import _stable_logdet


EXPV7_METRIC_NAMES = (
    "expv7_robust_standardized_margin",
    "expv7_pattern_class_margin",
    "expv7_robust_weighted_pattern_margin",
    "expv7_certified_pattern_margin",
    "expv7_robust_weighted_pattern_logdet",
)

# CIFAR-10 normalisation constants used by the project's student runners.
_PIXEL_STANDARD_DEVIATION = (63.0 / 255.0, 62.1 / 255.0, 66.7 / 255.0)


@dataclass(frozen=True)
class RobustExpressivityResult:
    robust_standardized_margin: float
    pattern_class_margin: float
    robust_weighted_pattern_margin: float
    certified_pattern_margin: float
    robust_weighted_pattern_logdet: float
    num_samples: int
    num_activation_layers: int

    def to_metric_map(self) -> dict[str, float]:
        return {
            "expv7_robust_standardized_margin": self.robust_standardized_margin,
            "expv7_pattern_class_margin": self.pattern_class_margin,
            "expv7_robust_weighted_pattern_margin": self.robust_weighted_pattern_margin,
            "expv7_certified_pattern_margin": self.certified_pattern_margin,
            "expv7_robust_weighted_pattern_logdet": self.robust_weighted_pattern_logdet,
        }


def _standardized_margin_and_sensitivity(
    model: nn.Module,
    inputs: torch.Tensor,
    labels: torch.Tensor,
    *,
    batch_size: int = 8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return per-sample standardised logit margin and pixel-space L_inf sensitivity.

    ``sensitivity_i = ||grad_x z_i||_{inf -> 1}`` in pixel units, where
    ``z_i = (f_{y_i}(x_i) - max_{k != y_i} f_k(x_i)) / std(f(x_i))``.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    model.eval()
    model.zero_grad(set_to_none=True)
    n = int(inputs.shape[0])
    label_vec = torch.as_tensor(labels).detach().to("cpu").reshape(-1).to(torch.long)
    if label_vec.shape[0] != n:
        raise ValueError("labels must have one entry per input")
    device = inputs.device
    pixel_std = torch.tensor(
        _PIXEL_STANDARD_DEVIATION, dtype=torch.float64, device=device
    ).view(1, 3, 1, 1)
    margins: list[torch.Tensor] = []
    sensitivities: list[torch.Tensor] = []
    with torch.enable_grad():
        for start in range(0, n, batch_size):
            stop = min(start + batch_size, n)
            chunk = inputs[start:stop].detach().clone().requires_grad_(True)
            logits = _extract_logits(model(chunk)).float()
            if logits.ndim != 2 or int(logits.shape[1]) < 2:
                raise ValueError("model logits must have shape (N, C) with C >= 2")
            target = label_vec[start:stop].to(device)
            if bool((target < 0).any()) or bool((target >= logits.shape[1]).any()):
                raise ValueError("label outside the logit class range")
            true_logit = logits.gather(1, target[:, None]).squeeze(1)
            masked = logits.scatter(1, target[:, None], float("-inf"))
            best_other = masked.max(dim=1).values
            spread = logits.std(dim=1).clamp_min(1e-12)
            z = (true_logit - best_other) / spread
            grad = torch.autograd.grad(z.sum(), chunk, retain_graph=False)[0]
            # The student inputs are normalised per channel; multiplying by
            # the channel standard deviation expresses the L_inf dual norm in
            # the original pixel budget epsilon=8/255.
            sensitivity = (
                grad.to(torch.float64).abs() * pixel_std.to(grad.dtype)
            ).sum(dim=(1, 2, 3))
            margins.append(z.detach().to("cpu", dtype=torch.float64))
            sensitivities.append(sensitivity.detach().to("cpu", dtype=torch.float64))
    model.zero_grad(set_to_none=True)
    return torch.cat(margins), torch.cat(sensitivities)


def _pattern_class_margins(
    patterns: torch.Tensor, labels: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return per-sample nearest-other-class Hamming margins and full distances."""
    n = int(patterns.shape[0])
    dots = _dot_matrix(patterns)
    distances = _hamming_distances(patterns, dots, normalize=True)
    same = labels[:, None] == labels[None, :]
    other = (~same) & (~torch.eye(n, dtype=torch.bool))
    other_min = distances.masked_fill(~other, float("inf")).min(dim=1).values
    valid = torch.isfinite(other_min)
    out = torch.full((n,), float("nan"), dtype=torch.float64, device=distances.device)
    out[valid] = other_min[valid]
    return out, distances


def _robust_weighted_pattern_logdet(
    distances: torch.Tensor, robust_z: torch.Tensor
) -> float:
    """Per-sample logdet of a robustness-weighted, adaptive-width kernel."""
    n = int(distances.shape[0])
    if n < 2:
        return float("nan")
    off_diagonal = distances[~torch.eye(n, dtype=torch.bool)]
    if off_diagonal.numel() == 0:
        return float("nan")
    tau = float(torch.median(off_diagonal))
    if not math.isfinite(tau) or tau <= 1e-9:
        kernel = torch.eye(n, dtype=torch.float64, device=distances.device)
    else:
        kernel = torch.exp(-distances.to(torch.float64) / tau)
    weights = torch.sigmoid(robust_z.to(torch.float64))
    mean_weight = float(weights.mean())
    if not math.isfinite(mean_weight) or mean_weight <= 1e-12:
        return float("nan")
    weights = weights / mean_weight
    kernel = kernel * weights[:, None] * weights[None, :]
    kernel = 0.5 * (kernel + kernel.T) + torch.eye(
        n, dtype=torch.float64, device=distances.device
    )
    logdet = _stable_logdet(kernel)
    if not math.isfinite(logdet):
        return float("nan")
    return float(logdet / float(n))


def compute_robust_expressivity_metrics(
    model: nn.Module,
    inputs: torch.Tensor,
    labels: torch.Tensor,
    *,
    epsilon: float = 8.0 / 255.0,
    batch_size: int = 8,
) -> RobustExpressivityResult:
    """Compute the E49 robust-expressivity family on clean probe inputs."""
    n = int(inputs.shape[0])
    label_vec = torch.as_tensor(labels).detach().to("cpu").reshape(-1).to(torch.long)
    if label_vec.shape[0] != n:
        raise ValueError("labels must have one entry per input")
    if n < 1:
        raise ValueError("inputs must be non-empty")

    clean_z, sensitivity = _standardized_margin_and_sensitivity(
        model, inputs, label_vec, batch_size=batch_size
    )
    robust_z = clean_z - float(epsilon) * sensitivity
    # A bounded, smooth weight keeps wrong but confident samples from
    # dominating the product metrics while still ranking them low.
    robustness_weight = F.softplus(robust_z)
    robust_margin = float(robustness_weight.mean())
    certified_radius = torch.log1p(
        torch.clamp(clean_z, min=0.0) / (sensitivity + 1e-6)
    )

    layers = _layer_patterns(model, inputs)
    pattern_margins: list[float] = []
    weighted_margins: list[float] = []
    certified_margins: list[float] = []
    weighted_logdets: list[float] = []
    for patterns in layers:
        if patterns.shape[0] != n:
            continue
        h, distances = _pattern_class_margins(patterns, label_vec)
        valid = torch.isfinite(h)
        if bool(valid.any()):
            h_valid = h[valid]
            pattern_margins.append(float(h_valid.mean()))
            weighted_margins.append(
                float((h_valid * robustness_weight[valid]).mean())
            )
            certified_margins.append(
                float((h_valid * certified_radius[valid]).mean())
            )
        weighted_logdets.append(
            _robust_weighted_pattern_logdet(distances, robust_z)
        )

    return RobustExpressivityResult(
        robust_standardized_margin=robust_margin,
        pattern_class_margin=_finite_mean(pattern_margins),
        robust_weighted_pattern_margin=_finite_mean(weighted_margins),
        certified_pattern_margin=_finite_mean(certified_margins),
        robust_weighted_pattern_logdet=_finite_mean(weighted_logdets),
        num_samples=n,
        num_activation_layers=len(layers),
    )
