"""Third-generation expressivity probes (E45).

E44 used a per-layer *normalised* Hamming similarity kernel, while the strong
ECoM3 signal comes from a single Hamming-distance matrix over the
concatenated ReLU patterns of all layers.  E45 keeps the concatenated view
and probes several kernel/scale choices:

* ``expv3_relu_sim_logdet``: logdet of ``1 - D/width`` over concatenated patterns.
* ``expv3_relu_rbf_logdet``: logdet of an RBF Hamming kernel with median scale.
* ``expv3_relu_cosine_logdet``: logdet of the binary-pattern cosine kernel.
* ``expv3_relu_raw_logdet_norm``: ECoM3-style raw Hamming logdet / width.
* ``expv3_relu_sim_erank``: effective rank of the normalised similarity kernel.
* ``expv3_relu_mean_distance``: mean off-diagonal Hamming distance / width.
* ``expv3_relu_active_fraction``: mean fraction of active ReLU entries.

All metrics are computed on clean inputs with ``model.eval()`` and never
update parameters.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn

from .expressivity_metrics import (
    _forward_outputs,
    _stable_eigvalsh,
    _stable_logdet,
)
from .expanded_expressivity_metrics import _extract_logits


EXPV3_METRIC_NAMES = (
    "expv3_relu_sim_logdet",
    "expv3_relu_rbf_logdet",
    "expv3_relu_cosine_logdet",
    "expv3_relu_raw_logdet_norm",
    "expv3_relu_sim_erank",
    "expv3_relu_mean_distance",
    "expv3_relu_active_fraction",
)


@dataclass(frozen=True)
class ExpandedExpressivityV3Result:
    relu_sim_logdet: float
    relu_rbf_logdet: float
    relu_cosine_logdet: float
    relu_raw_logdet_norm: float
    relu_sim_erank: float
    relu_mean_distance: float
    relu_active_fraction: float
    num_samples: int
    num_relu_width: int

    def to_metric_map(self) -> dict[str, float]:
        return {
            "expv3_relu_sim_logdet": float(self.relu_sim_logdet),
            "expv3_relu_rbf_logdet": float(self.relu_rbf_logdet),
            "expv3_relu_cosine_logdet": float(self.relu_cosine_logdet),
            "expv3_relu_raw_logdet_norm": float(self.relu_raw_logdet_norm),
            "expv3_relu_sim_erank": float(self.relu_sim_erank),
            "expv3_relu_mean_distance": float(self.relu_mean_distance),
            "expv3_relu_active_fraction": float(self.relu_active_fraction),
        }


def _relu_patterns_v3(model: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    activations = _forward_outputs(
        model,
        inputs,
        lambda module, output: isinstance(module, nn.ReLU) and output.ndim >= 2,
    )
    if activations.shape[1] == 0:
        return torch.zeros((int(inputs.shape[0]), 0), dtype=torch.float64)
    return (activations > 0).to(torch.float64)


def _distance_matrix(patterns: torch.Tensor) -> torch.Tensor:
    values = patterns.to(torch.float64)
    sums = values.sum(dim=1)
    distances = sums[:, None] + sums[None, :] - 2.0 * (values @ values.T)
    distances = distances.clamp(min=0.0)
    distances.fill_diagonal_(0.0)
    return distances


def _effective_rank(matrix: torch.Tensor) -> float:
    values = _stable_eigvalsh(matrix)
    if values is None:
        return float("nan")
    positive = values.clamp_min(0.0)
    total = float(positive.sum())
    if total <= 1e-12:
        return float("nan")
    p = positive / total
    entropy = float(-(p[p > 0] * p[p > 0].log()).sum())
    return math.exp(entropy)


def compute_expanded_expressivity_v3_metrics(
    model: nn.Module,
    inputs: torch.Tensor,
    labels: torch.Tensor,  # noqa: ARG001 - kept for uniform runner interface
) -> ExpandedExpressivityV3Result:
    del labels
    n = int(inputs.shape[0])
    patterns = _relu_patterns_v3(model, inputs)
    width = int(patterns.shape[1])
    if width == 0 or n < 3:
        nan = float("nan")
        return ExpandedExpressivityV3Result(
            relu_sim_logdet=nan,
            relu_rbf_logdet=nan,
            relu_cosine_logdet=nan,
            relu_raw_logdet_norm=nan,
            relu_sim_erank=nan,
            relu_mean_distance=nan,
            relu_active_fraction=nan,
            num_samples=n,
            num_relu_width=width,
        )

    distances = _distance_matrix(patterns)
    normalized = distances / float(width)
    sim = 1.0 - normalized
    sim = 0.5 * (sim + sim.T)
    sim_logdet = _stable_logdet(sim)

    off = distances[~torch.eye(n, dtype=torch.bool)]
    scale = float(off.median()) if off.numel() else 0.0
    if not math.isfinite(scale) or scale <= 1e-12:
        scale = float(width) / 2.0
    rbf = torch.exp(-distances / max(scale, 1e-12))
    rbf = 0.5 * (rbf + rbf.T)
    rbf_logdet = _stable_logdet(rbf)

    active = patterns.sum(dim=1)
    denom = torch.sqrt(active[:, None] * active[None, :]).clamp_min(1e-12)
    cosine = (patterns @ patterns.T) / denom
    cosine = 0.5 * (cosine + cosine.T)
    cosine = cosine.clamp(min=-1.0, max=1.0)
    cosine_logdet = _stable_logdet(cosine)

    raw_logdet = _stable_logdet(distances)
    raw_logdet_norm = raw_logdet / float(width) if math.isfinite(raw_logdet) else float("nan")

    sim_erank = _effective_rank(sim)
    mean_distance = float(normalized[~torch.eye(n, dtype=torch.bool)].mean())
    active_fraction = float(active.mean() / float(width))

    return ExpandedExpressivityV3Result(
        relu_sim_logdet=sim_logdet,
        relu_rbf_logdet=rbf_logdet,
        relu_cosine_logdet=cosine_logdet,
        relu_raw_logdet_norm=raw_logdet_norm,
        relu_sim_erank=sim_erank,
        relu_mean_distance=mean_distance,
        relu_active_fraction=active_fraction,
        num_samples=n,
        num_relu_width=width,
    )
