"""E50: label-permutation-calibrated expressivity probes (self-designed).

Each statistic is contrasted with its within-model, same-input null obtained
by randomly permuting the 64 sample labels.  The contrast removes the
architecture-dependent baseline level (e.g. how wide/deep its binary
activation patterns or logit gaps are) without using parameter count or any
other capacity proxy in the formula.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from .expanded_expressivity_metrics import _extract_logits
from .expanded_expressivity_v5_metrics import (
    _dot_matrix,
    _finite_mean,
    _layer_patterns,
)
from .expanded_expressivity_v6_metrics import _hamming_distances


EXPV8_METRIC_NAMES = (
    "expv8_pattern_margin_alignment",
    "expv8_pattern_margin_alignment_z",
    "expv8_standardized_margin_alignment",
    "expv8_standardized_margin_alignment_z",
)

DEFAULT_NUM_PERMUTATIONS = 32
DEFAULT_PERMUTATION_SEED = 20261223


@dataclass(frozen=True)
class RobustExpressivityV2Result:
    pattern_margin_alignment: float
    pattern_margin_alignment_z: float
    standardized_margin_alignment: float
    standardized_margin_alignment_z: float
    num_samples: int
    num_activation_layers: int
    num_permutations: int

    def to_metric_map(self) -> dict[str, float]:
        return {
            "expv8_pattern_margin_alignment": self.pattern_margin_alignment,
            "expv8_pattern_margin_alignment_z": self.pattern_margin_alignment_z,
            "expv8_standardized_margin_alignment": self.standardized_margin_alignment,
            "expv8_standardized_margin_alignment_z": self.standardized_margin_alignment_z,
        }


def _logits_matrix(
    model: nn.Module, inputs: torch.Tensor, *, batch_size: int = 8
) -> torch.Tensor:
    """Return clean logits as an ``(N, C)`` float64 CPU matrix."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    model.eval()
    rows: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, int(inputs.shape[0]), batch_size):
            logits = _extract_logits(model(inputs[start : start + batch_size])).detach()
            logits = logits.to(device="cpu", dtype=torch.float64)
            if logits.ndim != 2 or int(logits.shape[1]) < 2:
                raise ValueError("model logits must have shape (N, C) with C >= 2")
            rows.append(logits)
    if not rows:
        return torch.empty((0, 0), dtype=torch.float64)
    return torch.cat(rows, dim=0)


def _standardized_margins(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Per-sample ``(true - best other) / std(logit)`` for given labels."""
    n = int(logits.shape[0])
    idx = torch.arange(n)
    labels = labels.to(torch.long)
    true = logits[idx, labels]
    masked = logits.clone()
    masked[idx, labels] = float("-inf")
    best_other = masked.max(dim=1).values
    spread = logits.std(dim=1).clamp_min(1e-12)
    return (true - best_other) / spread


def _permutation_bank(
    n: int, num_permutations: int, seed: int
) -> torch.Tensor:
    if num_permutations < 2:
        raise ValueError("num_permutations must be at least 2")
    generator = torch.Generator().manual_seed(int(seed))
    return torch.stack(
        [torch.randperm(n, generator=generator) for _ in range(num_permutations)],
        dim=0,
    )


def _pattern_margin_alignments(
    layers: list[torch.Tensor],
    labels: torch.Tensor,
    permutations: torch.Tensor,
) -> tuple[float, float]:
    """Return layer-balanced (alignment, alignment / null std) for pattern margins."""
    n = int(labels.shape[0])
    eye = torch.eye(n, dtype=torch.bool)
    alignments: list[float] = []
    zscores: list[float] = []
    for patterns in layers:
        if int(patterns.shape[0]) != n:
            continue
        dots = _dot_matrix(patterns)
        distances = _hamming_distances(patterns, dots, normalize=True)

        def mean_margin(given: torch.Tensor) -> float:
            same = given[:, None] == given[None, :]
            other = (~same) & (~eye)
            nearest = distances.masked_fill(~other, float("inf")).min(dim=1).values
            valid = torch.isfinite(nearest)
            if not bool(valid.any()):
                return float("nan")
            return float(nearest[valid].mean())

        observed = mean_margin(labels)
        nulls = torch.tensor(
            [mean_margin(labels[p]) for p in permutations], dtype=torch.float64
        )
        nulls = nulls[torch.isfinite(nulls)]
        if (not torch.isfinite(torch.tensor(observed))) or nulls.numel() < 2:
            continue
        delta = observed - float(nulls.mean())
        null_std = float(nulls.std(unbiased=False))
        alignments.append(delta)
        zscores.append(delta / (null_std + 1e-8))
    return _finite_mean(alignments), _finite_mean(zscores)


def compute_robust_expressivity_v2_metrics(
    model: nn.Module,
    inputs: torch.Tensor,
    labels: torch.Tensor,
    *,
    num_permutations: int = DEFAULT_NUM_PERMUTATIONS,
    permutation_seed: int = DEFAULT_PERMUTATION_SEED,
) -> RobustExpressivityV2Result:
    """Compute E50 label-permutation-calibrated expressivity probes."""
    n = int(inputs.shape[0])
    label_vec = torch.as_tensor(labels).detach().to("cpu").reshape(-1).to(torch.long)
    if label_vec.shape[0] != n:
        raise ValueError("labels must have one entry per input")
    if n < 2:
        raise ValueError("at least two inputs are required")
    permutations = _permutation_bank(n, num_permutations, permutation_seed)

    logits = _logits_matrix(model, inputs)
    observed_margin = float(_standardized_margins(logits, label_vec).mean())
    null_margin_means = torch.tensor(
        [
            float(_standardized_margins(logits, label_vec[p]).mean())
            for p in permutations
        ],
        dtype=torch.float64,
    )
    margin_delta = observed_margin - float(null_margin_means.mean())
    margin_null_std = float(null_margin_means.std(unbiased=False))
    margin_alignment = margin_delta
    margin_alignment_z = margin_delta / (margin_null_std + 1e-8)

    layers = _layer_patterns(model, inputs)
    pattern_alignment, pattern_alignment_z = _pattern_margin_alignments(
        layers, label_vec, permutations
    )
    return RobustExpressivityV2Result(
        pattern_margin_alignment=pattern_alignment,
        pattern_margin_alignment_z=pattern_alignment_z,
        standardized_margin_alignment=margin_alignment,
        standardized_margin_alignment_z=margin_alignment_z,
        num_samples=n,
        num_activation_layers=len(layers),
        num_permutations=int(num_permutations),
    )
