from __future__ import annotations

import math

import torch
import torch.nn as nn

from robust_metric_lab.metric_registry import METRIC_BY_NAME
from robust_metric_lab.robust_expressivity_v2_metrics import (
    EXPV8_METRIC_NAMES,
    compute_robust_expressivity_v2_metrics,
)


def _tiny_conv_net() -> nn.Module:
    return nn.Sequential(
        nn.Conv2d(3, 8, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.Conv2d(8, 4, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(4, 10),
    )


def test_expv8_metrics_finite_and_deterministic():
    torch.manual_seed(0)
    model = _tiny_conv_net()
    inputs = torch.randn(16, 3, 8, 8)
    labels = torch.arange(16) % 10
    first = compute_robust_expressivity_v2_metrics(
        model, inputs, labels, num_permutations=8
    )
    second = compute_robust_expressivity_v2_metrics(
        model, inputs, labels, num_permutations=8
    )
    metric_map = first.to_metric_map()
    assert set(metric_map) == set(EXPV8_METRIC_NAMES)
    assert first.num_samples == 16
    assert first.num_activation_layers >= 2
    assert first.num_permutations == 8
    for name, value in metric_map.items():
        assert math.isfinite(value), (name, value)
        assert value == second.to_metric_map()[name]


def test_expv8_registry_entries():
    for name in EXPV8_METRIC_NAMES:
        spec = METRIC_BY_NAME[name]
        assert spec.direction == "higher"
        assert spec.reference.startswith("Ours")
