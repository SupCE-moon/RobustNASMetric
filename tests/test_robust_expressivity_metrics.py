from __future__ import annotations

import math

import torch
import torch.nn as nn

from robust_metric_lab.metric_registry import METRIC_BY_NAME
from robust_metric_lab.robust_expressivity_metrics import (
    EXPV7_METRIC_NAMES,
    compute_robust_expressivity_metrics,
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


def test_expv7_metrics_finite_and_bounds():
    torch.manual_seed(0)
    model = _tiny_conv_net()
    inputs = torch.randn(16, 3, 8, 8)
    labels = torch.arange(16) % 10
    result = compute_robust_expressivity_metrics(model, inputs, labels, batch_size=4)
    metric_map = result.to_metric_map()
    assert set(metric_map) == set(EXPV7_METRIC_NAMES)
    assert result.num_samples == 16
    assert result.num_activation_layers >= 2
    for name, value in metric_map.items():
        assert math.isfinite(value), (name, value)
    assert metric_map["expv7_pattern_class_margin"] >= 0.0
    assert metric_map["expv7_robust_weighted_pattern_margin"] >= 0.0
    assert metric_map["expv7_certified_pattern_margin"] >= 0.0
    assert metric_map["expv7_robust_weighted_pattern_logdet"] >= 0.0


def test_expv7_registry_entries_and_non_relu_capture():
    for name in EXPV7_METRIC_NAMES:
        spec = METRIC_BY_NAME[name]
        assert spec.direction == "higher"
        assert spec.reference.startswith("Ours")
    torch.manual_seed(1)
    model = nn.Sequential(
        nn.Conv2d(3, 6, kernel_size=3, padding=1),
        nn.GELU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(6, 10),
    )
    inputs = torch.randn(8, 3, 8, 8)
    labels = torch.arange(8) % 4
    result = compute_robust_expressivity_metrics(model, inputs, labels)
    assert all(math.isfinite(v) for v in result.to_metric_map().values())
