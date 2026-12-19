from __future__ import annotations

import math

import torch
import torch.nn as nn

from robust_metric_lab.expanded_expressivity_v6_metrics import (
    EXPV6_METRIC_NAMES,
    compute_expanded_expressivity_v6_metrics,
)
from robust_metric_lab.metric_registry import METRIC_BY_NAME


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


def test_expv6_metrics_finite_and_bounds():
    torch.manual_seed(0)
    model = _tiny_conv_net()
    inputs = torch.randn(16, 3, 8, 8)
    labels = torch.arange(16) % 10
    result = compute_expanded_expressivity_v6_metrics(model, inputs, labels)
    metric_map = result.to_metric_map()
    assert set(metric_map) == set(EXPV6_METRIC_NAMES)
    for name, value in metric_map.items():
        assert math.isfinite(value), (name, value)
    assert -1.0 <= metric_map["expv6_pattern_layer_silhouette"] <= 1.0
    assert -1.0 <= metric_map["expv6_pattern_layer_centroid_ratio"] <= 1.0
    assert 0.0 <= metric_map["expv6_pattern_layer_knn_purity"] <= 1.0
    assert 0.0 <= metric_map["expv6_pattern_layer_spectral_entropy_ratio"] <= 1.0
    assert metric_map["expv6_pattern_layer_stable_rank"] >= 1.0
    assert metric_map["expv6_pattern_layer_rank_pr_q25"] > 0.0
    assert 0.0 <= metric_map["expv6_pattern_layer_noise_stability"] <= 1.0
    assert 0.0 <= metric_map["expv6_pattern_layer_adv_stability"] <= 1.0


def test_expv6_registry_entries_and_non_relu_capture():
    for name in EXPV6_METRIC_NAMES:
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
    result = compute_expanded_expressivity_v6_metrics(model, inputs, labels)
    assert all(math.isfinite(v) for v in result.to_metric_map().values())
