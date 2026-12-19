from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from robust_metric_lab.expanded_expressivity_v4_metrics import (
    EXPV4_METRIC_NAMES,
    compute_expanded_expressivity_v4_metrics,
)


class _ReluNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3, padding=1)
        self.relu = nn.ReLU()
        self.fc = nn.Linear(4 * 8 * 8, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.relu(self.conv(x)).flatten(1))


class _FunctionalReluNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3, padding=1)
        self.fc = nn.Linear(4 * 8 * 8, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(F.relu(self.conv(x)).flatten(1))


class _GeluNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3, padding=1)
        self.act = nn.GELU()
        self.fc = nn.Linear(4 * 8 * 8, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.act(self.conv(x)).flatten(1))


class _NoActivationNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3, padding=1)
        self.fc = nn.Linear(4 * 8 * 8, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.conv(x).flatten(1))


def _run(model: nn.Module) -> dict[str, float]:
    inputs = torch.randn(6, 3, 8, 8)
    labels = torch.tensor([0, 1, 2, 0, 1, 2])
    result = compute_expanded_expressivity_v4_metrics(model, inputs, labels)
    values = result.to_metric_map()
    assert set(values) == set(EXPV4_METRIC_NAMES)
    assert result.num_activation_width > 0
    assert all(math.isfinite(v) for v in values.values())
    return values


def test_relu_module_and_functional_relu_work() -> None:
    _run(_ReluNet())
    _run(_FunctionalReluNet())


def test_non_relu_and_fallback_work() -> None:
    _run(_GeluNet())
    _run(_NoActivationNet())
