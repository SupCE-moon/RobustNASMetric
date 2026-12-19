import torch
import torch.nn as nn

from robust_metric_lab.expanded_expressivity_v2_metrics import (
    EXPV2_METRIC_NAMES,
    compute_expanded_expressivity_v2_metrics,
)
from robust_metric_lab.metric_registry import METRIC_BY_NAME
from robust_metric_lab.student_runner import _DefaultMetricComputer


def _tiny_conv_net():
    return nn.Sequential(
        nn.Conv2d(3, 4, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.Conv2d(4, 4, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(4, 3),
    )


def _sample_batch():
    torch.manual_seed(7)
    inputs = torch.rand(6, 3, 8, 8)
    labels = torch.tensor([0, 0, 1, 1, 2, 2])
    return inputs, labels


def test_expanded_expressivity_v2_metrics_are_registered_and_finite():
    torch.manual_seed(0)
    model = _tiny_conv_net()
    inputs, labels = _sample_batch()
    before = {name: value.detach().clone() for name, value in model.state_dict().items()}

    result = compute_expanded_expressivity_v2_metrics(model, inputs, labels)

    assert result.num_samples == 6
    assert result.num_conv_layers > 0
    assert result.num_relu_layers > 0
    assert all(name in METRIC_BY_NAME for name in EXPV2_METRIC_NAMES)
    for name in EXPV2_METRIC_NAMES:
        value = result.to_metric_map()[name]
        assert torch.isfinite(torch.tensor(value)), f"{name} is not finite: {value}"
    for name, value in model.state_dict().items():
        assert torch.equal(value, before[name])


def test_expanded_expressivity_v2_dispatch_matches_direct_computation():
    torch.manual_seed(1)
    model = _tiny_conv_net()
    inputs, labels = _sample_batch()
    direct = compute_expanded_expressivity_v2_metrics(model, inputs, labels).to_metric_map()
    computer = _DefaultMetricComputer({"inputs": inputs, "labels": labels})

    for name in EXPV2_METRIC_NAMES:
        value = computer(name, model, {"inputs": inputs, "labels": labels}, None)
        assert torch.isfinite(torch.tensor(value))
        assert abs(value - direct[name]) <= 1e-9 + 1e-9 * abs(direct[name])
