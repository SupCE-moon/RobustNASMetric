import torch
import torch.nn as nn

from robust_metric_lab.adv_expressivity_metrics import (
    ADV_EXPRESSIVITY_METRIC_NAMES,
    compute_adv_expressivity_metrics,
)
from robust_metric_lab.metric_registry import METRIC_BY_NAME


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


def test_adv_expressivity_metrics_are_registered_and_finite():
    torch.manual_seed(7)
    model = _tiny_conv_net()
    inputs = torch.rand(6, 3, 8, 8)
    labels = torch.tensor([0, 0, 1, 1, 2, 2])
    before = {name: value.detach().clone() for name, value in model.state_dict().items()}

    result = compute_adv_expressivity_metrics(
        model, inputs, labels, epsilon=8 / 255, batch_size=3
    )

    assert result.num_samples == 6
    assert result.num_anchors >= 2
    assert all(name in METRIC_BY_NAME for name in ADV_EXPRESSIVITY_METRIC_NAMES)
    for name in ADV_EXPRESSIVITY_METRIC_NAMES:
        value = result.to_metric_map()[name]
        assert torch.isfinite(torch.tensor(value)), f"{name} is not finite: {value}"
    for name, value in model.state_dict().items():
        assert torch.equal(value, before[name])
