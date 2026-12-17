import torch
import torch.nn as nn

from robust_metric_lab.expressivity_metrics import (
    ECOM3_METRIC_NAMES,
    _cosine_logdet,
    _hamming_distance_matrix,
    _stable_logdet,
    compute_ecom3_metrics,
)


def _tiny_conv_net():
    return nn.Sequential(
        nn.Conv2d(3, 4, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.Conv2d(4, 2, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(2, 3),
    )


def test_ecom3_metrics_are_finite_and_leave_parameters_unchanged():
    torch.manual_seed(0)
    model = _tiny_conv_net()
    inputs = torch.rand(4, 3, 8, 8)
    labels = torch.tensor([0, 1, 2, 1])
    before = {name: value.detach().clone() for name, value in model.state_dict().items()}

    result = compute_ecom3_metrics(model, inputs, labels)

    assert result.num_samples == 4
    assert result.num_relu_units > 0
    assert result.num_conv_outputs > 0
    assert 1 <= result.lr_count <= 4
    assert result.ntk_cond > 0
    for name in ECOM3_METRIC_NAMES:
        value = result.to_metric_map()[name]
        assert torch.isfinite(torch.tensor(value)), f"{name} is not finite: {value}"
    for name, value in model.state_dict().items():
        assert torch.equal(value, before[name])


def test_lr_count_is_sample_level_unique_activation_patterns():
    torch.manual_seed(3)
    model = _tiny_conv_net()
    inputs = torch.rand(5, 3, 8, 8)
    labels = torch.tensor([0, 1, 2, 0, 2])

    result = compute_ecom3_metrics(model, inputs, labels)

    patterns = []
    handles = []
    for module in model.modules():
        if isinstance(module, nn.ReLU):
            handles.append(
                module.register_forward_hook(
                    lambda _m, _i, out: patterns.append(
                        (out > 0).to(torch.uint8).flatten(1).detach().cpu()
                    )
                )
            )
    with torch.no_grad():
        model(inputs)
    for handle in handles:
        handle.remove()
    expected = int(torch.unique(torch.cat(patterns, dim=1), dim=0).shape[0])

    assert result.lr_count == expected
    assert result.lr_count <= inputs.shape[0]


def test_hamming_distance_matrix_matches_binary_distance():
    patterns = torch.tensor([[0, 0, 1, 1], [1, 1, 0, 0], [0, 0, 1, 0]], dtype=torch.uint8)

    distances = _hamming_distance_matrix(patterns)

    assert distances[0, 1] == 4.0
    assert distances[0, 2] == 1.0
    assert distances[0, 0] == 0.0


def test_cosine_logdet_of_identity_kernel_is_zero():
    vectors = torch.eye(3)

    value = _cosine_logdet(vectors)

    assert torch.isfinite(torch.tensor(value))
    assert abs(value) < 1e-3


def test_stable_logdet_is_finite_on_singular_matrix():
    value = _stable_logdet(torch.zeros(3, 3, dtype=torch.float64))

    assert torch.isfinite(torch.tensor(value))
