"""Extended zero-cost expressivity metrics inspired by ECoM3.

The ECoM3 family measures global kernel log-determinants, NTK conditioning
and ReLU pattern diversity.  This module adds a complementary batch of
label-aware and layer-normalised representation-diversity proxies that are
still zero-cost (one forward pass over a fixed clean sample batch, plus a
light input-gradient pass for the gradient margin metric).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


EXP_METRIC_NAMES = (
    "exp_label_cka",
    "exp_linear_probe_loo",
    "exp_fisher_ratio",
    "exp_nearest_class_margin",
    "exp_layerwise_feature_diversity",
    "exp_layerwise_relu_diversity",
    "exp_logit_margin",
    "exp_input_gradient_class_margin",
)


@dataclass(frozen=True)
class ExpandedExpressivityResult:
    label_cka: float
    linear_probe_loo: float
    fisher_ratio: float
    nearest_class_margin: float
    layerwise_feature_diversity: float
    layerwise_relu_diversity: float
    logit_margin: float
    input_gradient_class_margin: float
    num_samples: int
    num_conv_layers: int
    num_relu_layers: int

    def to_metric_map(self) -> dict[str, float]:
        return {
            "exp_label_cka": float(self.label_cka),
            "exp_linear_probe_loo": float(self.linear_probe_loo),
            "exp_fisher_ratio": float(self.fisher_ratio),
            "exp_nearest_class_margin": float(self.nearest_class_margin),
            "exp_layerwise_feature_diversity": float(self.layerwise_feature_diversity),
            "exp_layerwise_relu_diversity": float(self.layerwise_relu_diversity),
            "exp_logit_margin": float(self.logit_margin),
            "exp_input_gradient_class_margin": float(self.input_gradient_class_margin),
        }


def _extract_logits(output: object) -> torch.Tensor:
    if torch.is_tensor(output):
        return output
    if isinstance(output, (tuple, list)):
        for value in output:
            if torch.is_tensor(value):
                return value
    if isinstance(output, dict):
        for value in output.values():
            if torch.is_tensor(value):
                return value
    raise TypeError(f"unsupported model output type: {type(output).__name__}")


def _forward_capture(
    model: nn.Module,
    inputs: torch.Tensor,
    batch_size: int = 8,
) -> tuple[list[torch.Tensor], list[tuple[torch.Tensor, torch.Tensor, int]], torch.Tensor]:
    """Capture pooled conv features, ReLU-pattern Gram statistics and logits."""
    model.eval()
    n = int(inputs.shape[0])
    conv_layers = [module for module in model.modules() if isinstance(module, nn.Conv2d)]
    relu_layers = [module for module in model.modules() if isinstance(module, nn.ReLU)]

    conv_chunks: list[list[torch.Tensor]] = [[] for _ in conv_layers]
    relu_grams = [torch.zeros((n, n), dtype=torch.float64) for _ in relu_layers]
    relu_sums = [torch.zeros(n, dtype=torch.float64) for _ in relu_layers]
    relu_widths = [0] * len(relu_layers)
    relu_calls = [0] * len(relu_layers)
    state = {"offset": 0}

    handles: list[torch.utils.hooks.RemovableHandle] = []

    def make_conv_hook(index: int):
        def hook(_module, _inputs, output):
            if not torch.is_tensor(output) or output.ndim != 4:
                return
            pooled = output.detach().mean(dim=(2, 3)).to(torch.float32).cpu()
            if pooled.numel() > 0:
                conv_chunks[index].append(pooled)

        return hook

    def make_relu_hook(index: int):
        def hook(_module, _inputs, output):
            if not torch.is_tensor(output) or output.ndim < 2:
                return
            start = int(state["offset"])
            batch = int(output.shape[0])
            flat = (output.detach() > 0).reshape(batch, -1)
            width = int(flat.shape[1])
            if width == 0:
                return
            if relu_widths[index] == 0:
                relu_widths[index] = width
            if relu_widths[index] != width:
                return
            values = flat.to(torch.float64).cpu()
            relu_grams[index][start : start + batch, start : start + batch] += values @ values.T
            relu_sums[index][start : start + batch] += values.sum(dim=1)
            relu_calls[index] += 1

        return hook

    for index, module in enumerate(conv_layers):
        handles.append(module.register_forward_hook(make_conv_hook(index)))
    for index, module in enumerate(relu_layers):
        handles.append(module.register_forward_hook(make_relu_hook(index)))

    logits_chunks: list[torch.Tensor] = []
    expected_batches = max(1, math.ceil(n / batch_size))
    try:
        with torch.no_grad():
            for start in range(0, n, batch_size):
                state["offset"] = start
                chunk = inputs[start : start + batch_size]
                logits = _extract_logits(model(chunk))
                logits_chunks.append(logits.detach().to(torch.float32).cpu())
    finally:
        for handle in handles:
            handle.remove()

    feature_layers: list[torch.Tensor] = []
    for index, chunks in enumerate(conv_chunks):
        if not chunks:
            continue
        joined = torch.cat(chunks, dim=0)
        if joined.shape[0] != n:
            continue
        if joined.shape[1] == 0:
            continue
        feature_layers.append(joined)

    relu_stats: list[tuple[torch.Tensor, torch.Tensor, int]] = []
    for index in range(len(relu_layers)):
        if relu_widths[index] == 0:
            continue
        # Shared ReLU modules called more than once per batch would corrupt the
        # offset-based accumulation; skip them rather than returning a wrong value.
        if relu_calls[index] != expected_batches:
            continue
        relu_stats.append((relu_grams[index], relu_sums[index], relu_widths[index]))

    logits = torch.cat(logits_chunks, dim=0) if logits_chunks else torch.empty((n, 0))
    return feature_layers, relu_stats, logits


def _normalise_rows(values: torch.Tensor) -> torch.Tensor:
    norms = values.norm(dim=1, keepdim=True).clamp_min(1e-12)
    return values / norms


def _layer_features(
    feature_layers: list[torch.Tensor],
    logits: torch.Tensor,
    n: int,
) -> list[torch.Tensor]:
    layers: list[torch.Tensor] = []
    for values in feature_layers:
        if values.shape[0] != n or values.shape[1] == 0:
            continue
        values = values.to(torch.float64)
        values = values - values.mean(dim=0, keepdim=True)
        if float(values.norm(dim=1).max()) < 1e-12:
            continue
        layers.append(_normalise_rows(values))
    if not layers and logits.ndim == 2 and logits.shape[0] == n and logits.shape[1] > 0:
        values = logits.to(torch.float64)
        values = values - values.mean(dim=0, keepdim=True)
        if float(values.norm(dim=1).max()) >= 1e-12:
            layers.append(_normalise_rows(values))
    return layers


def _classes_and_targets(labels: torch.Tensor, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    labels = labels.reshape(-1).to(torch.long).cpu()
    if int(labels.numel()) != n:
        raise ValueError("labels and inputs have different sizes")
    classes = torch.unique(labels, sorted=True)
    if int(classes.numel()) == 0:
        raise ValueError("empty labels")
    targets = torch.searchsorted(classes, labels)
    return classes, targets


def _label_cka(features: torch.Tensor, targets: torch.Tensor, num_classes: int) -> float:
    if features.shape[0] < 3 or num_classes < 2:
        return float("nan")
    n = int(features.shape[0])
    values = _normalise_rows(features.to(torch.float64))
    kernel = values @ values.T
    eye = torch.eye(num_classes, dtype=torch.float64)
    onehot = eye[targets]
    label_kernel = onehot @ onehot.T
    center = torch.eye(n, dtype=torch.float64) - torch.ones((n, n), dtype=torch.float64) / n
    kc = center @ kernel @ center
    lc = center @ label_kernel @ center
    numerator = torch.sum(kc * lc)
    denominator = torch.sqrt(torch.sum(kc * kc) * torch.sum(lc * lc))
    if float(denominator) <= 1e-12:
        return float("nan")
    return float(numerator / denominator)


def _linear_probe_loo(
    features: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
) -> float:
    if features.shape[0] < 4 or num_classes < 2:
        return float("nan")
    n = int(features.shape[0])
    values = _normalise_rows(features.to(torch.float64))
    kernel = values @ values.T
    eye = torch.eye(num_classes, dtype=torch.float64)
    onehot = eye[targets]
    scale = float(kernel.diagonal().mean())
    ridge = max(1e-2 * scale, 1e-8)
    correct = 0
    total = 0
    for index in range(n):
        mask = torch.ones(n, dtype=torch.bool)
        mask[index] = False
        kept = kernel[mask][:, mask] + ridge * torch.eye(n - 1, dtype=torch.float64)
        try:
            alpha = torch.linalg.solve(kept, onehot[mask])
        except RuntimeError:
            continue
        scores = kernel[index, mask] @ alpha
        prediction = int(torch.argmax(scores))
        correct += int(prediction == int(targets[index]))
        total += 1
    if total == 0:
        return float("nan")
    return correct / total


def _fisher_ratio(layers: list[torch.Tensor], targets: torch.Tensor, num_classes: int) -> float:
    if num_classes < 2:
        return float("nan")
    scores: list[float] = []
    for layer in layers:
        values = layer.to(torch.float64)
        mean = values.mean(dim=0)
        between = 0.0
        within = 0.0
        for class_index in range(num_classes):
            class_values = values[targets == class_index]
            if class_values.shape[0] == 0:
                continue
            class_mean = class_values.mean(dim=0)
            between += float(class_values.shape[0]) * float((class_mean - mean).pow(2).sum())
            within += float((class_values - class_mean).pow(2).sum())
        if within <= 1e-12 and between <= 1e-12:
            continue
        scores.append(between / (within + 1e-12))
    if not scores:
        return float("nan")
    return float(sum(scores) / len(scores))


def _nearest_class_margin(
    layers: list[torch.Tensor],
    targets: torch.Tensor,
    num_classes: int,
) -> float:
    if num_classes < 2:
        return float("nan")
    scores: list[float] = []
    for layer in layers:
        n = int(layer.shape[0])
        values = _normalise_rows(layer.to(torch.float64))
        similarity = values @ values.T
        distance = (1.0 - similarity).clamp_min(0.0)
        for index in range(n):
            same = (targets == targets[index])
            same[index] = False
            other = (targets != targets[index])
            if bool(same.any()) and bool(other.any()):
                same_distance = float(distance[index][same].min())
                other_distance = float(distance[index][other].min())
                denominator = same_distance + other_distance + 1e-12
                scores.append((other_distance - same_distance) / denominator)
    if not scores:
        return float("nan")
    return float(sum(scores) / len(scores))


def _layer_feature_diversity(layers: list[torch.Tensor]) -> float:
    scores: list[float] = []
    for layer in layers:
        n = int(layer.shape[0])
        if n < 2:
            continue
        values = _normalise_rows(layer.to(torch.float64))
        kernel = values @ values.T
        mean_similarity = (float(kernel.sum()) - float(kernel.diagonal().sum())) / (n * (n - 1))
        scores.append(1.0 - mean_similarity)
    if not scores:
        return float("nan")
    return float(sum(scores) / len(scores))


def _relu_diversity(
    relu_stats: list[tuple[torch.Tensor, torch.Tensor, int]],
    n: int,
) -> float:
    scores: list[float] = []
    if n < 2:
        return float("nan")
    pairs = n * (n - 1) / 2.0
    for gram, sums, width in relu_stats:
        if width <= 0:
            continue
        total_hamming = (
            (n - 1) * float(sums.sum())
            - (float(gram.sum()) - float(gram.diagonal().sum()))
        )
        value = total_hamming / (float(width) * pairs)
        if math.isfinite(value):
            scores.append(value)
    if not scores:
        return float("nan")
    return float(sum(scores) / len(scores))


def _logit_margin(logits: torch.Tensor, classes: torch.Tensor, targets: torch.Tensor) -> float:
    if logits.ndim != 2 or classes.numel() < 2:
        return float("nan")
    values = logits.to(torch.float64)
    num_classes = int(values.shape[1])
    if int(classes.max()) >= num_classes:
        return float("nan")
    margins: list[float] = []
    for index in range(int(values.shape[0])):
        target_label = int(classes[int(targets[index])])
        target_logit = float(values[index, target_label])
        other = values[index].clone()
        other[target_label] = -float("inf")
        best_wrong = float(other.max())
        spread = float(values[index].std())
        if not math.isfinite(best_wrong) or spread <= 1e-12:
            continue
        margins.append((target_logit - best_wrong) / spread)
    if not margins:
        return float("nan")
    return float(sum(margins) / len(margins))


def _input_gradient_class_margin(
    model: nn.Module,
    inputs: torch.Tensor,
    labels: torch.Tensor,
    classes: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
) -> float:
    """Class-consistency margin of per-sample input loss gradients."""
    if num_classes < 2:
        return float("nan")
    model.eval()
    gradients: list[torch.Tensor] = []
    for index in range(int(inputs.shape[0])):
        sample = inputs[index : index + 1].detach().clone().requires_grad_(True)
        try:
            logits = _extract_logits(model(sample))
            if logits.ndim != 2 or int(classes.max()) >= int(logits.shape[1]):
                continue
            target_label = (
                labels.reshape(-1)[index : index + 1]
                .to(dtype=torch.long, device=logits.device)
            )
            loss = F.cross_entropy(logits, target_label)
            grad = torch.autograd.grad(loss, sample, retain_graph=False)[0]
        except RuntimeError:
            continue
        gradients.append(grad.detach().flatten().to(torch.float64).cpu())
    if len(gradients) < 2:
        return float("nan")
    matrix = torch.stack(gradients, dim=0)
    # centre across samples so shared mean gradient does not dominate cosine geometry
    matrix = matrix - matrix.mean(dim=0, keepdim=True)
    matrix = _normalise_rows(matrix)
    similarity = matrix @ matrix.T
    margins: list[float] = []
    for index in range(int(matrix.shape[0])):
        same = targets == targets[index]
        same[index] = False
        other = targets != targets[index]
        if bool(same.any()) and bool(other.any()):
            same_similarity = float(similarity[index][same].max())
            other_similarity = float(similarity[index][other].max())
            denominator = abs(same_similarity) + abs(other_similarity) + 1e-12
            margins.append((same_similarity - other_similarity) / denominator)
    if not margins:
        return float("nan")
    return float(sum(margins) / len(margins))


def compute_expanded_expressivity_metrics(
    model: nn.Module,
    inputs: torch.Tensor,
    labels: torch.Tensor,
) -> ExpandedExpressivityResult:
    """Compute the extended expressivity batch on clean inputs."""
    n = int(inputs.shape[0])
    classes, targets = _classes_and_targets(labels, n)
    num_classes = int(classes.numel())
    feature_layers, relu_stats, logits = _forward_capture(model, inputs)
    layers = _layer_features(feature_layers, logits, n)
    if layers:
        concatenated = torch.cat(layers, dim=1)
        concatenated = _normalise_rows(concatenated.to(torch.float64))
    else:
        concatenated = torch.empty((n, 0), dtype=torch.float64)

    label_cka = _label_cka(concatenated, targets, num_classes) if concatenated.shape[1] else float("nan")
    linear_probe = _linear_probe_loo(concatenated, targets, num_classes) if concatenated.shape[1] else float("nan")
    fisher = _fisher_ratio(layers, targets, num_classes)
    nearest_margin = _nearest_class_margin(layers, targets, num_classes)
    feature_diversity = _layer_feature_diversity(layers)
    relu_diversity = _relu_diversity(relu_stats, n)
    logit_margin = _logit_margin(logits, classes, targets)
    gradient_margin = _input_gradient_class_margin(model, inputs, labels, classes, targets, num_classes)

    return ExpandedExpressivityResult(
        label_cka=label_cka,
        linear_probe_loo=linear_probe,
        fisher_ratio=fisher,
        nearest_class_margin=nearest_margin,
        layerwise_feature_diversity=feature_diversity,
        layerwise_relu_diversity=relu_diversity,
        logit_margin=logit_margin,
        input_gradient_class_margin=gradient_margin,
        num_samples=n,
        num_conv_layers=len(feature_layers),
        num_relu_layers=len(relu_stats),
    )
