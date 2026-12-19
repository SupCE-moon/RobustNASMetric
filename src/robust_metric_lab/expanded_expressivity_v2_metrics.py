"""Second-generation expressivity probes (E44).

These probes are project-designed (Ours). They refine the E42 / ECoM3
expressivity family in three directions:

* ReLU pattern-geometry: normalised Hamming similarity kernel log-det
  (layer-averaged and whole-network effective rank), per-unit activation
  entropy, and label alignment (CKA of the ReLU kernel).
* Linear-probe margin: LOO ridge linear probe margin (not just accuracy).
* Tail logit margin: mean of the worst quartile of per-sample margins.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn

from .expressivity_metrics import _stable_eigvalsh, _stable_logdet
from .expanded_expressivity_metrics import (
    _classes_and_targets,
    _extract_logits,
    _layer_features,
    _normalise_rows,
)


EXPV2_METRIC_NAMES = (
    "expv2_relu_kernel_logdet",
    "expv2_relu_layer_logdet",
    "expv2_relu_effective_rank",
    "expv2_relu_entropy",
    "expv2_relu_label_cka",
    "expv2_probe_margin",
    "expv2_logit_margin_tail",
)


@dataclass(frozen=True)
class ExpandedExpressivityV2Result:
    relu_kernel_logdet: float
    relu_layer_logdet: float
    relu_effective_rank: float
    relu_entropy: float
    relu_label_cka: float
    probe_margin: float
    logit_margin_tail: float
    num_samples: int
    num_conv_layers: int
    num_relu_layers: int

    def to_metric_map(self) -> dict[str, float]:
        return {
            "expv2_relu_kernel_logdet": float(self.relu_kernel_logdet),
            "expv2_relu_layer_logdet": float(self.relu_layer_logdet),
            "expv2_relu_effective_rank": float(self.relu_effective_rank),
            "expv2_relu_entropy": float(self.relu_entropy),
            "expv2_relu_label_cka": float(self.relu_label_cka),
            "expv2_probe_margin": float(self.probe_margin),
            "expv2_logit_margin_tail": float(self.logit_margin_tail),
        }


def _forward_capture_v2(
    model: nn.Module,
    inputs: torch.Tensor,
    batch_size: int = 8,
):
    """Capture pooled conv features, ReLU Gram/sums/unit counts and logits."""
    model.eval()
    n = int(inputs.shape[0])
    conv_layers = [module for module in model.modules() if isinstance(module, nn.Conv2d)]
    relu_layers = [module for module in model.modules() if isinstance(module, nn.ReLU)]

    conv_chunks: list[list[torch.Tensor]] = [[] for _ in conv_layers]
    relu_grams = [torch.zeros((n, n), dtype=torch.float64) for _ in relu_layers]
    relu_sums = [torch.zeros(n, dtype=torch.float64) for _ in relu_layers]
    relu_unit_sums: list[torch.Tensor | None] = [None] * len(relu_layers)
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
                relu_unit_sums[index] = torch.zeros(width, dtype=torch.float64)
            if relu_widths[index] != width:
                return
            values = flat.to(torch.float64).cpu()
            relu_grams[index][start : start + batch, start : start + batch] += values @ values.T
            relu_sums[index][start : start + batch] += values.sum(dim=1)
            assert relu_unit_sums[index] is not None
            relu_unit_sums[index] += values.sum(dim=0)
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
    for chunks in conv_chunks:
        if not chunks:
            continue
        joined = torch.cat(chunks, dim=0)
        if joined.shape[0] == n and joined.shape[1] > 0:
            feature_layers.append(joined)

    relu_stats: list[tuple[torch.Tensor, torch.Tensor, int, torch.Tensor]] = []
    for index in range(len(relu_layers)):
        if relu_widths[index] == 0:
            continue
        if relu_calls[index] != expected_batches:
            continue
        unit_sums = relu_unit_sums[index]
        if unit_sums is None:
            continue
        relu_stats.append((relu_grams[index], relu_sums[index], relu_widths[index], unit_sums))

    logits = torch.cat(logits_chunks, dim=0) if logits_chunks else torch.empty((n, 0))
    return feature_layers, relu_stats, logits


def _pattern_kernels(
    relu_stats: list[tuple[torch.Tensor, torch.Tensor, int, torch.Tensor]],
) -> list[torch.Tensor]:
    kernels: list[torch.Tensor] = []
    for gram, sums, width, _unit_sums in relu_stats:
        if width <= 0:
            continue
        distances = sums[:, None] + sums[None, :] - 2.0 * gram
        distances = distances.clamp(min=0.0)
        distances.fill_diagonal_(0.0)
        kernel = 1.0 - distances / float(width)
        kernel = 0.5 * (kernel + kernel.T)
        kernels.append(kernel)
    return kernels


def _mean_kernel(kernels: list[torch.Tensor]) -> torch.Tensor | None:
    if not kernels:
        return None
    stacked = torch.stack(kernels, dim=0)
    mean = stacked.mean(dim=0)
    return 0.5 * (mean + mean.T)


def _kernel_cka(kernel: torch.Tensor, targets: torch.Tensor, num_classes: int) -> float:
    if kernel.shape[0] < 3 or num_classes < 2:
        return float("nan")
    n = int(kernel.shape[0])
    values = kernel.to(torch.float64)
    eye = torch.eye(num_classes, dtype=torch.float64)
    onehot = eye[targets]
    label_kernel = onehot @ onehot.T
    center = torch.eye(n, dtype=torch.float64) - torch.ones((n, n), dtype=torch.float64) / n
    kc = center @ values @ center
    lc = center @ label_kernel @ center
    numerator = torch.sum(kc * lc)
    denominator = torch.sqrt(torch.sum(kc * kc) * torch.sum(lc * lc))
    if float(denominator) <= 1e-12:
        return float("nan")
    return float(numerator / denominator)


def _pattern_entropy(
    relu_stats: list[tuple[torch.Tensor, torch.Tensor, int, torch.Tensor]], n: int
) -> float:
    if n < 2:
        return float("nan")
    scores: list[float] = []
    for _gram, _sums, width, unit_sums in relu_stats:
        if width <= 0:
            continue
        probability = (unit_sums / float(n)).clamp(min=1e-12, max=1.0 - 1e-12)
        entropy = -(probability * probability.log() + (1.0 - probability) * (1.0 - probability).log())
        scores.append(float(entropy.mean()))
    if not scores:
        return float("nan")
    return float(sum(scores) / len(scores))


def _probe_margin(features: torch.Tensor, targets: torch.Tensor, num_classes: int) -> float:
    if features.shape[0] < 4 or num_classes < 2:
        return float("nan")
    n = int(features.shape[0])
    values = _normalise_rows(features.to(torch.float64))
    kernel = values @ values.T
    eye = torch.eye(num_classes, dtype=torch.float64)
    onehot = eye[targets]
    scale = float(kernel.diagonal().mean())
    ridge = max(1e-2 * scale, 1e-8)
    margins: list[float] = []
    for index in range(n):
        mask = torch.ones(n, dtype=torch.bool)
        mask[index] = False
        kept = kernel[mask][:, mask] + ridge * torch.eye(n - 1, dtype=torch.float64)
        try:
            alpha = torch.linalg.solve(kept, onehot[mask])
        except RuntimeError:
            continue
        scores = kernel[index, mask] @ alpha
        if scores.numel() < 2:
            continue
        target = int(targets[index])
        if target < 0 or target >= scores.numel():
            continue
        other = scores.clone()
        other[target] = -float("inf")
        best_wrong = float(other.max())
        spread = float(scores.std())
        if spread <= 1e-12 or not math.isfinite(best_wrong):
            continue
        margins.append((float(scores[target]) - best_wrong) / spread)
    if not margins:
        return float("nan")
    return float(sum(margins) / len(margins))


def _logit_margin_tail(
    logits: torch.Tensor, classes: torch.Tensor, targets: torch.Tensor
) -> float:
    if logits.ndim != 2 or classes.numel() < 2:
        return float("nan")
    values = logits.to(torch.float64)
    margins: list[float] = []
    for index in range(int(values.shape[0])):
        target_label = int(classes[int(targets[index])])
        if target_label < 0 or target_label >= int(values.shape[1]):
            continue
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
    margins.sort()
    take = max(1, len(margins) // 4)
    return float(sum(margins[:take]) / take)


def compute_expanded_expressivity_v2_metrics(
    model: nn.Module,
    inputs: torch.Tensor,
    labels: torch.Tensor,
) -> ExpandedExpressivityV2Result:
    n = int(inputs.shape[0])
    classes, targets = _classes_and_targets(labels, n)
    num_classes = int(classes.numel())
    feature_layers, relu_stats, logits = _forward_capture_v2(model, inputs)
    layers = _layer_features(feature_layers, logits, n)
    if layers:
        concatenated = torch.cat(layers, dim=1)
        concatenated = _normalise_rows(concatenated.to(torch.float64))
    else:
        concatenated = torch.empty((n, 0), dtype=torch.float64)

    kernels = _pattern_kernels(relu_stats)
    mean_kernel = _mean_kernel(kernels)
    if mean_kernel is not None:
        relu_kernel_logdet = _stable_logdet(mean_kernel)
        relu_layer_logdet = (
            float(sum(_stable_logdet(kernel) for kernel in kernels) / len(kernels))
            if kernels
            else float("nan")
        )
        eigenvalues = _stable_eigvalsh(mean_kernel)
        if eigenvalues is None:
            relu_effective_rank = float("nan")
        else:
            positive = eigenvalues.clamp_min(0.0)
            total = float(positive.sum())
            if total <= 1e-12:
                relu_effective_rank = float("nan")
            else:
                p = positive / total
                entropy = float(-(p[p > 0] * p[p > 0].log()).sum())
                relu_effective_rank = math.exp(entropy)
        relu_entropy = _pattern_entropy(relu_stats, n)
        relu_label_cka = _kernel_cka(mean_kernel, targets, num_classes)
    else:
        relu_kernel_logdet = relu_layer_logdet = relu_effective_rank = float("nan")
        relu_entropy = relu_label_cka = float("nan")

    probe_margin = _probe_margin(concatenated, targets, num_classes) if concatenated.shape[1] else float("nan")
    logit_margin_tail = _logit_margin_tail(logits, classes, targets)

    return ExpandedExpressivityV2Result(
        relu_kernel_logdet=relu_kernel_logdet,
        relu_layer_logdet=relu_layer_logdet,
        relu_effective_rank=relu_effective_rank,
        relu_entropy=relu_entropy,
        relu_label_cka=relu_label_cka,
        probe_margin=probe_margin,
        logit_margin_tail=logit_margin_tail,
        num_samples=n,
        num_conv_layers=len(feature_layers),
        num_relu_layers=len(relu_stats),
    )
