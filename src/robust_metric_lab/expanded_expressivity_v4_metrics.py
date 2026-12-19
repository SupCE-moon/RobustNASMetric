"""Fourth-generation expressivity probes (E46).

This module addresses two limitations found in E45:

* E45 only hooked ``nn.ReLU`` modules, so 21 of the 40 RB40 models (which use
  functional ReLU or non-ReLU activations) had zero width and NaN values.
* The strong ECoM3-style raw Hamming logdet signal was negatively oriented in
  every setting.  Here we expose the signed form directly:
  ``expv4_actbin_raw_logdet_norm_signed = -log|det(D)| / width`` (higher is
  better), together with kernel/rank variants.

Activation patterns are captured for any activation module (ReLU6, LeakyReLU,
PReLU, ELU, CELU, GELU, SiLU, Mish, Hardswish, ...) and for functional
``F.relu`` / ``torch.relu`` calls.  If a model exposes no activation hooks at
all, we fall back to binarised Conv2d feature maps so that every architecture
still yields a finite value.  All metrics use clean inputs under ``model.eval()``
and never update parameters.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from .expressivity_metrics import _forward_outputs, _stable_eigvalsh, _stable_logdet


EXPV4_METRIC_NAMES = (
    "expv4_actbin_raw_logdet_norm_signed",
    "expv4_actbin_sim_logdet",
    "expv4_actbin_rbf_logdet",
    "expv4_actbin_erank",
    "expv4_actbin_mean_distance",
)


@dataclass(frozen=True)
class ExpandedExpressivityV4Result:
    actbin_raw_logdet_norm: float
    actbin_sim_logdet: float
    actbin_rbf_logdet: float
    actbin_erank: float
    actbin_mean_distance: float
    num_samples: int
    num_activation_width: int

    def to_metric_map(self) -> dict[str, float]:
        return {
            "expv4_actbin_raw_logdet_norm_signed": float(-self.actbin_raw_logdet_norm),
            "expv4_actbin_sim_logdet": float(self.actbin_sim_logdet),
            "expv4_actbin_rbf_logdet": float(self.actbin_rbf_logdet),
            "expv4_actbin_erank": float(self.actbin_erank),
            "expv4_actbin_mean_distance": float(self.actbin_mean_distance),
        }


_NON_RELU_ACTIVATIONS = (
    nn.ReLU6,
    nn.LeakyReLU,
    nn.PReLU,
    nn.ELU,
    nn.CELU,
    nn.SELU,
    nn.GELU,
    nn.SiLU,
    nn.Mish,
    nn.Hardswish,
    nn.Hardsigmoid,
    nn.Sigmoid,
    nn.Tanh,
    nn.Softplus,
    nn.Softsign,
    nn.Threshold,
)


def _is_non_relu_activation(module: nn.Module) -> bool:
    if isinstance(module, _NON_RELU_ACTIVATIONS):
        return True
    return type(module).__name__.lower() in {"swish", "mish"}


class _ActivationCapture:
    """Capture activation outputs (including functional ReLU) for a forward pass."""

    def __init__(self, model: nn.Module):
        self.model = model
        self.outputs: list[torch.Tensor] = []
        self.handles: list[torch.utils.hooks.RemovableHandle] = []
        self._old_f_relu: Callable[..., torch.Tensor] | None = None
        self._old_torch_relu: Callable[..., torch.Tensor] | None = None
        self._depth = 0

    def _append(self, output: torch.Tensor) -> None:
        if torch.is_tensor(output) and output.ndim >= 2 and output.numel() > 0:
            self.outputs.append(output.detach())

    def __enter__(self) -> "_ActivationCapture":
        for module in self.model.modules():
            if _is_non_relu_activation(module):
                self.handles.append(
                    module.register_forward_hook(lambda _m, _i, out: self._append(out))
                )
        old_f = F.relu
        old_t = torch.relu
        self._old_f_relu = old_f
        self._old_torch_relu = old_t

        def record(function, *args, **kwargs):
            outermost = self._depth == 0
            self._depth += 1
            try:
                output = function(*args, **kwargs)
            finally:
                self._depth -= 1
            if outermost:
                self._append(output)
            return output

        def functional_relu(input_tensor, inplace=False):
            return record(old_f, input_tensor, inplace=inplace)

        def torch_relu(input_tensor):
            return record(old_t, input_tensor)

        F.relu = functional_relu  # type: ignore[assignment]
        torch.relu = torch_relu  # type: ignore[assignment]
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        for handle in self.handles:
            handle.remove()
        if self._old_f_relu is not None:
            F.relu = self._old_f_relu
        if self._old_torch_relu is not None:
            torch.relu = self._old_torch_relu


def _batch_activation_patterns(model: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    """Return binary activation patterns ``(N, width)`` as uint8 on CPU."""
    model.eval()
    batches: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, int(inputs.shape[0]), 8):
            chunk = inputs[start : start + 8]
            with _ActivationCapture(model) as capture:
                model(chunk)
                if capture.outputs:
                    vectors = torch.cat(
                        [output.flatten(1) for output in capture.outputs], dim=1
                    )
                    batches.append((vectors > 0).to(torch.uint8).cpu())
    if not batches:
        return torch.zeros((int(inputs.shape[0]), 0), dtype=torch.uint8)
    return torch.cat(batches, dim=0)


def _fallback_conv_patterns(model: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    outputs = _forward_outputs(
        model,
        inputs,
        lambda module, output: isinstance(module, nn.Conv2d) and output.ndim == 4,
        batch_size=8,
    )
    if outputs.numel() == 0:
        return torch.zeros((int(inputs.shape[0]), 0), dtype=torch.uint8)
    return (outputs > 0).to(torch.uint8).cpu()


def _distance_matrix(patterns: torch.Tensor, chunk: int = 1_000_000) -> torch.Tensor:
    """Hamming-distance matrix for binary patterns, computed chunk-wise."""
    n, width = patterns.shape
    sums = patterns.sum(dim=1, dtype=torch.float64)
    dots = torch.zeros((n, n), dtype=torch.float64)
    for start in range(0, width, chunk):
        piece = patterns[:, start : start + chunk].to(torch.float32)
        dots += (piece @ piece.T).to(torch.float64)
    distances = sums[:, None] + sums[None, :] - 2.0 * dots
    distances = distances.clamp(min=0.0)
    distances.fill_diagonal_(0.0)
    return distances


def _effective_rank(matrix: torch.Tensor) -> float:
    values = _stable_eigvalsh(matrix)
    if values is None:
        return float("nan")
    positive = values.clamp_min(0.0)
    total = float(positive.sum())
    if total <= 1e-12:
        return float("nan")
    p = positive / total
    entropy = float(-(p[p > 0] * p[p > 0].log()).sum())
    return math.exp(entropy)


def compute_expanded_expressivity_v4_metrics(
    model: nn.Module,
    inputs: torch.Tensor,
    labels: torch.Tensor,  # noqa: ARG001 - kept for uniform runner interface
) -> ExpandedExpressivityV4Result:
    del labels
    n = int(inputs.shape[0])
    patterns = _batch_activation_patterns(model, inputs)
    if int(patterns.shape[1]) == 0:
        patterns = _fallback_conv_patterns(model, inputs)
    width = int(patterns.shape[1])
    if width == 0 or n < 3:
        nan = float("nan")
        return ExpandedExpressivityV4Result(
            actbin_raw_logdet_norm=nan,
            actbin_sim_logdet=nan,
            actbin_rbf_logdet=nan,
            actbin_erank=nan,
            actbin_mean_distance=nan,
            num_samples=n,
            num_activation_width=width,
        )

    distances = _distance_matrix(patterns)
    normalized = distances / float(width)
    sim = 1.0 - normalized
    sim = 0.5 * (sim + sim.T)
    sim_logdet = _stable_logdet(sim)

    off = distances[~torch.eye(n, dtype=torch.bool)]
    scale = float(off.median()) if off.numel() else 0.0
    if not math.isfinite(scale) or scale <= 1e-12:
        scale = float(width) / 2.0
    rbf = torch.exp(-distances / max(scale, 1e-12))
    rbf = 0.5 * (rbf + rbf.T)
    rbf_logdet = _stable_logdet(rbf)

    raw_logdet = _stable_logdet(distances)
    raw_logdet_norm = (
        raw_logdet / float(width) if math.isfinite(raw_logdet) else float("nan")
    )
    sim_erank = _effective_rank(sim)
    mean_distance = float(normalized[~torch.eye(n, dtype=torch.bool)].mean())

    return ExpandedExpressivityV4Result(
        actbin_raw_logdet_norm=raw_logdet_norm,
        actbin_sim_logdet=sim_logdet,
        actbin_rbf_logdet=rbf_logdet,
        actbin_erank=sim_erank,
        actbin_mean_distance=mean_distance,
        num_samples=n,
        num_activation_width=width,
    )
