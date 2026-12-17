"""ECoM3 zero-cost expressivity metrics (Zhang et al., 2025).

Implements the seven metrics described in the ECoM3 paper:

* ``ecom3_ntk_cond``: condition number of the NTK matrix built from
  per-sample parameter gradients (lower is better).
* ``ecom3_lr_count``: number of distinct ReLU activation patterns observed
  in the input batch (sampling estimate of the number of linear regions).
* ``ecom3_relu_logdet``: log determinant of the Hamming-distance kernel of
  the multi-dimensional binary codes (lower distance -> more distinct codes).
* ``ecom3_jacob_cov``: Jacobian covariance score from per-sample output
  gradients w.r.t. the input.
* ``ecom3_fm_logdet``: log determinant of the cosine kernel of concatenated
  feature maps.
* ``ecom3_gp_logdet``: log determinant of the cosine kernel of per-sample
  parameter gradients.
* ``ecom3_gf_logdet``: log determinant of the cosine kernel of per-sample
  feature-map gradients.

The implementation follows the paper's definitions on a single batch of
clean inputs.  It does not perturb the inputs and it never updates the model
parameters (all gradients are only used for the metrics).
"""

from __future__ import annotations

import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


ECOM3_METRIC_NAMES = (
    "ecom3_ntk_cond",
    "ecom3_lr_count",
    "ecom3_relu_logdet",
    "ecom3_jacob_cov",
    "ecom3_fm_logdet",
    "ecom3_gp_logdet",
    "ecom3_gf_logdet",
)


@dataclass(frozen=True)
class Ecom3MetricResult:
    ntk_cond: float
    lr_count: float
    relu_logdet: float
    jacob_cov: float
    fm_logdet: float
    gp_logdet: float
    gf_logdet: float
    num_samples: int
    num_relu_units: int
    num_feature_maps: int
    num_conv_outputs: int

    def to_metric_map(self) -> dict[str, float]:
        return {
            "ecom3_ntk_cond": float(self.ntk_cond),
            "ecom3_lr_count": float(self.lr_count),
            "ecom3_relu_logdet": float(self.relu_logdet),
            "ecom3_jacob_cov": float(self.jacob_cov),
            "ecom3_fm_logdet": float(self.fm_logdet),
            "ecom3_gp_logdet": float(self.gp_logdet),
            "ecom3_gf_logdet": float(self.gf_logdet),
        }


def _forward_outputs(
    model: nn.Module,
    inputs: torch.Tensor,
    predicate: Callable[[nn.Module, torch.Tensor], bool],
    batch_size: int = 8,
) -> torch.Tensor:
    """Run batched forward passes and return selected module outputs on CPU."""
    handles: list[torch.utils.hooks.RemovableHandle] = []
    captured: list[torch.Tensor] = []

    def make_hook(module: nn.Module):
        def hook(_module, _inputs, output):
            if torch.is_tensor(output) and predicate(module, output):
                captured.append(output.detach().to("cpu"))

        return hook

    for module in model.modules():
        handles.append(module.register_forward_hook(make_hook(module)))
    batches: list[torch.Tensor] = []
    try:
        model.eval()
        with torch.no_grad():
            for start in range(0, int(inputs.shape[0]), batch_size):
                captured.clear()
                model(inputs[start : start + batch_size])
                if captured:
                    batches.append(
                        torch.cat([output.flatten(1) for output in captured], dim=1)
                    )
    finally:
        for handle in handles:
            handle.remove()
    if not batches:
        return torch.empty((int(inputs.shape[0]), 0))
    return torch.cat(batches, dim=0)


def _relu_patterns(model: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    activations = _forward_outputs(
        model,
        inputs,
        lambda module, output: isinstance(module, nn.ReLU) and output.ndim >= 2,
    )
    if activations.shape[1] == 0:
        return torch.zeros((inputs.shape[0], 0), dtype=torch.uint8)
    return (activations > 0).to(torch.uint8)


def _conv_feature_map(model: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    return _forward_outputs(
        model,
        inputs,
        lambda module, output: isinstance(module, nn.Conv2d) and output.ndim == 4,
    )


def _hamming_distance_matrix(patterns: torch.Tensor) -> torch.Tensor:
    values = patterns.to(torch.float64)
    sums = values.sum(dim=1)
    distances = sums[:, None] + sums[None, :] - 2.0 * (values @ values.T)
    distances = distances.clamp(min=0.0)
    distances.fill_diagonal_(0.0)
    return distances


def _stable_logdet(matrix: torch.Tensor) -> float:
    """log|det(matrix)| with a tiny diagonal jitter for near-singular inputs."""
    n = matrix.shape[0]
    eye = torch.eye(n, dtype=torch.float64, device=matrix.device)
    scale = float(matrix.abs().max()) if matrix.numel() else 1.0
    base = max(scale, 1.0)
    for exponent in (-12, -10, -8, -6, -4, -2):
        candidate = matrix + eye * (10.0**exponent) * base
        sign, logabsdet = torch.linalg.slogdet(candidate)
        if sign != 0 and torch.isfinite(logabsdet):
            return float(logabsdet)
    return float("nan")


def _cosine_logdet(vectors: torch.Tensor) -> float:
    if vectors.ndim != 2 or vectors.shape[1] == 0:
        return float("nan")
    values = vectors.to(torch.float64)
    norms = values.norm(dim=1, keepdim=True).clamp_min(1e-12)
    unit = values / norms
    kernel = unit @ unit.T
    kernel = 0.5 * (kernel + kernel.T)
    return _stable_logdet(kernel)


def _relu_logdet(patterns: torch.Tensor) -> float:
    if patterns.shape[1] == 0:
        return float("nan")
    return _stable_logdet(_hamming_distance_matrix(patterns))


def _stable_eigvalsh(matrix: torch.Tensor) -> torch.Tensor | None:
    """Symmetric eigenvalues in float64 with a diagonal-jitter fallback.

    Large, rank-deficient gradient kernels can make ``eigvalsh`` fail to
    converge on CUDA.  Symmetrise in float64 and retry with a small relative
    diagonal nudge before giving up.
    """
    working = 0.5 * (matrix + matrix.transpose(-1, -2)).to(torch.float64)
    eye = torch.eye(working.shape[-1], dtype=torch.float64, device=working.device)
    scale = float(working.diagonal(dim1=-2, dim2=-1).abs().amax().clamp_min(1.0))
    for factor in (0.0, 1e-10, 1e-8, 1e-6, 1e-4):
        candidate = working if factor == 0.0 else working + eye * (factor * scale)
        try:
            return torch.linalg.eigvalsh(candidate)
        except RuntimeError:
            continue
    return None


def _condition_number_from_kernel(kernel: torch.Tensor) -> float:
    eigenvalues = _stable_eigvalsh(kernel)
    if eigenvalues is None:
        return float("nan")
    largest = float(eigenvalues[-1].clamp_min(0.0))
    smallest = float(eigenvalues[0].clamp_min(0.0))
    if largest <= 0:
        return float("nan")
    # Numerical floor: a rank-deficient kernel has infinite condition number;
    # clamp so the value stays finite and usable in rankings.
    floor = max(1e-12 * largest, 1e-30)
    return largest / max(smallest, floor)


def _ntk_condition_number(parameter_gradients: torch.Tensor) -> float:
    values = parameter_gradients.to(torch.float64)
    return _condition_number_from_kernel(values @ values.T)


def _parameter_gram(
    parameter_gradients: torch.Tensor | np.ndarray,
    chunk_size: int = 2_000_000,
) -> torch.Tensor:
    """Chunked Gram matrix for (n, P) per-sample gradients on CPU or disk memmap."""
    rows = parameter_gradients
    n, width = rows.shape
    if isinstance(rows, np.ndarray):
        gram = torch.zeros((n, n), dtype=torch.float64)
        for start in range(0, width, chunk_size):
            block = torch.from_numpy(
                np.array(rows[:, start : start + chunk_size], dtype=np.float64)
            )
            gram += block @ block.T
        return gram
    gram = torch.zeros((n, n), dtype=torch.float64, device=rows.device)
    for start in range(0, width, chunk_size):
        block = rows[:, start : start + chunk_size].to(torch.float64)
        gram += block @ block.T
    return gram


def _cosine_logdet_from_gram(gram: torch.Tensor) -> float:
    diagonal = gram.diagonal().clamp_min(0.0)
    norms = diagonal.sqrt().clamp_min(1e-12)
    kernel = gram / (norms[:, None] * norms[None, :])
    kernel = 0.5 * (kernel + kernel.T)
    return _stable_logdet(kernel)


def _jacob_cov(input_gradients: torch.Tensor, epsilon: float = 1e-6) -> float:
    values = input_gradients.to(torch.float64)
    centered = values - values.mean(dim=0, keepdim=True)
    norms = centered.norm(dim=1, keepdim=True).clamp_min(1e-12)
    unit = centered / norms
    kernel = unit @ unit.T
    eigenvalues = _stable_eigvalsh(kernel)
    if eigenvalues is None:
        return float("nan")
    eigenvalues = eigenvalues.clamp_min(0.0)
    shifted = eigenvalues + epsilon
    score = -(torch.log(shifted) + 1.0 / shifted).sum()
    return float(score)


def _per_sample_gradients(
    model: nn.Module,
    inputs: torch.Tensor,
    labels: torch.Tensor,
    cpu_parameter_grads: bool = False,
    parameter_disk_path: str | None = None,
) -> tuple[torch.Tensor | np.ndarray, torch.Tensor, torch.Tensor]:
    """Return (parameter grads, output-w.r.t.-input grads, conv-output grads).

    The parameter-gradient matrix can be staged on CPU memory (preallocated,
    no ``torch.stack`` doubling) or on a disk ``numpy.memmap`` for very large
    RB40 models.
    """
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not parameters:
        raise ValueError("model has no trainable parameters")

    captured: list[torch.Tensor] = []
    handles: list[torch.utils.hooks.RemovableHandle] = []

    def hook(_module, _inputs, output):
        if torch.is_tensor(output) and output.ndim == 4 and output.requires_grad:
            output.retain_grad()
            captured.append(output)

    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            handles.append(module.register_forward_hook(hook))

    num_samples = int(inputs.shape[0])
    width = sum(int(parameter.numel()) for parameter in parameters)
    parameter_memmap = None
    parameter_matrix: torch.Tensor | None = None
    if parameter_disk_path is not None:
        parameter_memmap = np.memmap(
            parameter_disk_path, dtype=np.float32, mode="w+", shape=(num_samples, width)
        )
    elif cpu_parameter_grads:
        parameter_matrix = torch.empty(
            (num_samples, width), dtype=torch.float32, device="cpu"
        )
    parameter_rows: list[torch.Tensor] = []
    input_rows: list[torch.Tensor] = []
    feature_rows: list[torch.Tensor] = []
    model.eval()
    try:
        for index in range(num_samples):
            captured.clear()
            model.zero_grad(set_to_none=True)
            sample = inputs[index : index + 1].detach().clone().requires_grad_(True)
            logits = model(sample)
            loss = F.cross_entropy(logits, labels[index : index + 1])
            loss.backward(retain_graph=True)

            parameter_grad = torch.cat(
                [
                    (
                        parameter.grad.detach().flatten()
                        if parameter.grad is not None
                        else torch.zeros(parameter.numel(), device=parameter.device)
                    )
                    for parameter in parameters
                ]
            )
            if parameter_memmap is not None:
                parameter_memmap[index] = parameter_grad.detach().to("cpu").numpy()
            elif parameter_matrix is not None:
                parameter_matrix[index].copy_(parameter_grad.detach())
            else:
                parameter_rows.append(parameter_grad)

            # Jacobian covariance uses w_i = d f(x_i) / d x_i of the network
            # output, not the loss gradient used for parameter/feature grads.
            output_grad = torch.autograd.grad(
                logits.sum(), sample, retain_graph=False
            )[0]
            input_rows.append(output_grad.detach().flatten().to("cpu", copy=True))

            feature_grad = torch.cat(
                [
                    (
                        tensor.grad.detach().flatten()
                        if tensor.grad is not None
                        else torch.zeros(tensor.numel(), device=tensor.device)
                    )
                    for tensor in captured
                ]
            ) if captured else torch.zeros(0, device=inputs.device)
            feature_rows.append(feature_grad.detach().to("cpu", copy=True))
            captured.clear()
    finally:
        for handle in handles:
            handle.remove()

    if parameter_memmap is not None:
        parameter_memmap.flush()
        parameter_result: torch.Tensor | np.ndarray = parameter_memmap
    elif parameter_matrix is not None:
        parameter_result = parameter_matrix
    else:
        parameter_result = torch.stack(parameter_rows, dim=0)
    input_matrix = torch.stack(input_rows, dim=0)
    feature_matrix = torch.stack(feature_rows, dim=0)
    return parameter_result, input_matrix, feature_matrix


def compute_ecom3_metrics(
    model: nn.Module,
    inputs: torch.Tensor,
    labels: torch.Tensor,
) -> Ecom3MetricResult:
    """Compute the seven ECoM3 metrics on one batch of clean inputs."""
    model.eval()
    patterns = _relu_patterns(model, inputs)
    feature_map = _conv_feature_map(model, inputs)
    parameter_count = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    use_cpu_parameter_grads = parameter_count * int(inputs.shape[0]) > 50_000_000
    disk_path: str | None = None
    if use_cpu_parameter_grads:
        parameter_bytes = parameter_count * int(inputs.shape[0]) * 4
        if parameter_bytes > 40 * 1024**3:
            fd, disk_path = tempfile.mkstemp(
                prefix="ecom3_param_grads_", suffix=".bin", dir=os.environ.get("ECOM3_DISK_DIR", "/tmp")
            )
            os.close(fd)
    try:
        parameter_grads, input_grads, feature_grads = _per_sample_gradients(
            model,
            inputs,
            labels,
            cpu_parameter_grads=use_cpu_parameter_grads and disk_path is None,
            parameter_disk_path=disk_path,
        )

        if patterns.shape[1] == 0:
            lr_count = float("nan")
        else:
            lr_count = float(torch.unique(patterns, dim=0).shape[0])
        relu_logdet = _relu_logdet(patterns)
        fm_logdet = _cosine_logdet(feature_map)
        gf_logdet = _cosine_logdet(feature_grads)
        if use_cpu_parameter_grads:
            gram = _parameter_gram(parameter_grads)
            gp_logdet = _cosine_logdet_from_gram(gram)
            ntk_cond = _condition_number_from_kernel(gram)
        else:
            gp_logdet = _cosine_logdet(parameter_grads)
            ntk_cond = _ntk_condition_number(parameter_grads)
        jacob_cov = _jacob_cov(input_grads)

        value = Ecom3MetricResult(
            ntk_cond=ntk_cond,
            lr_count=lr_count,
            relu_logdet=relu_logdet,
            jacob_cov=jacob_cov,
            fm_logdet=fm_logdet,
            gp_logdet=gp_logdet,
            gf_logdet=gf_logdet,
            num_samples=int(inputs.shape[0]),
            num_relu_units=int(patterns.shape[1]),
            num_feature_maps=int(feature_map.shape[1]),
            num_conv_outputs=int(feature_grads.shape[1]),
        )
        del parameter_grads, input_grads, feature_grads
        return value
    finally:
        if disk_path is not None:
            try:
                os.unlink(disk_path)
            except FileNotFoundError:
                pass
