# 早期信号换一个扰动还在不在（2026-11-12）

基准表：`D:\Project\RobustNAS\DynamicBN\DynamicBN20251203\robust_metric\outputs\e28_capacity_family\nb201_e0_n400_20261112.csv`（sha256 `b618ecf32fede27655386ba7fc81c87c9f76e45bc5429d221dfa25e779a9014c`，24 个架构）
两个变体：`weak` = FGSM 4/255（半径减半）、`pgd` = PGD-3 8/255（同半径、更强攻击）。
所有数字都是**控制 clean 准确率与参数量之后**的偏秩相关。

## 结论

**weak**：最强指标从 `margin_input_grad_ratio`（0.621）变成 `margin_input_grad_ratio`（0.484）；两个变体之间，每个指标的偏相关秩相关是 0.186。
**pgd**：最强指标从 `margin_input_grad_ratio`（0.621）变成 `margin_input_grad_ratio`（0.484）；两个变体之间，每个指标的偏相关秩相关是 0.171。

## 怎么读

- `rho_between_variants` 衡量的是「哪些指标在这种扰动下强」这件事有没有变。接近 1 说明排序不变，接近 0 说明换一个扰动就是另一批指标赢。
- 单个指标的偏相关本身有抽样误差（这里只有几百个架构），所以**不要**拿两个变体的差值当效应量，要看的是整体排序是否稳定。
- 这只检验一种稳健性：扰动强度。没有检验别的随机初始化、别的样本子集、别的训练协议。

## 移动最大的十个指标

| 变体 | 指标 | 基准 | 变体 | 差 |
| --- | --- | --- | --- | --- |
| weak | `input_loss_delta` | +0.240 | -0.545 | -0.785 |
| weak | `feature_measure_local_delta` | -0.438 | +0.264 | +0.701 |
| weak | `feature_measure_weighted_delta` | -0.428 | +0.262 | +0.690 |
| weak | `feature_spectral_decay_exponent_static` | +0.063 | -0.612 | -0.675 |
| weak | `feature_measure_robust_delta` | -0.428 | +0.232 | +0.660 |
| weak | `feature_measure_relu_active_delta` | -0.531 | +0.109 | +0.640 |
| weak | `feature_measure_robust_spatial_delta` | -0.463 | +0.171 | +0.634 |
| weak | `feature_measure_relu_active_hybrid_delta` | -0.565 | +0.068 | +0.633 |
| weak | `feature_measure_robust_hybrid_delta` | -0.445 | +0.180 | +0.625 |
| weak | `feature_measure_robust_spatial_rel_delta` | -0.463 | +0.160 | +0.623 |
| pgd | `input_loss_delta` | +0.240 | -0.545 | -0.785 |
| pgd | `feature_spectral_decay_exponent_static` | +0.063 | -0.612 | -0.675 |
| pgd | `feature_measure_relu_active_delta` | -0.531 | +0.135 | +0.667 |
| pgd | `feature_measure_local_delta` | -0.438 | +0.227 | +0.664 |
| pgd | `feature_measure_weighted_delta` | -0.428 | +0.228 | +0.656 |
| pgd | `feature_measure_relu_active_hybrid_delta` | -0.565 | +0.079 | +0.644 |
| pgd | `feature_measure_robust_delta` | -0.428 | +0.202 | +0.630 |
| pgd | `feature_measure_robust_hybrid_delta` | -0.445 | +0.182 | +0.627 |
| pgd | `feature_measure_robust_spatial_rel_delta` | -0.463 | +0.157 | +0.620 |
| pgd | `feature_measure_robust_spatial_delta` | -0.463 | +0.154 | +0.618 |

## 复现

```powershell
python scripts/audit_e0_perturbation_sensitivity.py `
  --wide <n400 宽表>.csv `
  --data-root <cifar10 目录> `
  --limit 150 `
  --json results\audits\e0-perturbation-20261112.json `
  --report results\audits\e0-perturbation-20261112.md
```
