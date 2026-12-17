# 早期信号换一个扰动还在不在（2026-11-12）

基准表：`D:\Project\RobustNAS\DynamicBN\DynamicBN20251203\robust_metric\outputs\e28_capacity_family\nb201_e0_n400_20261112.csv`（sha256 `b618ecf32fede27655386ba7fc81c87c9f76e45bc5429d221dfa25e779a9014c`，150 个架构）
两个变体：`weak` = FGSM 4/255（半径减半）、`pgd` = PGD-3 8/255（同半径、更强攻击）。
所有数字都是**控制 clean 准确率与参数量之后**的偏秩相关。

## 结论

**weak**：最强指标从 `margin_input_grad_ratio`（0.253）变成 `jacobian_effective_rank`（0.484）；两个变体之间，每个指标的偏相关秩相关是 0.060。
**pgd**：最强指标从 `margin_input_grad_ratio`（0.253）变成 `jacobian_effective_rank`（0.484）；两个变体之间，每个指标的偏相关秩相关是 0.056。

## 怎么读

- `rho_between_variants` 衡量的是「哪些指标在这种扰动下强」这件事有没有变。接近 1 说明排序不变，接近 0 说明换一个扰动就是另一批指标赢。
- 单个指标的偏相关本身有抽样误差（这里只有几百个架构），所以**不要**拿两个变体的差值当效应量，要看的是整体排序是否稳定。
- 这只检验一种稳健性：扰动强度。没有检验别的随机初始化、别的样本子集、别的训练协议。

## 移动最大的十个指标

| 变体 | 指标 | 基准 | 变体 | 差 |
| --- | --- | --- | --- | --- |
| weak | `feature_measure_local_delta` | -0.362 | +0.412 | +0.774 |
| weak | `feature_measure_weighted_delta` | -0.360 | +0.395 | +0.755 |
| weak | `feature_measure_robust_delta` | -0.364 | +0.388 | +0.752 |
| weak | `feature_spectral_erank_static` | -0.376 | +0.361 | +0.738 |
| weak | `feature_measure_robust_hybrid_delta` | -0.327 | +0.384 | +0.711 |
| weak | `feature_measure_robust_spatial_delta` | -0.304 | +0.376 | +0.680 |
| weak | `feature_measure_robust_spatial_rel_delta` | -0.299 | +0.374 | +0.673 |
| weak | `jacobian_effective_rank` | -0.153 | +0.484 | +0.637 |
| weak | `feature_measure_struct_delta` | -0.345 | +0.292 | +0.636 |
| weak | `jacobian_spectral_decay` | +0.070 | -0.523 | -0.594 |
| pgd | `feature_measure_local_delta` | -0.362 | +0.407 | +0.769 |
| pgd | `feature_measure_robust_delta` | -0.364 | +0.391 | +0.755 |
| pgd | `feature_measure_weighted_delta` | -0.360 | +0.390 | +0.750 |
| pgd | `feature_spectral_erank_static` | -0.376 | +0.361 | +0.738 |
| pgd | `feature_measure_robust_hybrid_delta` | -0.327 | +0.379 | +0.706 |
| pgd | `feature_measure_robust_spatial_delta` | -0.304 | +0.371 | +0.675 |
| pgd | `feature_measure_robust_spatial_rel_delta` | -0.299 | +0.368 | +0.667 |
| pgd | `feature_measure_struct_delta` | -0.345 | +0.301 | +0.646 |
| pgd | `jacobian_effective_rank` | -0.153 | +0.484 | +0.637 |
| pgd | `jacobian_spectral_decay` | +0.070 | -0.523 | -0.594 |

## 复现

```powershell
python scripts/audit_e0_perturbation_sensitivity.py `
  --wide <n400 宽表>.csv `
  --data-root <cifar10 目录> `
  --limit 150 `
  --json results\audits\e0-perturbation-20261112.json `
  --report results\audits\e0-perturbation-20261112.md
```
