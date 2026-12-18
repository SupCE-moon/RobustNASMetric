# E42：扩展表达能力/可训练性指标（Ours）

## 目标

在 ECoM3 的 7 个 zero-cost expressivity/trainability 代理之外，设计一批补充指标，
覆盖标签感知表示可区分性、层归一化特征/激活多样性、输出 margin 与输入梯度类一致性，
并在 DARTS / NAS-Bench-201 / RB40 三个空间上检验它们与最终鲁棒准确率的 Spearman 相关性。

## 指标定义（实现：`src/robust_metric_lab/expanded_expressivity_metrics.py`）

所有指标只在 clean 固定 64 样本上计算，模型参数不变：

| 指标名 | 方向 | 定义 |
| --- | --- | --- |
| `exp_label_cka` | higher | 拼接各层 clean 特征 cosine kernel 与 one-hot 标签 kernel 的中心化 CKA。 |
| `exp_linear_probe_loo` | higher | 用 leave-one-out ridge 线性探针对 clean 特征做分类的准确率（kernel 形式，ridge = 0.01 * mean diag(K)）。 |
| `exp_fisher_ratio` | higher | 各层按类别计算 between-class / within-class scatter 比，跨层平均。 |
| `exp_nearest_class_margin` | higher | 每层 cosine 空间中最近同类距离与最近异类距离的归一化 margin，样本/层平均。 |
| `exp_layerwise_feature_diversity` | higher | 每层样本间 cosine similarity 的非对角均值，`1 - mean`，跨层平均。 |
| `exp_layerwise_relu_diversity` | higher | 每层 ReLU 二值激活模式的 pairwise 归一化 Hamming 多样性，跨层平均（在线 Gram 计算，避免存大矩阵）。 |
| `exp_logit_margin` | higher | `(target_logit - max_wrong_logit) / logits_std`，样本平均。 |
| `exp_input_gradient_class_margin` | higher | 每样本 clean loss 输入梯度（中心化/归一化后）的同类最大 cosine 相似度减异类最大相似度，归一化后平均。 |

## 实现入口

- 注册：`src/robust_metric_lab/metric_registry.py`（8 项 `MetricSpec`，source `Ours`）
- 调度：`src/robust_metric_lab/student_runner.py`（懒缓存 `_expanded_expressivity`）
- 资格配置：`configs/metric_eligibility.json`
- 计算脚本：`scripts/e42_expanded_expressivity.py`
- 分析脚本：`scripts/analyze_e42_expanded_expressivity.py`
- 测试：`tests/test_expanded_expressivity_metrics.py`

## 运行

```bash
cd /workspace/robust_metric_git
PYTHONPATH=$PWD/src /workspace/robust_metric_lab_nas/.venv/bin/python \
  scripts/e42_expanded_expressivity.py \
  --benchmark darts \
  --bundle-root /workspace/robust_metric_lab_nas/shared_benchmarks/robust_metric_v1 \
  --data-root /workspace/robust_metric_lab_nas/data/cifar10 \
  --e10-checkpoint-dir outputs/e38b/checkpoints \
  --output-dir outputs/e42 --device cuda
```

NB201 与 RB40 只需替换 `--benchmark` 与 `--output-dir`（NB201 会自动寻找 vendored libnas）。

## 结果（九设置已完成）

分析文件：`outputs/e42/analysis_darts/darts_expanded_expressivity_correlations.csv`、
`outputs/e42_nb201/analysis_nb201/nb201_expanded_expressivity_correlations.csv`、
`outputs/e42_rb40/analysis_rb40/rb40_expanded_expressivity_correlations.csv`。
所有公式均为 raw Spearman ρ（未按方向翻转）；方向列全部预设 higher。

| 指标 | darts_e0 | darts_e10 | darts_e100 | nb201_e0 | nb201_e5 | nb201_e10 | nb201_e25 | nb201_e50 | rb40 | mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| exp_fisher_ratio | -0.122 | -0.064 | -0.209 | -0.354 | +0.537 | +0.087 | +0.156 | +0.283 | +0.094 | +0.045 |
| exp_input_gradient_class_margin | +0.059 | -0.353 | -0.288 | +0.352 | -0.491 | -0.558 | -0.770 | -0.838 | +0.282 | -0.289 |
| exp_label_cka | -0.129 | +0.067 | +0.498 | -0.505 | +0.579 | +0.165 | -0.127 | -0.179 | +0.599 | +0.108 |
| exp_layerwise_feature_diversity | -0.121 | -0.306 | -0.218 | +0.072 | +0.273 | +0.336 | -0.439 | -0.452 | +0.453 | -0.045 |
| exp_layerwise_relu_diversity | -0.405 | -0.409 | -0.205 | -0.157 | -0.556 | -0.444 | -0.218 | -0.208 | +0.307 (n=19) | -0.255 |
| exp_linear_probe_loo | +0.011 | +0.032 | +0.267 | -0.340 | +0.504 | +0.570 | +0.801 | +0.782 | +0.586 | +0.357 |
| exp_logit_margin | +0.202 | +0.143 | +0.631 | -0.058 | +0.546 | +0.742 | +0.892 | +0.958 | +0.516 | +0.508 |
| exp_nearest_class_margin | -0.254 | -0.229 | -0.083 | +0.104 | +0.038 | +0.099 | -0.036 | -0.285 | +0.675 | +0.003 |

- 本地完整 `tests` 目录：753 passed, 2 skipped（含新增测试）。
- 代码提交：`5f873aa`（new-origin/main）；本文档与结果 CSV 待提交。
- 结论：
  - `exp_logit_margin` 是表现最好的指标（九设置均值 0.508）：在 NB201 后期（e25 0.892、e50 0.958）、
    DARTS e100（0.631）和 RB40（0.516）较强，但 e0 仍弱（DARTS 0.202、NB201 -0.058）。
  - `exp_linear_probe_loo` 次之（均值 0.357），同样在训练后期/成熟模型上较强，e0 弱或负。
  - `exp_input_gradient_class_margin` 在 NB201 后期强负（e25 -0.770、e50 -0.838）、DARTS e100 -0.288，
    说明预设 higher 方向在该指标上不成立，或相关方向随空间翻转。
  - `exp_nearest_class_margin` 在 RB40 最强（0.675），但 DARTS 全负、NB201 较弱，跨空间不通用。
  - 总体仍是“表达能力代理在成熟/训练后期模型上有效，在零成本 e0 上弱/不稳”，与既有 ECoM3 结论一致。
