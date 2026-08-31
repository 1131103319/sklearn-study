# 第 08 章：模型选择与超参调优（高级）

> 依赖：ch03（评估）、ch06（集成）、ch07（Pipeline）。前置已掌握交叉验证与 Pipeline 前缀调参。

## 章节目标

学完本章你应当能：

1. 用 `GridSearchCV` / `RandomizedSearchCV` 在 Pipeline 内调参，写出正确的 `步骤名__参数` 前缀，读懂 `cv_results_` / `best_params_` / `best_score_`。
2. 用 `validation_curve` / `learning_curve` 画曲线，判断过拟合/欠拟合、是否还需加数据。
3. 用多指标 `scoring` + `refit` 一次评估多个指标；理解 `HalvingGridSearchCV` 的逐轮淘汰机制与适用场景。

## 核心心智模型

```
超参搜索三件套:
  GridSearchCV      : 穷举(组合数×cv 次 fit), 适合小空间
  RandomizedSearchCV: 随机抽 n_iter 组, 适合大空间/连续分布
  HalvingGridSearchCV: 逐轮淘汰 + 资源倍增, 省算力(单指标)

诊断两曲线:
  validation_curve : 横轴=超参值   → 选参 + 判过/欠拟合
  learning_curve   : 横轴=训练样本数 → 判要不要加数据
```

## 子主题

| 序号 | 文件 | 主题 |
|------|------|------|
| 01 | [01-grid-random-search.py](01-grid-random-search.py) / [01-grid-random-search.md](01-grid-random-search.md) | GridSearchCV/RandomizedSearchCV + Pipeline 内调参(param_name 前缀) |
| 02 | [02-validation-learning-curve.py](02-validation-learning-curve.py) / [02-validation-learning-curve.md](02-validation-learning-curve.md) | 验证曲线 validation_curve 与学习曲线 learning_curve |
| 03 | [03-multimetric-halving.py](03-multimetric-halving.py) / [03-multimetric-halving.md](03-multimetric-halving.md) | scorers 多指标与 HalvingGridSearchCV 概念 |

## 学习路径

```
01 网格/随机搜索 + Pipeline 前缀调参
        │
        ▼
02 验证曲线/学习曲线(诊断过拟合与数据瓶颈)
        │
        ▼
03 多指标评分 + Halving 逐轮淘汰
```

## 速查

| 需求 | 用什么 |
|------|--------|
| 小空间穷举找最优 | `GridSearchCV` |
| 大空间快速逼近 | `RandomizedSearchCV`(`n_iter`) |
| 省算力逐轮淘汰 | `HalvingGridSearchCV`(单指标) |
| 看某超参敏感度 | `validation_curve` |
| 看加数据有没有用 | `learning_curve` |
| 同时看多个指标 | `GridSearchCV(scoring=[...], refit=...)` |
| Pipeline 内调参 | 参数名 `步骤名__参数` |

## 关键易错点

- 调参永远用 CV 验证折分数，测试集只最后评估一次，不能反复调参再测。
- Pipeline 调参必须用 `步骤名__参数` 双下划线前缀。
- `best_score_` 略乐观于真实泛化，必须独立测试集报告。
- HalvingGridSearchCV 需 `from sklearn.experimental import enable_halving_search_cv`，且只支持单指标。
- validation_curve 一次只变一个参数；横轴是超参；learning_curve 横轴是样本数，二者不要混。
