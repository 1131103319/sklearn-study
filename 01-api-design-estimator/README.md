# ch01 API 设计与 Estimator 体系（入门）

> 假设已掌握 numpy 基本操作。本章是 sklearn 的地基——理解了统一 API，后续所有章节都是这套接口的不同应用。

## 学习目标
- 理解 sklearn 统一接口 `fit`/`predict`/`transform` 的设计哲学
- 掌握 `get_params`/`set_params` 超参数机制与 `predict_proba`/`decision_function` 输出
- 熟悉数据表示约定（X 二维、y 一维）与内置数据集
- 掌握 `train_test_split` 划分与 `random_state` 可复现

## 知识点

| 文件 | 主题 |
|------|------|
| [01-unified-api-estimator](01-unified-api-estimator.py) | 统一接口 fit/predict/transform + get_params/set_params + predict_proba/decision_function |
| [02-data-representation-datasets](02-data-representation-datasets.py) | 数据表示(X/y 二维矩阵) + load_iris/digits |
| [03-train-test-split](03-train-test-split.py) | train_test_split 划分 + random_state + stratify |

## 核心心法
1. **统一接口**：所有模型 = `fit` 学参数 + `predict`/`transform` 出结果。换模型只改一行。
2. **二维表格**：X 永远 `(n_samples, n_features)`，单样本也要保持二维。
3. **先划分再训练**：`fit` 只碰训练集，测试集只用于评估。固定 `random_state` 保证可复现。

## 运行方式
```bash
python3 01-unified-api-estimator.py
python3 02-data-representation-datasets.py
python3 03-train-test-split.py
```

## 下一章
→ [ch02 预处理与特征工程](../02-preprocessing/README.md)
