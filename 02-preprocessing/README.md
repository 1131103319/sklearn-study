# ch02 预处理与特征工程（入门→进阶）

> 假设已掌握 ch01 的 fit/transform 接口。本章讲怎么把"脏数据"变成模型能吃的"干净特征"。

## 学习目标
- 掌握标准化/归一化/分布变换的选型与用法
- 掌握类别编码（Ordinal/OneHot/Label）与自定义变换（FunctionTransformer）
- 掌握缺失值填充（Simple/KNN/Iterative）与特征构造（多项式/分箱）

## 知识点

| 文件 | 主题 |
|------|------|
| [01-scaling-distribution](01-scaling-distribution.py) | StandardScaler/MinMaxScaler/RobustScaler/Normalizer + PowerTransformer/QuantileTransformer |
| [02-encoding-function](02-encoding-function.py) | OrdinalEncoder/OneHotEncoder/LabelEncoder + FunctionTransformer |
| [03-imputation-polynomial-binning](03-imputation-polynomial-binning.py) | SimpleImputer/KNNImputer/IterativeImputer + PolynomialFeatures/KBinsDiscretizer |

## 核心心法
1. **Transformer 也是 Estimator**：所有预处理器都遵循 `fit` + `transform` 接口，和模型一样。
2. **训练集 fit，测试集 transform**：永远不在测试集上 fit，否则数据泄露。
3. **选型看数据**：有异常值用 RobustScaler，有偏态用 PowerTransformer，类别编码看有序/无序。

## 运行方式
```bash
python3 01-scaling-distribution.py
python3 02-encoding-function.py
python3 03-imputation-polynomial-binning.py
```

## 下一章
→ [ch03 模型评估与交叉验证](../03-model-evaluation/README.md)
