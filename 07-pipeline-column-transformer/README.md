# 第 07 章：Pipeline 与 ColumnTransformer（高级）

> 依赖：ch02（预处理）、ch06（集成模型）。前置已掌握 sklearn 统一 fit/predict/transform 接口。

## 章节目标

学完本章你应当能：

1. 用 `Pipeline` 把预处理 + 模型串成单一 Estimator，理解 `fit` 时 `fit_transform`、`predict` 时 `transform` 的内部流转。
2. 解释为什么把预处理包进 Pipeline 能杜绝交叉验证/调参时的数据泄露。
3. 用 `ColumnTransformer` 对数值列和类别列分别施加不同预处理，再用 `remainder` 控制其余列去留。
4. 区分 `FeatureUnion`（横向并联拼接）与 `Pipeline`（纵向串联流过），并会用 `make_pipeline` / `make_column_transformer` 简写。

## 核心心智模型

```
Pipeline          :  X → T1 → T2 → ... → 模型        (串联, 数据流过)
ColumnTransformer :  不同列 → 不同 Transformer → 拼接   (按列横向分拣)
FeatureUnion      :  同一 X → 多个 Transformer → 拼接   (并行横向拼接)
```

三者可嵌套：`Pipeline([('pre', ColumnTransformer([...]), ('clf', 模型)])`。

## 子主题

| 序号 | 文件 | 主题 |
|------|------|------|
| 01 | [01-pipeline-basic.py](01-pipeline-basic.py) / [01-pipeline-basic.md](01-pipeline-basic.md) | Pipeline 串联预处理+模型与 fit/predict 流程 |
| 02 | [02-column-transformer.py](02-column-transformer.py) / [02-column-transformer.md](02-column-transformer.md) | ColumnTransformer 异构列分别处理(数值/类别) |
| 03 | [03-feature-union.py](03-feature-union.py) / [03-feature-union.md](03-feature-union.md) | FeatureUnion 与 make_pipeline/make_column_transformer |

## 学习路径

```
01 Pipeline 基础(串联, 防泄露)
        │
        ▼
02 ColumnTransformer(按列分拣异构数据)
        │
        ▼
03 FeatureUnion(横向并联) + make_* 简写
```

## 速查

| 需求 | 用什么 |
|------|--------|
| 预处理 + 模型一气呵成 | `Pipeline` |
| 数值列标准化、类别列独热 | `ColumnTransformer` |
| 多种特征提取结果拼一起 | `FeatureUnion` |
| 快速搭原型少起名 | `make_pipeline` / `make_column_transformer` |
| Pipeline 内调某步参数 | `param_grid={"步骤名__参数": [...]}` |

## 关键易错点

- 手动分步预处理容易泄露测试集；放进 Pipeline 后交叉验证自动每折独立 fit。
- Pipeline 调参必须用 `步骤名__参数` 双下划线前缀。
- ColumnTransformer 用字符串列名需 pandas DataFrame；numpy 用整数索引。
- FeatureUnion 是横向拼接（列数相加），不是 Pipeline 的纵向串联。
