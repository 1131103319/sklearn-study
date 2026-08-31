# 02 ColumnTransformer 异构列分别处理(数值/类别)

> 配对代码：`02-column-transformer.py`（可运行，输出与 `# 预期输出:` 一致）

## 一句话比喻

ColumnTransformer 像快递分拣中心的不同传送带：易碎品（数值列）走"气泡膜+封箱"线，文件（类别列）走"信封+贴条码"线，每条线只处理自己那类货物，最后统一码到一辆车上发出。

## 定义

`ColumnTransformer` 把**不同列**指定给**不同 Transformer** 并行处理，再把各路输出横向拼接（`hstack`）成一个特征矩阵。它是 Pipeline 在"列维度"上的扩展——Pipeline 是按步骤**纵向串联**，ColumnTransformer 是按列**横向并联**。

```python
ColumnTransformer(
    transformers=[
        ("名字1", transformer1, 列名列表1),   # 这些列用 transformer1
        ("名字2", transformer2, 列名列表2),   # 这些列用 transformer2
    ],
    remainder="drop",   # 没被指定的列：丢弃(默认) / "passthrough"原样保留
)
```

- 每路的 transformer 可以是一个 `Pipeline`（例如 `SimpleImputer → StandardScaler`）。
- 列名可用字符串列表（需 pandas DataFrame）、整数索引列表、或 callable。
- 输出顺序：按 `transformers` 列表顺序拼接，`remainder='passthrough'` 的列追加到最后。

## 为什么需要它

1. **真实表格数据是异构的**：同一张表里既有数值列（年龄、收入）又有类别列（城市、颜色）。数值列要标准化、类别列要独热编码，两种列的预处理逻辑完全不同，不能用同一个 Transformer 一把梭。
2. **缺失值策略不同**：数值列通常用中位数填补，类别列通常用众数填补。ColumnTransformer 让每列走自己的填补流水线。
3. **与 Pipeline 组合后无泄露**：把 ColumnTransformer 当作 Pipeline 的第一步，整条流水线交给 `cross_val_score` 时，每折的填补中位数/众数只在训练折内统计，杜绝泄露。
4. **`get_feature_names_out` 追溯列来源**：变换后输出是纯数组，但列名带 `num__num1`、`cat__city_北京` 前缀，能知道每列由哪条线、哪个原始列产生。

## 何时用

- 只要特征里**同时**有数值列和类别列，就该用 ColumnTransformer。
- 列需要不同预处理（标准化 vs 独热 vs 分箱）时。
- 想让 `remainder='passthrough'` 保留某些不需要处理的列。

## 逐字拆解

> 对应 `02-column-transformer.py`。

数值列流水线——中位数填补再标准化：

```python
numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])
```

类别列流水线——众数填补再独热编码：

```python
categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore")),  # 测试集出现新城市不报错，该列全 0
])
```

把两路按列绑定：

```python
preprocessor = ColumnTransformer([
    ("num", numeric_transformer, ["num1","num2","num3","num4"]),
    ("cat", categorical_transformer, ["city","color"]),
], remainder="drop")
```

变换后形状 `(140, 11)`：4 个数值 + 4 个城市独热 + 3 个颜色独热 = 11 列。`OneHotEncoder` 默认每个类别一列（共 4+3=7 个独热列）。

再串分类器：

```python
clf = Pipeline([("preprocess", preprocessor),
                ("classifier", LogisticRegression(...))])
clf.fit(X_train, y_train)   # 缺失值填补、标准化、独热都在 fit 内完成
```

## 易错点

1. **字符串列名要 DataFrame**：`ColumnTransformer` 用字符串列名时，输入必须是 pandas DataFrame；传 numpy 数组会报 `Specifying the columns using strings is only supported for dataframes`。用 numpy 时改用整数索引 `[..., 0, 1]`。
2. **`handle_unknown` 要设 `ignore`**：默认 `OneHotEncoder` 遇到测试集新类别会报错；设 `handle_unknown="ignore"` 后未知类别对应独热列全为 0，不报错。
3. **`remainder='drop'` 会丢列**：默认丢弃所有未指定的列，想保留某些列记得设 `'passthrough'`，否则模型可能拿不到你以为还在的特征。
4. **列顺序变了**：变换后输出按 `transformers` 顺序拼接，不再是原始列顺序；passthrough 列在最后。调参时记住这个顺序。
5. **填补器 fit 在训练集**：`SimpleImputer` 的中位数/众数是在 `fit` 时统计的。若不放进 Pipeline 而手动对全数据 fit 再 split，会泄露。
