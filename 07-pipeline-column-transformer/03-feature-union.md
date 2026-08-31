# 03 FeatureUnion 与 make_pipeline/make_column_transformer

> 配对代码：`03-feature-union.py`（可运行，输出与 `# 预期输出:` 一致）

## 一句话比喻

FeatureUnion 像三明治夹多种馅料：面包师同时烤生菜、肉饼、酱料（并行），最后横向叠在一起；而 Pipeline 是流水线一道道往下传（串联）。`make_pipeline` / `make_column_transformer` 则是"懒人快键"，省去给每个步骤起名的麻烦。

## 定义

- **FeatureUnion**：把多个 Transformer **并行**跑在同一份输入上，各自 `transform` 后把输出**横向拼接**（`hstack`）。输出列数 = 各路输出列数之和。
- **make_pipeline(...)**：`Pipeline` 的简写，自动用各步骤类名小写（如 `standardscaler`、`svc`）作步骤名。同名类重复时加后缀 `-1`、`-2`。
- **make_column_transformer(...)**：`ColumnTransformer` 的简写，传 `(transformer, 列)` 序列，自动起名，少打 `transformers=[...]` 的壳。

```
FeatureUnion :  X ──┬→ TransformerA → hstack ──→ [A的输出 | B的输出]
                    └→ TransformerB ─┘

Pipeline     :  X → TransformerA → TransformerB → ... → 最后一步输出
```

## 为什么需要它

1. **想同时用多种特征提取**：比如 PCA 降维 + SelectKBest 选特征，两路各取所长，拼起来喂给模型。FeatureUnion 让两路并行、避免手动 concat。
2. **简写减少出错**：`make_pipeline(StandardScaler(), SVC())` 不用手动起 `"scaler"`/`"svc"` 名字，代码更短；但调参时步骤名变成类名小写（`svc__C`）。
3. **可嵌套**：FeatureUnion 每一路可以本身是 Pipeline（先标准化再 PCA），ColumnTransformer 每一路也可以是 Pipeline，三者能自由组合搭出复杂预处理图。

## 何时用

- FeatureUnion：需要把多种特征变换的结果**拼在一起**（列数增加）而非串联（数据流过）时。
- make_pipeline / make_column_transformer：快速搭原型、步骤不多、不需要自定义步骤名时。
- 复杂结构：`Pipeline([('features', FeatureUnion([...]), ('clf', 模型)])` 或 `Pipeline([('pre', ColumnTransformer(...)), ('clf', 模型)])`。

## 逐字拆解

> 对应 `03-feature-union.py`。

FeatureUnion 两路并行：

```python
combined = FeatureUnion([
    ("pca",   Pipeline([("scaler", StandardScaler()),
                        ("pca", PCA(n_components=2, random_state=42))])),
    ("kbest", Pipeline([("scaler", StandardScaler()),
                        ("kbest", SelectKBest(f_classif, k=2))])),
])
combined.fit(X_train, y_train)
X_feat = combined.transform(X_train)   # shape (105, 4) = 2 + 2
```

- 两路各跑一遍 `StandardScaler`（参数相同，无副作用），PCA 出 2 列、KBest 出 2 列，拼成 4 列。
- FeatureUnion 也支持 `fit_transform`，且 `fit` 时各路独立。

make_pipeline 简写：

```python
pipe_quick = make_pipeline(StandardScaler(), SVC(...))
# 步骤名自动为 ['standardscaler', 'svc']
```

make_column_transformer 简写：

```python
ct = make_column_transformer(
    (StandardScaler(), [0, 1]),
    (StandardScaler(), [2, 3]),
    remainder="drop",
    verbose_feature_names_out=False,   # 列名不加 transformer 前缀
)
# get_feature_names_out → ['x0','x1','x2','x3']
```

`verbose_feature_names_out=False` 让输出列名干净（`x0` 而非 `standardscaler-1__x0`）。

## 易错点

1. **混淆 FeatureUnion 与 Pipeline**：FeatureUnion 是横向拼接（列数相加），Pipeline 是纵向串联（数据流过）。把 PCA 和 SelectKBest 放进 Pipeline 会变成"PCA 的输出喂给 KBest"，语义完全不同。
2. **make_pipeline 的步骤名是类名小写**：调参前缀要写 `svc__C`、`standardscaler__with_mean`，不是自定义名。若类名太长或重复，建议改用显式 `Pipeline([...])` 起短名。
3. **FeatureUnion 各路独立 fit**：每一路会各自 `fit` 一遍输入，重复算 StandardScaler 没问题但浪费；若 Transformer 很重，考虑把公共前置标准化提到 FeatureUnion 之外的 Pipeline 步骤里。
4. **FeatureUnion 不能放最终模型**：和 Pipeline 中间步骤一样，FeatureUnion 的各路都必须是 Transformer（有 `transform`）。
5. **`verbose_feature_names_out` 默认 True**：make_column_transformer 默认给列名加 `transformer名__` 前缀，想干净列名要显式设 `False`。
