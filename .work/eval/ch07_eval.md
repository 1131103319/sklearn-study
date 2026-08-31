# ch07 Pipeline 与 ColumnTransformer 验证报告

## 一、章内角色互验

### 1.1 比喻与定义一致性

| 文件 | 比喻 | 定义 | 一致 |
|------|------|------|------|
| 01-pipeline-basic | 工厂流水线(原料→工位→成品，按一次启动) | Transformer+Estimator 纵向串联，fit 时 fit_transform、predict 时 transform | 是 |
| 02-column-transformer | 快递分拣中心不同传送带(易碎品/文件各走各线，最后统一码车) | 不同列指定不同 Transformer 并行处理再 hstack | 是 |
| 03-feature-union | 三明治夹多种馅料(并行烤，横向叠) | 多个 Transformer 并行跑同一输入，输出 hstack | 是 |

Pipeline(纵向串联) vs ColumnTransformer(按列横向并联) vs FeatureUnion(同输入横向拼接) 三者区分清晰，无混淆。

### 1.2 代码行为/输出与 md 定义对应

- 01: md 称"手动分步准确率与 Pipeline 完全相同(0.9333)" → 代码输出两者均 0.9333。一致。
- 01: md 称"cross_val_score 每折在 4 折上 fit" → 代码 `cross_val_score(pipe, X, y, cv=5)` 输出 5 折分数。一致。
- 02: md 称"变换后形状 (140, 11): 4 数值+4 城市+3 颜色" → 代码输出 `(140, 11) (4 数值 + 4 城市 + 3 颜色 = 11)`。一致。
- 02: md 列名前缀 `num__`/`cat__` → 代码输出 `['num__num1', ..., 'cat__city_上海', ...]`。一致。
- 03: md 称"PCA 2 列+KBest 2 列=4 列" → 代码输出 `(105, 4) (PCA 2列 + KBest 2列 = 4列)`。一致。
- 03: md 称 make_pipeline 步骤名为类名小写 → 代码输出 `dict_keys(['standardscaler', 'svc'])`。一致。

### 1.3 易错点与代码相关性

全部 5+5+5=15 条易错点均直接对应代码中展示或注释的模式(如手动泄露、调参前缀、handle_unknown、remainder、FeatureUnion vs Pipeline 混淆等)。无无关易错点。

### 1.4 预期输出 vs 实际运行

| 脚本 | 一致 |
|------|------|
| 01-pipeline-basic.py | 是(逐行匹配) |
| 02-column-transformer.py | 是(逐行匹配) |
| 03-feature-union.py | 是(逐行匹配) |

### 1.5 同章矛盾检查

无矛盾。README 速查表与各子文件定义一致。

## 二、层2答题(两视角)

### 文档视角(仅 .md)

**Q: Pipeline 为何能防数据泄露？ColumnTransformer 解决什么问题？Pipeline 内调参的 param_name 前缀怎么写？**

- 防泄露: 01-md 明确"把预处理放进 Pipeline 后，cross_val_score/GridSearchCV 会在每折的训练折内部独立 fit，验证折只 transform，泄露自然消失"。覆盖 required_fact 1。
- ColumnTransformer: 02-md 明确"把不同列指定给不同 Transformer 并行处理...数值列要标准化、类别列要独热编码"。覆盖 required_fact 2。
- 前缀: 01-md 明确"param_grid={"svc__C": [...]}...步骤名 + 双下划线 + 参数名"。覆盖 required_fact 3。

全部 required_facts 覆盖。通过。

### 代码视角(仅 .py)

- 防泄露: 01-py 注释"Pipeline 直接喂给 cross_val_score：每折内部独立 fit/transform，杜绝泄露" + `cross_val_score(pipe, X, y, cv=5)` 代码。覆盖。
- ColumnTransformer: 02-py 完整展示 numeric_transformer(中位数+标准化) 和 categorical_transformer(众数+独热) 分别绑定不同列再合并。覆盖。
- 前缀: 01-py(修复后)注释"步骤名 scaler/svc 也是调参前缀：GridSearchCV 里写 svc__C、scaler__with_mean(步骤名__参数名)"。覆盖。

全部 required_facts 覆盖。通过。

## 三、修复记录

| 文件 | 修复内容 | 原因 |
|------|----------|------|
| 01-pipeline-basic.py | 在 pipe.fit 前添加注释说明调参前缀 `步骤名__参数名`(如 svc__C) | 代码视角原缺 param_name 前缀的显式说明，补齐后代码视角自洽 |

修复后重运行 01-pipeline-basic.py，输出与预期完全一致。

## 四、结论

ch07 通过。比喻/定义/代码/输出/易错点全部一致，两视角答题全部 required_facts 覆盖，无矛盾。
