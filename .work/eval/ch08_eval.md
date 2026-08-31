# ch08 模型选择与超参调优 验证报告

## 一、章内角色互验

### 1.1 比喻与定义一致性

| 文件 | 比喻 | 定义 | 一致 |
|------|------|------|------|
| 01-grid-random-search | Grid=地毯式搜查, Random=撒网抽样 | Grid 穷举所有组合; Random 从分布抽 n_iter 组 | 是 |
| 02-validation-learning-curve | 验证曲线=调焦距(转一个旋钮), 学习曲线=加练习量(加题数) | validation_curve 变一个超参; learning_curve 变训练样本数 | 是 |
| 03-multimetric-halving | 多指标=同时考语数英, Halving=选秀层层海选 | 多指标一次算多列+refit 选最优; Halving 逐轮淘汰+资源倍增 | 是 |

### 1.2 代码行为/输出与 md 定义对应

- 01: md 称"3×3×2=18 组×5 折=90 次 fit" → 代码输出"共评估组合数: 18"。一致。
- 01: md 称 RandomizedSearchCV 用 loguniform → 代码 `loguniform(1e-2, 1e2)` + n_iter=10。一致。
- 01: md 称 best_score_ 是 CV 验证折均值(略乐观) → 代码输出 best CV=0.9810 vs 测试=0.9111，确实有差。一致。
- 02: md 称"n_estimators 到 10 后验证分稳定在 0.9667" → 代码输出验证均值在 10 后为 [0.9667, 0.96, 0.9667, 0.9667, 0.9667]，整体趋势稳定在 0.96-0.9667。基本一致(n=20 微降到 0.96 属正常波动)。
- 02: md 称"验证分从 0.3333(12 样本)升到 0.9667" → 代码输出 [0.3333, 0.3333, 0.6667, 0.6667, 0.9533, 0.9667]。一致。
- 03: md 称"iter 0 用 35 样本评 6 个候选→留 2 个→iter 1 用 105 样本评 2 个" → 代码输出完全匹配。一致。
- 03: md 称"共 8 条 cv_results_ 记录" → 代码输出 8。一致。
- 03: md 称"best 行 accuracy=0.9714, roc_auc=0.9986" → 代码输出 mean_test_accuracy: 0.9714, mean_test_roc_auc_ovr: 0.9986。一致。

### 1.3 易错点与代码相关性

全部 6+5+6=17 条易错点均直接对应代码模式(忘前缀、用测试集调参、best_score_ 非测试分、组合爆炸、random_state、数据泄露、只看训练分、一次一个参数、小样本抖动、横轴混淆、中文字体、Halving 不支持多指标、refit 必须指定、best 行其他指标、NaN、实验导入、response_method)。无无关易错点。

### 1.4 预期输出 vs 实际运行

| 脚本 | 一致 |
|------|------|
| 01-grid-random-search.py | 是(逐行匹配) |
| 02-validation-learning-curve.py | 是(逐行匹配) |
| 03-multimetric-halving.py | 是(修复后逐行匹配，stderr 警告已抑制) |

### 1.5 同章矛盾检查

无矛盾。README 速查表与各子文件定义一致。

## 二、层2答题(两视角)

### 文档视角(仅 .md)

**Q: GridSearchCV vs RandomizedSearchCV 区别？学习曲线 vs 验证曲线分别诊断什么？**

- Grid vs Random: 01-md 明确"GridSearchCV 穷举 param_grid 里所有超参组合""RandomizedSearchCV 从分布里随机抽 n_iter 组...适合参数空间大"。覆盖 required_facts 1, 2。
- 学习曲线: 02-md 明确"learning_curve...让训练集大小从少到多...判要不要加数据""学习曲线上验证分还在随样本数上升→加数据有用...两条线都低且收敛→欠拟合"。覆盖 required_fact 3。
- 验证曲线: 02-md 明确"validation_curve...只让一个超参 param_name 在 param_range 上取不同值"。覆盖 required_fact 4。

全部 required_facts 覆盖。通过。

### 代码视角(仅 .py)

- Grid vs Random: 01-py 注释"GridSearchCV：穷举所有组合" + `GridSearchCV(pipe, param_grid, cv=5)`; 注释"RandomizedSearchCV：从分布随机抽 n_iter 组" + `RandomizedSearchCV(pipe, param_dist, n_iter=10, ...)`。覆盖。
- 学习曲线: 02-py 注释"learning_curve：变训练集比例...看加数据还有没有用" + `learning_curve(...train_sizes=train_sizes, cv=5)` + gap 输出过拟合判断。覆盖。
- 验证曲线: 02-py 注释"validation_curve：变 n_estimators...训练分数+验证分数 vs 参数值" + `validation_curve(model, X, y, param_name=..., param_range=..., cv=5)`。覆盖。

全部 required_facts 覆盖。通过。

## 三、修复记录

| 文件 | 修复内容 | 原因 |
|------|----------|------|
| 03-multimetric-halving.py | 添加 `warnings.filterwarnings("ignore", message="Scoring failed")` 和 `"One or more of the test scores are non-finite"` | Halving 早期轮 35 样本时部分 CV 折仅含 2 类导致 roc_auc_ovr 报 NaN(属正常淘汰, md 易错点4 已说明)，但 stderr 警告刷屏且未在预期输出中记录，抑制后输出干净一致 |

修复后重运行 03-multimetric-halving.py，stdout 与预期完全一致，无警告刷屏。

## 四、结论

ch08 通过。比喻/定义/代码/输出/易错点全部一致，两视角答题全部 required_facts 覆盖，无矛盾。
