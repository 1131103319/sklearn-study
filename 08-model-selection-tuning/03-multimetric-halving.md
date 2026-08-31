# 03 scorers 多指标与 HalvingGridSearchCV 概念

> 配对代码：`03-multimetric-halving.py`（可运行，输出与 `# 预期输出:` 一致）

## 一句话比喻

多指标评分像同时考语数英三门——一次搜出每门的成绩单，再按你指定的主科（`refit`）录取第一名；HalvingGridSearchCV 像选秀层层海选——第一轮用小资源快速淘汰大半选手，第二轮给幸存者加码资源再比，越往后资源越多、人越少，总耗时远低于全员决赛。

## 定义

- **scorer**：把一个指标函数（如 `f1_score`）包装成 sklearn 调用的评分器。`make_scorer(metric, ...)` 自定义；`get_scorer_names()` 列出内置名（如 `accuracy`、`f1_macro`、`roc_auc_ovr`）。
- **多指标评分**：`GridSearchCV(..., scoring=["accuracy","f1_macro","roc_auc_ovr"], refit="roc_auc_ovr")`。一次性算出每组参数在每个指标上的分数，`cv_results_` 里有 `mean_test_<指标>` 多列；`refit` 指定按哪个指标选 `best_estimator_`（其他指标只做记录不决定最优）。
- **HalvingGridSearchCV(estimator, param_grid, factor, scoring)**：逐轮淘汰的搜索。第 0 轮用最小资源（样本数）评估所有候选，按分数留 `1/factor`，资源 ×factor 进入下一轮，直到剩 1 个或资源到顶。`scoring` 只接受**单指标**（str）或 callable，不支持多指标列表。

## 为什么需要它

1. **一个指标会骗人**：不平衡数据上 accuracy 高可能是多数类撑的。同时看 accuracy + f1_macro + roc_auc，能从多角度选模型，避免偏科。
2. **多指标一次算省时**：若分别用三个 GridSearchCV 跑三遍，fit 三遍同样的模型；多指标评分只 fit 一遍，同时产出三个指标的分数。
3. **Halving 大幅省算力**：普通 GridSearchCV 对每组参数都用全部数据 × cv，组合多时极慢。Halving 用小资源快速筛掉差的，只给少数好候选投全量资源，总 fit 次数大幅下降。

## 何时用

- 多指标：要同时兼顾多个目标（准确率 + 召回 + AUC），或想对比同一组参数在不同指标下的表现时。
- Halving：参数组合多、单次 fit 较慢、想快速逼近最优时。注意 Halving 要求数据量够"分层加资源"（每轮资源 ×factor 不能超过样本数）。

## 逐字拆解

> 对应 `03-multimetric-halving.py`。

自定义 scorer：

```python
custom_f1 = make_scorer(f1_score, average="macro")
# response_method='predict' 表示 scorer 调 predict 得标签再算 f1
```

多指标 GridSearchCV：

```python
scoring = ["accuracy", "f1_macro", "roc_auc_ovr"]
grid = GridSearchCV(pipe, param_grid, scoring=scoring, refit="roc_auc_ovr", cv=5)
grid.fit(X_train, y_train)
# best_params_ / best_estimator_ 由 roc_auc_ovr 决定
# cv_results_ 同时含 mean_test_accuracy / mean_test_f1_macro / mean_test_roc_auc_ovr
```

注意：`refit` 指定的指标行（`best_index_`）上，其他指标值不一定最高——本例 best 行 accuracy=0.9714，roc_auc=0.9986，因为最优是按 roc_auc 选的，accuracy 最高可能在另一组参数。

HalvingGridSearchCV 单指标：

```python
halving = HalvingGridSearchCV(pipe, param_grid, scoring="roc_auc_ovr",
                              factor=3, cv=5, random_state=42)
```

逐轮资源变化：iter 0 用 35 样本评 6 个候选 → 留 2 个 → iter 1 用 105 样本评 2 个。共 8 条 cv_results_ 记录，远少于普通 GridSearchCV 的 6×5=30 次 fit。

## 易错点

1. **Halving 不支持多指标列表**：`HalvingGridSearchCV` 的 `scoring` 只能是 str 或 callable，传列表会报 `InvalidParameterError`。要多指标用 `GridSearchCV`，要省算力用 Halving 单指标。
2. **`refit` 必须指定**：多指标时若不设 `refit`，`best_estimator_` 不可用（不知道按哪个选）。设 `refit="roc_auc_ovr"` 才能用 `grid.best_estimator_`。
3. **best 行的其他指标不是最高**：`best_index_` 按 `refit` 指标取，其他指标在该行未必最优。要看某指标全局最优，自己在 `cv_results_` 里 argmax。
4. **Halving 小资源可能 NaN**：资源很少时某些参数组合的 roc_auc 可能算不出（概率退化），出现 NaN 被淘汰，属正常现象；若想避免，调高 `min_resources` 或换不依赖概率的指标（如 accuracy）。
5. **需启用实验导入**：`HalvingGridSearchCV` 在 `sklearn.experimental`，要先 `from sklearn.experimental import enable_halving_search_cv` 才能 import。
6. **`make_scorer` 的 `response_method`**：指标需要概率（AUC）时要让 scorer 调 `predict_proba`；新版 sklearn 用 `response_method="predict_proba"` 参数（旧版 `needs_proba=True`）。
