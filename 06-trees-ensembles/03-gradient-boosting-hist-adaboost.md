# 03 GradientBoosting/HistGradientBoosting 与 AdaBoost

> 配对代码：`03-gradient-boosting-hist-adaboost.py`（可运行，输出与 `# 预期输出:` 一致）

## 一句话比喻

> **比喻师**：Boosting 是"接力赛"而非"并行赛"——每棵树接过前一棵的接力棒，专门补前一棵犯错的地方。GradientBoosting 是"每棵树拟合上一棵的残差"（你差多少我补多少）；AdaBoost 是"把上一轮猜错的样本权重调高"（让下一棵更关注难样本）；HistGradientBoosting 是 GradientBoosting 的"快速版"——先把连续特征塞进直方图桶里再算分裂点，速度飞涨。

## 定义

- **GradientBoostingClassifier**：逐步加法模型。第 $m$ 轮训练一棵树 $h_m$ 拟合负梯度（残差），$F_m(x) = F_{m-1}(x) + \text{lr} \cdot h_m(x)$。`n_estimators`=树数，`learning_rate`=每棵树贡献的收缩系数，`max_depth`=每棵树深度（通常 3~5）。
- **HistGradientBoostingClassifier**：GradientBoosting 的直方图加速实现（类似 LightGBM）。把连续特征分桶为整数直方图，分裂时遍历桶而非所有候选阈值→训练快一个数量级。原生支持缺失值（NaN 自动走最优方向），支持大数据（>万级样本）。
- **AdaBoostClassifier**：经典提升算法。每轮提高错分样本权重、降低正确样本权重，新树更关注"难样本"。预测时按各树准确率加权投票。默认基估计器是 `DecisionTree(max_depth=1)`（树桩）。

## 为什么需要它

> **动机师**：
> 1. Boosting 与 Bagging（随机森林）互补：Bagging 降方差（树独立并行），Boosting 降偏差（树串行纠错）。当单棵树欠拟合时，Boosting 逐步提升表现。
> 2. `learning_rate` 和 `n_estimators` 是 Boosting 的核心权衡：lr 小→每步修正少→需要更多树→但泛化通常更好（收缩正则化）。lr 大→步子大→少树就能拟合→但容易跳过最优。
> 3. HistGradientBoosting 是 sklearn 对 LightGBM 的回应——在万级以上样本上比原版 GradientBoosting 快 10~100 倍，且自动处理缺失值，是表格数据的首选模型之一。

## 何时用

| 场景 | 推荐 |
|------|------|
| 中小数据（<万级）表格分类 | GradientBoosting |
| 大数据（>万级）表格分类 | HistGradientBoosting |
| 数据有缺失值 | HistGradientBoosting（原生 NaN 支持） |
| 教学/简单基线 | AdaBoost（树桩，最直观） |
| 要并行训练 | RandomForest（Boosting 天然串行） |

## 逐字拆解

> **拆解师**：对应 `03-gradient-boosting-hist-adaboost.py`。

```python
gb = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)
```
- 100 棵深度 3 的树串行训练。`learning_rate=0.1` 是经典起点（sklearn 默认 0.1）。
- `staged_predict` 逐步输出每轮迭代的预测，可用于绘制"准确率 vs 迭代数"曲线找最优树数。

```python
staged_accs = [accuracy_score(y_test, pred) for pred in gb.staged_predict(X_test)]
```
- 第 1 棵树就达 0.9778（iris 简单，单棵树已很强），但第 100 棵降到 0.9333——iris 太小，过多迭代反而过拟合。这展示了 `staged_predict` 的诊断价值：可以找到"最优停止点"。

```python
hgb = HistGradientBoostingClassifier(max_iter=100, learning_rate=0.1, max_depth=3, random_state=42)
```
- `max_iter` 对应 GB 的 `n_estimators`（迭代次数=树数）。
- HistGB **没有 `staged_predict`**（实现不同），也不支持 `oob_score`。用 `early_stopping=True` + `validation_fraction` 自动找最优停止点。
- 注意：HistGB 在小数据（<几百样本）上可能不如 GB——直方图分桶在小数据上损失信息。iris 105 样本下 HistGB（0.867）不如 GB（0.933）就是这个原因。

```python
ada = AdaBoostClassifier(n_estimators=100, learning_rate=0.5, random_state=42)
```
- 默认基估计器是 `DecisionTreeClassifier(max_depth=1)`（树桩），每棵树只做一次分裂。`learning_rate` 缩放各树贡献权重。
- AdaBoost 的 `estimator_errors_` 属性暴露每轮错误率，可用于诊断。

```python
for lr, n_est in [(0.01, 100), (0.1, 100), (0.1, 200), (0.5, 100), (1.0, 50)]:
```
- lr=0.01+100 树：学习太慢，100 树不够→测试 0.911（欠拟合）。
- lr=0.1+100 树：最优组合→测试 0.933。
- lr=1.0+50 树：步子太大→跳过最优→测试 0.889（最差）。
- 经验法则：lr 小 + n_estimators 大（用 early_stopping 自动选停止点）通常最稳。

## 易错点

> **易错师**：
> 1. **HistGradientBoosting 在小数据上可能更差**：直方图分桶损失精度，<几百样本时不如原版 GB。HistGB 的设计目标是大数据（>万级），小数据用 GB。
> 2. **learning_rate 太大 → 跳过最优**：lr=1.0 时每步修正太大，模型在最优点附近震荡。lr=0.01~0.1 是安全范围，配合更多树数。
> 3. **n_estimators 太大 → 过拟合**：Boosting 是串行纠错，树越多训练集拟合越紧。用 `staged_predict`（GB）或 `early_stopping=True`（HistGB）找停止点。
> 4. **AdaBoost 基估计器太强 → 过拟合**：AdaBoost 设计用于弱学习器（树桩 max_depth=1）。若改用 max_depth=10 的强树，Boosting 退化为单棵树+微调，失去意义。
> 5. **HistGB 没有 feature_importances_**：GradientBoosting 有 `feature_importances_`，但 HistGradientBoosting 没有（实现不同）。需要特征重要性时用 `permutation_importance`（ch10）。
> 6. **Boosting 不能并行训练**：树是串行依赖的（第 m 棵需要第 m-1 棵的残差），`n_jobs` 对 Boosting 无效（HistGB 内部有部分并行优化）。要并行用 RandomForest。
