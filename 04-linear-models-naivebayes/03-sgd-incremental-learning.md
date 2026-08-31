# 03 SGDClassifier/SGDRegressor 增量学习

> 配对代码：`03-sgd-incremental-learning.py`（可运行，输出与 `# 预期输出:` 一致）

## 一句话比喻

> **比喻师**：普通 `fit` 是"一口气把所有题做完再交卷"（全量），SGD 的 `partial_fit` 是"做完一批题就学一批、下次接着做下一批"（增量）——数据大到内存放不下或数据流式到来时，你只能选后者。

## 定义

- **SGDClassifier / SGDRegressor**：用随机梯度下降（SGD）训练的线性模型。每次抽一个（或一小批）样本更新梯度，$O(1)$ 内存，天然支持增量学习。
- **`partial_fit(X, y, classes=...)`**：增量训练接口。第一次调用必须传 `classes`（所有可能类别），后续调用可省略。模型参数在已有基础上继续更新，不重置。
- **`loss` 参数**决定等价于哪种模型：
  - `hinge` → 线性 SVM（不支持 `predict_proba`）
  - `log_loss` → 逻辑回归
  - `modified_huber` → 鲁棒 SVM 变体，支持 `predict_proba`，对噪声标签更鲁棒
  - `squared_error`（回归默认）→ 最小二乘

## 为什么需要它

> **动机师**：
> 1. 当数据量 > 内存（如日志流、线上点击流），无法一次性 `fit`。SGD 的 `partial_fit` 让你"来一批学一批"，内存恒定。
> 2. 在线学习场景：数据分布随时间漂移（如用户行为变化），模型需要持续更新而非定期重训。`partial_fit` 天然适配。
> 3. SGD 通过 `loss` 参数一行切换等价模型（SVM/逻辑回归/Huber），且训练速度快于对应专用求解器在大数据上的表现，是大规模线性模型的瑞士军刀。

## 何时用

| 场景 | 推荐 |
|------|------|
| 数据放得进内存、中等规模 | `LogisticRegression`/`SVC` 等专用求解器更精确 |
| 数据 > 内存 / 流式数据 / 在线学习 | `SGDClassifier` + `partial_fit` |
| 需要 sparse 特征 + 大规模文本 | `SGDClassifier(loss='log_loss')` |
| 噪声标签 / 需要 predict_proba | `SGDClassifier(loss='modified_huber')` |

## 逐字拆解

> **拆解师**：对应 `03-sgd-incremental-learning.py`。

```python
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
```
- **SGD 对特征尺度极敏感**——梯度更新步长对所有特征统一，量纲大的特征会主导。必须标准化。

```python
clf_full = SGDClassifier(loss="log_loss", random_state=42, max_iter=1000, tol=1e-3)
clf_full.fit(X_train_s, y_train)
```
- `fit` 是多轮全量遍历（`max_iter` 轮），收敛后返回。等价于 `LogisticRegression` 但用 SGD 求解。

```python
clf_inc.partial_fit(X_batch, y_batch, classes=classes)
```
- 第一次调用必须传 `classes=np.unique(y)`，告诉模型总共有哪些类别（因为增量时某批次可能不含所有类）。后续批次可省略。
- 每批只遍历一次该批数据，准确率随批次递增（0.69→0.80），最终接近但略低于全量 fit——增量学习的代价是收敛不如全量充分。

```python
for loss in ["hinge", "log_loss", "modified_huber"]:
```
- `hinge` 是 SVM 的损失，**不支持 `predict_proba`**（只输出 `decision_function`）；`log_loss` 和 `modified_huber` 支持概率输出。需要概率时别选 hinge。

```python
reg_inc = SGDRegressor(random_state=42)
reg_inc.partial_fit(Xr_train_s[start:end], yr_train[start:end])
```
- 回归同理：增量 R² 随批次从 0.41 升到 0.87，逐步逼近全量的 0.9956。批次越多越接近。

## 易错点

> **易错师**：
> 1. **partial_fit 第一次忘记传 classes**：`ValueError: classes not specified`。第一批必须告诉模型全部类别标签，否则遇到新类时无法处理。
> 2. **标准化统计量泄漏**：`StandardScaler` 的均值/方差应只在训练集上 `fit`，但增量场景下若分批 fit_transform，每批的统计量不同→特征尺度不一致。正确做法：第一批 `fit_transform` 得到 scaler，后续批次用同一 scaler 的 `transform`。
> 3. **hinge loss 调 predict_proba 报错**：`SGDClassifier(loss='hinge')` 没有 `predict_proba`。需要概率就用 `log_loss` 或 `modified_huber`。
> 4. **learning_rate 未调**：SGD 默认 `learning_rate='optimal'`（eta 随 epoch 衰减），但在 `partial_fit` 场景下 epoch 计数从 0 重新开始→学习率重置。需要手动控制 `eta0`/`learning_rate='constant'` 或用 `warm_start`。
> 5. **增量不如全量精确**：partial_fit 每批只遍历一次，收敛不充分。若数据可全量放入，优先用 `fit`（多轮迭代）；增量是"数据放不下"时的妥协。
