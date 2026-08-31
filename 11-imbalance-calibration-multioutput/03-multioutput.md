# 多标签 / 多输出分类 ③ MultiOutputClassifier

> 配套代码：`03-multioutput.py`（make_multilabel_classification + MultiOutputClassifier/Regressor + 子集准确率，可直接运行）

## 一句话比喻

**多标签分类像"一张图同时贴多个标签"**：一张照片可以同时是"猫""室外""晴天"——标签不互斥。MultiOutputClassifier 的做法很笨但有效：每个标签列各训一个独立的二分类器，4 个标签就训 4 个模型，各自预测各自的，互不干涉。

## 定义

- **多分类（Multiclass）**：1 个样本 → 1 个标签，标签互斥。如 iris：setosa/versicolor/virginica 三选一。y 是 1D 整数数组。
- **多标签（Multilabel）**：1 个样本 → 多个二值标签，不互斥。如电影类型：[动作=1, 喜剧=0, 爱情=1]。y 是 2D 0/1 矩阵，形状 (n_samples, n_labels)。
- **多输出（Multioutput）**：泛指 y 是 2D 的任务。y 全是 0/1 叫多标签分类；y 是连续值叫多输出回归。
- **MultiOutputClassifier**：元估计器。对 y 的每一列各 `clone` 一个 base 分类器独立 `fit`。`predict` 返回 2D 矩阵，`predict_proba` 返回每列各自的概率列表。
- **MultiOutputRegressor**：同理，对每个连续目标列各训一个回归器。
- **子集准确率（subset accuracy / exact match）**：一个样本的所有标签列都预测对才算对，最严格。4 列各 90% 准确，子集准确率约 0.9⁴≈0.66。

## 为什么需要它

- **现实任务常是多标签**：文档多主题标注、图片多物体识别、基因多功能注释。强行用多分类（互斥）会丢失"同时属于多个类"的信息。
- **统一接口省心**：不用手写循环 `for i in range(n_labels): fit(X, Y[:,i])`。MultiOutputClassifier 封装好，支持 `fit/predict/score`，还能进 Pipeline、参与 GridSearchCV。
- **每个标签可独立评估**：某标签难学（f1 低）不会拖累其他标签，便于定位问题列。
- **多输出回归**：预测多个相关目标（如同时预测温度+湿度+气压），各列独立建模，比手动循环干净。

## 何时用

- 标签不互斥、一个样本可属多个类 → MultiOutputClassifier。
- 标签互斥（三选一）→ 用普通多分类（LogisticRegression 多分类策略 / RandomForest 等），别用 MultiOutput。
- 标签间有依赖（"是猫"则更可能"是宠物"）→ MultiOutputClassifier 忽略依赖；要建模依赖可用 ClassifierChain（链式传递前序标签预测作为后续特征）。
- 多个连续目标 → MultiOutputRegressor。
- 只有个别标签列难、其余简单 → MultiOutput 让每列用不同 base 估计算不了（它对所有列用同一个 estimator 类）。需不同模型要手写或用 ColumnTransformer 思路。

## 逐字拆解

**1) make_multilabel_classification**
`n_classes=4, n_labels=2`：生成 4 个标签列，每个样本平均 2 个正标签。Y 形状 (300, 4)，是 0/1 矩阵。各列正例比例 [0.36, 0.63, 0.56, 0.53]——列间不平衡不同，各列难度不同。

**2) MultiOutputClassifier.fit**
`moc.estimators_` 是长度 4 的列表，每个元素是一个独立 `LogisticRegression`，分别 `fit(X_train, Y_train[:, i])`。各列训练准确率 [0.90, 0.88, 0.86, 0.88]——列 2 最难（0.86）。

**3) 子集准确率 vs 各列 f1**
- `accuracy_score(Y_test, Y_pred)` = 0.4778：4 列全对才算对。即使每列 ~88%，4 列连乘后只剩 ~48%。
- 各列 f1 = [0.82, 0.83, 0.84, 0.89]：单列看都不错。子集准确率"严格"是因为它惩罚"差一点"和"全错"一样重。
- 实践中多标签评估常用各列平均 f1（`f1_score(average='samples')` 或各列 macro），而非子集准确率。

**4) MultiOutputRegressor**
`make_regression(n_targets=3)` 生成 3 个连续目标。`mor.estimators_` 三个 LinearRegression 各拟合一列。各列 R²=[0.57, 0.76, 0.90]——同一组特征对不同目标的预测力不同，独立建模能看清哪列好预测。

## 易错点

- **多标签的 y 必须是 2D 稀疏/密集 0/1 矩阵**：传 1D y 会被当成多分类。用 `Y.shape` 确认是 (n_samples, n_labels)。
- **子集准确率过于严格，别当主指标**：4 列各 95% 子集准确率才 0.95⁴≈0.81。多标签用 `f1_score(average='samples')`（每样本算 f1 再平均）或各列 macro/micro。
- **MultiOutputClassifier 的 predict_proba 返回列表不是数组**：`moc.predict_proba(X)` 返回 `[prob_col0, prob_col1, ...]`，每元素是 (n, 2)。要拼成 (n, n_labels) 需 `np.hstack([p[:,1] for p in probs])` 取正类概率。
- **MultiOutputClassifier 对所有列用同一类 estimator**：不能让列 0 用 LogisticRegression、列 1 用 RandomForest。要异构需手写或用 ClassifierChain 等。
- **标签列间相关时 MultiOutput 浪费信息**：独立建模忽略"标签共现"。用 `ClassifierChain`（把前序列预测当特征）或 `MultiLabel` 专用算法能利用依赖。
- **make_multilabel_classification 的 n_labels 是平均值**：实际每样本标签数围绕它波动，不是每样本恰好 n_labels 个。
