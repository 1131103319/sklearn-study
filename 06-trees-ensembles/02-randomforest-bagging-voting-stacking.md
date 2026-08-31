# 02 RandomForest/Bagging 与 oob 评估 + Voting/Stacking

> 配对代码：`02-randomforest-bagging-voting-stacking.py`（可运行，输出与 `# 预期输出:` 一致）

## 一句话比喻

> **比喻师**：Bagging 是"请 100 个学生独立做同一套题再取平均"——每人看的数据不同（有放回抽样），出错的地方也不同，一平均就稳了；RandomForest 是"还规定每题只许看部分提示"（特征子集随机），让学生们答案更多样；Voting 是"三个不同科目的专家会诊投票"；Stacking 是"先让三个专家各自出结论，再请一个'主任'学习该信谁多少"。

## 定义

- **BaggingClassifier**：对训练集做有放回抽样（bootstrap），训练多个基估计器，预测时投票/平均。降低方差。
- **RandomForestClassifier**：Bagging + 决策树 + **分裂时只随机选特征子集**（`max_features`）。双重随机（样本随机+特征随机）让树去相关，集成效果更强。
- **oob_score（袋外评估）**：每棵树训练时约 37% 样本未被抽到（"袋外"），用这些样本对该树做预测→聚合后得到无偏泛化估计，**无需单独验证集**。`oob_score=True` 开启。
- **VotingClassifier**：
  - `voting='hard'`：多数类投票（每个模型投一票）
  - `voting='soft'`：平均 `predict_proba` 概率，取概率最高的类
- **StackingClassifier**：用交叉验证生成"元特征"（各基模型的预测），再用 `final_estimator`（元学习器）学习如何最优组合。

## 为什么需要它

> **动机师**：
> 1. 单棵决策树方差大、易过拟合。Bagging 通过集成多棵独立树取平均，方差降低 $\sqrt{n}$ 倍级。RandomForest 进一步去相关，效果通常优于纯 Bagging。
> 2. oob 评估是随机森林的"免费午餐"——不需要划验证集、不需要交叉验证，训练时自动得到泛化估计。调 `n_estimators` 时直接看 `oob_score_` 即可。
> 3. Voting/Stacking 能组合**异质模型**（如 LR + SVM + KNN），利用各模型在不同样本上的优势。Stacking 比 Voting 更灵活——元学习器学到"在什么情况下信哪个模型"，而 Voting 是固定权重。

## 何时用

| 场景 | 推荐 |
|------|------|
| 表格数据分类/回归首选 | RandomForest（开箱即用、抗过拟合） |
| 想免验证集评估 | RandomForest + `oob_score=True` |
| 有多个表现接近的不同模型 | Voting（简单）或 Stacking（更强） |
| 追求极致性能 | Stacking + 交叉验证调参 |

## 逐字拆解

> **拆解师**：对应 `02-randomforest-bagging-voting-stacking.py`。

```python
rf = RandomForestClassifier(n_estimators=100, oob_score=True, random_state=42, n_jobs=-1)
rf.oob_score_   # 袋外准确率
```
- `n_jobs=-1` 用全部 CPU 并行训练 100 棵树。`oob_score=True` 训练后自动计算袋外评估。
- iris 上 oob=0.9524，比测试准确率 0.8889 更高——iris 太小（105 个训练样本），测试集 45 个波动大。oob 用全部训练样本评估，更稳定。

```python
for n in [10, 50, 100, 200]:
```
- `n_estimators` 越多越稳，但边际递减。50→100→200 的 oob 几乎不变（0.9524）。通常 100~500 足够，再多只是浪费时间。

```python
bag = BaggingClassifier(estimator=DecisionTreeClassifier(), n_estimators=100, ...)
```
- `estimator=` 指定基估计器（1.2+ 用 `estimator` 替代旧名 `base_estimator`）。Bagging 对树做样本随机，但分裂时看全部特征；RF 额外做特征随机。

```python
VotingClassifier(estimators=[("lr", lr), ("svc", svc), ("knn", knn)], voting="soft")
```
- `voting='soft'` 要求所有基模型支持 `predict_proba`。`SVC` 需设 `probability=True` 才有 `predict_proba`。
- Voting 假设各模型同等重要（等权）。若某模型明显更强，Voting 可能拉低整体——这时用 Stacking。

```python
StackingClassifier(estimators=[...], final_estimator=LogisticRegression(...), cv=5)
```
- `cv=5`：每个基模型用 5 折交叉验证生成预测（避免用训练数据直接预测→泄漏）。这些预测作为元特征喂给 `final_estimator`。
- `final_estimator_.coef_.shape = (3, 9)`：3 类 × 9 个元特征（3 基模型 × 3 类的 predict_proba 列）。

## 易错点

> **易错师**：
> 1. **Voting soft 要求所有模型有 predict_proba**：SVC 默认无概率输出，需 `SVC(probability=True)`。否则 `ValueError`。
> 2. **oob_score 和 test_acc 不一致是正常的**：oob 用全部训练样本评估，test 只用 30% 测试集。小数据上测试集波动大，oob 更可靠。
> 3. **n_estimators 不是越大越好**：超过某阈值后准确率不再提升，只增加训练时间和内存。用 oob 曲线找拐点。
> 4. **Stacking 不用 cv 会泄漏**：StackingClassifier 默认 `cv=5` 交叉验证生成元特征。若手动实现 Stacking 且直接用训练集预测→元学习器看到训练标签→严重过拟合。
> 5. **BaggingClassifier 的 estimator 参数名**：sklearn 1.2+ 将 `base_estimator` 改名为 `estimator`，旧名在 1.4 移除。用 `estimator=`。
> 6. **RandomForest 不需要标准化**：树基模型对单调变换不敏感。但 Voting/Stacking 中若含 LR/SVM/KNN，这些模型需标准化——应放 Pipeline 里处理（ch07）。
