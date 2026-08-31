# 02 LogisticRegression 多分类 + 朴素贝叶斯

> 配对代码：`02-logistic-multiclass-naivebayes.py`（可运行，输出与 `# 预期输出:` 一致）

## 一句话比喻

> **比喻师**：LogisticRegression 多分类像"一个老师教三门课一起考"（multinomial/softmax，全局优化），ovr 像"请三个家教各管一门、谁分高听谁的"（一对多，各自独立）；朴素贝叶斯则像一个"只看单科成绩就拍板"的速判员——它假设各特征相互独立（朴素），用贝叶斯公式 $P(y|X) \propto P(y)\prod P(x_j|y)$ 直接算概率。

## 定义

### LogisticRegression 多分类

- **ovr（One-vs-Rest）**：对 K 分类训练 K 个二分类器（"该类 vs 其余"），预测时取置信度最高的类。1.7 起推荐用 `OneVsRestClassifier(LogisticRegression(...))` 显式包装（`multi_class='ovr'` 将在 1.8 移除）。
- **multinomial（softmax）**：直接用 softmax 输出 K 类概率分布，最小化多类交叉熵。1.7 起这是默认行为，无需指定 `multi_class`。

### 朴素贝叶斯三兄弟

| 模型 | 适用特征 | 分布假设 | 典型场景 |
|------|---------|---------|---------|
| `GaussianNB` | 连续值 | $P(x_j|y)\sim\mathcal{N}(\mu_{yj},\sigma^2_{yj})$ | iris 等连续特征分类 |
| `MultinomialNB` | 计数/频次 | 多项分布 + 拉普拉斯平滑(alpha) | 文本词频(TF)分类 |
| `BernoulliNB` | 0/1 二值 | 伯努利分布 | 文本二值化(词出现与否) |

三者都基于贝叶斯定理 $P(y|X) \propto P(y)\prod_{j=1}^d P(x_j|y)$，"朴素"指假设特征条件独立。

## 为什么需要它

> **动机师**：
> 1. ovr 简单、可并行（K 个独立二分类器），但各分类器独立训练、概率校准差；multinomial 全局优化一个 softmax，概率更一致。样本充足时 multinomial 通常略优。
> 2. 朴素贝叶斯训练是闭式解（只需统计各类的均值/方差/频次），**无需迭代**，速度极快，是强基线和小数据场景的首选。scikit-learn 文档分类的默认起点就是 MultinomialNB。
> 3. MultinomialNB 的 `alpha`（拉普拉斯平滑）防止"测试时遇到训练集未见过的词→概率为 0→连乘归零"的问题；BernoulliNB 的 `binarize` 参数自动把连续特征阈值化为 0/1。

## 何时用

- **LogisticRegression**：特征与 logit 是线性关系、要可解释的系数、需要校准概率 → 用 multinomial（默认）。数据量小或需并行 → ovr。
- **GaussianNB**：连续特征、数据少、追求速度、或作为 Pipeline 中的快速基线。
- **MultinomialNB**：文本分类（TF/TF-IDF 特征），`alpha=1.0` 是经典起点。
- **BernoulliNB**：短文本、只关心"词出现与否"不关心频次（如垃圾邮件关键词命中）。

## 逐字拆解

> **拆解师**：对应 `02-logistic-multiclass-naivebayes.py`。

```python
ovr_clf = OneVsRestClassifier(LogisticRegression(solver="lbfgs", max_iter=1000, random_state=42))
```
- `OneVsRestClassifier` 把任意二分类器包装成 ovr 多分类器。对 iris（3 类）训练 3 个"该类 vs 其余"的逻辑回归，predict 时比较三者决策分数。

```python
multi_clf = LogisticRegression(solver="lbfgs", max_iter=1000, random_state=42)
```
- 不指定 `multi_class` → 1.7 默认 multinomial（softmax）。`lbfgs` 是支持多类 L2 正则逻辑回归的推荐求解器。

```python
gnb = GaussianNB()
gnb.fit(X_train, y_train)
gnb.class_prior_   # 各类先验 P(y)
gnb.theta_         # 各类各特征均值 μ_yj  shape (n_classes, n_features)
gnb.var_           # 各类各特征方差 σ²_yj
```
- 训练就是统计各类的均值/方差/先验，闭式解。`theta_` 和 `var_` 直接暴露——朴素贝叶斯是少数你能"看到模型内部参数"的算法。

```python
mnb = MultinomialNB(alpha=1.0)
```
- `alpha` 是拉普拉斯平滑：$P(x_j|y) = \frac{N_{yj} + \alpha}{N_y + \alpha d}$。alpha=1 经典，alpha 越大平滑越强（抗过拟合但欠拟合风险）。

```python
X_train_bin = (X_train > median).astype(int)
```
- BernoulliNB 需 0/1 输入，用各列训练集中位数做阈值二值化。二值化丢弃了连续信息的量级，所以准确率从 0.91 降到 0.73 属正常。

## 易错点

> **易错师**：
> 1. **MultinomialNB 输入不能有负值**：它假设计数特征 $\geq 0$。若用了 StandardScaler（产生负值）再喂 MultinomialNB 会报错。连续特征应先归一化到非负（如 MinMaxScaler）或改用 GaussianNB。
> 2. **混淆 ovr 和 multinomial 的概率含义**：ovr 各二分类器独立，`predict_proba` 输出经过归一化但非真正 softmax；multinomial 的概率是全局 softmax。两者概率值不可直接比较。
> 3. **BernoulliNB 忘记二值化**：直接喂连续值，模型会把每个值当"出现次数"处理，结果无意义。用 `binarize=` 参数或手动 `Binarizer`/比较。
> 4. **朴素贝叶斯的"独立性假设"很强**：特征高度相关时（如文本中"机器"和"学习"常共现），假设不成立，但实践中仍常出奇地好——因为分类只需排序概率、不需概率精确。
> 5. **GaussianNB 方差为 0 崩溃**：某特征在某类中所有值相同 → 方差为 0 → 除零。sklearn 默认加 `var_smoothing=1e-9`（乘以最大方差）防此问题。
