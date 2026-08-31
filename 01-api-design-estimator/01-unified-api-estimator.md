# 统一接口 fit/predict/transform 与 Estimator 体系

## 一句话比喻
sklearn 里所有模型都像"同一个模具刻出来的电器"——不管你买的是洗衣机还是微波炉，开机键都叫 `fit`，出结果键都叫 `predict`，参数调节都用同一个旋钮面板 `get_params/set_params`。

## 定义
scikit-learn 的核心设计哲学是**统一 API**：所有算法对象（Estimator）遵循同一套方法签名，让你换模型就像换灯泡一样简单。

- **Estimator**：任何能从数据中学到参数的对象，核心方法 `fit(X, [y])`。
- **Predictor**（分类器/回归器）：额外有 `predict(X)` → 输出预测标签/值。
- **Transformer**（预处理器）：额外有 `transform(X)` → 输出变换后的数据。
- **参数机制**：`get_params()` / `set_params(**kwargs)` 统一管理超参数。
- **概率输出**：分类器可额外提供 `predict_proba()`（概率）和 `decision_function()`（置信分数）。

## 为什么需要它
如果每个模型都有自己一套不同的 API（PyTorch 早期就是这样），换模型要重写大量代码。统一接口让你可以用同一份代码框架测试几十种算法，只需改一行模型名。这是 sklearn 能成为最流行 ML 库的根本原因。

## 何时用
- 永远。这是 sklearn 的地基，后续所有章节都建立在这套接口上。
- 需要概率而非硬标签时（如设阈值、计算 AUC）→ `predict_proba`
- 需要调参时 → `get_params` 看当前值，`set_params` 修改

## 逐字拆解

### fit / predict / transform
```python
clf = LogisticRegression()      # 创建对象（此时没学任何东西）
clf.fit(X, y)                   # 训练：从 (X, y) 中学参数，存入 clf.coef_ 等属性
y_pred = clf.predict(X_new)     # 预测：用学到的参数对新数据输出标签

scaler = StandardScaler()
scaler.fit(X)                   # 只学统计量（均值、标准差），不需要 y
X_new = scaler.transform(X)     # 用学到的统计量变换数据
# 等价快捷方式：X_new = scaler.fit_transform(X)  # 一步到位，内部有优化
```

关键区别：
- `fit` 只学不输出变换结果；`transform` 只变换不学。
- `fit_transform` ≠ `fit` 后 `transform` 的简单拼接——某些 Transformer 内部会缓存中间结果，`fit_transform` 更高效。
- **数据泄露警告**：`fit` 只能在训练集上调用，测试集只能 `transform`。

### get_params / set_params
```python
clf.get_params()          # 返回所有超参数的字典
clf.set_params(C=0.1)     # 修改超参数（修改后需重新 fit 才生效）
```
GridSearchCV 等自动调参工具内部正是靠 `get_params`/`set_params` 遍历参数组合。
支持嵌套访问：Pipeline 中 `set_params(clf__C=0.1)` 可直达子对象参数（详见 ch07）。

### predict_proba / decision_function
```python
proba = clf.predict_proba(X)        # shape=(n_samples, n_classes)，每行和=1
score = clf.decision_function(X)    # 到决策边界的距离，可正可负，不归一化
# predict 的结果 = argmax(predict_proba, axis=1)
```
- `predict_proba`：经 softmax/sigmoid 归一化的概率，适合设阈值。
- `decision_function`：原始决策分数，适合排序、比较相对置信度。
- 不是所有分类器都有这两个方法（如 KNN 有 `predict_proba` 但没有 `decision_function`）。

## 易错点
1. **在测试集上 fit**：导致数据泄露。`fit` 只碰训练集，测试集永远只 `transform`。
2. **set_params 后忘了重新 fit**：超参数改了但模型没重训，用的还是旧参数。
3. **把 fit_transform 当 fit + transform 用两次**：`fit_transform` 已经包含了 fit，再调 `transform` 会重复变换。
4. **混淆 Transformer 和 Predictor**：Transformer 输出变换后的特征矩阵，Predictor 输出标签/值，不要搞反。
5. **predict_proba 不等于真概率**：某些模型（如 SVM）的概率是 Platt scaling 拟合的，未必校准（ch03 讲校准）。
