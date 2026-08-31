# 01 Pipeline 串联预处理+模型与 fit/predict 流程

> 配对代码：`01-pipeline-basic.py`（可运行，输出与 `# 预期输出:` 一致）

## 一句话比喻

Pipeline 就像工厂流水线：原料（原始 X）进第一个工位，加工完传给下一个工位，最后一个工位产出成品（预测标签）；你只需按一次"启动"按钮（`fit`），整条线自动顺序运转，不用自己搬半成品。

## 定义

`Pipeline` 把若干个 **Transformer**（有 `fit_transform`）和最后一个 **Estimator**（有 `fit`/`predict`，通常是模型）按顺序串成一个复合 Estimator，对外暴露统一的 `fit` / `predict` / `score` 接口。

构造形式：

```python
Pipeline([
    ("步骤名1", Transformer1()),
    ("步骤名2", Transformer2()),
    ("模型名",   FinalEstimator()),   # 最后一个必须是 Estimator
])
```

- `fit(X, y)`：第 1 到倒数第 2 步执行 `fit_transform`，最后一步执行 `fit`。
- `predict(X)`：前几步依次 `transform`，最后一步 `predict`。
- 中间步骤**必须**实现 `fit_transform`（或 `transform` + `fit`），否则报错。

## 为什么需要它

1. **杜绝数据泄露**：手动分步时，容易先对全数据 `fit` scaler 再划分，等于让预处理"偷看"了测试集。把预处理放进 Pipeline 后，`cross_val_score` / `GridSearchCV` 会在每折的训练折内部独立 `fit`，验证折只 `transform`，泄露自然消失。
2. **避免漏 transform**：步骤一多，手动写 `scaler.transform → pca.transform → model.predict` 容易漏一步。Pipeline 自动按序调用，不会漏。
3. **可整体调参/持久化**：整条流水线是一个 Estimator，可以直接交给 `GridSearchCV` 调参（用 `步骤名__参数` 前缀），也可以用 `joblib.dump(pipe)` 一次存全部步骤。

## 何时用

- 只要预处理 + 训练超过 1 步，就值得用 Pipeline。
- 用 `cross_val_score`、`GridSearchCV`、`RandomizedSearchCV` 时**必须**把预处理包进 Pipeline，否则会泄露。
- 模型上线后，预处理逻辑和模型绑在一起 `joblib` 存取，避免训练/推理预处理不一致。

## 逐字拆解

> 对应 `01-pipeline-basic.py`。

```python
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("svc", SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42)),
])
pipe.fit(X_train, y_train)
acc = pipe.score(X_test, y_test)
```

- `("scaler", ...)`：给步骤起名 `scaler`，后续调参用 `svc__C`、`scaler__with_mean` 这样的前缀访问。
- `pipe.fit` 内部等价于：`Xs = StandardScaler().fit_transform(X_train)` → `SVC().fit(Xs, y_train)`。注意 `StandardScaler` 在训练集上 `fit`，参数存进 `pipe.named_steps["scaler"]`。
- `pipe.score(X_test)` 内部：`Xs_test = scaler.transform(X_test)` → `svc.score(Xs_test, y_test)`，测试集**只 transform 不 fit**。
- 手动分步版本得到的准确率与 Pipeline 完全相同（`0.9333`），证明 Pipeline 只是封装，不改变计算。

访问内部已学参数：

```python
scaler_in_pipe = pipe.named_steps["scaler"]   # 也可 pipe["scaler"] / pipe[0]
print(scaler_in_pipe.mean_)                    # 标准化器在训练集上学到的均值
```

交叉验证时 Pipeline 保证每折独立 fit：

```python
scores = cross_val_score(pipe, X, y, cv=5)
# 每折：在 4 折上 fit scaler+svc，在 1 折上 transform+predict
```

## 易错点

1. **中间步骤不能是最终模型**：Pipeline 除最后一步外都必须是 Transformer（有 `transform`）。若中间放了一个只有 `predict` 的分类器会报 `TypeError: Last step ... not the last step`。
2. **手动分步泄露**：先 `scaler.fit(X)` 再 `train_test_split` 是经典错误，scaler 见过测试集。Pipeline + `cross_val_score` 自动规避。
3. **调参忘了前缀**：Pipeline 内调 SVC 的 `C` 要写 `param_grid={"svc__C": [...]}`，不是 `{"C": [...]}`。步骤名 + 双下划线 + 参数名。
4. **步骤名不能重复**：`("svc", SVC())` 出现两次会冲突；起名要唯一。
5. **`fit` 后又拿原始 X 直接 `predict`**：Pipeline 的 `predict` 会自动 transform，所以传原始 X 进去是对的；不要自己先 transform 再传，会双重标准化。
