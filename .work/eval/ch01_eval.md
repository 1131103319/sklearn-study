# ch01 API 设计与 Estimator 体系 — 综合验证报告

## 一、章内角色互验

### 1. 比喻与定义一致性
- 比喻"同一个模具刻出来的电器——开机键叫 fit，出结果键叫 predict，参数旋钮面板 get_params/set_params"与定义中 Estimator/Predictor/Transformer/参数机制完全一致。 ✓
- 数据表示比喻"Excel 表——行是样本，列是特征"与 X=(n_samples,n_features)、y=(n_samples,) 定义一致。 ✓
- train_test_split 比喻"练习卷/考试卷，random_state 是摇骰子次数"与定义一致。 ✓

### 2. 代码行为/输出与 md 定义对齐
- 01-unified-api: md 说 fit→学参数、predict→输出标签、transform→变换数据；代码 clf.fit(X,y)→predict(X[:3])=[0 0 0]、scaler.fit(X)→transform(X[:3]) 完全对应。 ✓
- md 说 predict_proba 每行和=1、decision_function 可正可负不归一化；代码输出 proba.sum(axis=1)=[1.1.1.]、decision 含负值 -10.7。 ✓
- md 说 predict=argmax(predict_proba)；代码验证 np.array_equal→True。 ✓
- 02-data-representation: md 说 X 二维 y 一维；代码 X.shape=(5,3)、y.shape=(5,) 一致。 ✓
- md 说 load_iris 返回 150×4、load_digits 返回 1797×64；代码输出完全匹配。 ✓
- 03-train-test-split: md 说 stratify 保持比例；代码输出各类比例 [0.3333 0.3333 0.3333] 一致。 ✓

### 3. 易错点与代码实际行为相关性
- "在测试集上 fit 导致泄露" — 代码注释反复强调 fit 只碰训练集。 ✓
- "set_params 后忘重新 fit" — 代码注释写明"不重新 fit 不生效"。 ✓
- "单样本传一维" — 代码演示 X[:1] shape=(1,3) 正确用法。 ✓
- "返回值顺序记错" — 代码按 X_train,X_test,y_train,y_test 顺序解包。 ✓
全部易错点与代码行为直接相关。 ✓

### 4. # 预期输出 注释与实际运行一致性
全部 3 个 .py 文件的预期输出注释与 `python3` 实际运行结果逐行匹配。 ✓

### 5. 同章无事实矛盾、术语统一
- 术语 fit/predict/transform/predict_proba/decision_function/get_params/set_params 在 3 个文件中用法统一。 ✓

### 6. 发现并修复的冲突
| # | 文件 | 冲突 | 修复 |
|---|------|------|------|
| 1 | 01-unified-api-estimator.md | required_facts 提到"(供 GridSearch)"但 md/code 均未明确提及 GridSearchCV | md 添加"GridSearchCV 等自动调参工具内部正是靠 get_params/set_params 遍历参数组合"；code 添加"get_params/set_params 是 GridSearchCV 等调参工具遍历参数组合的底层机制" |
| 2 | 02-data-representation-datasets.md | 第 35 行拼写错误"特文名列表" | 改为"特征名列表" |

修复后全部 `python3` 重运行通过。 ✓

---

## 二、层2答题（两视角）

### Q: estimator 统一接口 fit/predict/transform 各做什么？predict_proba 与 decision_function 区别？get_params/set_params 用途？

**required_facts:**
1. fit 训练、predict 预测、transform 转换(预处理)
2. predict_proba 返回概率分布、decision_function 返回置信分数
3. get_params 取参数/set_params 改参数(供 GridSearch)

#### 文档视角（只看 .md）

| required_fact | 覆盖 | 出处 |
|---|---|---|
| fit 训练 | ✓ | 01-unified-api-estimator.md 第 9,28 行："fit(X,[y])""训练：从(X,y)中学参数" |
| predict 预测 | ✓ | 第 10,29 行："predict(X)→输出预测标签/值" |
| transform 转换(预处理) | ✓ | 第 11,33 行："transform(X)→输出变换后的数据" |
| predict_proba 返回概率分布 | ✓ | 第 13,51 行："经 softmax/sigmoid 归一化的概率""shape=(n_samples,n_classes)，每行和=1" |
| decision_function 返回置信分数 | ✓ | 第 13,52 行："原始决策分数""到决策边界的距离，可正可负，不归一化" |
| get_params 取参数 | ✓ | 第 12,44 行："返回所有超参数的字典" |
| set_params 改参数 | ✓ | 第 12,45 行："修改超参数" |
| (供 GridSearch) | ✓ | 第 47 行(修复后)："GridSearchCV 等自动调参工具内部正是靠 get_params/set_params 遍历参数组合" |

文档视角：全部 required_facts 覆盖。 ✓

#### 代码视角（只看 .py）

| required_fact | 覆盖 | 出处 |
|---|---|---|
| fit 训练 | ✓ | 01-unified-api-estimator.py 第 28 行："clf.fit(X, y) # 训练：从数据中学参数" |
| predict 预测 | ✓ | 第 29 行："y_pred = clf.predict(X[:3]) # 预测：输出类别标签" |
| transform 转换(预处理) | ✓ | 第 35 行："X_scaled = scaler.transform(X[:3]) # 用全量学到的统计量变换数据" |
| predict_proba 返回概率分布 | ✓ | 第 59 行："proba = clf.predict_proba(X[:3]) # 概率，shape=(3, 3)" + 第 61 行每行和=1 |
| decision_function 返回置信分数 | ✓ | 第 56 行注释"置信分数" + 第 63 行："decision = clf.decision_function(X[:3])" |
| get_params 取参数 | ✓ | 第 47 行："clf2.get_params()" |
| set_params 改参数 | ✓ | 第 51 行："clf2.set_params(C=0.5, max_iter=500)" |
| (供 GridSearch) | ✓ | 第 50 行(修复后)："get_params/set_params 是 GridSearchCV 等调参工具遍历参数组合的底层机制" |

代码视角：全部 required_facts 覆盖。 ✓

---

## 三、最终判定

**通过** — 章内互验无残留冲突，层2两视角全部 required_facts 覆盖，全部 .py 重运行通过。
