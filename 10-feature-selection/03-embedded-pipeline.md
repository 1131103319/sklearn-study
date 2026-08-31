# 特征选择 ③ 嵌入式选择与 Pipeline 集成

> 配套代码：`03-embedded-pipeline.py`（L1 稀疏 + SelectFromModel 进 Pipeline + GridSearchCV 调参 + joblib 一致性，可直接运行）

## 一句话比喻

**嵌入式选择像"边考试边淘汰"**：L1 正则在训练过程中把噪声列的系数直接压成 0，特征选择不是单独一步而是训练的副产物。把它塞进 Pipeline，就像给"筛人→面试"流程套上标准化 SOP——筛人规则只在训练池里定，绝不偷看测试池，杜绝走后门（数据泄露）。

## 定义

- **嵌入式选择（Embedded）**：特征选择发生在模型训练内部。L1 正则是典型——`min Loss + λΣ|w|`，λ 越大越多系数被压到 0。本课 L2 正则非零系数 20 个（全保留），L1 正则非零系数仅 5 个（噪声列全归零）。
- **Pipeline 集成**：把 `SelectFromModel` 作为 `Pipeline` 的一个 step。`fit` 时先在该步骤的输入数据上选特征，`transform` 后传给下一步分类器。交叉验证时特征选择只在每折训练数据上进行。
- **双重下划线访问嵌套参数**：调 `Pipeline` 内 `SelectFromModel` 的 `estimator` 的 `C`，参数名写成 `sfm__estimator__C`（`步骤名__参数名__子参数名`）。

## 为什么需要它

- **数据泄露是隐蔽致命 bug**：如果在 `train_test_split` 之前就用全量数据 `fit` SelectKBest，特征选择已经"偷看"了测试集的标签分布，交叉验证准确率会虚高。把选择器放进 Pipeline，`cross_val_score` 会自动只在训练折上 `fit` 选择器，测试折用相同变换——这才是诚实的评估。
- **L1 是最省事的选择**：训一次模型顺带完成选择，不用额外步骤。`SelectFromModel(LogisticRegression(penalty='l1'))` 一行搞定。
- **可调参**：L1 的 `C`（正则强度倒数）控制稀疏程度。C 小→正则强→留的特征少；C 大→正则弱→留的特征多。用 GridSearchCV 调 `sfm__estimator__C` 自动找平衡点。
- **可持久化**：整个 Pipeline（含选择器+分类器）用 joblib 存一个文件，加载后选哪些列、怎么预测完全一致，部署无忧。

## 何时用

- 任何"先选特征再训练"的场景，**都应该放进 Pipeline** 而非手动分步——这是 sklearn 工程铁律。
- 想要稀疏可解释模型 → L1 正则 LogisticRegression / LinearSVC。
- 想要自动化调"留几个特征" → SelectFromModel + GridSearchCV 调 `C` 或 `threshold`。
- 不确定留几个 → RFECV（见 02 课），但更慢。

## 逐字拆解

**1) L1 vs L2 系数稀疏性**
- L2：`min Loss + λΣw²`，惩罚让 w 变小但 rarely 恰好为 0 → 20 个系数全非零。
- L1：`min Loss + λΣ|w|`，|w| 在 0 处有尖点，优化会把弱特征的系数精确压到 0 → 仅 5 个非零，正好是 [0,1,2,3,4]。
- C 是正则强度的**倒数**：C=0.1（较强正则）留 5 个；C 太小（如 0.01）会连有用特征都压没（"No features were selected" 警告）；C 太大退化为 L2 行为。

**2) Pipeline([('sfm', SelectFromModel(...)), ('clf', LogisticRegression(...))])**
- `pipe.fit(X_train, y_train)`：sfm 在 X_train 上 fit（学出要保留哪些列）→ transform 出 5 列 → clf 在这 5 列上 fit。
- `pipe.score(X_test, y_test)`：sfm 用训练时学到的掩码 transform X_test（绝不重新 fit）→ clf 预测。本课测试准确率 0.9750。
- `pipe.named_steps['sfm'].get_support()` 取出选中列掩码 = [0,1,2,3,4]。

**3) GridSearchCV(pipe, {'sfm__estimator__C': [...]})**
- 参数名拆解：`sfm`（Pipeline 步骤名）→ `estimator`（SelectFromModel 的参数，指内部那个 LogisticRegression）→ `C`（LogisticRegression 的参数）。三级用双下划线连。
- 本课网格 [0.1, 0.15, 0.2, 0.3, 0.5]，最优 C=0.15，CV 准确率 0.9667，对应保留 6 个特征（5 有用 + 1 边界噪声）。注意最优值未必恰好是"最稀疏"的那个，CV 在精度和稀疏间自动权衡。

**4) joblib 持久化**
`joblib.dump(gs.best_estimator_, path)` 存整个 Pipeline；`joblib.load(path)` 加载后 `named_steps['sfm'].get_support()` 与原模型完全一致（都是 6 个特征）。说明 Pipeline 的选择逻辑被完整序列化，部署时不会"换台就选错列"。

## 易错点

- **C 太小导致选 0 个特征 → 后续分类器报错 "Found array with 0 feature(s)"**：L1 正则过强会把所有系数压没。GridSearchCV 网格里别放太小的 C（本课 C=0.01 就会选 0），或设 `error_score='raise'` 提前发现。
- **手动选特征再划分会数据泄露**：错误顺序 `SelectKBest.fit(X_full, y_full)` → `train_test_split` → 训练。正确顺序：`train_test_split` → 把 SelectKBest 放进 Pipeline → `fit` 在训练集上。判断标准：选择器的 `fit` 是否接触过测试集的 `y`。
- **SelectFromModel 默认 threshold 会随 estimator 变**：用 `coef_` 时 threshold 默认 `1e-5`×mean(|coef|)；用 `feature_importances_` 时默认 `mean`。换 estimator 要重新检查留了几个。
- **Pipeline 步骤名不能有双下划线**：因为双下划线是参数嵌套分隔符。步骤名用 `sfm`、`clf` 这种简单名，别用 `sfm__v2`。
- **L1 的 solver 限制**：`penalty='l1'` 时 LogisticRegression 必须用 `solver='liblinear'` 或 `'saga'`，默认的 `'lbfgs'` 不支持 L1 会报错。
