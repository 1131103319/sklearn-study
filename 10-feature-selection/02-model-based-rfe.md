# 特征选择 ② SelectFromModel + RFE/RFECV（嵌入法与包装法）

> 配套代码：`02-model-based-rfe.py`（SelectFromModel + RFE + RFECV，可直接运行）

## 一句话比喻

- **SelectFromModel 像"师傅带完徒弟顺手给打分，分数低的直接开除"**：训练一个模型，模型自己告诉你哪些特征没用（系数≈0 或重要性低），顺手砍掉——选特征和训练是一次完成的（嵌入法）。
- **RFE 像"末位淘汰赛"**：每轮训练完，把最不重要的一个特征踢掉，剩下的再训，重复到只剩目标个数。一轮轮淘汰，比一刀切更精细（包装法）。

## 定义

- **嵌入法（Embedded）**：特征选择内嵌在模型训练里。代表：L1 正则 LogisticRegression（系数被压到 0）、树模型（`feature_importances_`）。
- **SelectFromModel**：元估计器。先 `fit` 一个有 `coef_` 或 `feature_importances_` 的模型，再按 `threshold` 砍掉低于门槛的特征。`threshold='median'` 表示重要性高于中位数才保留。
- **包装法（Wrapper）**：把特征子集选择当成搜索问题，反复训练模型评估子集质量。代表 RFE。
- **RFE（递归特征消除）**：初始用全部特征训练模型 → 砍掉 `step` 个最不重要的 → 用剩余特征再训练 → 重复直到剩 `n_features_to_select` 个。
- **RFECV**：RFE + 交叉验证。每砍一个特征就用 CV 评估，自动选出"CV 准确率最高"的特征数，不用人工指定 `n_features_to_select`。

## 为什么需要它

- **能看到特征交互**：树模型的 `feature_importances_` 是基于"用了这个特征分裂能降多少不纯度"算的，天然捕捉交互；单变量选择看不到。
- **RFE 比 SelectFromModel 更精细**：SelectFromModel 是一次性按门槛砍；RFE 是逐步淘汰，能纠正"某特征单独没用但和别的组合有用"被误砍的情况——因为每轮都在剩余特征上重新评估。
- **RFECV 自动定特征数**：人工指定 k 要试很多次；RFECV 把"留几个"也用 CV 选了，全自动化。
- **本课实测**：全 20 特征（含 15 噪声）准确率 0.8167；RFE/RFECV 砍到 5 个有用特征后准确率 0.9500，提升 13 个百分点。

## 何时用

- 有 `coef_`（线性模型）或 `feature_importances_`（树模型）可用 → SelectFromModel，又快又简单。
- 想精细淘汰、特征数不多（<几百）→ RFE。
- 不知留几个特征 → RFECV（注意：RFECV 计算量大，是 RFE 的 cv 倍）。
- 特征数上万 → 别用 RFE/RFECV（太慢），用 SelectFromModel 或过滤法先砍。

## 逐字拆解

**1) SelectFromModel(rf, threshold='median')**
`rf.feature_importances_` 给出每个特征的重要性。`threshold='median'` 意为：重要性 > 中位数的特征保留。iris 上重要性=[0.11, 0.02, 0.44, 0.44]，中位数≈0.27，所以保留第 2、3 列（花瓣长度/宽度）。也可用 `threshold='mean'`、`threshold='1.25*mean'` 或传具体数值。`prefit=True` 可传入已训练模型（注意 sklearn 版本兼容性，1.7 推荐直接传 estimator 让它自己 fit）。

**2) RFE(estimator, n_features_to_select=5, step=1)**
- `estimator` 必须暴露 `coef_` 或 `feature_importances_`。
- `fit` 后 `rfe.ranking_`：值为 1 的特征被保留；值越大表示越早被淘汰（最没用的 ranking 最大）。
- 本课 ranking_=[1,1,1,1,1, 8,5,3,4,7, 12,9,14,15,16, 11,13,2,6,10]：前 5 个（有用特征）ranking=1 全保留；第 17 列（index 17）ranking=2 是"最后被砍的"即最接近有用的噪声列。

**3) RFECV(estimator, step=1, cv=5, scoring='accuracy')**
- `fit` 后 `rfecv.n_features_` 是 CV 选出的最优特征数（本课=5）。
- `rfecv.cv_results_['mean_test_score']` 是特征数从 1 到 N 的 CV 准确率曲线。本课前 6 个值=[0.673, 0.76, 0.793, 0.873, 0.947, 0.94]，在 5 个特征时达到峰值 0.947，第 6 个加的是噪声列所以略降。
- `rfecv.get_support()` 返回最终保留的布尔掩码。

**4) 准确率对比**
全特征(20)=0.8167 → SelectFromModel(4)=0.8500（L1 砍到 4 个，少选 1 个有用特征略亏）→ RFE(k=5)=0.9500 → RFECV(k=5)=0.9500。RFE/RFECV 精确保留全部 5 个有用特征，效果最好。

## 易错点

- **RFE 的基估计器必须有 coef_ 或 feature_importances_**：KNN、SVM（无核或 rbf 时无 coef_）不能用。LogisticRegression、RandomForest、LinearSVC 都可以。
- **RFE 计算量 = O(特征数 × 训练一次成本)**：20 特征砍到 5 要训 15 轮。上千特征时极慢，应先用过滤法砍到几百再上 RFE。
- **RFECV 的 cv_results_ 结构在 1.7 是字典**：取均值用 `cv_results_['mean_test_score']`，别用旧的 `grid_scores_`（已废弃）。
- **SelectFromModel 默认 threshold='mean'×1.0**：砍法可能比你预期狠或松。务必 `get_support().sum()` 检查实际留了几个，别盲信。
- **RFE 在共线性特征上会"随机"砍**：两个高度相关的特征，RFE 会留一个砍一个，但留哪个可能受随机种子影响。需固定 `random_state`。
