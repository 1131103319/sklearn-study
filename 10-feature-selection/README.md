# ch10 特征选择（高级）

> 前置：ch06 决策树与集成（feature_importances_）、ch07 Pipeline。本章假设你已掌握 ml-study 的算法原理，重点是 sklearn 特征选择 API 速查。

## 章节地图

| 小节 | 方法类别 | 核心类 | 一句话 |
|------|---------|--------|--------|
| 01 方差阈值+单变量选择 | 过滤法 Filter | `VarianceThreshold` / `SelectKBest` / `SelectPercentile` + `f_classif` | 只看统计量不看模型，最廉价，先砍一刀 |
| 02 SelectFromModel+RFE | 嵌入法 Embedded + 包装法 Wrapper | `SelectFromModel` / `RFE` / `RFECV` | 借模型自身的 coef_/importance 选；RFE 逐轮淘汰更精细 |
| 03 嵌入式+Pipeline 集成 | 工程实践 | L1 正则 + `SelectFromModel` 进 `Pipeline` + `GridSearchCV` | 选择器进 Pipeline 杜绝数据泄露，是工程铁律 |

## 三类方法对比

- **过滤法（Filter）**：独立于模型，按方差/F值/卡方打分截断。快，但看不到特征交互，可能误砍"单独无用组合有用"的特征。
- **包装法（Wrapper）**：反复训练模型评估子集。最精细（RFE/RFECV），但计算量 = O(特征数×训练成本)，高维慢。
- **嵌入法（Embedded）**：选择内化在训练里（L1 系数稀疏、树 importance）。一次训练顺便选了，性价比最高，但绑定特定模型。

## 速查 API

```python
from sklearn.feature_selection import (
    VarianceThreshold,        # vt.fit_transform(X)，只看 X
    SelectKBest,              # SelectKBest(f_classif, k=5).fit(X, y).get_support()
    SelectPercentile,         # 按百分位
    f_classif, f_regression, chi2, mutual_info_classif,  # score_func
    SelectFromModel,          # SelectFromModel(rf, threshold='median')
    RFE, RFECV,               # RFE(est, n_features_to_select=5, step=1)
)
```

关键属性：`get_support()`（布尔掩码）、`.scores_`/`.pvalues_`（SelectKBest）、`.ranking_`（RFE）、`.n_features_`/`.cv_results_`（RFECV）。

## 核心结论

1. 选对特征能**提升**准确率（噪声列干扰线性模型），不是"为快而牺牲精度"。
2. 特征选择放进 Pipeline 是**工程铁律**——否则交叉验证会数据泄露、准确率虚高。
3. RFECV 自动定特征数，但慢；SelectFromModel 快但 threshold 要检查实际留几个。
4. 高维（上万特征）先用过滤法廉价砍到几百，再上 RFE/嵌入法精修。

## 运行

```bash
python3 01-variance-univariate.py
python3 02-model-based-rfe.py
python3 03-embedded-pipeline.py
```
