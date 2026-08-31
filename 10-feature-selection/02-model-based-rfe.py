"""
特征选择 ② 模型选择(SelectFromModel) + 递归特征消除(RFE)
=========================================================
本脚本演示（包装法 / Wrapper 与 嵌入法 / Embedded）：
1. SelectFromModel：用树模型的 feature_importances_ 当门槛自动选特征
2. RFE 递归特征消除：每次砍掉最不重要的一列，递归到目标个数
3. RFECV：用交叉验证自动决定保留多少列
4. 对比三者选出的特征与准确率

iris 4 特征做清晰讲解 + 合成数据(0-4 列有用, 5-19 列噪声)做实战。
固定 random_state=42。

# 预期输出:
=== 1. SelectFromModel（基于 feature_importances_）===
iris 4 特征重要性: [0.11 0.02 0.44 0.44]
SelectFromModel(median) 保留列索引: [2 3]
  → 花瓣相关特征(petal)最重要，萼片宽度被砍

=== 2. RFE 递归特征消除（合成 20 特征）===
原始特征数: 20
RFE(n_features_to_select=5) 保留列索引: [0 1 2 3 4]
RFE ranking_: [ 1  1  1  1  1  8  5  3  4  7 12  9 14 15 16 11 13  2  6 10]
  → ranking_=1 表示被保留，其余按'被砍的先后'排序(越大越早被砍)

=== 3. RFECV 自动选特征数 ===
RFECV 最优特征数: 5
RFECV 保留列索引: [0 1 2 3 4]
交叉验证准确率随特征数变化(前6): [0.673 0.76  0.793 0.873 0.947 0.94 ]

=== 4. 选出特征准确率对比 ===
全特征(20)                准确率=0.8167
SelectFromModel(4)     准确率=0.8500
RFE(k=5)               准确率=0.9500
RFECV(k=5)             准确率=0.9500
结论: 三种方法都把噪声列砍掉、留下 5 个有用特征，准确率不降反升
"""

import numpy as np
from sklearn.datasets import load_iris
from sklearn.feature_selection import SelectFromModel, RFE, RFECV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, StratifiedKFold

# ----------------------------------------------------------------------
# 0. 数据：iris 讲解 + 合成数据实战
# ----------------------------------------------------------------------
iris = load_iris()
X_iris, y_iris = iris.data, iris.target

# 合成数据：5 有用特征(0-4) + 15 噪声特征(5-19) = 20 特征
rng = np.random.RandomState(42)
n = 150
X_useful = rng.randn(n, 5)
w = np.array([2.0, 1.5, 1.2, -1.0, 0.8])
y = (X_useful @ w + rng.randn(n) * 0.3 > 0).astype(int)
X_noise = rng.randn(n, 15)
X = np.hstack([X_useful, X_noise])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.4, random_state=42
)

# ----------------------------------------------------------------------
# 1. SelectFromModel：用 feature_importances_ 自动定门槛
# ----------------------------------------------------------------------
print("=== 1. SelectFromModel（基于 feature_importances_）===")
rf_iris = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_iris, y_iris)
print("iris 4 特征重要性:", np.round(rf_iris.feature_importances_, 2))
# threshold='median': 重要性高于中位数的列才保留
sfm = SelectFromModel(rf_iris, threshold="median")
sfm.fit(X_iris, y_iris)
print("SelectFromModel(median) 保留列索引:", np.where(sfm.get_support())[0])
print("  → 花瓣相关特征(petal)最重要，萼片宽度被砍")

# ----------------------------------------------------------------------
# 2. RFE 递归特征消除
# ----------------------------------------------------------------------
print("\n=== 2. RFE 递归特征消除（合成 20 特征）===")
print(f"原始特征数: {X.shape[1]}")
# 基估计器必须有 coef_ 或 feature_importances_
rfe = RFE(
    estimator=RandomForestClassifier(n_estimators=50, random_state=42),
    n_features_to_select=5,
    step=1,  # 每轮砍 1 个
)
rfe.fit(X, y)
print("RFE(n_features_to_select=5) 保留列索引:", np.where(rfe.get_support())[0])
print("RFE ranking_:", rfe.ranking_)
print("  → ranking_=1 表示被保留，其余按'被砍的先后'排序(越大越早被砍)")

# ----------------------------------------------------------------------
# 3. RFECV：交叉验证自动决定保留特征数
# ----------------------------------------------------------------------
print("\n=== 3. RFECV 自动选特征数 ===")
rfecv = RFECV(
    estimator=LogisticRegression(max_iter=2000, random_state=42),
    step=1,
    cv=StratifiedKFold(5, shuffle=True, random_state=42),
    scoring="accuracy",
)
rfecv.fit(X, y)
print(f"RFECV 最优特征数: {rfecv.n_features_}")
print("RFECV 保留列索引:", np.where(rfecv.get_support())[0])
# cv_results_ 在 1.7 是 dict，mean test score 在 'mean_test_score'
mean_scores = rfecv.cv_results_["mean_test_score"]
print("交叉验证准确率随特征数变化(前6):", np.round(mean_scores[:6], 3))

# ----------------------------------------------------------------------
# 4. 准确率对比
# ----------------------------------------------------------------------
print("\n=== 4. 选出特征准确率对比 ===")


def eval_cols(cols_idx, name):
    clf = LogisticRegression(max_iter=2000, random_state=42)
    clf.fit(X_train[:, cols_idx], y_train)
    acc = clf.score(X_test[:, cols_idx], y_test)
    print(f"{name:<22} 准确率={acc:.4f}")
    return acc


# SelectFromModel 在合成数据上：用带 L1 正则的逻辑回归，让噪声列系数归零
sfm_l1 = SelectFromModel(
    LogisticRegression(penalty="l1", solver="liblinear", C=0.1, random_state=42)
)
sfm_l1.fit(X_train, y_train)
sfm_cols = sfm_l1.get_support()

eval_cols(np.arange(X.shape[1]), f"全特征({X.shape[1]})")
eval_cols(sfm_cols, f"SelectFromModel({sfm_cols.sum()})")
eval_cols(rfe.get_support(), "RFE(k=5)")
eval_cols(rfecv.get_support(), f"RFECV(k={rfecv.n_features_})")
print("结论: 三种方法都把噪声列砍掉、留下 5 个有用特征，准确率不降反升")
