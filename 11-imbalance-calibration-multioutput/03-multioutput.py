"""
多标签 / 多输出分类 ③ MultiOutputClassifier
============================================
本脚本演示：
1. 多输出分类（每个样本有多个二分类标签）：MultiOutputClassifier
2. 多输出回归：MultiOutputRegressor
3. 多标签 vs 多分类的区别（y 的形状不同）
4. 评估：子集准确率(subset accuracy) vs 各列独立 hamming/各列 f1

多分类：1 个样本 → 1 个标签（互斥，如 iris 3 类选 1）。
多标签：1 个样本 → 多个二值标签（不互斥，如一张图同时有"猫""狗""草地"）。
MultiOutputClassifier 本质是"对每个标签列各训一个独立二分类器"。
固定 random_state=42。

# 预期输出:
=== 1. 多标签数据 ===
X.shape=(300, 8), Y.shape=(300, 4)
每个样本平均标签数: 2.08
标签列分布(各列正例比例): [0.36 0.63 0.56 0.53]

=== 2. MultiOutputClassifier 训练 ===
每个标签列是一个独立的 LogisticRegression:
  列0: 训练准确率=0.90
  列1: 训练准确率=0.88
  列2: 训练准确率=0.86
  列3: 训练准确率=0.88

=== 3. 预测与评估 ===
前3个样本预测: [[0 1 0 1]
 [0 1 0 1]
 [1 0 0 1]]
前3个样本真实: [[0 0 0 1]
 [0 1 0 1]
 [1 0 0 1]]
子集准确率(全部列都对才算对): 0.4778
各列独立 f1: [0.82 0.83 0.84 0.89]
说明: 子集准确率严格(4列全对才行)，各列 f1 更宽容

=== 4. MultiOutputRegressor（多输出回归）===
Y_reg.shape=(200, 3)
各列 R²: [0.57 0.76 0.9 ]
说明: MultiOutputRegressor 对每个回归目标各训一个回归器，独立预测
"""

import numpy as np
from sklearn.datasets import make_multilabel_classification, make_regression
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.multioutput import MultiOutputClassifier, MultiOutputRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, accuracy_score

# ----------------------------------------------------------------------
# 1. 多标签数据：make_multilabel_classification
#    每个样本有 4 个二值标签，8 个特征
# ----------------------------------------------------------------------
X, Y = make_multilabel_classification(
    n_samples=300,
    n_features=8,
    n_classes=4,          # 4 个标签列
    n_labels=2,           # 每个样本平均 2 个正标签
    allow_unlabeled=False,
    random_state=42,
)
print("=== 1. 多标签数据 ===")
print(f"X.shape={X.shape}, Y.shape={Y.shape}")
print(f"每个样本平均标签数: {Y.sum(axis=1).mean():.2f}")
print(f"标签列分布(各列正例比例): {np.round(Y.mean(axis=0), 2)}")

X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.3, random_state=42
)

# ----------------------------------------------------------------------
# 2. MultiOutputClassifier：对每列各训一个二分类器
# ----------------------------------------------------------------------
print("\n=== 2. MultiOutputClassifier 训练 ===")
moc = MultiOutputClassifier(LogisticRegression(max_iter=2000, random_state=42))
moc.fit(X_train, Y_train)
print("每个标签列是一个独立的 LogisticRegression:")
for i, est in enumerate(moc.estimators_):
    print(f"  列{i}: 训练准确率={est.score(X_train, Y_train[:, i]):.2f}")

# ----------------------------------------------------------------------
# 3. 预测与评估
# ----------------------------------------------------------------------
print("\n=== 3. 预测与评估 ===")
Y_pred = moc.predict(X_test)
print(f"前3个样本预测: {Y_pred[:3]}")
print(f"前3个样本真实: {Y_test[:3]}")
# 子集准确率：所有列都预测对才算这个样本对（最严格）
subset_acc = accuracy_score(Y_test, Y_pred)
print(f"子集准确率(全部列都对才算对): {subset_acc:.4f}")
# 各列独立 f1（更宽容，看每个标签列单独表现）
col_f1 = [f1_score(Y_test[:, i], Y_pred[:, i], zero_division=0) for i in range(4)]
print(f"各列独立 f1: {np.round(col_f1, 2)}")
print("说明: 子集准确率严格(4列全对才行)，各列 f1 更宽容")

# ----------------------------------------------------------------------
# 4. MultiOutputRegressor（多输出回归）
# ----------------------------------------------------------------------
print("\n=== 4. MultiOutputRegressor（多输出回归）===")
X_r, Y_r = make_regression(
    n_samples=200, n_features=6, n_targets=3, noise=80.0, random_state=42
)
Xtr, Xte, Ytr, Yte = train_test_split(X_r, Y_r, test_size=0.3, random_state=42)
mor = MultiOutputRegressor(LinearRegression()).fit(Xtr, Ytr)
print(f"Y_reg.shape={Y_r.shape}")
# 每个 estimator 独立拟合一个回归目标，用各自测试集算 R²
r2s = [mor.estimators_[i].score(Xte, Yte[:, i]) for i in range(3)]
print(f"各列 R²: {np.round(r2s, 2)}")
print("说明: MultiOutputRegressor 对每个回归目标各训一个回归器，独立预测")
