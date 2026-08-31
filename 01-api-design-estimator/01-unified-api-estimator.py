# -*- coding: utf-8 -*-
"""
ch01-1: 统一接口 fit/predict/transform 与 Estimator 体系
        + get_params/set_params 参数机制
        + predict_proba/decision_function 输出
重点：sklearn 所有算法对象都遵循同一套 API，学会这套接口 = 学会一半 sklearn。
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import load_iris

# 固定随机种子，保证可复现
random_state = 42
np.random.seed(random_state)

# ──────────────────────────────────────────────
# 1. Estimator 体系：所有算法对象都继承 BaseEstimator
#    - 分类器/回归器(监督) → fit(X, y) + predict(X)
#    - Transformer(预处理) → fit(X) + transform(X)
#    - 部分模型兼具 predict 和 transform（如 PCA）
# ──────────────────────────────────────────────
iris = load_iris()
X, y = iris.data, iris.target

# --- 分类器：fit → predict ---
clf = LogisticRegression(max_iter=200, random_state=random_state)
clf.fit(X, y)                       # 训练：从数据中学参数
y_pred = clf.predict(X[:3])         # 预测：输出类别标签
print("predict 输出（类别标签）:", y_pred)

# --- Transformer：fit → transform ---
scaler = StandardScaler()
scaler.fit(X)                       # 只学统计量(均值/标准差)，不碰 y
X_scaled = scaler.transform(X[:3])  # 用全量学到的统计量变换数据（前3行不代表全体）
print("StandardScaler transform 前 3 行（用全量统计量变换）:", X_scaled.round(3).tolist())

# fit_transform = fit + transform 一步到位（效率更高，内部可优化）
X_scaled_all = scaler.fit_transform(X)
print("fit_transform 全量均值(应≈0):", X_scaled_all.mean(axis=0).round(3))

# ──────────────────────────────────────────────
# 2. get_params / set_params：统一的超参数机制
#    所有 Estimator 都有，可用字符串嵌套访问子对象参数
# ──────────────────────────────────────────────
clf2 = LogisticRegression(C=1.0, max_iter=200, random_state=random_state)
print("\nget_params 部分参数:", {k: clf2.get_params()[k] for k in ['C', 'max_iter', 'penalty']})

# set_params 修改超参数（不重新 fit 不生效于已学参数）
# get_params/set_params 是 GridSearchCV 等调参工具遍历参数组合的底层机制
clf2.set_params(C=0.5, max_iter=500)
print("set_params 后 C =", clf2.get_params()['C'], ", max_iter =", clf2.get_params()['max_iter'])

# ──────────────────────────────────────────────
# 3. predict_proba / decision_function：分类器额外的概率/置信度输出
#    - predict_proba: 每个样本对各类别的概率（行和=1）
#    - decision_function: 每个样本到各决策边界的"置信分数"（可正可负）
# ──────────────────────────────────────────────
clf.fit(X, y)
proba = clf.predict_proba(X[:3])        # 概率，shape=(3, 3)
print("\npredict_proba 前 3 行:\n", proba.round(4))
print("每行概率和(应=1):", proba.sum(axis=1))

decision = clf.decision_function(X[:3]) # 决策分数，shape=(3, 3)
print("decision_function 前 3 行:\n", decision.round(3))

# predict 的结果 = predict_proba 取最大值的列
print("predict == argmax(predict_proba):",
      np.array_equal(clf.predict(X[:3]), np.argmax(proba, axis=1)))

# 预期输出:
# predict 输出（类别标签）: [0 0 0]
# StandardScaler transform 前 3 行（用全量统计量变换）: [[-0.901, 1.019, -1.34, -1.315], [-1.143, -0.132, -1.34, -1.315], [-1.385, 0.328, -1.397, -1.315]]
# fit_transform 全量均值(应≈0): [-0. -0. -0. -0.]
#
# get_params 部分参数: {'C': 1.0, 'max_iter': 200, 'penalty': 'l2'}
# set_params 后 C = 0.5 , max_iter = 500
#
# predict_proba 前 3 行:
#  [[0.9817 0.0183 0.    ]
#  [0.9715 0.0285 0.    ]
#  [0.9853 0.0147 0.    ]]
# 每行概率和(应=1): [1. 1. 1.]
# decision_function 前 3 行:
#  [[  7.34    3.36  -10.7  ]
#  [  6.941   3.412 -10.352]
#  [  7.47    3.263 -10.733]]
# predict == argmax(predict_proba): True
