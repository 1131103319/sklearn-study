"""
GridSearchCV/RandomizedSearchCV 网格与随机搜索 + Pipeline 内调参(param_name 前缀)
================================================================================
本脚本演示：
1. 用 Pipeline(StandardScaler + SVC) 包装后做网格搜索
2. GridSearchCV：穷举 param_grid 所有组合，best_params_ / best_score_ / cv_results_
3. param_name 前缀："svc__C"、"svc__gamma" —— 步骤名 + 双下划线 + 参数名
4. RandomizedSearchCV：从分布/列表里随机抽 n_iter 组，更快覆盖大空间
5. 用 best_estimator_ 在测试集上评估

固定 random_state=42，示例用 iris，小网格快速跑。
"""

import numpy as np
from scipy.stats import loguniform
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline

# ----------------------------------------------------------------------
# 0. 数据
# ----------------------------------------------------------------------
iris = load_iris()
X, y = iris.data, iris.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# ----------------------------------------------------------------------
# 1. Pipeline：StandardScaler + SVC
#    调参时参数名要带步骤名前缀：svc__C, svc__gamma
# ----------------------------------------------------------------------
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("svc", SVC(kernel="rbf", random_state=42)),
])

# ----------------------------------------------------------------------
# 2. GridSearchCV：穷举所有组合
#    3 个 C × 3 个 gamma × 2 个 kernel = 18 组，每组 5 折 = 90 次 fit
# ----------------------------------------------------------------------
param_grid = {
    "svc__C": [0.1, 1.0, 10.0],
    "svc__gamma": ["scale", 0.1, 1.0],
    "svc__kernel": ["rbf", "linear"],
}
grid = GridSearchCV(pipe, param_grid, cv=5, n_jobs=-1)
grid.fit(X_train, y_train)

print("=== GridSearchCV ===")
print("最佳参数:", grid.best_params_)
print(f"最佳 CV 均值: {grid.best_score_:.4f}")
print(f"测试集准确率: {grid.score(X_test, y_test):.4f}")
print(f"共评估组合数: {len(grid.cv_results_['params'])}")

# ----------------------------------------------------------------------
# 3. cv_results_ 结构：每组参数的各折分数与均值/标准差
# ----------------------------------------------------------------------
import numpy as _np
mean_scores = grid.cv_results_["mean_test_score"]
params = grid.cv_results_["params"]
best_idx = _np.argmax(mean_scores)
print("最优组合详情:", params[best_idx], f"均值={mean_scores[best_idx]:.4f}")

# ----------------------------------------------------------------------
# 4. RandomizedSearchCV：从分布随机抽 n_iter 组
#    用 loguniform 给 C 一个连续对数均匀分布；gamma 用列表随机抽
# ----------------------------------------------------------------------
param_dist = {
    "svc__C": loguniform(1e-2, 1e2),   # C 在 0.01~100 对数均匀采样
    "svc__gamma": ["scale", 0.01, 0.1, 1.0, 10.0],
    "svc__kernel": ["rbf"],
}
rand = RandomizedSearchCV(
    pipe, param_dist, n_iter=10, cv=5, random_state=42, n_jobs=-1
)
rand.fit(X_train, y_train)

print("\n=== RandomizedSearchCV ===")
bp = rand.best_params_
print(f"最佳参数: C={float(bp['svc__C']):.4f}, gamma={bp['svc__gamma']}, kernel={bp['svc__kernel']}")
print(f"最佳 CV 均值: {rand.best_score_:.4f}")
print(f"测试集准确率: {rand.score(X_test, y_test):.4f}")
print(f"实际评估组合数: {len(rand.cv_results_['params'])} (n_iter=10)")

# ----------------------------------------------------------------------
# 5. best_estimator_ 是已 fit 的 Pipeline，可直接 predict / 持久化
# ----------------------------------------------------------------------
best = rand.best_estimator_
print(f"\n[best_estimator_ predict] 前5预测: {best.predict(X_test[:5])}")
print(f"[best_estimator_ predict] 前5真实: {y_test[:5]}")

# 预期输出:
# === GridSearchCV ===
# 最佳参数: {'svc__C': 1.0, 'svc__gamma': 0.1, 'svc__kernel': 'rbf'}
# 最佳 CV 均值: 0.9810
# 测试集准确率: 0.9111
# 共评估组合数: 18
# 最优组合详情: {'svc__C': 1.0, 'svc__gamma': 0.1, 'svc__kernel': 'rbf'} 均值=0.9810
#
# === RandomizedSearchCV ===
# 最佳参数: C=2.5378, gamma=0.1, kernel=rbf
# 最佳 CV 均值: 0.9714
# 测试集准确率: 0.9556
# 实际评估组合数: 10 (n_iter=10)
#
# [best_estimator_ predict] 前5预测: [2 1 1 1 2]
# [best_estimator_ predict] 前5真实: [2 1 2 1 2]
