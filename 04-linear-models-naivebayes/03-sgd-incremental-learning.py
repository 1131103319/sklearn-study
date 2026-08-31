"""
SGDClassifier/SGDRegressor 增量学习
====================================
本脚本演示：
1. SGDClassifier 用 partial_fit 做增量学习（分批次喂数据）
2. 对比一次性 fit vs 分批 partial_fit 的准确率
3. SGDRegressor 增量回归
4. loss 参数选择：hinge(SVM) / log_loss(逻辑回归) / modified_huber(容忍噪声)

SGD = 随机梯度下降，每次只用一个样本更新梯度，天然支持增量学习。
"""

import numpy as np
from sklearn.datasets import load_iris, make_regression
from sklearn.model_selection import train_test_split
from sklearn.linear_model import SGDClassifier, SGDRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, r2_score

rng = np.random.default_rng(42)

# ----------------------------------------------------------------------
# 1. 分类：iris + SGDClassifier 增量学习
# ----------------------------------------------------------------------
iris = load_iris()
X, y = iris.data, iris.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# SGD 对特征尺度敏感，必须标准化
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# --- 一次性 fit ---
clf_full = SGDClassifier(loss="log_loss", random_state=42, max_iter=1000, tol=1e-3)
clf_full.fit(X_train_s, y_train)
full_acc = accuracy_score(y_test, clf_full.predict(X_test_s))
print("=== SGDClassifier 一次性 fit ===")
print(f"  loss=log_loss  准确率={full_acc:.4f}")

# --- 增量 partial_fit：分 5 个批次 ---
print("\n=== SGDClassifier 增量 partial_fit（分 5 批）===")
clf_inc = SGDClassifier(loss="log_loss", random_state=42)
n_batches = 5
batch_size = len(X_train_s) // n_batches
classes = np.unique(y)  # partial_fit 第一次必须传 classes
for i in range(n_batches):
    start = i * batch_size
    end = start + batch_size if i < n_batches - 1 else len(X_train_s)
    X_batch = X_train_s[start:end]
    y_batch = y_train[start:end]
    clf_inc.partial_fit(X_batch, y_batch, classes=classes)
    batch_acc = accuracy_score(y_test, clf_inc.predict(X_test_s))
    print(f"  批次 {i+1}: 样本 {start}-{end-1} ({end-start}个)  累计测试准确率={batch_acc:.4f}")

inc_acc = accuracy_score(y_test, clf_inc.predict(X_test_s))

# ----------------------------------------------------------------------
# 2. 不同 loss 函数对比
# ----------------------------------------------------------------------
print("\n=== SGDClassifier 不同 loss 对比 ===")
for loss in ["hinge", "log_loss", "modified_huber"]:
    clf = SGDClassifier(loss=loss, random_state=42, max_iter=1000, tol=1e-3)
    clf.fit(X_train_s, y_train)
    acc = accuracy_score(y_test, clf.predict(X_test_s))
    has_proba = hasattr(clf, "predict_proba")
    print(f"  loss={loss:>15s}  准确率={acc:.4f}  predict_proba={has_proba}")

# ----------------------------------------------------------------------
# 3. 回归：make_regression + SGDRegressor 增量
# ----------------------------------------------------------------------
print("\n=== SGDRegressor 增量回归 ===")
X_reg, y_reg = make_regression(
    n_samples=500, n_features=10, noise=10, random_state=42
)
Xr_train, Xr_test, yr_train, yr_test = train_test_split(
    X_reg, y_reg, test_size=0.3, random_state=42
)
scaler_r = StandardScaler()
Xr_train_s = scaler_r.fit_transform(Xr_train)
Xr_test_s = scaler_r.transform(Xr_test)

# 一次性
reg_full = SGDRegressor(random_state=42, max_iter=1000, tol=1e-3)
reg_full.fit(Xr_train_s, yr_train)
print(f"  一次性 fit  R²={r2_score(yr_test, reg_full.predict(Xr_test_s)):.4f}")

# 增量
reg_inc = SGDRegressor(random_state=42)
n_batches_r = 5
batch_size_r = len(Xr_train_s) // n_batches_r
for i in range(n_batches_r):
    start = i * batch_size_r
    end = start + batch_size_r if i < n_batches_r - 1 else len(Xr_train_s)
    reg_inc.partial_fit(Xr_train_s[start:end], yr_train[start:end])
    r2 = r2_score(yr_test, reg_inc.predict(Xr_test_s))
    print(f"  批次 {i+1}: ({end-start}个样本)  累计R²={r2:.4f}")

# 汇总
print("\n=== 汇总 ===")
print(f"  SGDClassifier 一次性={full_acc:.4f}  增量={inc_acc:.4f}")
print(f"  SGDRegressor   一次性={r2_score(yr_test, reg_full.predict(Xr_test_s)):.4f}  "
      f"增量={r2_score(yr_test, reg_inc.predict(Xr_test_s)):.4f}")

# 预期输出:
# === SGDClassifier 一次性 fit ===
#   loss=log_loss  准确率=0.8889
#
# === SGDClassifier 增量 partial_fit（分 5 批）===
#   批次 1: 样本 0-20 (21个)  累计测试准确率=0.6889
#   批次 2: 样本 21-41 (21个)  累计测试准确率=0.7556
#   批次 3: 样本 42-62 (21个)  累计测试准确率=0.7556
#   批次 4: 样本 63-83 (21个)  累计测试准确率=0.8000
#   批次 5: 样本 84-104 (21个)  累计测试准确率=0.8000
#
# === SGDClassifier 不同 loss 对比 ===
#   loss=          hinge  准确率=0.8000  predict_proba=False
#   loss=       log_loss  准确率=0.8889  predict_proba=True
#   loss= modified_huber  准确率=0.9111  predict_proba=True
#
# === SGDRegressor 增量回归 ===
#   一次性 fit  R²=0.9956
#   批次 1: (70个样本)  累计R²=0.4144
#   批次 2: (70个样本)  累计R²=0.6240
#   批次 3: (70个样本)  累计R²=0.7323
#   批次 4: (70个样本)  累计R²=0.8092
#   批次 5: (70个样本)  累计R²=0.8663
#
# === 汇总 ===
#   SGDClassifier 一次性=0.8889  增量=0.8000
#   SGDRegressor   一次性=0.9956  增量=0.8663
