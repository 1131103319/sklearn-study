"""
KNeighborsClassifier/Regressor 与 n_neighbors 影响
==================================================
本脚本演示：
1. KNeighborsClassifier 在 iris 上的用法与准确率
2. n_neighbors (k) 对决策边界复杂度的影响：k 小→过拟合，k 大→欠拟合
3. KNeighborsRegressor 在合成数据上的回归效果
4. weights 参数：uniform vs distance

固定 random_state=42。
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris, make_regression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, r2_score

# ----------------------------------------------------------------------
# 1. KNeighborsClassifier 基础用法（iris 全 4 特征）
# ----------------------------------------------------------------------
iris = load_iris()
X, y = iris.data, iris.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

print("=== KNeighborsClassifier 基础用法 ===")
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train_s, y_train)
acc = accuracy_score(y_test, knn.predict(X_test_s))
print(f"  n_neighbors=5  准确率={acc:.4f}")

# ----------------------------------------------------------------------
# 2. n_neighbors 对分类准确率的影响
# ----------------------------------------------------------------------
print("\n=== n_neighbors 对准确率的影响 ===")
print(f"  {'k':>4s} {'train_acc':>10s} {'test_acc':>10s}")
k_results = []
for k in [1, 3, 5, 7, 11, 21, 51]:
    clf = KNeighborsClassifier(n_neighbors=k)
    clf.fit(X_train_s, y_train)
    tr = accuracy_score(y_train, clf.predict(X_train_s))
    te = accuracy_score(y_test, clf.predict(X_test_s))
    k_results.append((k, tr, te))
    print(f"  {k:>4d} {tr:>10.4f} {te:>10.4f}")

# ----------------------------------------------------------------------
# 3. weights: uniform vs distance
# ----------------------------------------------------------------------
print("\n=== weights 参数对比（k=5）===")
for w in ["uniform", "distance"]:
    clf = KNeighborsClassifier(n_neighbors=5, weights=w)
    clf.fit(X_train_s, y_train)
    tr = accuracy_score(y_train, clf.predict(X_train_s))
    te = accuracy_score(y_test, clf.predict(X_test_s))
    print(f"  weights={w:>8s}  训练准确率={tr:.4f}  测试准确率={te:.4f}")

# ----------------------------------------------------------------------
# 4. KNeighborsRegressor：合成数据
# ----------------------------------------------------------------------
print("\n=== KNeighborsRegressor 回归 ===")
X_reg, y_reg = make_regression(
    n_samples=300, n_features=1, noise=20, random_state=42
)
Xr_train, Xr_test, yr_train, yr_test = train_test_split(
    X_reg, y_reg, test_size=0.3, random_state=42
)
scaler_r = StandardScaler()
Xr_train_s = scaler_r.fit_transform(Xr_train)
Xr_test_s = scaler_r.transform(Xr_test)

print(f"  {'k':>4s} {'train_R²':>10s} {'test_R²':>10s}")
for k in [1, 5, 15, 50]:
    reg = KNeighborsRegressor(n_neighbors=k)
    reg.fit(Xr_train_s, yr_train)
    tr = r2_score(yr_train, reg.predict(Xr_train_s))
    te = r2_score(yr_test, reg.predict(Xr_test_s))
    print(f"  {k:>4d} {tr:>10.4f} {te:>10.4f}")

# ----------------------------------------------------------------------
# 5. 可视化：n_neighbors 对决策边界的影响（iris 前 2 特征）
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
X_2d = iris.data[:, :2]  # 只用 sepal length/width
X_2d_s = StandardScaler().fit_transform(X_2d)
X_tr2, X_te2, y_tr2, y_te2 = train_test_split(
    X_2d_s, y, test_size=0.3, random_state=42, stratify=y
)

for ax, k in zip(axes, [1, 5, 30]):
    clf = KNeighborsClassifier(n_neighbors=k)
    clf.fit(X_tr2, y_tr2)
    # 网格预测
    x_min, x_max = X_2d_s[:, 0].min() - 0.5, X_2d_s[:, 0].max() + 0.5
    y_min, y_max = X_2d_s[:, 1].min() - 0.5, X_2d_s[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200),
                         np.linspace(y_min, y_max, 200))
    Z = clf.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    ax.contourf(xx, yy, Z, alpha=0.3, cmap="Set1")
    ax.scatter(X_tr2[:, 0], X_tr2[:, 1], c=y_tr2, cmap="Set1",
               edgecolors="k", s=25, label="train")
    te_acc = accuracy_score(y_te2, clf.predict(X_te2))
    ax.set_title(f"k={k}  test_acc={te_acc:.3f}")
    ax.set_xlabel("sepal length (standardized)")
    ax.set_ylabel("sepal width (standardized)")

plt.tight_layout()
plt.savefig(
    "/Users/code/IdeaProjects/agent/study/sklearn-study/"
    "05-svm-neighbors/02-knn-decision-boundary.png",
    dpi=120,
)
print("\n图像已保存: 02-knn-decision-boundary.png")

# 预期输出:
# === KNeighborsClassifier 基础用法 ===
#   n_neighbors=5  准确率=0.9111
#
# === n_neighbors 对准确率的影响 ===
#      k  train_acc   test_acc
#      1     1.0000     0.9333
#      3     0.9714     0.9111
#      5     0.9810     0.9111
#      7     0.9810     0.9333
#     11     0.9714     0.9556
#     21     0.9714     0.8889
#     51     0.8762     0.8222
#
# === weights 参数对比（k=5）===
#   weights= uniform  训练准确率=0.9810  测试准确率=0.9111
#   weights=distance  训练准确率=1.0000  测试准确率=0.9333
#
# === KNeighborsRegressor 回归 ===
#      k   train_R²    test_R²
#      1     1.0000     0.3756
#      5     0.6918     0.6193
#     15     0.6237     0.6425
#     50     0.5733     0.5800
#
# 图像已保存: 02-knn-decision-boundary.png
