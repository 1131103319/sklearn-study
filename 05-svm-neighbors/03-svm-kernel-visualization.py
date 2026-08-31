"""
SVM 核函数可视化决策边界
========================
本脚本演示：
1. 用合成月牙形数据（make_moons）展示不同核函数的决策边界
2. 对比 linear / rbf / poly 三种核的边界形态
3. rbf 核 gamma 大小对边界复杂度的影响（过拟合 vs 欠拟合）
4. 生成可视化 png

固定 random_state=42。
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# ----------------------------------------------------------------------
# 1. 生成月牙形非线性数据
# ----------------------------------------------------------------------
X, y = make_moons(n_samples=200, noise=0.2, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

print("数据形状: X_train =", X_train_s.shape, "X_test =", X_test_s.shape)

# 创建网格用于绘制决策边界
x_min, x_max = X_train_s[:, 0].min() - 0.5, X_train_s[:, 0].max() + 0.5
y_min, y_max = X_train_s[:, 1].min() - 0.5, X_train_s[:, 1].max() + 0.5
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 300),
                     np.linspace(y_min, y_max, 300))
grid = np.c_[xx.ravel(), yy.ravel()]

# ----------------------------------------------------------------------
# 2. 三种核函数决策边界对比
# ----------------------------------------------------------------------
print("\n=== 三种核函数对比 ===")
kernels = [
    ("linear", {}),
    ("rbf", {"gamma": 0.5}),
    ("poly", {"degree": 3, "coef0": 1}),
]

fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
for ax, (kernel, params) in zip(axes, kernels):
    clf = SVC(kernel=kernel, C=1.0, random_state=42, **params)
    clf.fit(X_train_s, y_train)
    Z = clf.predict(grid).reshape(xx.shape)
    ax.contourf(xx, yy, Z, alpha=0.3, cmap="coolwarm")
    # 画出支持向量
    ax.scatter(X_train_s[:, 0], X_train_s[:, 1], c=y_train, cmap="coolwarm",
               edgecolors="k", s=30, zorder=3)
    # 标出支持向量
    sv = clf.support_vectors_
    ax.scatter(sv[:, 0], sv[:, 1], s=100, facecolors="none",
               edgecolors="lime", linewidths=1.5, zorder=4, label="SV")
    tr_acc = accuracy_score(y_train, clf.predict(X_train_s))
    te_acc = accuracy_score(y_test, clf.predict(X_test_s))
    n_sv = clf.n_support_.sum()
    title = f"kernel={kernel}\ntrain={tr_acc:.3f} test={te_acc:.3f} SV={n_sv}"
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=7, loc="upper right")
    print(f"  kernel={kernel:>7s}  训练={tr_acc:.4f}  测试={te_acc:.4f}  支持向量={n_sv}")

plt.tight_layout()
plt.savefig(
    "/Users/code/IdeaProjects/agent/study/sklearn-study/"
    "05-svm-neighbors/03-svm-kernels-boundary.png",
    dpi=120,
)

# ----------------------------------------------------------------------
# 3. RBF gamma 大小对边界的影响
# ----------------------------------------------------------------------
print("\n=== RBF gamma 影响对比 ===")
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
gammas = [0.01, 0.5, 50.0]
for ax, gamma in zip(axes, gammas):
    clf = SVC(kernel="rbf", C=1.0, gamma=gamma, random_state=42)
    clf.fit(X_train_s, y_train)
    Z = clf.predict(grid).reshape(xx.shape)
    ax.contourf(xx, yy, Z, alpha=0.3, cmap="coolwarm")
    ax.scatter(X_train_s[:, 0], X_train_s[:, 1], c=y_train, cmap="coolwarm",
               edgecolors="k", s=30, zorder=3)
    tr_acc = accuracy_score(y_train, clf.predict(X_train_s))
    te_acc = accuracy_score(y_test, clf.predict(X_test_s))
    n_sv = clf.n_support_.sum()
    label = "underfit" if gamma < 0.05 else ("overfit" if gamma > 10 else "good")
    ax.set_title(f"gamma={gamma} ({label})\ntrain={tr_acc:.3f} test={te_acc:.3f} SV={n_sv}",
                 fontsize=9)
    print(f"  gamma={gamma:>6.2f}  训练={tr_acc:.4f}  测试={te_acc:.4f}  SV={n_sv}  ({label})")

plt.tight_layout()
plt.savefig(
    "/Users/code/IdeaProjects/agent/study/sklearn-study/"
    "05-svm-neighbors/03-svm-gamma-effect.png",
    dpi=120,
)

print("\n图像已保存: 03-svm-kernels-boundary.png, 03-svm-gamma-effect.png")

# 预期输出:
# 数据形状: X_train = (140, 2) X_test = (60, 2)
#
# === 三种核函数对比 ===
#   kernel= linear  训练=0.8071  测试=0.9000  支持向量=55
#   kernel=    rbf  训练=0.9500  测试=0.9500  支持向量=52
#   kernel=   poly  训练=0.9571  测试=0.9333  支持向量=42
#
# === RBF gamma 影响对比 ===
#   gamma=  0.01  训练=0.8214  测试=0.9000  SV=90  (underfit)
#   gamma=  0.50  训练=0.9500  测试=0.9500  SV=52  (good)
#   gamma= 50.00  训练=1.0000  测试=0.8833  SV=128  (overfit)
#
# 图像已保存: 03-svm-kernels-boundary.png, 03-svm-gamma-effect.png
