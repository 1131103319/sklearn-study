"""
LinearRegression 与 Ridge/Lasso 正则化
======================================
本脚本演示：
1. LinearRegression 普通最小二乘拟合
2. Ridge（L2 正则化）对系数的收缩效果，alpha 越大收缩越强
3. Lasso（L1 正则化）的稀疏化能力——部分系数被压到精确 0
4. 对比三者系数向量与测试 R²

使用合成数据 + 糊涂特征（部分无用特征），突出 Lasso 的特征选择效果。
"""

import numpy as np
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

# 固定随机种子
rng = np.random.default_rng(42)

# ----------------------------------------------------------------------
# 1. 生成回归数据：10 个特征，但只有 3 个真正有用
#    y = 3*x0 - 2*x1 + 1.5*x2 + noise，其余 7 个特征是噪声特征
# ----------------------------------------------------------------------
n_samples = 200
n_features = 10
X = rng.standard_normal((n_samples, n_features))
# 真实系数：前 3 个有用，后 7 个为 0
true_coef = np.array([3.0, -2.0, 1.5, 0, 0, 0, 0, 0, 0, 0])
y = X @ true_coef + rng.normal(0, 1.0, n_samples)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

print("数据形状: X_train =", X_train.shape, "X_test =", X_test.shape)
print("真实系数:", true_coef)

# ----------------------------------------------------------------------
# 2. LinearRegression（普通最小二乘，无正则化）
# ----------------------------------------------------------------------
lr = LinearRegression()
lr.fit(X_train, y_train)
lr_train_r2 = r2_score(y_train, lr.predict(X_train))
lr_test_r2 = r2_score(y_test, lr.predict(X_test))

print("\n=== LinearRegression（无正则化）===")
print(f"  训练 R² = {lr_train_r2:.4f}  测试 R² = {lr_test_r2:.4f}")
print("  系数:", np.round(lr.coef_, 3))

# ----------------------------------------------------------------------
# 3. Ridge（L2 正则化）：alpha 越大，系数整体收缩（趋于 0 但不全为 0）
# ----------------------------------------------------------------------
print("\n=== Ridge（L2 正则化）===")
for alpha in [0.1, 1.0, 10.0]:
    ridge = Ridge(alpha=alpha, random_state=42)
    ridge.fit(X_train, y_train)
    tr2 = r2_score(y_train, ridge.predict(X_train))
    te2 = r2_score(y_test, ridge.predict(X_test))
    n_nonzero = np.sum(np.abs(ridge.coef_) > 1e-6)
    print(f"  alpha={alpha:>5.1f}  训练R²={tr2:.4f}  测试R²={te2:.4f}  "
          f"非零系数={n_nonzero}  系数L2范数={np.linalg.norm(ridge.coef_):.3f}")

# ----------------------------------------------------------------------
# 4. Lasso（L1 正则化）：alpha 越大，越多系数被精确压到 0（稀疏化/特征选择）
# ----------------------------------------------------------------------
print("\n=== Lasso（L1 正则化）===")
for alpha in [0.1, 0.5, 1.0]:
    lasso = Lasso(alpha=alpha, random_state=42, max_iter=10000)
    lasso.fit(X_train, y_train)
    tr2 = r2_score(y_train, lasso.predict(X_train))
    te2 = r2_score(y_test, lasso.predict(X_test))
    n_zero = np.sum(np.abs(lasso.coef_) < 1e-8)
    print(f"  alpha={alpha:>5.1f}  训练R²={tr2:.4f}  测试R²={te2:.4f}  "
          f"零系数个数={n_zero}/10  系数={np.round(lasso.coef_, 3)}")

# ----------------------------------------------------------------------
# 5. 对比总结：用 alpha=1.0 的 Ridge 和 Lasso 画系数对比条形图
# ----------------------------------------------------------------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ridge1 = Ridge(alpha=1.0, random_state=42).fit(X_train, y_train)
lasso1 = Lasso(alpha=0.5, random_state=42, max_iter=10000).fit(X_train, y_train)

fig, ax = plt.subplots(figsize=(10, 4.5))
x_pos = np.arange(n_features)
w = 0.22
ax.bar(x_pos - w, true_coef, w, label="true coef", color="gray", alpha=0.6)
ax.bar(x_pos, lr.coef_, w, label="LinearRegression", color="steelblue")
ax.bar(x_pos + w, ridge1.coef_, w, label="Ridge(α=1.0)", color="orange")
ax.bar(x_pos + 2 * w, lasso1.coef_, w, label="Lasso(α=0.5)", color="red", alpha=0.8)
ax.axhline(0, color="black", lw=0.8)
ax.set_xticks(x_pos)
ax.set_xticklabels([f"x{i}" for i in range(n_features)])
ax.set_ylabel("coefficient value")
ax.set_title("Coefficient Comparison: LinearRegression vs Ridge vs Lasso")
ax.legend(fontsize=8)
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(
    "/Users/code/IdeaProjects/agent/study/sklearn-study/"
    "04-linear-models-naivebayes/01-ridge-lasso-coef.png",
    dpi=120,
)
print("\n图像已保存: 01-ridge-lasso-coef.png")

# 预期输出:
# 数据形状: X_train = (140, 10) X_test = (60, 10)
# 真实系数: [ 3.  -2.   1.5  0.   0.   0.   0.   0.   0.   0. ]
#
# === LinearRegression（无正则化）===
#   训练 R² = 0.9303  测试 R² = 0.9564
#   系数: [ 3.181 -2.033  1.474  0.073  0.013  0.126 -0.022  0.129 -0.029  0.105]
#
# === Ridge（L2 正则化）===
#   alpha=  0.1  训练R²=0.9303  测试R²=0.9564  非零系数=10  系数L2范数=4.055
#   alpha=  1.0  训练R²=0.9302  测试R²=0.9568  非零系数=10  系数L2范数=4.018
#   alpha= 10.0  训练R²=0.9224  测试R²=0.9517  非零系数=10  系数L2范数=3.681
#
# === Lasso（L1 正则化）===
#   alpha=  0.1  训练R²=0.9234  测试R²=0.9564  零系数个数=6/10  系数=[ 3.007 -1.92   1.299  0.     0.     0.01  -0.     0.    -0.     0.   ]
#   alpha=  0.5  训练R²=0.8415  测试R²=0.8646  零系数个数=7/10  系数=[ 2.428 -1.38   0.696  0.    -0.     0.    -0.     0.    -0.     0.   ]
#   alpha=  1.0  训练R²=0.5953  测试R²=0.5788  零系数个数=8/10  系数=[ 1.708 -0.703  0.     0.    -0.     0.    -0.    -0.    -0.    -0.   ]
#
# 图像已保存: 01-ridge-lasso-coef.png
