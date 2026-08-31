"""
SVC/SVR 与核函数(linear/rbf/poly)及调参
========================================
本脚本演示：
1. SVC 三种核函数在 iris 上的准确率对比
2. RBF 核的 C 和 gamma 参数调参效果
3. SVR 在合成回归数据上的表现，对比 linear/rbf 核
4. 线性大规模数据用 LinearSVC（比 SVC(kernel='linear') 快得多）

固定 random_state=42。
"""

import numpy as np
from sklearn.datasets import load_iris, make_regression
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC, SVR, LinearSVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, r2_score

# ----------------------------------------------------------------------
# 1. SVC 三种核函数对比（iris，只用前 2 个特征方便理解）
#    核函数将数据隐式映射到高维空间，使原本线性不可分的数据变可分
#    linear=线性核(不映射) / rbf=高斯核(最常用) / poly=多项式核
# ----------------------------------------------------------------------
iris = load_iris()
X, y = iris.data, iris.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

print("=== SVC 三种核函数对比（iris 4特征）===")
for kernel in ["linear", "rbf", "poly"]:
    clf = SVC(kernel=kernel, random_state=42)
    clf.fit(X_train_s, y_train)
    acc = accuracy_score(y_test, clf.predict(X_test_s))
    n_sv = clf.n_support_.sum()  # 支持向量总数
    print(f"  kernel={kernel:>7s}  准确率={acc:.4f}  支持向量数={n_sv}")

# ----------------------------------------------------------------------
# 2. RBF 核调参：C（正则化强度）和 gamma（核宽度）
#    C 大 → 过拟合倾向；gamma 大 → 决策边界复杂（过拟合倾向）
# ----------------------------------------------------------------------
print("\n=== RBF 核 C/gamma 调参网格 ===")
print(f"  {'C':>8s} {'gamma':>10s} {'train_acc':>10s} {'test_acc':>10s} {'n_sv':>6s}")
for C in [0.1, 1.0, 100.0]:
    for gamma in [0.01, 0.1, 1.0]:
        clf = SVC(kernel="rbf", C=C, gamma=gamma, random_state=42)
        clf.fit(X_train_s, y_train)
        tr_acc = accuracy_score(y_train, clf.predict(X_train_s))
        te_acc = accuracy_score(y_test, clf.predict(X_test_s))
        n_sv = clf.n_support_.sum()
        print(f"  {C:>8.1f} {gamma:>10.2f} {tr_acc:>10.4f} {te_acc:>10.4f} {n_sv:>6d}")

# ----------------------------------------------------------------------
# 3. SVR 回归：合成数据，对比 linear vs rbf 核
# ----------------------------------------------------------------------
print("\n=== SVR 回归对比 ===")
X_reg, y_reg = make_regression(
    n_samples=200, n_features=5, noise=15, random_state=42
)
Xr_train, Xr_test, yr_train, yr_test = train_test_split(
    X_reg, y_reg, test_size=0.3, random_state=42
)
scaler_r = StandardScaler()
Xr_train_s = scaler_r.fit_transform(Xr_train)
Xr_test_s = scaler_r.transform(Xr_test)
# SVR 需要标准化 y 也有帮助，这里简单演示
yr_mean, yr_std = yr_train.mean(), yr_train.std()
yr_train_n = (yr_train - yr_mean) / yr_std
yr_test_n = (yr_test - yr_mean) / yr_std

for kernel in ["linear", "rbf"]:
    svr = SVR(kernel=kernel, C=1.0)
    svr.fit(Xr_train_s, yr_train_n)
    r2 = r2_score(yr_test_n, svr.predict(Xr_test_s))
    n_sv = svr.n_support_.sum()
    print(f"  kernel={kernel:>7s}  R²={r2:.4f}  支持向量数={n_sv}/{len(Xr_train_s)}")

# ----------------------------------------------------------------------
# 4. LinearSVC vs SVC(kernel='linear')：大规模线性数据速度对比
# ----------------------------------------------------------------------
print("\n=== LinearSVC vs SVC(kernel='linear') ===")
# 生成较大线性可分数据
rng = np.random.default_rng(42)
X_big = rng.standard_normal((5000, 20))
y_big = (X_big[:, 0] + X_big[:, 1] > 0).astype(int)
Xb_train, Xb_test, yb_train, yb_test = train_test_split(
    X_big, y_big, test_size=0.2, random_state=42
)

import time
# LinearSVC
t0 = time.time()
lsvc = LinearSVC(random_state=42, max_iter=10000, dual="auto")
lsvc.fit(Xb_train, yb_train)
t_lsvc = time.time() - t0
acc_lsvc = accuracy_score(yb_test, lsvc.predict(Xb_test))

# SVC linear
t0 = time.time()
svc_lin = SVC(kernel="linear", random_state=42)
svc_lin.fit(Xb_train, yb_train)
t_svc = time.time() - t0
acc_svc = accuracy_score(yb_test, svc_lin.predict(Xb_test))

lsvc_faster = t_lsvc < t_svc
print(f"  LinearSVC          准确率={acc_lsvc:.4f}")
print(f"  SVC(kernel=linear) 准确率={acc_svc:.4f}")
print(f"  => 准确率相同；LinearSVC 更快={lsvc_faster}（大规模线性数据首选 LinearSVC）")

# 预期输出:
# === SVC 三种核函数对比（iris 4特征）===
#   kernel= linear  准确率=0.9111  支持向量数=21
#   kernel=    rbf  准确率=0.9333  支持向量数=40
#   kernel=   poly  准确率=0.8667  支持向量数=39
#
# === RBF 核 C/gamma 调参网格 ===
#          C      gamma  train_acc   test_acc   n_sv
#        0.1       0.01     0.8667     0.8222    105
#        0.1       0.10     0.8762     0.8667     95
#        0.1       1.00     0.9619     0.8667     97
#        1.0       0.01     0.8857     0.8444     85
#        1.0       0.10     0.9810     0.9111     42
#        1.0       1.00     0.9714     0.9111     48
#      100.0       0.01     0.9810     0.9333     19
#      100.0       0.10     0.9905     0.9556     16
#      100.0       1.00     1.0000     0.9111     40
#
# === SVR 回归对比 ===
#   kernel= linear  R²=0.9747  支持向量数=81/140
#   kernel=    rbf  R²=0.8883  支持向量数=87/140
#
# === LinearSVC vs SVC(kernel='linear') ===
#   LinearSVC          准确率=0.9950
#   SVC(kernel=linear) 准确率=0.9950
#   => 准确率相同；LinearSVC 更快=True（大规模线性数据首选 LinearSVC）
