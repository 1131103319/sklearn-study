"""
GradientBoosting/HistGradientBoosting 与 AdaBoost
================================================
本脚本演示：
1. GradientBoostingClassifier：逐步拟合残差的提升树
2. HistGradientBoostingClassifier：直方图加速版（类似 LightGBM），大数据快
3. AdaBoostClassifier：样本加权提升
4. 三者在 iris 上的准确率与训练时间对比
5. learning_rate 和 n_estimators 的偏差-方差权衡

Boosting vs Bagging：Bagging 并行独立有放回采样→降方差；
Boosting 串行纠正前一轮错误（拟合残差/加大错分权重）→降偏差。

固定 random_state=42。
"""

import time
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    AdaBoostClassifier,
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# ----------------------------------------------------------------------
# 1. 加载 iris
# ----------------------------------------------------------------------
iris = load_iris()
X, y = iris.data, iris.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)
print("iris: X_train =", X_train.shape, "X_test =", X_test.shape)

# ----------------------------------------------------------------------
# 2. GradientBoostingClassifier
#    每棵新树拟合前一轮的残差（负梯度），逐步降低训练损失
# ----------------------------------------------------------------------
print("\n=== GradientBoostingClassifier ===")
gb = GradientBoostingClassifier(
    n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42
)
t0 = time.time()
gb.fit(X_train, y_train)
t_gb = time.time() - t0
tr_acc = accuracy_score(y_train, gb.predict(X_train))
te_acc = accuracy_score(y_test, gb.predict(X_test))
print(f"  n_estimators=100, lr=0.1, max_depth=3")
print(f"  训练准确率={tr_acc:.4f}  测试准确率={te_acc:.4f}")
# 训练过程中各阶段准确率（staged_predict 逐步输出每轮迭代的预测）
staged_accs = [accuracy_score(y_test, pred) for pred in gb.staged_predict(X_test)]
print(f"  第1棵树 test_acc={staged_accs[0]:.4f}  第10棵树 test_acc={staged_accs[9]:.4f}  第100棵树 test_acc={staged_accs[-1]:.4f}")

# ----------------------------------------------------------------------
# 3. HistGradientBoostingClassifier（直方图加速，无 staged_predict）
#    把连续特征分桶成直方图，分裂时只遍历桶而非所有阈值→快很多
# ----------------------------------------------------------------------
print("\n=== HistGradientBoostingClassifier ===")
hgb = HistGradientBoostingClassifier(
    max_iter=100, learning_rate=0.1, max_depth=3, random_state=42
)
t0 = time.time()
hgb.fit(X_train, y_train)
t_hgb = time.time() - t0
tr_hgb = accuracy_score(y_train, hgb.predict(X_train))
te_hgb = accuracy_score(y_test, hgb.predict(X_test))
print(f"  max_iter=100, lr=0.1, max_depth=3")
print(f"  训练准确率={tr_hgb:.4f}  测试准确率={te_hgb:.4f}")
print(f"  (HistGB 原生支持缺失值、速度快于 GB，类似 LightGBM；耗时受机器影响不校验)")

# ----------------------------------------------------------------------
# 4. AdaBoostClassifier
#    每轮提高被错分样本的权重，新树更关注"难样本"
# ----------------------------------------------------------------------
print("\n=== AdaBoostClassifier ===")
# 默认基估计器是 DecisionTree(max_depth=1)（树桩）
ada = AdaBoostClassifier(
    n_estimators=100, learning_rate=0.5, random_state=42
)
t0 = time.time()
ada.fit(X_train, y_train)
t_ada = time.time() - t0
tr_ada = accuracy_score(y_train, ada.predict(X_train))
te_ada = accuracy_score(y_test, ada.predict(X_test))
print(f"  n_estimators=100, lr=0.5, 基估计器=DecisionTree(max_depth=1)")
print(f"  训练准确率={tr_ada:.4f}  测试准确率={te_ada:.4f}")

# ----------------------------------------------------------------------
# 5. learning_rate 与 n_estimators 的权衡
#    lr 小 + n_estimators 大 = 慢但可能更精确（需要更多迭代）
#    lr 大 + n_estimators 小 = 快但可能欠拟合
# ----------------------------------------------------------------------
print("\n=== GradientBoosting learning_rate × n_estimators 权衡 ===")
print(f"  {'lr':>6s} {'n_est':>6s} {'train_acc':>10s} {'test_acc':>10s}")
for lr, n_est in [(0.01, 100), (0.1, 100), (0.1, 200), (0.5, 100), (1.0, 50)]:
    clf = GradientBoostingClassifier(
        n_estimators=n_est, learning_rate=lr, max_depth=3, random_state=42
    )
    clf.fit(X_train, y_train)
    tr = accuracy_score(y_train, clf.predict(X_train))
    te = accuracy_score(y_test, clf.predict(X_test))
    print(f"  {lr:>6.2f} {n_est:>6d} {tr:>10.4f} {te:>10.4f}")

# 汇总
print("\n=== 汇总 ===")
print(f"  GradientBoosting      test_acc={te_acc:.4f}")
print(f"  HistGradientBoosting  test_acc={te_hgb:.4f}")
print(f"  AdaBoost              test_acc={te_ada:.4f}")

# 预期输出:
# iris: X_train = (105, 4) X_test = (45, 4)
#
# === GradientBoostingClassifier ===
#   n_estimators=100, lr=0.1, max_depth=3
#   训练准确率=1.0000  测试准确率=0.9333
#   第1棵树 test_acc=0.9778  第10棵树 test_acc=0.9778  第100棵树 test_acc=0.9333
#
# === HistGradientBoostingClassifier ===
#   max_iter=100, lr=0.1, max_depth=3
#   训练准确率=1.0000  测试准确率=0.8667
#   (HistGB 原生支持缺失值、速度快于 GB，类似 LightGBM；耗时受机器影响不校验)
#
# === AdaBoostClassifier ===
#   n_estimators=100, lr=0.5, 基估计器=DecisionTree(max_depth=1)
#   训练准确率=1.0000  测试准确率=0.9333
#
# === GradientBoosting learning_rate × n_estimators 权衡 ===
#       lr  n_est  train_acc   test_acc
#     0.01    100     1.0000     0.9111
#     0.10    100     1.0000     0.9333
#     0.10    200     1.0000     0.9111
#     0.50    100     1.0000     0.9111
#     1.00     50     1.0000     0.8889
#
# === 汇总 ===
#   GradientBoosting      test_acc=0.9333
#   HistGradientBoosting  test_acc=0.8667
#   AdaBoost              test_acc=0.9333
