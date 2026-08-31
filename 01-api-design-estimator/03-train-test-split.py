# -*- coding: utf-8 -*-
"""
ch01-3: train_test_split 划分与 random_state 可复现
重点：把数据分成训练集/测试集，random_state 固定后结果可复现。
"""
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# ──────────────────────────────────────────────
# 1. 基本划分：train_test_split
#    默认按 stratify=None 随机打乱后切分
# ──────────────────────────────────────────────
iris = load_iris()
X, y = iris.data, iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.3,          # 30% 做测试集
    random_state=42,        # 固定种子 → 每次运行结果完全一致
)
print("训练集 X_train:", X_train.shape, " 测试集 X_test:", X_test.shape)
print("训练集 y_train:", y_train.shape, " 测试集 y_test:", y_test.shape)

# ──────────────────────────────────────────────
# 2. random_state 可复现性演示
#    相同 random_state → 完全相同的划分；不同 → 不同划分
# ──────────────────────────────────────────────
X_tr_a, X_te_a = train_test_split(X, test_size=0.3, random_state=42)
X_tr_b, X_te_b = train_test_split(X, test_size=0.3, random_state=42)
X_tr_c, X_te_c = train_test_split(X, test_size=0.3, random_state=0)

print("\nrandom_state=42 两次划分相同:", np.array_equal(X_te_a, X_te_b))
print("random_state=42 vs 0 划分不同:", not np.array_equal(X_te_a, X_te_c))

# ──────────────────────────────────────────────
# 3. stratify 分层抽样：保持各类别比例
#    分类问题强烈建议 stratify=y，否则小类别可能全进测试集
# ──────────────────────────────────────────────
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)
# 各类别在训练集中的比例
train_ratio = np.bincount(y_tr) / len(y_tr)
test_ratio = np.bincount(y_te) / len(y_te)
print("\n分层抽样后训练集各类比例:", train_ratio.round(4))
print("分层抽样后测试集各类比例:", test_ratio.round(4))

# ──────────────────────────────────────────────
# 4. 完整流程：划分 → 训练 → 评估
# ──────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)
clf = LogisticRegression(max_iter=200, random_state=42)
clf.fit(X_train, y_train)
acc = accuracy_score(y_test, clf.predict(X_test))
print("\nLogisticRegression 测试集准确率: {:.4f}".format(acc))

# 预期输出:
# 训练集 X_train: (105, 4)  测试集 X_test: (45, 4)
# 训练集 y_train: (105,)  测试集 y_test: (45,)
#
# random_state=42 两次划分相同: True
# random_state=42 vs 0 划分不同: True
#
# 分层抽样后训练集各类比例: [0.3333 0.3333 0.3333]
# 分层抽样后测试集各类比例: [0.3333 0.3333 0.3333]
#
# LogisticRegression 测试集准确率: 0.9333
