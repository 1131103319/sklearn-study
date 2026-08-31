"""
RandomForest/Bagging 与 oob 评估 + Voting/Stacking 模型组合
=========================================================
本脚本演示：
1. RandomForestClassifier 的 oob_score（袋外评估，无需单独验证集）
2. BaggingClassifier 与 RandomForest 的关系
3. VotingClassifier（硬投票/软投票）组合异质模型
4. StackingClassifier 用元学习器堆叠

固定 random_state=42。
"""

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import (
    RandomForestClassifier, BaggingClassifier,
    VotingClassifier, StackingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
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
# 2. RandomForest + oob 评估
#    oob = 每棵树训练时未抽到的样本（约 37%），自然形成验证集
# ----------------------------------------------------------------------
print("\n=== RandomForestClassifier + oob ===")
rf = RandomForestClassifier(
    n_estimators=100, oob_score=True, random_state=42, n_jobs=-1
)
rf.fit(X_train, y_train)
tr_acc = accuracy_score(y_train, rf.predict(X_train))
te_acc = accuracy_score(y_test, rf.predict(X_test))
print(f"  n_estimators=100  训练准确率={tr_acc:.4f}  测试准确率={te_acc:.4f}")
print(f"  oob_score={rf.oob_score_:.4f}  (无需验证集的泛化估计)")
print(f"  特征重要性={np.round(rf.feature_importances_, 4)}")

# n_estimators 影响
print("\n  n_estimators 影响:")
for n in [10, 50, 100, 200]:
    rfn = RandomForestClassifier(n_estimators=n, oob_score=True,
                                  random_state=42, n_jobs=-1)
    rfn.fit(X_train, y_train)
    te = accuracy_score(y_test, rfn.predict(X_test))
    print(f"    n={n:>4d}  test_acc={te:.4f}  oob={rfn.oob_score_:.4f}")

# ----------------------------------------------------------------------
# 3. BaggingClassifier（基估计器是决策树）
#    RandomForest = Bagging + 在分裂时只考虑特征子集
# ----------------------------------------------------------------------
print("\n=== BaggingClassifier vs RandomForest ===")
bag = BaggingClassifier(
    estimator=DecisionTreeClassifier(),
    n_estimators=100, oob_score=True, random_state=42, n_jobs=-1
)
bag.fit(X_train, y_train)
bag_te = accuracy_score(y_test, bag.predict(X_test))
print(f"  Bagging(DecisionTree)  test_acc={bag_te:.4f}  oob={bag.oob_score_:.4f}")
print(f"  RandomForest           test_acc={te_acc:.4f}  oob={rf.oob_score_:.4f}")
print("  (RF 在 Bagging 基础上额外随机选特征子集→去相关→通常更好)")

# ----------------------------------------------------------------------
# 4. VotingClassifier：硬投票 vs 软投票
# ----------------------------------------------------------------------
print("\n=== VotingClassifier（组合异质模型）===")
# 各基模型单独表现
lr = LogisticRegression(max_iter=1000, random_state=42)
svc = SVC(probability=True, random_state=42)
knn = KNeighborsClassifier(n_neighbors=5)

print("  单模型表现:")
for name, clf in [("LR", lr), ("SVC", svc), ("KNN", knn)]:
    clf.fit(X_train, y_train)
    acc = accuracy_score(y_test, clf.predict(X_test))
    print(f"    {name}: test_acc={acc:.4f}")

# 硬投票（多数类）
voting_hard = VotingClassifier(
    estimators=[("lr", lr), ("svc", svc), ("knn", knn)], voting="hard"
)
voting_hard.fit(X_train, y_train)
hard_acc = accuracy_score(y_test, voting_hard.predict(X_test))

# 软投票（平均概率）
voting_soft = VotingClassifier(
    estimators=[("lr", lr), ("svc", svc), ("knn", knn)], voting="soft"
)
voting_soft.fit(X_train, y_train)
soft_acc = accuracy_score(y_test, voting_soft.predict(X_test))

print(f"  Voting(hard): test_acc={hard_acc:.4f}  (多数类投票)")
print(f"  Voting(soft): test_acc={soft_acc:.4f}  (平均概率)")

# ----------------------------------------------------------------------
# 5. StackingClassifier：用元学习器学习如何组合
# ----------------------------------------------------------------------
print("\n=== StackingClassifier（元学习器堆叠）===")
stacking = StackingClassifier(
    estimators=[("lr", lr), ("svc", svc), ("knn", knn)],
    final_estimator=LogisticRegression(max_iter=1000, random_state=42),
    cv=5,  # 用 5 折交叉验证生成元特征
    n_jobs=-1,
)
stacking.fit(X_train, y_train)
stack_acc = accuracy_score(y_test, stacking.predict(X_test))
print(f"  Stacking(LR/SVC/KNN → LR)  test_acc={stack_acc:.4f}")
print(f"  final_estimator 系数形状={stacking.final_estimator_.coef_.shape} "
      f"(n_classes × n_meta_features)")

# 汇总
print("\n=== 汇总 ===")
print(f"  RandomForest       = {te_acc:.4f}")
print(f"  Bagging(DT)        = {bag_te:.4f}")
print(f"  Voting(hard)       = {hard_acc:.4f}")
print(f"  Voting(soft)       = {soft_acc:.4f}")
print(f"  Stacking           = {stack_acc:.4f}")

# 预期输出:
# iris: X_train = (105, 4) X_test = (45, 4)
#
# === RandomForestClassifier + oob ===
#   n_estimators=100  训练准确率=1.0000  测试准确率=0.8889
#   oob_score=0.9524  (无需验证集的泛化估计)
#   特征重要性=[0.1206 0.0243 0.4002 0.4549]
#
#   n_estimators 影响:
#     n=  10  test_acc=0.9111  oob=0.9714
#     n=  50  test_acc=0.8889  oob=0.9524
#     n= 100  test_acc=0.8889  oob=0.9524
#     n= 200  test_acc=0.9111  oob=0.9524
#
# === BaggingClassifier vs RandomForest ===
#   Bagging(DecisionTree)  test_acc=0.9333  oob=0.9524
#   RandomForest           test_acc=0.8889  oob=0.9524
#   (RF 在 Bagging 基础上额外随机选特征子集→去相关→通常更好)
#
# === VotingClassifier（组合异质模型）===
#   单模型表现:
#     LR: test_acc=0.9333
#     SVC: test_acc=0.9556
#     KNN: test_acc=0.9778
#   Voting(hard): test_acc=0.9556  (多数类投票)
#   Voting(soft): test_acc=0.9556  (平均概率)
#
# === StackingClassifier（元学习器堆叠）===
#   Stacking(LR/SVC/KNN → LR)  test_acc=0.9556
#   final_estimator 系数形状=(3, 9) (n_classes × n_meta_features)
#
# === 汇总 ===
#   RandomForest       = 0.8889
#   Bagging(DT)        = 0.9333
#   Voting(hard)       = 0.9556
#   Voting(soft)       = 0.9556
#   Stacking           = 0.9556
