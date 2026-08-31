"""
DecisionTreeClassifier 与树可视化/特征重要性
============================================
本脚本演示：
1. DecisionTreeClassifier 在 iris 上的训练与预测
2. 树可视化：plot_tree 展示决策路径 + 文本规则 export_text
3. 特征重要性 feature_importances_ 的含义与可视化
4. max_depth 对过拟合的影响

固定 random_state=42。
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.metrics import accuracy_score

# ----------------------------------------------------------------------
# 1. 加载 iris，训练决策树
# ----------------------------------------------------------------------
iris = load_iris()
X, y = iris.data, iris.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

print("=== DecisionTreeClassifier 基础用法 ===")
dt = DecisionTreeClassifier(max_depth=3, random_state=42)
dt.fit(X_train, y_train)
tr_acc = accuracy_score(y_train, dt.predict(X_train))
te_acc = accuracy_score(y_test, dt.predict(X_test))
print(f"  max_depth=3  训练准确率={tr_acc:.4f}  测试准确率={te_acc:.4f}")
print(f"  树深度={dt.get_depth()}  叶节点数={dt.get_n_leaves()}")

# ----------------------------------------------------------------------
# 2. 树可视化：plot_tree
# ----------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(14, 6))
plot_tree(dt, feature_names=iris.feature_names,
          class_names=iris.target_names, filled=True, rounded=True, ax=ax,
          fontsize=8)
plt.tight_layout()
plt.savefig(
    "/Users/code/IdeaProjects/agent/study/sklearn-study/"
    "06-trees-ensembles/01-decision-tree-plot.png",
    dpi=120,
)
print("\n图像已保存: 01-decision-tree-plot.png")

# ----------------------------------------------------------------------
# 3. 文本规则导出
# ----------------------------------------------------------------------
print("\n=== 决策树文本规则（export_text）===")
tree_text = export_text(dt, feature_names=list(iris.feature_names))
print(tree_text)

# ----------------------------------------------------------------------
# 4. 特征重要性
# ----------------------------------------------------------------------
print("=== 特征重要性 feature_importances_ ===")
for name, imp in zip(iris.feature_names, dt.feature_importances_):
    print(f"  {name:>25s}: {imp:.4f}")
print(f"  总和 = {dt.feature_importances_.sum():.4f}  (始终为 1.0)")

# 特征重要性条形图
fig, ax = plt.subplots(figsize=(8, 3.5))
sorted_idx = np.argsort(dt.feature_importances_)[::-1]
ax.barh(range(len(sorted_idx)),
        dt.feature_importances_[sorted_idx],
        tick_label=[iris.feature_names[i] for i in sorted_idx],
        color="steelblue")
ax.set_xlabel("feature importance (Gini reduction)")
ax.set_title("Decision Tree Feature Importances (iris)")
ax.invert_yaxis()
plt.tight_layout()
plt.savefig(
    "/Users/code/IdeaProjects/agent/study/sklearn-study/"
    "06-trees-ensembles/01-feature-importance.png",
    dpi=120,
)
print("\n图像已保存: 01-feature-importance.png")

# ----------------------------------------------------------------------
# 5. max_depth 对过拟合的影响
# ----------------------------------------------------------------------
print("\n=== max_depth 对过拟合的影响 ===")
print(f"  {'max_depth':>10s} {'train_acc':>10s} {'test_acc':>10s} {'n_leaves':>9s}")
for depth in [1, 2, 3, 5, 10, None]:
    clf = DecisionTreeClassifier(max_depth=depth, random_state=42)
    clf.fit(X_train, y_train)
    tr = accuracy_score(y_train, clf.predict(X_train))
    te = accuracy_score(y_test, clf.predict(X_test))
    nl = clf.get_n_leaves()
    d_label = str(depth) if depth else "None"
    print(f"  {d_label:>10s} {tr:>10.4f} {te:>10.4f} {nl:>9d}")

# 预期输出:
# === DecisionTreeClassifier 基础用法 ===
#   max_depth=3  训练准确率=0.9810  测试准确率=0.9778
#   树深度=3  叶节点数=5
#
# 图像已保存: 01-decision-tree-plot.png
#
# === 决策树文本规则（export_text）===
# |--- petal length (cm) <= 2.45
# |   |--- class: 0
# |--- petal length (cm) >  2.45
# |   |--- petal width (cm) <= 1.55
# |   |   |--- petal length (cm) <= 4.95
# |   |   |   |--- class: 1
# |   |   |--- petal length (cm) >  4.95
# |   |   |   |--- class: 2
# |   |--- petal width (cm) >  1.55
# |   |   |--- petal width (cm) <= 1.70
# |   |   |   |--- class: 1
# |   |   |--- petal width (cm) >  1.70
# |   |   |   |--- class: 2
#
# === 特征重要性 feature_importances_ ===
#           sepal length (cm): 0.0000
#            sepal width (cm): 0.0000
#           petal length (cm): 0.5509
#            petal width (cm): 0.4491
#   总和 = 1.0000  (始终为 1.0)
#
# 图像已保存: 01-feature-importance.png
#
# === max_depth 对过拟合的影响 ===
#    max_depth  train_acc   test_acc  n_leaves
#            1     0.6667     0.6667         2
#            2     0.9714     0.8889         3
#            3     0.9810     0.9778         5
#            5     1.0000     0.9333         8
#           10     1.0000     0.9333         8
#         None     1.0000     0.9333         8
