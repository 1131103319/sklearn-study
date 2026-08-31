# -*- coding: utf-8 -*-
"""
ch01-2: 数据表示(X/y 二维特征矩阵)与内置数据集(load_iris/digits)
重点：sklearn 用 numpy 二维数组表示数据，X 是 (n_samples, n_features) 矩阵，y 是一维标签。
"""
import numpy as np
from sklearn.datasets import load_iris, load_digits

# ──────────────────────────────────────────────
# 1. 数据表示约定：X 二维、y 一维
#    X: shape = (n_samples, n_features)  → 每行一个样本，每列一个特征
#    y: shape = (n_samples,)             → 一维标签向量
# ──────────────────────────────────────────────

# 合成数据：5 个样本，3 个特征
X = np.array([
    [5.1, 3.5, 1.4],
    [4.9, 3.0, 1.4],
    [6.2, 3.4, 5.4],
    [5.9, 3.0, 5.1],
    [7.0, 3.2, 4.7],
])
y = np.array([0, 0, 2, 2, 1])
print("X shape:", X.shape, "(5 样本 × 3 特征)")
print("y shape:", y.shape, "(5 个标签)")

# 单样本预测时必须保持二维：(1, n_features)，不能传一维
X_one = X[:1]                       # shape=(1,3) ✓
print("\n单样本 X[:1] shape:", X_one.shape)

# ──────────────────────────────────────────────
# 2. 内置数据集 load_iris / load_digits
#    返回 Bunch 对象（类字典），含 data/target/feature_names/target_names 等
# ──────────────────────────────────────────────
iris = load_iris()
print("\n=== iris ===")
print("data shape:", iris.data.shape)            # (150, 4)
print("target shape:", iris.target.shape)         # (150,)
print("feature_names:", iris.feature_names)       # 4 个特征名
print("target_names:", iris.target_names)         # 3 个类别名
print("前 3 行 X:\n", iris.data[:3])
print("前 3 个 y:", iris.target[:3])

digits = load_digits()
print("\n=== digits ===")
print("data shape:", digits.data.shape)           # (1797, 64) → 8×8 像素展平成 64 维
print("target shape:", digits.target.shape)        # (1797,)
print("类别数:", len(np.unique(digits.target)))    # 10 (0-9)
print("像素值范围:", digits.data.min(), "~", digits.data.max())  # 0~16

# ──────────────────────────────────────────────
# 3. Bunch 对象的常用属性
# ──────────────────────────────────────────────
print("\n=== Bunch 常用属性 ===")
print("iris.keys():", list(iris.keys()))
print("iris.data 和 iris['data'] 等价:", np.array_equal(iris.data, iris['data']))
print("iris.DESCR 前 80 字:", iris.DESCR[:80].replace('\n', ' '))

# 预期输出:
# X shape: (5, 3) (5 样本 × 3 特征)
# y shape: (5,) (5 个标签)
#
# 单样本 X[:1] shape: (1, 3)
#
# === iris ===
# data shape: (150, 4)
# target shape: (150,)
# feature_names: ['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)']
# target_names: ['setosa' 'versicolor' 'virginica']
# 前 3 行 X:
#  [[5.1 3.5 1.4 0.2]
#  [4.9 3.  1.4 0.2]
#  [4.7 3.2 1.3 0.2]]
# 前 3 个 y: [0 0 0]
#
# === digits ===
# data shape: (1797, 64)
# target shape: (1797,)
# 类别数: 10
# 像素值范围: 0.0 ~ 16.0
#
# === Bunch 常用属性 ===
# iris.keys(): ['data', 'target', 'frame', 'target_names', 'DESCR', 'feature_names', 'filename', 'data_module']
# iris.data 和 iris['data'] 等价: True
# iris.DESCR 前 80 字: .. _iris_dataset:  Iris plants dataset --------------------  **Data Set Characte
