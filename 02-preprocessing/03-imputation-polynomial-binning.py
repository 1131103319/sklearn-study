# -*- coding: utf-8 -*-
"""
ch02-3: 缺失值(SimpleImputer/KNNImputer/IterativeImputer)
        + 多项式特征(PolynomialFeatures) + 分箱(KBinsDiscretizer)
重点：sklearn 不接受 NaN，必须先填充；多项式/分箱是特征构造手段。
"""
import numpy as np
from sklearn.experimental import enable_iterative_imputer  # 必须显式 import 才能解锁 IterativeImputer
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from sklearn.preprocessing import PolynomialFeatures, KBinsDiscretizer

np.random.seed(42)

# ──────────────────────────────────────────────
# 1. SimpleImputer：用均值/中位数/众数/常数填充缺失值
# ──────────────────────────────────────────────
X = np.array([
    [1.0, 2.0, np.nan],
    [3.0, np.nan, 4.0],
    [np.nan, 6.0, 5.0],
    [7.0, 8.0, 6.0],
])
si = SimpleImputer(strategy='mean')   # 也可 'median'/'most_frequent'/'constant'
X_si = si.fit_transform(X)
print("=== SimpleImputer (mean) ===")
print("原始:\n", X)
print("填充后:\n", X_si.round(2))
print("各列填充值:", si.statistics_.round(2))

# ──────────────────────────────────────────────
# 2. KNNImputer：用最近邻的值加权填充（利用样本间相似性）
# ──────────────────────────────────────────────
knn_imp = KNNImputer(n_neighbors=2)
X_knn = knn_imp.fit_transform(X)
print("\n=== KNNImputer (n_neighbors=2) ===")
print("填充后:\n", X_knn.round(2))

# ──────────────────────────────────────────────
# 3. IterativeImputer：用其他特征建模预测缺失值（多轮迭代）
#    需先 from sklearn.experimental import enable_iterative_imputer
# ──────────────────────────────────────────────
it_imp = IterativeImputer(random_state=42, max_iter=10)
X_it = it_imp.fit_transform(X)
print("\n=== IterativeImputer ===")
print("填充后:\n", X_it.round(4))

# ──────────────────────────────────────────────
# 4. PolynomialFeatures：生成多项式/交互特征
#    degree=2, include_bias=False → [x1, x2, x1², x1*x2, x2²]
# ──────────────────────────────────────────────
X_feat = np.array([[2.0, 3.0]])
poly = PolynomialFeatures(degree=2, include_bias=False)
X_poly = poly.fit_transform(X_feat)
print("\n=== PolynomialFeatures (degree=2) ===")
print("原始:", X_feat[0])
print("多项式特征:", X_poly[0])
print("特征名:", poly.get_feature_names_out(['x1', 'x2']))

# ──────────────────────────────────────────────
# 5. KBinsDiscretizer：把连续值分成若干个箱（分箱/离散化）
#    strategy='uniform'等宽 / 'quantile'等频 / 'kmeans'聚类
# ──────────────────────────────────────────────
X_cont = np.array([[1.0], [2.0], [3.0], [10.0], [11.0], [12.0]])
kbd = KBinsDiscretizer(n_bins=3, encode='ordinal', strategy='uniform')
X_binned = kbd.fit_transform(X_cont)
print("\n=== KBinsDiscretizer (3 bins, uniform) ===")
print("原始:", X_cont.flatten())
print("分箱后:", X_binned.flatten())
print("箱边界:", kbd.bin_edges_[0].round(2))

# 预期输出:
# === SimpleImputer (mean) ===
# 原始:
#  [[ 1.  2. nan]
#  [ 3. nan  4.]
#  [nan  6.  5.]
#  [ 7.  8.  6.]]
# 填充后:
#  [[1.   2.   5.  ]
#  [3.   5.33 4.  ]
#  [3.67 6.   5.  ]
#  [7.   8.   6.  ]]
# 各列填充值: [3.67 5.33 5.  ]
#
# === KNNImputer (n_neighbors=2) ===
# 填充后:
#  [[1.  2.  4.5]
#  [3.  4.  4. ]
#  [5.  6.  5. ]
#  [7.  8.  6. ]]
#
# === IterativeImputer ===
# 填充后:
#  [[1.     2.     4.9999]
#  [3.     5.3333 4.    ]
#  [4.4286 6.     5.    ]
#  [7.     8.     6.    ]]
#
# === PolynomialFeatures (degree=2) ===
# 原始: [2. 3.]
# 多项式特征: [2. 3. 4. 6. 9.]
# 特征名: ['x1' 'x2' 'x1^2' 'x1 x2' 'x2^2']
#
# === KBinsDiscretizer (3 bins, uniform) ===
# 原始: [ 1.  2.  3. 10. 11. 12.]
# 分箱后: [0. 0. 0. 2. 2. 2.]
# 箱边界: [ 1.    4.67  8.33 12.  ]
