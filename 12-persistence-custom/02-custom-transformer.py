"""
自定义 Transformer ② BaseEstimator + TransformerMixin
=====================================================
本脚本演示：
1. 继承 BaseEstimator + TransformerMixin 自定义 Transformer
2. 实现 fit/transform，并支持 get_params/set_params（来自 BaseEstimator）
3. 自定义 Transformer 进 Pipeline 与 sklearn 内置组件混用
4. 用 GridSearchCV 调自定义 Transformer 的参数
5. 自定义 Transformer 的"无状态"vs"有状态"两种模式

规则：自定义 Transformer 必须遵循 sklearn 接口约定：
- __init__ 只做参数赋值，不做计算（克隆安全）
- fit 返回 self
- transform 不改状态
- 参数名与属性名一致（get_params 靠此反射）
固定 random_state=42。

# 预期输出:
=== 1. 无状态 Transformer：ClipOutlier（裁剪离群值）===
原始前5行: [[ 1.5 -0.2]
 [ 2.8  0.5]
 [-0.3  3.9]
 [ 0.1 -0.1]
 [ 5.   0.2]]
裁剪后(clip=3.0)前5行: [[ 1.5 -0.2]
 [ 2.8  0.5]
 [-0.3  3. ]
 [ 0.1 -0.1]
 [ 3.   0.2]]
说明: 无状态 Transformer 的 fit 什么都不做，transform 直接裁剪

=== 2. 有状态 Transformer：OutlierCounter（fit 学阈值，transform 标记）===
训练集学到的各列均值: [-0.14 -0.07]
训练集学到的各列标准差: [0.83 0.97]
阈值(均值±2σ): [[-1.79  1.52]
 [-2.02  1.88]]
新数据被标记为离群点的个数(每行): [0 1 0 2 1]
说明: 有状态 Transformer 的 fit 从训练集学统计量，transform 用学到的阈值标记

=== 3. 自定义 Transformer 进 Pipeline ===
Pipeline 步骤: [('clip', 'ClipOutlier'), ('scaler', 'StandardScaler'), ('clf', 'LogisticRegression')]
Pipeline 测试准确率: 0.9833

=== 4. GridSearchCV 调自定义参数 ===
参数网格: {'clip__clip': [1.0, 2.0, 3.0, 5.0]}
最优 clip: 5.0
最优交叉验证准确率: 0.9444

=== 5. get_params/set_params 来自 BaseEstimator ===
ClipOutlier(clip=2.5) 的 params: {'clip': 2.5}
clone 后: ClipOutlier(clip=2.5)
说明: 继承 BaseEstimator + __init__ 只赋值，自动获得 get_params/set_params/clone
"""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold


# ----------------------------------------------------------------------
# 1. 无状态 Transformer：裁剪离群值
#    fit 不学任何东西，transform 按 clip 裁剪
# ----------------------------------------------------------------------
class ClipOutlier(BaseEstimator, TransformerMixin):
    """把超出 ±clip 范围的值裁剪到 ±clip。无状态。"""

    def __init__(self, clip=3.0):
        self.clip = clip

    def fit(self, X, y=None):
        # 无状态：fit 什么都不做，直接返回 self
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float).copy()
        return np.clip(X, -self.clip, self.clip)


# ----------------------------------------------------------------------
# 2. 有状态 Transformer：学训练集各列均值/标准差，transform 标记离群点
# ----------------------------------------------------------------------
class OutlierCounter(BaseEstimator, TransformerMixin):
    """fit 学各列 mean/std，transform 输出每行离群点个数（|x-mean|>n_sigma*std）。"""

    def __init__(self, n_sigma=2.0):
        self.n_sigma = n_sigma

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        self.lower_ = self.mean_ - self.n_sigma * self.std_
        self.upper_ = self.mean_ + self.n_sigma * self.std_
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        is_outlier = (X < self.lower_) | (X > self.upper_)
        return is_outlier.sum(axis=1).reshape(-1, 1)


# ----------------------------------------------------------------------
# 演示
# ----------------------------------------------------------------------
rng = np.random.RandomState(42)
X_demo = np.column_stack([
    [1.5, 2.8, -0.3, 0.1, 5.0, -4.0, 0.5, 1.2],   # 含离群 5.0, -4.0
    [-0.2, 0.5, 3.9, -0.1, 0.2, 0.0, -0.5, 4.5],  # 含离群 3.9, 4.5
])
print("=== 1. 无状态 Transformer：ClipOutlier（裁剪离群值）===")
print(f"原始前5行: {np.round(X_demo[:5], 2)}")
clipper = ClipOutlier(clip=3.0)
X_clipped = clipper.fit_transform(X_demo)
print(f"裁剪后(clip=3.0)前5行: {np.round(X_clipped[:5], 2)}")
print("说明: 无状态 Transformer 的 fit 什么都不做，transform 直接裁剪")

print("\n=== 2. 有状态 Transformer：OutlierCounter（fit 学阈值，transform 标记）===")
oc = OutlierCounter(n_sigma=2.0)
X_train_demo = rng.randn(50, 2)
oc.fit(X_train_demo)
print(f"训练集学到的各列均值: {np.round(oc.mean_, 2)}")
print(f"训练集学到的各列标准差: {np.round(oc.std_, 2)}")
print(f"阈值(均值±2σ): {np.round(np.column_stack([oc.lower_, oc.upper_]), 2)}")
X_new = np.array([[0.0, 0.0], [5.0, 0.0], [0.5, 0.5], [6.0, 5.0], [0.0, 4.0]])
counts = oc.transform(X_new)
print(f"新数据被标记为离群点的个数(每行): {counts.ravel()}")
print("说明: 有状态 Transformer 的 fit 从训练集学统计量，transform 用学到的阈值标记")

# ----------------------------------------------------------------------
# 3. 自定义 Transformer 进 Pipeline
# ----------------------------------------------------------------------
print("\n=== 3. 自定义 Transformer 进 Pipeline ===")
iris = load_iris()
X, y = iris.data, iris.target
# 注入离群值让 ClipOutlier 有用武之地
X_noisy = X.copy()
X_noisy[0, 0] = 50.0
X_noisy[1, 2] = -30.0
X_train, X_test, y_train, y_test = train_test_split(
    X_noisy, y, test_size=0.4, random_state=42
)

pipe = Pipeline([
    ("clip", ClipOutlier(clip=3.0)),
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(max_iter=2000, random_state=42)),
])
pipe.fit(X_train, y_train)
print(
    "Pipeline 步骤:",
    [(n, type(s).__name__) for n, s in pipe.steps],
)
print(f"Pipeline 测试准确率: {pipe.score(X_test, y_test):.4f}")

# ----------------------------------------------------------------------
# 4. GridSearchCV 调自定义参数
# ----------------------------------------------------------------------
print("\n=== 4. GridSearchCV 调自定义参数 ===")
param_grid = {"clip__clip": [1.0, 2.0, 3.0, 5.0]}
print(f"参数网格: {param_grid}")
gs = GridSearchCV(
    pipe,
    param_grid,
    cv=StratifiedKFold(5, shuffle=True, random_state=42),
    scoring="accuracy",
)
gs.fit(X_train, y_train)
print(f"最优 clip: {gs.best_params_['clip__clip']}")
print(f"最优交叉验证准确率: {gs.best_score_:.4f}")

# ----------------------------------------------------------------------
# 5. get_params/set_params 来自 BaseEstimator
# ----------------------------------------------------------------------
print("\n=== 5. get_params/set_params 来自 BaseEstimator ===")
c = ClipOutlier(clip=2.5)
print(f"ClipOutlier(clip=2.5) 的 params: {c.get_params()}")
c2 = clone(c)
print(f"clone 后: {c2}")
print("说明: 继承 BaseEstimator + __init__ 只赋值，自动获得 get_params/set_params/clone")
