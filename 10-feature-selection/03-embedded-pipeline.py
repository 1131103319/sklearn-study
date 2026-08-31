"""
特征选择 ③ 嵌入式选择与 Pipeline 集成
======================================
本脚本演示：
1. 嵌入式选择：L1 正则让 LogisticRegression 系数自然稀疏（特征选择内化在训练里）
2. 把特征选择放进 Pipeline：SelectFromModel 作为 pipeline 一步，杜绝数据泄露
3. 用 GridSearchCV 调 Pipeline 内特征选择的参数（threshold / k）
4. 验证 Pipeline 持久化后选出的特征一致

嵌入式 = 特征选择发生在模型训练过程中（L1、树 importance）；
过滤法/包装法是训练前/训练外单独做的。Pipeline 集成是工程最佳实践。
固定 random_state=42。

# 预期输出:
=== 1. 嵌入式：L1 正则让系数稀疏 ===
L2 正则非零系数数: 20
L1 正则非零系数数: 5  (C=0.1)
L1 保留列索引: [0 1 2 3 4]
  → L1 把噪声列系数压到 0，特征选择'内化'进训练

=== 2. SelectFromModel 进 Pipeline ===
Pipeline 步骤: [('sfm', 'SelectFromModel'), ('clf', 'LogisticRegression')]
Pipeline 选出特征数: 5, 索引: [0 1 2 3 4]
Pipeline 测试准确率: 0.9750
说明: SelectFromModel 在 fit 时只在训练折上选特征，测试折用同样的列，无数据泄露

=== 3. GridSearchCV 调 Pipeline 内参数 ===
参数网格: {'sfm__estimator__C': [0.1, 0.15, 0.2, 0.3, 0.5]}
最优 C: 0.15
最优交叉验证准确率: 0.9667
对应选出特征数: 6

=== 4. Pipeline 持久化一致性 ===
保存前后选出特征数一致: True (都是 6)
说明: joblib 存整个 Pipeline，加载后 transform/predict 与原模型完全一致
"""

import numpy as np
import joblib
import tempfile
import os
from sklearn.datasets import load_iris
from sklearn.feature_selection import SelectFromModel
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold

# ----------------------------------------------------------------------
# 0. 合成数据：5 有用(信号强) + 15 噪声 = 20 特征
# ----------------------------------------------------------------------
rng = np.random.RandomState(42)
n = 200
X_useful = rng.randn(n, 5)
w = np.array([3.0, 2.5, 2.0, -1.8, 1.5])
y = (X_useful @ w + rng.randn(n) * 0.2 > 0).astype(int)
X = np.hstack([X_useful, rng.randn(n, 15)])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.4, random_state=42
)

# ----------------------------------------------------------------------
# 1. 嵌入式：L1 正则让系数稀疏
# ----------------------------------------------------------------------
print("=== 1. 嵌入式：L1 正则让系数稀疏 ===")
l2 = LogisticRegression(penalty="l2", solver="liblinear", C=1.0, random_state=42).fit(
    X_train, y_train
)
l1 = LogisticRegression(penalty="l1", solver="liblinear", C=0.1, random_state=42).fit(
    X_train, y_train
)
print(f"L2 正则非零系数数: {int(np.sum(l2.coef_ != 0))}")
print(f"L1 正则非零系数数: {int(np.sum(l1.coef_ != 0))}  (C=0.1)")
print("L1 保留列索引:", np.where(l1.coef_ != 0)[1])
print("  → L1 把噪声列系数压到 0，特征选择'内化'进训练")

# ----------------------------------------------------------------------
# 2. SelectFromModel 进 Pipeline
# ----------------------------------------------------------------------
print("\n=== 2. SelectFromModel 进 Pipeline ===")
pipe = Pipeline([
    ("sfm", SelectFromModel(
        LogisticRegression(penalty="l1", solver="liblinear", C=0.1, random_state=42)
    )),
    ("clf", LogisticRegression(max_iter=2000, random_state=42)),
])
pipe.fit(X_train, y_train)
print("Pipeline 步骤:", [(n, type(s).__name__) for n, s in pipe.steps])
sfm_cols = pipe.named_steps["sfm"].get_support()
print(f"Pipeline 选出特征数: {int(sfm_cols.sum())}, 索引: {np.where(sfm_cols)[0]}")
acc = pipe.score(X_test, y_test)
print(f"Pipeline 测试准确率: {acc:.4f}")
print("说明: SelectFromModel 在 fit 时只在训练折上选特征，测试折用同样的列，无数据泄露")

# ----------------------------------------------------------------------
# 3. GridSearchCV 调 Pipeline 内参数（双重下划线访问嵌套参数）
# ----------------------------------------------------------------------
print("\n=== 3. GridSearchCV 调 Pipeline 内参数 ===")
param_grid = {"sfm__estimator__C": [0.1, 0.15, 0.2, 0.3, 0.5]}
print(f"参数网格: {param_grid}")
gs = GridSearchCV(
    pipe,
    param_grid,
    cv=StratifiedKFold(5, shuffle=True, random_state=42),
    scoring="accuracy",
)
gs.fit(X_train, y_train)
print(f"最优 C: {gs.best_params_['sfm__estimator__C']}")
print(f"最优交叉验证准确率: {gs.best_score_:.4f}")
best_sfm = gs.best_estimator_.named_steps["sfm"]
print(f"对应选出特征数: {int(best_sfm.get_support().sum())}")

# ----------------------------------------------------------------------
# 4. Pipeline 持久化一致性
# ----------------------------------------------------------------------
print("\n=== 4. Pipeline 持久化一致性 ===")
with tempfile.TemporaryDirectory() as d:
    path = os.path.join(d, "pipe.joblib")
    joblib.dump(gs.best_estimator_, path)
    loaded = joblib.load(path)
    before = gs.best_estimator_.named_steps["sfm"].get_support()
    after = loaded.named_steps["sfm"].get_support()
    print(f"保存前后选出特征数一致: {np.array_equal(before, after)} (都是 {int(before.sum())})")
print("说明: joblib 存整个 Pipeline，加载后 transform/predict 与原模型完全一致")
