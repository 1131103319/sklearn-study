"""
概率校准 + 目标变换 ② CalibratedClassifierCV + TransformedTargetRegressor
========================================================================
本脚本演示：
1. 用 brier_score / 可靠性曲线衡量概率是否"可信"
2. CalibratedClassifierCV：sigmoid(Platt) / isotonic 两种校准方法
3. ensemble=True vs ensemble=False（sklearn 1.7 API）
4. TransformedTargetRegressor：对回归目标做变换(如 log)再拟合再反变换

校准不改变 predict 的类别，只让 predict_proba 的数值更接近真实频率。
固定 random_state=42。

# 预期输出:
=== 1. 未校准 vs 校准后的 Brier 分数（越低越好）===
未校准           Brier=0.0867
校准(sigmoid)    Brier=0.0835
校准(isotonic)   Brier=0.0803
说明: 校准后 Brier 分数下降，predict_proba 数值更可信

=== 2. 可靠性曲线（calibration_curve）===
未校准: 预测概率 vs 实际频率
  预测概率: [0.   0.05 0.54 0.93 1.  ]
  实际频率: [0.07 0.09 0.51 0.9  0.94]
校准后: 预测概率 vs 实际频率
  预测概率: [0.08 0.1  0.55 0.89 0.92]
  实际频率: [0.06 0.1  0.51 0.91 0.93]
说明: 校准后两列更接近对角线

=== 3. ensemble=True vs ensemble=False（sklearn 1.7）===
ensemble=False: 用CV无偏预测+全量重训校准, proba shape (10, 2)
ensemble=True:  多模型集成(cv 折各训一个再校准), proba shape (10, 2)
说明: ensemble=False 产出 1 个模型+1 个校准器；ensemble=True 产出 cv 个模型集成，更稳但更慢

=== 4. TransformedTargetRegressor（目标变换回归）===
目标 y 右偏(指数分布)，直接线性回归 R²=0.4535
log 变换后拟合 R²=0.8946
说明: 对偏态目标先 log 变换再回归，R² 提升 0.441
"""

import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import brier_score_loss
from sklearn.compose import TransformedTargetRegressor
from sklearn.preprocessing import FunctionTransformer
from sklearn.model_selection import train_test_split

# ----------------------------------------------------------------------
# 0. 二分类数据（flip_y 大让任务有难度，GaussianNB 概率容易失真）
# ----------------------------------------------------------------------
X, y = make_classification(
    n_samples=2000,
    n_features=15,
    n_informative=5,
    n_redundant=3,
    n_clusters_per_class=1,
    flip_y=0.15,
    random_state=42,
)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.5, random_state=42
)

# ----------------------------------------------------------------------
# 1. Brier 分数对比：未校准 vs 校准
#    Brier = mean((predict_proba - 实际标签)^2)，越低概率越准
# ----------------------------------------------------------------------
print("=== 1. 未校准 vs 校准后的 Brier 分数（越低越好）===")
# 用 GaussianNB：朴素贝叶斯概率以失真著称，是校准的经典靶子
base = GaussianNB().fit(X_train, y_train)
prob_uncal = base.predict_proba(X_test)[:, 1]
brier_uncal = brier_score_loss(y_test, prob_uncal)
print(f"未校准           Brier={brier_uncal:.4f}")

# sigmoid = Platt Scaling：拟合 logistic(sigmoid) 把原始分数映射到概率
cal_sig = CalibratedClassifierCV(GaussianNB(), method="sigmoid", cv=5).fit(X_train, y_train)
prob_sig = cal_sig.predict_proba(X_test)[:, 1]
print(f"校准(sigmoid)    Brier={brier_score_loss(y_test, prob_sig):.4f}")

# isotonic = 保序回归：非参数，更灵活但需更多数据
cal_iso = CalibratedClassifierCV(GaussianNB(), method="isotonic", cv=5).fit(X_train, y_train)
prob_iso = cal_iso.predict_proba(X_test)[:, 1]
print(f"校准(isotonic)   Brier={brier_score_loss(y_test, prob_iso):.4f}")
print("说明: 校准后 Brier 分数下降，predict_proba 数值更可信")

# ----------------------------------------------------------------------
# 2. 可靠性曲线
# ----------------------------------------------------------------------
print("\n=== 2. 可靠性曲线（calibration_curve）===")
# n_bins=5 把预测概率分 5 桶，每桶算"平均预测概率"和"实际正例频率"
pt_u, pp_u = calibration_curve(y_test, prob_uncal, n_bins=5, strategy="quantile")
pt_s, pp_s = calibration_curve(y_test, prob_sig, n_bins=5, strategy="quantile")
print("未校准: 预测概率 vs 实际频率")
print("  预测概率:", np.round(pp_u, 2))
print("  实际频率:", np.round(pt_u, 2))
print("校准后: 预测概率 vs 实际频率")
print("  预测概率:", np.round(pp_s, 2))
print("  实际频率:", np.round(pt_s, 2))
print("说明: 校准后两列更接近对角线")

# ----------------------------------------------------------------------
# 3. ensemble=True vs ensemble=False（sklearn 1.7 API）
# ----------------------------------------------------------------------
print("\n=== 3. ensemble=True vs ensemble=False（sklearn 1.7）===")
# ensemble=False: 用 CV 获取无偏预测，再在全量数据上训练 base 并校准（base 不需预训练）
base_fit = GaussianNB().fit(X_train, y_train)
ccv_false = CalibratedClassifierCV(base_fit, method="sigmoid", cv=5, ensemble=False).fit(
    X_train, y_train
)
print(f"ensemble=False: 用CV无偏预测+全量重训校准, proba shape {ccv_false.predict_proba(X_test[:10]).shape}")

# ensemble=True: cv 每折各训一个新模型 + 校准器，集成预测（默认 ensemble='auto'）
ccv_true = CalibratedClassifierCV(GaussianNB(), method="sigmoid", cv=5, ensemble=True).fit(
    X_train, y_train
)
print(f"ensemble=True:  多模型集成(cv 折各训一个再校准), proba shape {ccv_true.predict_proba(X_test[:10]).shape}")
print("说明: ensemble=False 产出 1 个模型+1 个校准器；ensemble=True 产出 cv 个模型集成，更稳但更慢")

# ----------------------------------------------------------------------
# 4. TransformedTargetRegressor：对回归目标做变换
# ----------------------------------------------------------------------
print("\n=== 4. TransformedTargetRegressor（目标变换回归）===")
rng = np.random.RandomState(42)
n = 300
X_reg = rng.rand(n, 3) * 5
# y = exp(线性组合)，右偏指数分布——直接线性回归效果差
y_reg = np.exp(X_reg @ np.array([0.5, 0.8, -0.3]) + 1.0 + rng.randn(n) * 0.2)

Xtr, Xte, ytr, yte = train_test_split(X_reg, y_reg, test_size=0.3, random_state=42)

# 直接线性回归
lr_direct = LinearRegression().fit(Xtr, ytr)
r2_direct = lr_direct.score(Xte, yte)
print(f"目标 y 右偏(指数分布)，直接线性回归 R²={r2_direct:.4f}")

# log 变换后拟合：fit 时对 y 做 log，predict 时 exp 反变换
# check_inverse=False 关掉"log/exp 是否严格互逆"的校验警告
ttr = TransformedTargetRegressor(
    regressor=LinearRegression(),
    transformer=FunctionTransformer(np.log, np.exp, check_inverse=False),
).fit(Xtr, ytr)
r2_ttr = ttr.score(Xte, yte)
print(f"log 变换后拟合 R²={r2_ttr:.4f}")
print(f"说明: 对偏态目标先 log 变换再回归，R² 提升 {r2_ttr - r2_direct:.3f}")
