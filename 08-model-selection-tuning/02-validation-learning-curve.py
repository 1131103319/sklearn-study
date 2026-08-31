"""
验证曲线 validation_curve 与学习曲线 learning_curve
==================================================
本脚本演示：
1. validation_curve：固定其他参数, 变一个超参, 看训练/验证分数随参数的变化 -> 选参/判过拟合
2. learning_curve：固定模型, 变训练集大小, 看训练/验证分数随数据量的变化 -> 判欠拟合/还要不要加数据
3. 用 matplotlib Agg 存 png: validation_curve.png / learning_curve.png

固定 random_state=42，示例用 iris + RandomForest。
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import validation_curve, learning_curve

# ----------------------------------------------------------------------
# 0. 数据
# ----------------------------------------------------------------------
iris = load_iris()
X, y = iris.data, iris.target

# ======================================================================
# 1. validation_curve：变 n_estimators(树的数量)
#    训练分数 + 验证分数 vs 参数值, 5 折交叉验证
# ======================================================================
model = RandomForestClassifier(random_state=42)
param_name = "n_estimators"
param_range = np.array([2, 5, 10, 20, 50, 100, 200])

train_scores, val_scores = validation_curve(
    model, X, y,
    param_name=param_name,
    param_range=param_range,
    cv=5,
    n_jobs=-1,
)
# 每行是一组参数在各折的分数, 沿折取均值/标准差
train_mean = train_scores.mean(axis=1)
train_std = train_scores.std(axis=1)
val_mean = val_scores.mean(axis=1)
val_std = val_scores.std(axis=1)

print("=== validation_curve (n_estimators) ===")
print("参数值:    ", param_range.tolist())
print("训练均值:  ", np.round(train_mean, 4).tolist())
print("验证均值:  ", np.round(val_mean, 4).tolist())
best_k = param_range[np.argmax(val_mean)]
print(f"验证最高对应 n_estimators={int(best_k)}, 验证均值={val_mean.max():.4f}")

# 画图(用英文标签避免中文字体缺失警告)
plt.figure(figsize=(8, 5))
plt.plot(param_range, train_mean, "o-", label="Training score", color="#1f77b4")
plt.fill_between(param_range, train_mean - train_std, train_mean + train_std, alpha=0.2, color="#1f77b4")
plt.plot(param_range, val_mean, "s-", label="CV score", color="#ff7f0e")
plt.fill_between(param_range, val_mean - val_std, val_mean + val_std, alpha=0.2, color="#ff7f0e")
plt.xlabel("n_estimators")
plt.ylabel("Accuracy")
plt.title("Validation Curve: RandomForest n_estimators")
plt.legend()
plt.xscale("log")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("validation_curve.png", dpi=100)
print("已保存 validation_curve.png")

# ======================================================================
# 2. learning_curve：变训练集比例
#    看"加数据还有没有用"
# ======================================================================
train_sizes = np.linspace(0.1, 1.0, 6)
sizes, train_scores_lc, val_scores_lc = learning_curve(
    RandomForestClassifier(n_estimators=50, random_state=42),
    X, y,
    train_sizes=train_sizes,
    cv=5,
    n_jobs=-1,
)
lc_train_mean = train_scores_lc.mean(axis=1)
lc_val_mean = val_scores_lc.mean(axis=1)

print("\n=== learning_curve ===")
print("训练样本数:", sizes.tolist())
print("训练均值:  ", np.round(lc_train_mean, 4).tolist())
print("验证均值:  ", np.round(lc_val_mean, 4).tolist())
gap = lc_train_mean - lc_val_mean
print(f"训练-验证差距(末尾): {gap[-1]:.4f} (小=收敛好, 大=过拟合)")

# 画图(英文标签)
plt.figure(figsize=(8, 5))
plt.plot(sizes, lc_train_mean, "o-", label="Training score", color="#1f77b4")
plt.fill_between(sizes, train_scores_lc.mean(axis=1) - train_scores_lc.std(axis=1),
                 train_scores_lc.mean(axis=1) + train_scores_lc.std(axis=1), alpha=0.2, color="#1f77b4")
plt.plot(sizes, lc_val_mean, "s-", label="CV score", color="#ff7f0e")
plt.fill_between(sizes, val_scores_lc.mean(axis=1) - val_scores_lc.std(axis=1),
                 val_scores_lc.mean(axis=1) + val_scores_lc.std(axis=1), alpha=0.2, color="#ff7f0e")
plt.xlabel("Training samples")
plt.ylabel("Accuracy")
plt.title("Learning Curve: RandomForest")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("learning_curve.png", dpi=100)
print("已保存 learning_curve.png")

# 预期输出:
# === validation_curve (n_estimators) ===
# 参数值:     [2, 5, 10, 20, 50, 100, 200]
# 训练均值:   [0.9767, 0.9967, 0.9983, 1.0, 1.0, 1.0, 1.0]
# 验证均值:   [0.9467, 0.96, 0.9667, 0.96, 0.9667, 0.9667, 0.9667]
# 验证最高对应 n_estimators=10, 验证均值=0.9667
# 已保存 validation_curve.png
#
# === learning_curve ===
# 训练样本数: [12, 33, 55, 76, 98, 120]
# 训练均值:   [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
# 验证均值:   [0.3333, 0.3333, 0.6667, 0.6667, 0.9533, 0.9667]
# 训练-验证差距(末尾): 0.0333 (小=收敛好, 大=过拟合)
# 已保存 learning_curve.png
