# -*- coding: utf-8 -*-
"""
ch03-2: 回归指标(MSE/MAE/R²) + 交叉验证 cross_val_score/cross_val_predict/cross_validate
重点：交叉验证比单次 train_test_split 更稳健，是模型评估的标配。
"""
import numpy as np
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split, cross_val_score, cross_val_predict, cross_validate
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ──────────────────────────────────────────────
# 准备数据：合成回归数据
# ──────────────────────────────────────────────
X, y = make_regression(n_samples=200, n_features=5, noise=15, random_state=42)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42)

model = LinearRegression()
model.fit(X_tr, y_tr)
y_pred = model.predict(X_te)

# ──────────────────────────────────────────────
# 1. 回归三指标：MSE / MAE / R²
# ──────────────────────────────────────────────
print("=== 回归指标 ===")
mse = mean_squared_error(y_te, y_pred)
mae = mean_absolute_error(y_te, y_pred)
r2 = r2_score(y_te, y_pred)
print(f"MSE  (均方误差, 越小越好): {mse:.2f}")
print(f"MAE  (平均绝对误差, 越小越好): {mae:.2f}")
print(f"R²   (决定系数, 越接近1越好): {r2:.4f}")
print(f"RMSE (MSE开根号, 与y同量纲): {np.sqrt(mse):.2f}")

# ──────────────────────────────────────────────
# 2. cross_val_score：K 折交叉验证，返回每折的分数
#    数据分 K 份，轮流用 1 份测试、K-1 份训练，共 K 个分数
# ──────────────────────────────────────────────
print("\n=== cross_val_score (5折) ===")
scores = cross_val_score(model, X, y, cv=5, scoring='r2')
print("各折 R²:", np.round(scores, 4))
print("平均 R²:", round(scores.mean(), 4), "±", round(scores.std(), 4))

# ──────────────────────────────────────────────
# 3. cross_val_predict：返回每折测试集的预测值（拼成完整预测）
#    用于画图/计算整体指标/ROC 曲线（可用 method='predict_proba' 取概率）
#    但不能用于模型选择（有泄露风险）
# ──────────────────────────────────────────────
print("\n=== cross_val_predict (5折) ===")
y_cv_pred = cross_val_predict(model, X, y, cv=5)
print("预测值 shape:", y_cv_pred.shape)
print("交叉验证 R²:", round(r2_score(y, y_cv_pred), 4))

# ──────────────────────────────────────────────
# 4. cross_validate：同时返回多个指标 + fit/score 时间
#    比 cross_val_score 更全面
# ──────────────────────────────────────────────
print("\n=== cross_validate (多指标) ===")
cv_results = cross_validate(
    model, X, y, cv=5,
    scoring=['r2', 'neg_mean_squared_error', 'neg_mean_absolute_error'],
)
print("返回的键:", list(cv_results.keys()))
print("各折 R²:", np.round(cv_results['test_r2'], 4))
print("各折 MSE(取负还原):", np.round(-cv_results['test_neg_mean_squared_error'], 2))
print("平均拟合时间:", round(cv_results['fit_time'].mean(), 3), "秒")

# 预期输出:
# === 回归指标 ===
# MSE  (均方误差, 越小越好): 184.44
# MAE  (平均绝对误差, 越小越好): 11.18
# R²   (决定系数, 越接近1越好): 0.9766
# RMSE (MSE开根号, 与y同量纲): 13.58
#
# === cross_val_score (5折) ===
# 各折 R²: [0.9803 0.9808 0.9708 0.9757 0.9625]
# 平均 R²: 0.974 ± 0.0068
#
# === cross_val_predict (5折) ===
# 预测值 shape: (200,)
# 交叉验证 R²: 0.975
#
# === cross_validate (多指标) ===
# 返回的键: ['fit_time', 'score_time', 'test_r2', 'test_neg_mean_squared_error', 'test_neg_mean_absolute_error']
# 各折 R²: [0.9803 0.9808 0.9708 0.9757 0.9625]
# 各折 MSE(取负还原): [163.67 223.62 267.82 251.37 270.86]
# 平均拟合时间: 0.0 秒
