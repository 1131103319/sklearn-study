# -*- coding: utf-8 -*-
"""
ch02-1: 标准化(StandardScaler/MinMaxScaler/RobustScaler)与归一化
        + PowerTransformer/QuantileTransformer 分布变换
重点：不同 Scaler 适合不同数据分布，Transformer 也遵循 fit/transform 统一接口。
"""
import numpy as np
from scipy.stats import skew
from sklearn.preprocessing import (
    StandardScaler, MinMaxScaler, RobustScaler, Normalizer,
    PowerTransformer, QuantileTransformer,
)

np.random.seed(42)

# 合成数据：3 列，第 0 列近似正态，第 1 列尺度大，第 2 列偏态
n = 200
col0 = np.random.randn(n)                    # 近似正态
col1 = np.random.randn(n) * 10 + 50          # 大尺度
col2 = np.random.exponential(2, size=n)      # 右偏分布
X = np.column_stack([col0, col1, col2])

# 注入少量异常值
X[0, 0] = 20; X[1, 1] = 300

# ──────────────────────────────────────────────
# 1. StandardScaler（标准化）：z = (x - mean) / std → 均值0、标准差1
#    适合近似正态分布，但对异常值敏感（异常值拉偏均值/标准差）
# ──────────────────────────────────────────────
ss = StandardScaler()
X_ss = ss.fit_transform(X)
print("=== StandardScaler ===")
print("均值(应≈0):", X_ss.mean(axis=0).round(4))
print("标准差(应≈1):", X_ss.std(axis=0).round(4))

# ──────────────────────────────────────────────
# 2. MinMaxScaler（归一化）：z = (x - min) / (max - min) → 压缩到 [0, 1]
#    适合需要固定范围的数据，但异常值会压缩正常数据的动态范围
# ──────────────────────────────────────────────
mms = MinMaxScaler()
X_mms = mms.fit_transform(X)
print("\n=== MinMaxScaler ===")
print("最小值(应=0):", X_mms.min(axis=0).round(4))
print("最大值(应=1):", X_mms.max(axis=0).round(4))

# ──────────────────────────────────────────────
# 3. RobustScaler：z = (x - median) / IQR → 用中位数和四分位距
#    对异常值鲁棒：不受异常值影响统计量，正常数据缩放更合理
# ──────────────────────────────────────────────
rs = RobustScaler()
X_rs = rs.fit_transform(X)
print("\n=== RobustScaler ===")
print("中位数(应≈0):", np.median(X_rs, axis=0).round(4))
print("IQR(四分位距, 应≈1):", np.percentile(X_rs, 75, axis=0).round(4) -
      np.percentile(X_rs, 25, axis=0).round(4))

# ──────────────────────────────────────────────
# 4. Normalizer：按行归一化（L2 范数=1），不是按列！
#    适合文本/图像等"样本方向"需归一化的场景
# ──────────────────────────────────────────────
norm = Normalizer(norm='l2')
X_norm = norm.fit_transform(X[:3])
print("\n=== Normalizer (L2) ===")
print("每行 L2 范数(应=1):", np.sqrt((X_norm**2).sum(axis=1)).round(4))

# ──────────────────────────────────────────────
# 5. PowerTransformer (Yeo-Johnson)：把偏态分布变换为近似正态
#    适合回归、需正态性假设的方法
# ──────────────────────────────────────────────
pt = PowerTransformer(method='yeo-johnson')
X_pt = pt.fit_transform(X)
print("\n=== PowerTransformer ===")
print("原始偏度:", skew(X, axis=0).round(3))
print("变换后偏度(应接近0):", skew(X_pt, axis=0).round(3))

# ──────────────────────────────────────────────
# 6. QuantileTransformer：把数据变换到均匀/正态分布
#    通过排名映射，对异常值完全鲁棒（异常值被压到边界）
# ──────────────────────────────────────────────
qt = QuantileTransformer(n_quantiles=50, output_distribution='normal', random_state=42)
X_qt = qt.fit_transform(X)
print("\n=== QuantileTransformer ===")
print("变换后偏度(应接近0):", skew(X_qt, axis=0).round(3))
print("变换后范围:", X_qt.min(axis=0).round(3), "~", X_qt.max(axis=0).round(3))

# 预期输出:
# === StandardScaler ===
# 均值(应≈0): [ 0. -0. -0.]
# 标准差(应≈1): [1. 1. 1.]
#
# === MinMaxScaler ===
# 最小值(应=0): [0. 0. 0.]
# 最大值(应=1): [1. 1. 1.]
#
# === RobustScaler ===
# 中位数(应≈0): [0. 0. 0.]
# IQR(四分位距, 应≈1): [1. 1. 1.]
#
# === Normalizer (L2) ===
# 每行 L2 范数(应=1): [1. 1. 1.]
#
# === PowerTransformer ===
# 原始偏度: [8.171 9.301 2.834]
# 变换后偏度(应接近0): [-0.008 -0.278  0.109]
#
# === QuantileTransformer ===
# 变换后偏度(应接近0): [ 0.01   0.001 -0.026]
# 变换后范围: [-5.199 -5.199 -5.199] ~ [5.199 5.199 5.199]
