"""
特征选择 ① 方差阈值 + 单变量选择
================================
本脚本演示（过滤法 / Filter）：
1. VarianceThreshold：按方差砍掉取值几乎不变的列
2. SelectKBest + f_classif：按 ANOVA F 值选 top-k 特征
3. SelectPercentile：按百分位选特征
4. 对比"全特征 vs 选后特征"在 LogisticRegression 上的准确率

合成数据：5 个有用特征 + 2 个近常数列 + 8 个纯噪声列 = 15 特征，120 样本。
样本数少、噪声列多，让"选对了不掉点、噪声多了会掉点"的故事讲得清楚。
固定 random_state=42。

# 预期输出:
=== 原始数据形状 ===
X.shape=(120, 15), 类别分布={0: 66, 1: 54}

=== 1. VarianceThreshold 方差阈值 ===
各列方差: [0.79 1.01 0.89 0.91 1.08 0.   0.   0.89 1.05 0.86 1.08 0.79 1.08 0.96
 1.15]
threshold=0.01 保留列数: 13 (砍掉 2 列)
被砍列索引: [5 6]
说明: 第5/6列方差≈0(近常数)，方差阈值只看 X 不看 y 就能砍掉

=== 2. SelectKBest + f_classif（ANOVA F 值）===
各特征 F 值(降序前5): [36.25 26.15 15.96  8.44  7.32]
各特征 p 值(降序前5): [0.   0.   0.   0.   0.01]
SelectKBest(k=5) 保留列索引: [0 1 2 3 4]
  → 正好选中 5 个有用特征，近常数列和噪声列 F 值极低被剔除

=== 3. SelectPercentile（按百分位）===
SelectPercentile(33%) 保留列数: 5, 索引: [0 1 2 3 4]

=== 4. 全特征 vs 选后特征 准确率对比 ===
全特征(15)            准确率=0.8542
方差阈值(13)           准确率=0.8542
KBest(k=5)         准确率=0.9167
KBest(k=8)         准确率=0.8958
结论: 选对 5 个有用特征反而最准(0.9167)，噪声列多了会干扰线性模型
"""

import numpy as np
from sklearn.feature_selection import (
    VarianceThreshold,
    SelectKBest,
    SelectPercentile,
    f_classif,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

# ----------------------------------------------------------------------
# 0. 合成数据：5 有用 + 2 近常数 + 8 噪声 = 15 特征
#    y 由 5 个有用特征的线性组合 + 阈值决定，让信号集中在 0-4 列
# ----------------------------------------------------------------------
rng = np.random.RandomState(42)
n = 120
# 5 个有用特征
X_useful = rng.randn(n, 5)
# 真实权重，y = (X_useful @ w) > 0
w = np.array([2.0, 1.5, 1.2, -1.0, 0.8])
y = (X_useful @ w + rng.randn(n) * 0.3 > 0).astype(int)
# 2 个近常数列（方差≈0）
X_const = 5.0 + rng.randn(n, 2) * 0.01
# 8 个纯噪声列（与 y 无关）
X_noise = rng.randn(n, 8)
X = np.hstack([X_useful, X_const, X_noise])

# 类别分布手动打印，避免 np.int64 键名
counts = np.bincount(y)
print("=== 原始数据形状 ===")
print(f"X.shape={X.shape}, 类别分布=" + "{" + f"0: {counts[0]}, 1: {counts[1]}" + "}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.4, random_state=42
)

# ----------------------------------------------------------------------
# 1. VarianceThreshold：只看特征本身的方差，不看 y
# ----------------------------------------------------------------------
print("\n=== 1. VarianceThreshold 方差阈值 ===")
variances = np.var(X, axis=0)
print("各列方差:", np.round(variances, 2))

vt = VarianceThreshold(threshold=0.01)
X_vt = vt.fit_transform(X)
print(f"threshold=0.01 保留列数: {X_vt.shape[1]} (砍掉 {X.shape[1] - X_vt.shape[1]} 列)")
print("被砍列索引:", np.where(~vt.get_support())[0])
print("说明: 第5/6列方差≈0(近常数)，方差阈值只看 X 不看 y 就能砍掉")

# ----------------------------------------------------------------------
# 2. SelectKBest + f_classif：ANOVA F 值，看 X 与 y 的相关性
# ----------------------------------------------------------------------
print("\n=== 2. SelectKBest + f_classif（ANOVA F 值）===")
skb = SelectKBest(f_classif, k=5)
X_kbest = skb.fit_transform(X, y)
F_values, p_values = skb.scores_, skb.pvalues_
top5 = np.argsort(F_values)[::-1][:5]
print("各特征 F 值(降序前5):", np.round(F_values[top5], 2))
print("各特征 p 值(降序前5):", np.round(p_values[top5], 2))
print("SelectKBest(k=5) 保留列索引:", np.where(skb.get_support())[0])
print("  → 正好选中 5 个有用特征，近常数列和噪声列 F 值极低被剔除")

# ----------------------------------------------------------------------
# 3. SelectPercentile：按百分位而非固定 k
# ----------------------------------------------------------------------
print("\n=== 3. SelectPercentile（按百分位）===")
sp = SelectPercentile(f_classif, percentile=33)
X_pct = sp.fit_transform(X, y)
print(f"SelectPercentile(33%) 保留列数: {X_pct.shape[1]}, 索引: {np.where(sp.get_support())[0]}")

# ----------------------------------------------------------------------
# 4. 全特征 vs 选后特征 准确率对比
# ----------------------------------------------------------------------
print("\n=== 4. 全特征 vs 选后特征 准确率对比 ===")


def eval_cols(cols_idx, name):
    """用指定列训练 LogisticRegression 并返回测试准确率。"""
    clf = LogisticRegression(max_iter=2000, random_state=42)
    clf.fit(X_train[:, cols_idx], y_train)
    acc = clf.score(X_test[:, cols_idx], y_test)
    print(f"{name:<18} 准确率={acc:.4f}")
    return acc


all_cols = np.arange(X.shape[1])
eval_cols(all_cols, f"全特征({X.shape[1]})")
eval_cols(vt.get_support(), f"方差阈值({X_vt.shape[1]})")
eval_cols(skb.get_support(), "KBest(k=5)")
# k=8（含部分噪声）
skb8 = SelectKBest(f_classif, k=8).fit(X, y)
eval_cols(skb8.get_support(), "KBest(k=8)")
print("结论: 选对 5 个有用特征反而最准(0.9167)，噪声列多了会干扰线性模型")
