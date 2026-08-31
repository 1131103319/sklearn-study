"""
PCA 降维与 explained_variance_ratio + TruncatedSVD/TSNE 可视化
============================================================
本脚本演示：
1. PCA 在 iris 上降维, 看 explained_variance_ratio_ 各主成分解释方差占比
2. 累计解释方差, 决定保留几个主成分
3. PCA 降到 2 维做散点可视化
4. TruncatedSVD: 不需中心化的稀疏友好降维(用 digits)
5. TSNE: 非线性降维做 2D 可视化(digits 64维 -> 2维), 簇结构更清晰

固定 random_state=42。matplotlib Agg 存 png: pca_variance.png, dimred_scatter.png
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris, load_digits
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.manifold import TSNE

# ======================================================================
# 1. PCA on iris: 解释方差比 + 累计方差
# ======================================================================
iris = load_iris()
X_iris, y_iris = iris.data, iris.target

# PCA 对量纲敏感, 先标准化
X_iris_s = StandardScaler().fit_transform(X_iris)
pca = PCA(random_state=42)
pca.fit(X_iris_s)

evr = pca.explained_variance_ratio_
cum_evr = np.cumsum(evr)
print("=== PCA on iris ===")
print("各主成分解释方差比:", np.round(evr, 4).tolist())
print("累计解释方差比:    ", np.round(cum_evr, 4).tolist())
# 前 2 个主成分累计解释 95.8% 方差
print(f"前2主成分累计解释: {cum_evr[1]*100:.2f}%  -> 降到 2 维几乎不丢信息")

# 画解释方差
plt.figure(figsize=(8, 4))
plt.bar(range(1, len(evr)+1), evr, alpha=0.7, label="individual", color="#1f77b4")
plt.plot(range(1, len(evr)+1), cum_evr, "o-", label="cumulative", color="#ff7f0e")
plt.axhline(0.95, ls="--", color="gray", label="95% threshold")
plt.xlabel("Principal component")
plt.ylabel("Explained variance ratio")
plt.title("PCA Explained Variance (iris)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("pca_variance.png", dpi=100)
print("已保存 pca_variance.png")

# ======================================================================
# 2. PCA 降到 2 维做散点(监督着色)
# ======================================================================
pca2 = PCA(n_components=2, random_state=42)
X_iris_2d = pca2.fit_transform(X_iris_s)
print("\nPCA 降维后形状:", X_iris_2d.shape, " 这 2 维解释方差占比:", round(pca2.explained_variance_ratio_.sum(), 4))

# ======================================================================
# 3. TruncatedSVD on digits: 不中心化, 适合稀疏矩阵
#    digits 是 8x8=64 维, 用 SVD 降到 2 维
# ======================================================================
digits = load_digits()
X_dig, y_dig = digits.data, digits.target
svd = TruncatedSVD(n_components=2, random_state=42)
X_svd_2d = svd.fit_transform(X_dig)
print("\n=== TruncatedSVD on digits ===")
print("降维前:", X_dig.shape, " 降维后:", X_svd_2d.shape)
print(f"解释方差比: {np.round(svd.explained_variance_ratio_, 4).tolist()} 累计={svd.explained_variance_ratio_.sum():.4f}")

# ======================================================================
# 4. TSNE on digits: 非线性 2D 可视化, 簇分离通常比 PCA/SVD 清晰
#    TSNE 不保留全局距离, 只用于可视化, 不能用于下游建模的特征
# ======================================================================
tsne = TSNE(n_components=2, random_state=42, init="pca", perplexity=30)
X_tsne_2d = tsne.fit_transform(X_dig)
print("\n=== TSNE on digits ===")
print("降维前:", X_dig.shape, " 降维后:", X_tsne_2d.shape)
print(f"(TSNE 无 explained_variance_ratio_; KL 散度: {tsne.kl_divergence_:.4f})")

# ======================================================================
# 5. 画三幅散点对比: iris-PCA / digits-SVD / digits-TSNE
# ======================================================================
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

# iris PCA
sc0 = axes[0].scatter(X_iris_2d[:, 0], X_iris_2d[:, 1], c=y_iris, cmap="tab10", s=15, alpha=0.8)
axes[0].set_title("PCA: iris (4D->2D)")
axes[0].set_xlabel("PC1"); axes[0].set_ylabel("PC2")

# digits SVD
axes[1].scatter(X_svd_2d[:, 0], X_svd_2d[:, 1], c=y_dig, cmap="tab10", s=8, alpha=0.6)
axes[1].set_title("TruncatedSVD: digits (64D->2D)")
axes[1].set_xlabel("SVD1"); axes[1].set_ylabel("SVD2")

# digits TSNE
axes[2].scatter(X_tsne_2d[:, 0], X_tsne_2d[:, 1], c=y_dig, cmap="tab10", s=8, alpha=0.6)
axes[2].set_title("TSNE: digits (64D->2D)")
axes[2].set_xlabel("t-SNE dim1"); axes[2].set_ylabel("t-SNE dim2")

fig.tight_layout()
fig.savefig("dimred_scatter.png", dpi=100)
print("\n已保存 dimred_scatter.png")

# 预期输出:
# === PCA on iris ===
# 各主成分解释方差比: [0.7296, 0.2285, 0.0367, 0.0052]
# 累计解释方差比:     [0.7296, 0.9581, 0.9948, 1.0]
# 前2主成分累计解释: 95.81%  -> 降到 2 维几乎不丢信息
# 已保存 pca_variance.png
#
# PCA 降维后形状: (150, 2)  这 2 维解释方差占比: 0.9581
#
# === TruncatedSVD on digits ===
# 降维前: (1797, 64)  降维后: (1797, 2)
# 解释方差比: [0.0287, 0.1489] 累计=0.1776
#
# === TSNE on digits ===
# 降维前: (1797, 64)  降维后: (1797, 2)
# (TSNE 无 explained_variance_ratio_; KL 散度: 0.7529)
#
# 已保存 dimred_scatter.png
