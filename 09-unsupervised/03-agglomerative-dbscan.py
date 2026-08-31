"""
层次聚类 AgglomerativeClustering(linkage) 与 DBSCAN/异常检测
==========================================================
本脚本演示：
1. AgglomerativeClustering: 自底向上合并, 对比 ward/average/complete 三种 linkage
2. DBSCAN: 基于密度, 自动发现簇数, 能标出噪声点(-1) -> 异常检测
3. 用合成数据(月牙+圆环+离群点)展示三种算法对非凸形状的表现差异
4. 评估: 有真实标签时用 adjusted_rand_score 对比
5. matplotlib Agg 存 png: clustering_compare.png

固定 random_state=42。
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

# ----------------------------------------------------------------------
# 0. 合成数据: 两弯月牙(非凸) + 少量离群点
# ----------------------------------------------------------------------
rng = np.random.default_rng(42)
X_moons, y_moons = make_moons(n_samples=300, noise=0.08, random_state=42)
outliers = rng.uniform(low=[-1.8, -1.2], high=[2.5, 1.8], size=(20, 2))
X = np.vstack([X_moons, outliers])
y_true = np.concatenate([y_moons, np.full(20, -1)])   # 离群点真实标签设 -1
print("数据形状:", X.shape, " (300 月牙 + 20 离群), 真实簇数=2")

# ----------------------------------------------------------------------
# 1. AgglomerativeClustering: 三种 linkage
#    ward: 最小化簇内方差增量(要求欧氏距离, 倾向等大球簇)
#    average: 平均距离, 介于之间
#    complete: 最大距离(最远两点), 倾向紧凑球簇
# ----------------------------------------------------------------------
print("\n=== AgglomerativeClustering (n_clusters=2) ===")
for linkage in ["ward", "average", "complete"]:
    ac = AgglomerativeClustering(n_clusters=2, linkage=linkage)
    lab = ac.fit_predict(X)
    # 离群点会被并入某簇, 所以 ARI 不高(层次聚类不区分噪声)
    ari = adjusted_rand_score(y_true, lab)
    sil = silhouette_score(X, lab) if len(set(lab)) > 1 else np.nan
    print(f"  linkage={linkage:8s}  ARI={ari:.4f}  silhouette={sil:.4f}")

# ----------------------------------------------------------------------
# 2. KMeans 对比: 假设凸簇, 月牙切不开
# ----------------------------------------------------------------------
km = KMeans(n_clusters=2, random_state=42, n_init=10)
lab_km = km.fit_predict(X)
ari_km = adjusted_rand_score(y_true, lab_km)
print(f"\n[KMeans]      ARI={ari_km:.4f}  (月牙非凸, KMeans 切不好)")

# ----------------------------------------------------------------------
# 3. DBSCAN: 基于密度, 自动定簇数 + 标噪声(-1)
#    eps=邻域半径, min_samples=成核心点所需邻居数
#    噪声点标签=-1, 可当作异常检测的输出
# ----------------------------------------------------------------------
db = DBSCAN(eps=0.2, min_samples=8)
lab_db = db.fit_predict(X)
n_clusters = len(set(lab_db)) - (1 if -1 in lab_db else 0)
n_noise = int(np.sum(lab_db == -1))
# 评估: 把噪声点也算一类 vs 真实
ari_db = adjusted_rand_score(y_true, lab_db)
print(f"\n=== DBSCAN (eps=0.2, min_samples=8) ===")
print(f"  发现簇数={n_clusters}  噪声点数={n_noise}  ARI={ari_db:.4f}")
print(f"  DBSCAN 把离群点标为噪声(-1), 可直接用于异常检测")

# ----------------------------------------------------------------------
# 4. 画四宫格对比: 真实 / KMeans / Agglomerative(ward) / DBSCAN
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 4, figsize=(18, 4.2))

def scatter(ax, X, lab, title):
    # 噪声点(-1)画黑色 x
    mask_noise = lab == -1
    mask_core = ~mask_noise
    ax.scatter(X[mask_core, 0], X[mask_core, 1], c=lab[mask_core], cmap="tab10", s=15, alpha=0.8)
    if mask_noise.any():
        ax.scatter(X[mask_noise, 0], X[mask_noise, 1], c="black", marker="x", s=30, label="noise")
        ax.legend(fontsize=8)
    ax.set_title(title); ax.set_xticks([]); ax.set_yticks([])

scatter(axes[0], X, y_true, f"True (ARI=1.0)")
scatter(axes[1], X, lab_km, f"KMeans (ARI={ari_km:.2f})")
scatter(axes[2], X, AgglomerativeClustering(n_clusters=2, linkage="ward").fit_predict(X),
        "Agglom(ward)")
scatter(axes[3], X, lab_db, f"DBSCAN (ARI={ari_db:.2f})")

fig.tight_layout()
fig.savefig("clustering_compare.png", dpi=100)
print("\n已保存 clustering_compare.png")

# 预期输出:
# 数据形状: (320, 2)  (300 月牙 + 20 离群), 真实簇数=2
#
# === AgglomerativeClustering (n_clusters=2) ===
#   linkage=ward      ARI=0.3698  silhouette=0.4244
#   linkage=average   ARI=0.0086  silhouette=0.3996
#   linkage=complete  ARI=0.2324  silhouette=0.4247
#
# [KMeans]      ARI=0.2165  (月牙非凸, KMeans 切不好)
#
# === DBSCAN (eps=0.2, min_samples=8) ===
#   发现簇数=2  噪声点数=15  ARI=0.9671
#   DBSCAN 把离群点标为噪声(-1), 可直接用于异常检测
#
# 已保存 clustering_compare.png
