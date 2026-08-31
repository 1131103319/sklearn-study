"""
KMeans 聚类与肘部法/inertia + 聚类评估(silhouette_score/adjusted_rand_score)
========================================================================
本脚本演示：
1. KMeans 在 iris(去掉标签) 上聚类, 固定 random_state=42
2. 肘部法: inertia(簇内平方和) 随 k 变化, 找"拐点"
3. 聚类评估指标:
   - silhouette_score: 簇内紧凑 vs 簇间分离 (-1~1, 越大越好), 不需要真实标签
   - adjusted_rand_score: 与真实标签的吻合度 (0=随机, 1=完美), 需要真实标签
4. matplotlib Agg 存 png: elbow_silhouette.png

固定 random_state=42，示例用 iris。
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score

# ----------------------------------------------------------------------
# 0. 数据: 用 iris 的 4 个特征做聚类(假装不知道标签), 但保留 y 用于 ARI 评估
# ----------------------------------------------------------------------
iris = load_iris()
X, y = iris.data, iris.target
print("数据形状:", X.shape, " 真实类别数:", len(np.unique(y)))

# ----------------------------------------------------------------------
# 1. 用真实类别数 k=3 训练一次 KMeans
# ----------------------------------------------------------------------
km = KMeans(n_clusters=3, random_state=42, n_init=10)
labels = km.fit_predict(X)
print(f"\n[k=3] inertia(簇内平方和) = {km.inertia_:.2f}")
print(f"[k=3] 聚类中心形状 = {km.cluster_centers_.shape}")
print(f"[k=3] 各簇样本数 = {np.bincount(labels)}")

# 与真实标签比(注意: 簇编号和类别编号不一定对应, ARI 不受标签排列影响)
ari = adjusted_rand_score(y, labels)
sil = silhouette_score(X, labels)
print(f"[k=3] silhouette_score = {sil:.4f}  (越大越好, >0.5 结构不错)")
print(f"[k=3] adjusted_rand_score = {ari:.4f}  (与真实标签吻合度, 1=完美)")

# ----------------------------------------------------------------------
# 2. 肘部法 + 轮廓系数: 遍历 k=1..8, 看 inertia 和 silhouette 的拐点
#    inertia 单调下降, 找下降变缓的"肘部"; silhouette 找最大值
# ----------------------------------------------------------------------
ks = range(1, 9)
inertias = []
sils = []
for k in ks:
    km_k = KMeans(n_clusters=k, random_state=42, n_init=10)
    lab = km_k.fit_predict(X)
    inertias.append(km_k.inertia_)
    sils.append(silhouette_score(X, lab) if k >= 2 else np.nan)

print("\n=== 肘部法 / 轮廓系数 ===")
print("k:        ", list(ks))
print("inertia:  ", [round(v, 2) for v in inertias])
print("silhouette:", [round(v, 4) if not np.isnan(v) else "nan" for v in sils])

best_sil_k = ks[np.nanargmax(sils)]
print(f"\n轮廓系数最高 k={best_sil_k} (sil={np.nanmax(sils):.4f})")
print(f"inertia 在 k=3 附近有明显拐点(真实类别数=3)")

# ----------------------------------------------------------------------
# 3. 画双轴图: inertia(肘部) + silhouette
# ----------------------------------------------------------------------
fig, ax1 = plt.subplots(figsize=(8, 5))
ax1.plot(list(ks), inertias, "o-", color="#1f77b4", label="inertia")
ax1.set_xlabel("k (n_clusters)")
ax1.set_ylabel("inertia (lower=better)", color="#1f77b4")
ax1.tick_params(axis="y", labelcolor="#1f77b4")

ax2 = ax1.twinx()
ax2.plot(list(ks), sils, "s-", color="#ff7f0e", label="silhouette")
ax2.set_ylabel("silhouette (higher=better)", color="#ff7f0e")
ax2.tick_params(axis="y", labelcolor="#ff7f0e")

plt.title("Elbow & Silhouette: KMeans on iris")
fig.tight_layout()
fig.savefig("elbow_silhouette.png", dpi=100)
print("已保存 elbow_silhouette.png")

# 预期输出:
# 数据形状: (150, 4)  真实类别数: 3
#
# [k=3] inertia(簇内平方和) = 78.85
# [k=3] 聚类中心形状 = (3, 4)
# [k=3] 各簇样本数 = [62 50 38]
# [k=3] silhouette_score = 0.5528  (越大越好, >0.5 结构不错)
# [k=3] adjusted_rand_score = 0.7302  (与真实标签吻合度, 1=完美)
#
# === 肘部法 / 轮廓系数 ===
# k:         [1, 2, 3, 4, 5, 6, 7, 8]
# inertia:   [681.37, 152.35, 78.85, 57.23, 46.46, 39.04, 34.31, 30.13]
# silhouette: ['nan', 0.681, 0.5528, 0.4981, 0.4912, 0.3648, 0.3543, 0.3487]
#
# 轮廓系数最高 k=2 (sil=0.6810)
# inertia 在 k=3 附近有明显拐点(真实类别数=3)
# 已保存 elbow_silhouette.png
