# 第 09 章：无监督学习（高级）

> 依赖：ch02（预处理）。前置已掌握 sklearn fit/transform 接口。

## 章节目标

学完本章你应当能：

1. 用 `KMeans` 聚类，用肘部法（inertia 拐点）+ 轮廓系数选 k，用 `silhouette_score` / `adjusted_rand_score` 评估。
2. 用 `PCA` / `TruncatedSVD` 降维，读懂 `explained_variance_ratio_`，用 `TSNE` 做 2D 可视化。
3. 用 `AgglomerativeClustering`（linkage）做层次聚类，用 `DBSCAN` 处理非凸形状并做异常检测（噪声标签 -1）。

## 核心心智模型

```
聚类:
  KMeans              : 凸球簇, 需给 k, 快
  AgglomerativeClustering : 层次合并, linkage 决定合并策略, 无 predict
  DBSCAN              : 密度连通, 自动定簇数, 标噪声(-1)=异常检测, 善处非凸

降维:
  PCA            : 线性, 中心化, 看 explained_variance_ratio, 稠密
  TruncatedSVD   : 线性, 不中心化, 稀疏友好(文本)
  TSNE           : 非线性, 仅可视化, 不保距, 不能当特征

选 k / 评估:
  肘部法(inertia 拐点) + silhouette(峰值) 定 k
  silhouette_score(无标签) / adjusted_rand_score(有标签)
```

## 子主题

| 序号 | 文件 | 主题 |
|------|------|------|
| 01 | [01-kmeans.py](01-kmeans.py) / [01-kmeans.md](01-kmeans.md) | KMeans 聚类与肘部法/inertia + 聚类评估(silhouette_score/adjusted_rand_score) |
| 02 | [02-pca-dimred.py](02-pca-dimred.py) / [02-pca-dimred.md](02-pca-dimred.md) | PCA 降维与 explained_variance_ratio + TruncatedSVD/TSNE 可视化 |
| 03 | [03-agglomerative-dbscan.py](03-agglomerative-dbscan.py) / [03-agglomerative-dbscan.md](03-agglomerative-dbscan.md) | 层次聚类 AgglomerativeClustering(linkage) 与 DBSCAN/异常检测 |

## 学习路径

```
01 KMeans + 肘部法 + 评估指标
        │
        ▼
02 PCA/SVD/TSNE 降维与可视化
        │
        ▼
03 层次聚类 + DBSCAN(非凸/异常检测)
```

## 速查

| 需求 | 用什么 |
|------|--------|
| 凸簇快速聚类 | `KMeans` |
| 选 k | 肘部法(inertia) + `silhouette_score` 峰值 |
| 非凸形状 / 异常检测 | `DBSCAN`(噪声=-1) |
| 层次嵌套结构 | `AgglomerativeClustering`(linkage) |
| 稠密降维 | `PCA`(先 StandardScaler) |
| 稀疏降维(文本) | `TruncatedSVD` |
| 高维可视化 | `TSNE`(仅看不用) |
| 无标签评估 | `silhouette_score` |
| 有标签评估 | `adjusted_rand_score` |

## 关键易错点

- KMeans 对量纲敏感，先 StandardScaler；簇编号≠类别编号，用 ARI 不用 accuracy。
- inertia 随 k 单调下降，不能单独定 k，看拐点。
- 稀疏矩阵不能喂 PCA（中心化破坏稀疏），用 TruncatedSVD。
- TSNE 输出不能当训练特征，只用于可视化。
- DBSCAN 的 eps 敏感，密度不均时考虑 HDBSCAN；`ward` linkage 要求欧氏距离。
