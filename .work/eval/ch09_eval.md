# ch09 无监督学习 验证报告

## 一、章内角色互验

### 1.1 比喻与定义一致性

| 文件 | 比喻 | 定义 | 一致 |
|------|------|------|------|
| 01-kmeans | 操场插 k 面旗，人走到最近旗下，旗移到人群中央，反复迭代 | KMeans 分 k 簇最小化簇内平方和；inertia=距离平方和；肘部法找拐点 | 是 |
| 02-pca-dimred | PCA=拍照找最佳角度(投影到信息量最大方向)；TSNE=揉皱的纸摊平到桌面 | PCA 线性降维看 explained_variance_ratio；SVD 不中心化稀疏友好；TSNE 仅可视化 | 是 |
| 03-agglomerative-dbscan | 层次聚类=家族族谱倒着长(最像两族先合)；DBSCAN=洪水识别岛屿(连通陆地=簇，孤石=噪声) | Agglomerative 自底向上合并(linkage 决定策略)；DBSCAN 密度连通，自动定簇数，标噪声(-1) | 是 |

### 1.2 代码行为/输出与 md 定义对应

- 01: md 称"silhouette=0.5528, ARI=0.7302" → 代码输出 `silhouette_score = 0.5528` `adjusted_rand_score = 0.7302`。一致。
- 01: md 称"inertia 在 k=3 处拐点(681→152→78→57)" → 代码输出 `[681.37, 152.35, 78.85, 57.23, ...]`。一致(整数简写)。
- 01: md 称"silhouette 在 k=2 最高(0.681)" → 代码输出 `轮廓系数最高 k=2 (sil=0.6810)`。一致。
- 01: md 称 silhouette 公式 `(b-a)/max(a,b)`，范围 [-1,1] → 代码注释 `-1~1, 越大越好`。一致。
- 02: md 称"第 1 主成分解释 73%，前 2 个累计 95.81%" → 代码输出 `[0.7296, 0.2285, ...]` `前2主成分累计解释: 95.81%`。一致。
- 02: md 称 SVD "累计 0.1776" → 代码输出 `累计=0.1776`。一致。
- 02: md 称 TSNE KL 散度 → 代码输出 `KL 散度: 0.7529`。一致。
- 03: md 称"KMeans ARI=0.2165, Agglomerative(ward) ARI=0.3698" → 代码输出完全匹配。一致。
- 03: md 称"DBSCAN ARI=0.9671，发现 2 簇+15 噪声点" → 代码输出 `发现簇数=2  噪声点数=15  ARI=0.9671`。一致。
- 03: md 称"average ARI=0.0086 几乎随机" → 代码输出 `linkage=average  ARI=0.0086`。一致。

### 1.3 易错点与代码相关性

全部 6+6+6=18 条易错点均直接对应代码模式(簇编号≠类别编号、inertia 单调下降、KMeans 凸簇假设、未标准化、n_init、silhouette 计算贵、PCA 不标准化、TSNE 当特征、降维后解释方差比、稀疏矩阵报错、perplexity、explained_variance_ratio 不解释标签、eps 敏感、密度不均、Agglomerative 不标噪声、ward 要求欧氏、不能 predict 新点、linkage 差异大)。无无关易错点。

### 1.4 预期输出 vs 实际运行

| 脚本 | 一致 |
|------|------|
| 01-kmeans.py | 是(逐行匹配) |
| 02-pca-dimred.py | 是(逐行匹配) |
| 03-agglomerative-dbscan.py | 是(逐行匹配) |

### 1.5 同章矛盾检查

无矛盾。README 速查表与各子文件定义一致。md 中两指标(肘部法 vs silhouette)可能给出不同 k 的讨论与代码输出一致(k=3 拐点 vs k=2 silhouette 最高)。

## 二、层2答题(两视角)

### 文档视角(仅 .md)

**Q: KMeans 为何需肘部法？silhouette_score 衡量什么？PCA 的 explained_variance_ratio 含义？DBSCAN 比 KMeans 优势？**

- 肘部法: 01-md 明确"inertia_随 k 单调下降(k=n 时为 0)，不能单独定 k""肘部法：画 inertia 随 k 的曲线，找下降明显变缓的拐点"。覆盖 required_fact 1。
- silhouette: 01-md 明确"silhouette_score：(b-a)/max(a,b)，a=同簇平均距离，b=最近异簇平均距离。范围[-1,1]，越大越好"。覆盖 required_fact 2。
- explained_variance_ratio: 02-md 明确"explained_variance_ratio_ 是每个主成分解释的方差占总方差的比例"。覆盖 required_fact 3。
- DBSCAN 优势: 03-md 明确"不需要预设簇数，能发现任意形状的簇并标出异常点""DBSCAN 不用给 k，密度不够的点直接标-1"。覆盖 required_fact 4。

全部 required_facts 覆盖。通过。

### 代码视角(仅 .py)

- 肘部法: 01-py `KMeans(n_clusters=3, ...)` 显示预设 K; 循环 `for k in ks: ... inertias.append(km_k.inertia_)` 收集 inertia; 输出"inertia 在 k=3 附近有明显拐点"。覆盖。
- silhouette: 01-py 注释"silhouette_score: 簇内紧凑 vs 簇间分离(-1~1, 越大越好)" + `sil = silhouette_score(X, labels)`。覆盖。
- explained_variance_ratio: 02-py `evr = pca.explained_variance_ratio_` + `print("各主成分解释方差比:", ...)`。覆盖。
- DBSCAN 优势: 03-py `DBSCAN(eps=0.2, min_samples=8)` 无 K 参数; `n_clusters = len(set(lab_db)) - (1 if -1 in lab_db else 0)` 自动定簇数; `n_noise = int(np.sum(lab_db == -1))` 标噪声; 月牙非凸数据 ARI=0.9671 远超 KMeans 0.2165。覆盖。

全部 required_facts 覆盖。通过。

## 三、修复记录

无修复。ch09 全部脚本输出与预期完全一致，md 与 py 无冲突。

## 四、结论

ch09 通过。比喻/定义/代码/输出/易错点全部一致，两视角答题全部 required_facts 覆盖，无矛盾。
