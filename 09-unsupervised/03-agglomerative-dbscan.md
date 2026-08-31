# 03 层次聚类 AgglomerativeClustering(linkage) 与 DBSCAN/异常检测

> 配对代码：`03-agglomerative-dbscan.py`（可运行，输出与 `# 预期输出:` 一致；图片存 `clustering_compare.png`）

## 一句话比喻

层次聚类像家族族谱倒着长——一开始每个人自成一族，最像的两族先合体，越合越大，最后用"剪刀"在某一高度剪断得到 k 个族；DBSCAN 像洪水识别岛屿——水位（eps）以下的连通陆地算一个岛，水面上的孤石既不够大也不连陆地，就是噪声（异常点）。

## 定义

- **AgglomerativeClustering(n_clusters=k, linkage=...)**：自底向上的凝聚层次聚类。初始每点一簇，反复合并"最相似"两簇直到剩 k 簇。`linkage` 决定"相似"怎么算：
  - `ward`：合并使簇内方差增量最小（要求欧氏距离，倾向等大球簇）
  - `average`：两簇所有点对的平均距离
  - `complete`：两簇最远两点距离（倾向紧凑球簇）
  - `single`：两簇最近两点距离（能处理非凸，但易链式合并）
- **DBSCAN(eps, min_samples)**：基于密度的聚类。一个点 eps 邻域内至少 `min_samples` 个点则为核心点，核心点连通成簇；非核心又不在任何核心邻域内 → 噪声（标签 -1）。**不需要预设簇数**，能发现任意形状的簇并标出异常点。

## 为什么需要它

1. **非凸形状**：KMeans 只能切凸球簇，月牙、圆环切不开。DBSCAN 按密度连通，能识别任意形状；层次聚类的 `single/average` linkage 也能一定程度处理非凸。
2. **自动定簇数 + 异常检测**：DBSCAN 不用给 k，密度不够的点直接标 -1，天然就是异常检测输出——比 KMeans（必须给 k、强塞每个点入簇）更适合找离群点。
3. **层次结构可解释**：层次聚类能画出树状图（dendrogram），看出簇的嵌套关系，适合想理解"哪些簇先合并"的场景。

## 何时用

- 簇形状不规则、想自动发现簇数、同时要做异常检测 → DBSCAN。
- 想看簇的层次嵌套关系、簇数大致已知 → AgglomerativeClustering。
- 簇近似凸球、规模相近、k 已知 → KMeans（更快）。
- 离群点检测专用：DBSCAN 的 -1 标签，或 IsolationForest / LocalOutlierFactor。

## 逐字拆解

> 对应 `03-agglomerative-dbscan.py`。

合成月牙 + 离群点数据，三种算法对比 ARI：

```python
# 层次聚类, 切换 linkage
ac = AgglomerativeClustering(n_clusters=2, linkage="ward")
lab = ac.fit_predict(X)

# DBSCAN
db = DBSCAN(eps=0.2, min_samples=8)
lab_db = db.fit_predict(X)
n_clusters = len(set(lab_db)) - (1 if -1 in lab_db else 0)   # 去掉噪声算簇数
n_noise = int(np.sum(lab_db == -1))
```

本例结果（月牙非凸 + 离群点）：
- KMeans ARI=0.2165、Agglomerative(ward) ARI=0.3698——都把月牙按位置横切，效果差。
- DBSCAN ARI=0.9671，发现 2 簇 + 15 个噪声点——密度连通正确还原两弯月牙，并把离群点标 -1。

可见 DBSCAN 对非凸形状 + 异常点场景明显占优。

异常检测用法：

```python
anomaly_mask = lab_db == -1   # True 即异常点
```

直接取 -1 标签作为异常点，无需训练单独的检测器。

## 易错点

1. **DBSCAN 的 eps 敏感**：eps 太小大量点变噪声，太大所有点成一簇。需用 k-距离图或网格试。sklearn 1.3+ 可设 `eps="auto"` 辅助。
2. **DBSCAN 对密度不均敏感**：簇间密度差异大时，一个 eps 难兼顾，有的簇被吞有的全变噪声。这种情况用 HDBSCAN。
3. **AgglomerativeClustering 不标噪声**：它把每个点强塞入某簇，离群点被并入最近簇，不像 DBSCAN 能单独标出。做异常检测要用 DBSCAN/IsolationForest。
4. **`ward` 要求欧氏距离**：`linkage='ward'` 不能配 `affinity='manhattan'` 等非欧距离，会报错。其他 linkage 可配任意距离。
5. **层次聚类不能 predict 新点**：`AgglomerativeClustering` 没有 `predict` 方法，新数据要重跑 `fit`。要预测新点用 KMeans/DBSCAN（DBSCAN 也无 predict，需 `fit_predict` 一次性）。
6. **linkage 结果差异大**：同一数据不同 linkage 结果可能天差地别（本例 average ARI=0.0086 几乎随机），务必按数据形状选 linkage，并多试几种对比。
