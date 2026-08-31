# 01 KMeans 聚类与肘部法/inertia + 聚类评估(silhouette_score/adjusted_rand_score)

> 配对代码：`01-kmeans.py`（可运行，输出与 `# 预期输出:` 一致；图片存 `elbow_silhouette.png`）

## 一句话比喻

KMeans 像在操场上插 k 面旗——每个人走到离自己最近的那面旗下，旗移到这群人的正中央，再让人重新选旗，反复迭代直到旗不再动。inertia 是"每个人到旗下距离的平方和"，肘部法就是看旗数从 1 加到 8 时这个值在哪变缓。

## 定义

- **KMeans(n_clusters=k)**：把样本分成 k 个簇，最小化簇内平方和（inertia）。迭代：分配样本到最近中心 → 中心移到簇均值 → 重复直到收敛。
- **inertia_**：所有样本到其所属簇中心的距离平方和，越小簇越紧凑。但随 k 单调下降（k=n 时为 0），不能单独定 k。
- **肘部法（Elbow）**：画 inertia 随 k 的曲线，找下降明显变缓的"拐点"作为 k。
- **silhouette_score**：`(b-a)/max(a,b)`，a=同簇平均距离，b=最近异簇平均距离。范围 [-1,1]，越大越好，>0.5 结构不错。**不需要真实标签**。
- **adjusted_rand_score**：聚类结果与真实标签的吻合度，0=随机一致，1=完美。**需要真实标签**，且对簇编号排列不敏感。

## 为什么需要它

1. **无标签找结构**：聚类不知道"正确答案"，靠 inertia（紧凑度）和 silhouette（分离度）从数据自身结构评估。
2. **inertia 不能单独定 k**：它随 k 单调下降，必须结合肘部法看拐点，或结合 silhouette 找峰值。
3. **有真实标签时验证**：调参或对比算法时，ARI 给出与真值的客观吻合度，比肉眼看散点可靠。

## 何时用

- 簇近似凸形、各簇规模相近、k 大致已知 → KMeans。
- 选 k：肘部法（看 inertia 拐点）+ 轮廓系数（看峰值）综合判断。
- 评估：无标签用 silhouette；有标签用 ARI。

## 逐字拆解

> 对应 `01-kmeans.py`。

```python
km = KMeans(n_clusters=3, random_state=42, n_init=10)
labels = km.fit_predict(X)          # 直接得到簇标签
km.inertia_                          # 簇内平方和
km.cluster_centers_                  # 簇中心 (3, 4)
```

- `n_init=10`：跑 10 次不同初始中心取最优（sklearn 1.4+ 默认 `n_init='auto'`，显式设 10 保证复现且稳定）。
- `fit_predict` 等价于 `fit` 后 `predict`，一次拿到标签。

评估：

```python
sil = silhouette_score(X, labels)        # 无标签, 看簇结构
ari = adjusted_rand_score(y, labels)     # 有真实标签 y, 看吻合
```

本例 iris k=3：silhouette=0.5528（结构不错），ARI=0.7302（与真实 3 类较吻合，但不完美——iris 的两类有重叠）。

肘部法遍历：

```python
for k in range(1, 9):
    km_k = KMeans(n_clusters=k, ...).fit(X)
    inertias.append(km_k.inertia_)
    sils.append(silhouette_score(X, km_k.labels_) if k >= 2 else nan)
```

注意 silhouette 要求 k≥2（单簇无"异簇"概念）。本例 inertia 在 k=3 处有明显拐点（681→152→78→57，3 之后变缓），与真实类别数一致；但 silhouette 在 k=2 最高（0.681）——因为 iris 有两类很近，合成一簇反而更"分离"。这说明两指标可能给出不同建议，需结合业务判断。

## 易错点

1. **簇编号 ≠ 类别编号**：KMeans 的 label 0/1/2 与真实类别 0/1/2 没有对应关系，不能直接比相等。用 ARI（排列无关）而非 accuracy。
2. **inertia 单调下降**：不能说"inertia 小的 k 更好"，k 越大 inertia 必然越小，到 k=n 时为 0。必须看拐点。
3. **KMeans 假设凸簇**：对环形、月牙形等非凸簇效果差，该用 DBSCAN / 谱聚类。
4. **未标准化**：KMeans 基于欧氏距离，特征量纲不同会让大量纲特征主导。先 `StandardScaler`（本例 iris 量纲接近故省略，实际应做）。
5. **`n_init` 影响**：默认可能只跑一次初始，结果不稳。显式 `n_init=10` 取多次最优，并设 `random_state` 复现。
6. **silhouette 计算贵**：O(n²)，大数据集用 `silhouette_score(..., sample_size=...)` 采样。
