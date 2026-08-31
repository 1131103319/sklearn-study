# 02 PCA 降维与 explained_variance_ratio + TruncatedSVD/TSNE 可视化

> 配对代码：`02-pca-dimred.py`（可运行，输出与 `# 预期输出:` 一致；图片存 `pca_variance.png`、`dimred_scatter.png`）

## 一句话比喻

PCA 像拍照找最佳角度——把高维数据"投影"到信息量最大的几个方向上，前几个方向能解释绝大部分画面（方差）；TruncatedSVD 是不先减均值的版本，对稀疏矩阵友好；TSNE 像把一团揉皱的高维纸重新摊平到桌面，让相似的点聚成一坨，专门用来"看"而不是"算"。

## 定义

- **PCA(n_components=k)**：线性降维。先中心化（减均值），再找方差最大的 k 个正交方向（主成分），把数据投影上去。`explained_variance_ratio_` 是每个主成分解释的方差占总方差的比例，降序排列。
- **TruncatedSVD(n_components=k)**：截断奇异值分解，**不中心化**，直接对原始矩阵分解。适合稀疏矩阵（如 TF-IDF），因为中心化会破坏稀疏性。
- **TSNE(n_components=2)**：非线性降维，把高维近邻关系映射到低维，使相似样本聚拢。**仅用于可视化**，不保留全局距离，不能当特征喂下游模型。

## 为什么需要它

1. **降维降噪**：高维数据常含冗余维度，PCA 把信息压缩到少数主成分，去掉低方差（噪声）方向。
2. **可视化**：人只能看 2D/3D，PCA/SVD/TSNE 把高维降到 2 维画散点，直观看到簇结构。
3. **稀疏矩阵不能中心化**：PCA 要减均值，会把稀疏矩阵变稠密（内存爆炸）。TruncatedSVD 不减均值，保稀疏，是文本特征降维的首选。
4. **决定保留几维**：看 `explained_variance_ratio_` 累计值，保留累计达 95% 的前 k 维，几乎不丢信息。

## 何时用

- 降维加速下游模型 / 去冗余 → PCA（稠密）或 TruncatedSVD（稀疏）。
- 2D 可视化看簇 → 先试 PCA/SVD，簇不分明再试 TSNE。
- 文本 TF-IDF / 稀疏矩阵 → TruncatedSVD（别用 PCA）。
- 永远不要把 TSNE 输出当训练特征——它没保距，每次跑坐标不同，且不能 transform 新数据（需 `fit_transform` 一次性）。

## 逐字拆解

> 对应 `02-pca-dimred.py`。

PCA 要先标准化（量纲敏感）：

```python
X_s = StandardScaler().fit_transform(X_iris)
pca = PCA(random_state=42).fit(X_s)
evr = pca.explained_variance_ratio_   # [0.7296, 0.2285, 0.0367, 0.0052]
cum = np.cumsum(evr)                  # [0.7296, 0.9581, 0.9948, 1.0]
```

iris 4 维：第 1 主成分就解释 73%，前 2 个累计 95.81%——降到 2 维几乎不丢信息。

指定降到 2 维：

```python
pca2 = PCA(n_components=2, random_state=42)
X_2d = pca2.fit_transform(X_s)        # (150, 2)
```

TruncatedSVD（digits 64 维稀疏友好）：

```python
svd = TruncatedSVD(n_components=2, random_state=42)
X_svd = svd.fit_transform(X_dig)      # 不需 StandardScaler
svd.explained_variance_ratio_         # 累计 0.1776, 远低于 iris 因 digits 64 维信息分散
```

TSNE（digits 64→2 可视化）：

```python
tsne = TSNE(n_components=2, random_state=42, init="pca", perplexity=30)
X_tsne = tsne.fit_transform(X_dig)
tsne.kl_divergence_                   # KL 散度, 越小嵌入越好(非方差比)
```

`init="pca"` 用 PCA 初始化比随机初始化更稳定；`perplexity` 控制近邻范围（5-50）。

## 易错点

1. **PCA 不标准化**：PCA 找最大方差方向，大量纲特征方差大就主导主成分。务必先 `StandardScaler`。TruncatedSVD 则一般不标准化（保稀疏）。
2. **用 TSNE 输出当特征**：TSNE 只用于可视化，不保距、不能 transform 新点、坐标随 random_state 变。喂模型用 PCA/SVD。
3. **PCA 降维后解释方差比要重新看**：`PCA(n_components=2).fit(...)` 的 `explained_variance_ratio_` 是这两维各自的占比，不是全集。要看全集先 `PCA()` 全维 fit。
4. **稀疏矩阵传给 PCA 报错**：PCA 内部中心化会触发 densification，稀疏矩阵要报错或爆内存。改用 TruncatedSVD。
5. **TSNE 的 perplexity**：太小（<5）只看极近邻、碎成小簇；太大（>50）糊成一团。通常 5-50，需试。大数据用 `perplexity` 配 `method='barnes_hut'`。
6. **`explained_variance_ratio_` 不解释标签信息**：它只看方差，主成分方向可能恰好是噪声方向，未必利于分类。降维后分类效果可能不升反降。
