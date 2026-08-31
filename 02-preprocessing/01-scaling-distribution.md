# 标准化、归一化与分布变换

## 一句话比喻
不同特征的量纲就像"身高用厘米、体重用吨"——直接喂给模型，体重几乎不起作用。Scaler 就是把所有特征拉到同一把尺子上，让模型公平对待每一列。

## 定义
- **标准化（Standardization）**：按列把特征变换到均值 0、标准差 1（StandardScaler）。
- **归一化（Min-Max Scaling）**：按列把特征压缩到 [0, 1] 区间（MinMaxScaler）。
  - ⚠️ 易混：sklearn 的 `Normalizer` 也叫"归一化"，但它是按**行**缩放（L2 范数=1），方向与上面两个完全不同，见下文。
- **分布变换**：把偏态分布变换为近似正态分布，改善模型假设。

## 为什么需要它
- 基于距离的算法（SVM、KNN、KMeans）对量纲敏感：大量纲特征会主导距离。
- 梯度下降类算法（逻辑回归、神经网络）标准化后收敛更快。
- 线性模型标准化后系数可比较重要性。

## 何时用
| Scaler | 适用场景 | 对异常值 |
|--------|---------|---------|
| StandardScaler | 近似正态分布，大多数默认选择 | 敏感 |
| MinMaxScaler | 需要固定 [0,1] 范围（如图像） | 极敏感 |
| RobustScaler | 数据含异常值 | 鲁棒 |
| Normalizer | 文本/图像按样本归一化 | — |
| PowerTransformer | 偏态→正态，回归任务 | 较鲁棒 |
| QuantileTransformer | 任意分布→正态/均匀，强鲁棒 | 完全鲁棒 |

## 逐字拆解

### StandardScaler / MinMaxScaler / RobustScaler
```python
StandardScaler()    # z = (x - mean) / std         → 均值0, 标准差1
MinMaxScaler()      # z = (x - min) / (max - min)  → [0, 1]
RobustScaler()      # z = (x - median) / IQR       → 中位数0, IQR=1
```
三者都是**按列**计算统计量、按列变换。`fit` 学统计量，`transform` 应用变换。

### Normalizer（注意方向！）
```python
Normalizer(norm='l2')  # 按行缩放：每行向量除以自己的 L2 范数
```
与上面三个相反：Normalizer 按**行**操作，让每个样本成为单位向量。适合文本 TF-IDF 等场景。

### PowerTransformer / QuantileTransformer
```python
PowerTransformer(method='yeo-johnson')      # 参数化变换，减偏度
QuantileTransformer(output_distribution='normal')  # 非参数化，按排名映射
```
- PowerTransformer：Yeo-Johnson（支持正负值）/ Box-Cox（仅正值），适合温和偏态。
- QuantileTransformer：用分位数映射，异常值被压到边界，适合极端偏态。

## 易错点
1. **混淆 Normalizer 和 StandardScaler**：前者按行，后者按列，方向完全不同。
2. **在测试集上 fit**：必须 `fit` 训练集，`transform` 测试集，否则数据泄露。
3. **树模型不需要标准化**：决策树/随机森林对单调变换不敏感，标准化无意义。
4. **QuantileTransformer 会破坏原始距离关系**：它只保留排名，适合不需要精确距离的场景。
5. **MinMaxScaler 对异常值极敏感**：一个极端值会把正常数据压缩到极窄区间。
