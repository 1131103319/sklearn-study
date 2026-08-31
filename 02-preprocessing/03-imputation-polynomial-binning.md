# 缺失值填充与特征构造

## 一句话比喻
数据有缺口就像拼图少了几块——SimpleImputer 用"平均大小"的块填，KNNImputer 找最像的几块拼图参考着填，IterativeImputer 用其他块的形状推算该填什么。多项式/分箱则是把拼图重新切割出新花样。

## 定义
- **SimpleImputer**：用均值/中位数/众数/常数填充缺失值（NaN）。
- **KNNImputer**：用最近邻样本的非缺失值加权填充。
- **IterativeImputer**：把每个含缺失值的列当目标，用其他列建模预测填充，多轮迭代。
- **PolynomialFeatures**：生成高次项和交互项（x1², x1*x2）。
- **KBinsDiscretizer**：把连续值分成若干区间（离散化/分箱）。

## 为什么需要它
- 真实数据几乎总有缺失值，sklearn 不接受 NaN，必须填充。
- 填充策略影响模型质量：SimpleImputer 简单但粗糙，KNN/Iterative 更精确但更慢。
- 多项式特征让线性模型拟合非线性关系；分箱让模型捕捉阈值效应。

## 何时用
| 工具 | 场景 |
|------|------|
| SimpleImputer | 快速基线，缺失少 |
| KNNImputer | 样本间有相似性，缺失适中 |
| IterativeImputer | 缺失多、特征间有相关关系 |
| PolynomialFeatures | 线性模型需拟合非线性 |
| KBinsDiscretizer | 连续值有阈值效应（如年龄分段） |

## 逐字拆解

### 三种 Imputer
```python
SimpleImputer(strategy='mean')      # 'median'/'most_frequent'/'constant'
KNNImputer(n_neighbors=2)           # 用 2 个最近邻加权填充
IterativeImputer(random_state=42)   # 多轮建模填充
```
- SimpleImputer：每列独立填同一个值，`statistics_` 属性查看填充值。
- KNNImputer：利用样本间相似性，比均值更合理但需计算距离。
- IterativeImputer：**需先 `from sklearn.experimental import enable_iterative_imputer`**，仍是实验性 API。

### PolynomialFeatures
```python
poly = PolynomialFeatures(degree=2, include_bias=False)
# 输入 [x1, x2] → 输出 [x1, x2, x1², x1*x2, x2²]
```
- `degree`：最高次幂。`interaction_only=True` 只生成交互项不生成平方项。
- `include_bias=False`：不生成全 1 列（避免与模型截距重复）。
- 特征数增长快：degree=d, 特征 n → C(n+d, d) 个特征。

### KBinsDiscretizer
```python
kbd = KBinsDiscretizer(n_bins=3, encode='ordinal', strategy='uniform')
# strategy: 'uniform'等宽 / 'quantile'等频 / 'kmeans'聚类
```
- `encode='ordinal'`：输出箱编号 0,1,2...；`encode='onehot'`：输出独热。
- `strategy='uniform'`：等宽分箱；`'quantile'`：等频分箱（每箱样本数相近）。

## 易错点
1. **IterativeImputer 忘记 enable**：必须 `from sklearn.experimental import enable_iterative_imputer`，否则 ImportError。
2. **Imputer 在测试集上 fit**：`fit` 训练集，`transform` 测试集，否则数据泄露。
3. **PolynomialFeatures degree 太高**：特征数爆炸，过拟合风险。
4. **KBinsDiscretizer 箱数太多**：每个箱样本太少，失去统计意义。
5. **填充值的选择影响模型**：均值填充会降低方差，可能扭曲分布，谨慎选择策略。
