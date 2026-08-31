# 数据表示与内置数据集

## 一句话比喻
sklearn 看数据就像看一张 Excel 表——行是样本（每一朵鸢尾花），列是特征（花萼长宽、花瓣长宽），最后一列是标签（品种）。所有模型都吃这种"表格"格式。

## 定义
- **X（特征矩阵）**：numpy 二维数组，`shape = (n_samples, n_features)`，每行一个样本，每列一个特征。
- **y（标签向量）**：numpy 一维数组，`shape = (n_samples,)`，监督学习才有。
- **Bunch 对象**：内置数据集返回的类字典容器，含 `data`、`target`、`feature_names`、`target_names`、`DESCR` 等属性。

## 为什么需要它
统一的二维表格表示让所有算法都能处理同样的输入格式。不管你是图像（像素展平成向量）、文本（TF-IDF 向量）还是表格数据，只要能变成 `(n_samples, n_features)` 的矩阵，就能喂给 sklearn。

## 何时用
- 需要练习/测试算法时 → 用 `load_iris`、`load_digits` 等内置数据集
- 确认数据形状 → `X.shape`，确保是二维
- 单样本预测时 → 必须保持二维 `(1, n_features)`，不能传一维

## 逐字拆解

### X / y 的形状约定
```python
X = np.array([[5.1, 3.5, 1.4], ...])  # (n_samples, n_features)
y = np.array([0, 0, 2, ...])           # (n_samples,)
```
- `X` 永远是二维，即使只有一个特征也要 `(n, 1)`，不能 `(n,)`。
- `y` 永远是一维 `(n,)`。
- 单样本预测时 `clf.predict(X[:1])` ✓，`clf.predict(X[0])` ✗（一维会报错）。

### load_iris / load_digits
```python
from sklearn.datasets import load_iris
iris = load_iris()
X, y = iris.data, iris.target         # data→特征矩阵, target→标签
iris.feature_names                     # 特征名列表
iris.target_names                      # 类别名列表
iris.DESCR                             # 数据集描述文档
```
- `load_iris()`：150 样本 × 4 特征，3 类，最适合入门练习。
- `load_digits()`：1797 样本 × 64 特征（8×8 手写数字图像展平），10 类。
- 还有 `load_wine`、`load_breast_cancer` 等小数据集，以及 `fetch_*` 开头的需下载的大数据集。

### Bunch 对象
```python
iris.keys()          # 查看所有可用键
iris['data']         # 字典式访问，等价于 iris.data
```
Bunch 既支持属性访问（`.data`）又支持字典访问（`['data']`），两者等价。

## 易错点
1. **单样本传一维**：`predict(X[0])` 会报错，必须 `predict(X[0:1])` 或 `predict(X[0].reshape(1, -1))`。
2. **混淆 data 和 target**：`iris.data` 是特征矩阵（4列），`iris.target` 是标签（1维），别搞反。
3. **忘记数据集已内置**：很多人去网上下 iris CSV，其实 `load_iris()` 直接就有。
4. **X 必须是数值型**：sklearn 不接受字符串特征，类别型需先编码（ch02 讲）。
