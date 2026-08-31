# 编码与自定义变换

## 一句话比喻
sklearn 是个"只懂数字的计算器"——你给它"北京/上海/广州"它不认识，得先翻译成数字（编码）。OneHot 是给每个城市发专属开关，Ordinal 是给城市排座次。

## 定义
- **OrdinalEncoder**：把类别特征（字符串）编码为整数，每列独立编号。
- **OneHotEncoder**：把每个类别展开为一列 0/1（独热），适合无序类别。
- **LabelEncoder**：把目标标签 y（一维）编码为整数，只用于 y 不用于 X。
- **FunctionTransformer**：把任意 Python 函数包装成 sklearn Transformer，可放入 Pipeline。

## 为什么需要它
sklearn 的所有算法只接受数值型输入。真实数据中的性别、城市、颜色等类别特征必须先编码为数字。不同编码方式对模型影响很大：有序类别用 Ordinal 省空间，无序类别用 OneHot 避免引入虚假大小关系。

## 何时用
- 有序类别（低/中/高、小/中/大）→ OrdinalEncoder
- 无序类别（北京/上海/广州）→ OneHotEncoder
- 编码目标标签 y → LabelEncoder（注意：只对 y 用）
- 需要自定义变换（log、自定义函数）→ FunctionTransformer

## 逐字拆解

### OrdinalEncoder vs OneHotEncoder
```python
# Ordinal: ['低','高','中','高'] → [[0],[2],[1],[2]]  （省空间，但引入大小关系）
oe = OrdinalEncoder()
X_oe = oe.fit_transform(X_cat)          # 输入二维，输出二维

# OneHot: 每个类别一列 0/1  （不引入大小关系，但维度增加）
ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
X_ohe = ohe.fit_transform(X_cat)
```
- `sparse_output=False`：返回密集 numpy 数组（默认 True 返回稀疏矩阵，大数据时省内存）。
- `handle_unknown='ignore'`：测试集出现新类别时，该列全输出 0（不报错）。
- `categories_`：查看每列学到的类别（按 Unicode 排序）。

### LabelEncoder（只对 y）
```python
le = LabelEncoder()
y_enc = le.fit_transform(y_str)         # 输入一维，输出一维
le.inverse_transform([0, 1, 2])         # 反向解码回字符串
```
- OrdinalEncoder 处理 X（二维），LabelEncoder 处理 y（一维），不要混用。

### FunctionTransformer
```python
log_t = FunctionTransformer(np.log1p)   # 把 log1p 包装成 Transformer
X_log = log_t.fit_transform(X)
```
- `fit` 不做任何事（无状态），`transform` 直接调用函数。
- 作用：让自定义函数能放入 Pipeline，与其他 Transformer 统一接口。
- `validate=True` 会检查输入是否为二维数值数组。

## 易错点
1. **用 OrdinalEncoder 编码无序类别**：模型会认为"广州=2 > 北京=1 > 上海=0"有大小关系，误导模型。
2. **用 LabelEncoder 编码 X**：LabelEncoder 只接受一维，用于 X 会出错。X 用 OrdinalEncoder。
3. **OneHotEncoder 忘加 handle_unknown**：测试集出现新类别时会报错。
4. **高基数类别用 OneHot**：类别数太多（如邮编）会爆维度，考虑用 target encoding 或嵌入。
5. **FunctionTransformer 是无状态的**：它不学任何参数，不能做需要统计量的变换。
