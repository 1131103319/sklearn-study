# ch02 预处理与特征工程 — 综合验证报告

## 一、章内角色互验

### 1. 比喻与定义一致性
- 标准化比喻"身高用厘米、体重用吨——Scaler 把所有特征拉到同一把尺子"与定义一致。 ✓
- 编码比喻"只懂数字的计算器——OneHot 给每个城市发专属开关，Ordinal 排座次"与定义一致。 ✓
- 缺失值比喻"拼图少了几块——SimpleImputer 用平均块填，KNNImputer 找最像的拼图参考"与定义一致。 ✓

### 2. 代码行为/输出与 md 定义对齐
- 01-scaling: md 说 StandardScaler→均值0标准差1、MinMaxScaler→[0,1]、RobustScaler→中位数0/IQR=1；代码输出完全匹配。 ✓
- md 说 Normalizer 按行 L2 范数=1；代码输出每行 L2 范数=[1.1.1.]。 ✓
- 02-encoding: md 说 OrdinalEncoder 输出整数、OneHotEncoder 输出0/1、handle_unknown='ignore' 未见类别输出0；代码输出 OrdinalEncoder [[1.1.][2.0.]...]、OneHotEncoder 4×6、深圳未见类别位=0。 ✓
- 03-imputation: md 说 SimpleImputer mean 策略用均值填充、IterativeImputer 需 enable_iterative_imputer；代码 si.statistics_=[3.67 5.33 5.]、import enable_iterative_imputer 在第 8 行。 ✓
- md 说 PolynomialFeatures degree=2 include_bias=False 输出 [x1,x2,x1²,x1*x2,x2²]；代码输出 [2.3.4.6.9.] 匹配。 ✓

### 3. 易错点与代码实际行为相关性
- "混淆 Normalizer 和 StandardScaler（前者按行后者按列）" — 代码 Normalizer 输出按行 L2=1，StandardScaler 按列均值0。 ✓
- "IterativeImputer 忘记 enable" — 代码第 8 行显式 import enable_iterative_imputer。 ✓
- "OneHotEncoder 忘加 handle_unknown" — 代码演示 handle_unknown='ignore' 处理新类别。 ✓
- "在测试集上 fit" — 代码注释强调 fit 训练集 transform 测试集。 ✓
全部易错点与代码行为直接相关。 ✓

### 4. # 预期输出 注释与实际运行一致性
全部 3 个 .py 文件的预期输出注释与 `python3` 实际运行结果逐行匹配。 ✓

### 5. 同章无事实矛盾、术语统一
- 修复前：md 定义中"归一化（Normalization）"专指 Normalizer（按行），与 required_facts 中"MinMaxScaler 归一化(0-1)"冲突。
- 修复后：标准化=StandardScaler(均值0方差1)、归一化=MinMaxScaler([0,1])、Normalizer 单独说明按行。术语统一。 ✓

### 6. 发现并修复的冲突
| # | 文件 | 冲突 | 修复 |
|---|------|------|------|
| 1 | 01-scaling-distribution.md | 定义中"归一化"专指 Normalizer(按行)，与 required_facts"MinMaxScaler 归一化(0-1)"冲突——学生从 md 视角无法将 MinMaxScaler 与"归一化"关联 | 定义改为：标准化=StandardScaler(均值0标准差1)、归一化=MinMaxScaler(压缩到[0,1])；Normalizer 单独注明"也叫归一化但按行缩放" |
| 2 | 01-scaling-distribution.py | 代码注释未用"标准化"/"归一化"术语标注 StandardScaler/MinMaxScaler，代码视角无法覆盖 required_facts 的术语标签 | StandardScaler 注释加"(标准化)"、MinMaxScaler 注释加"(归一化)" |
| 3 | 02-encoding-function.py | 第 42 行 print 标签"handle_unknown=ignore → 全0"与实际输出 [0.1.0.0.0.0.] 矛盾（只有未见类别"深圳"对应位为0，已知类别"低"正常编码为 [0.1.0.]） | 改为"handle_unknown=ignore → 未见类别位=0" |
| 4 | 03-imputation-polynomial-binning.py | 第 49 行注释"degree=2 → [1, x1, x2, x1², x1*x2, x2²]"与代码 include_bias=False 不一致（实际输出无 1） | 改为"degree=2, include_bias=False → [x1, x2, x1², x1*x2, x2²]" |

修复后全部 `python3` 重运行通过。 ✓

---

## 二、层2答题（两视角）

### Q: StandardScaler 与 MinMaxScaler 区别？OneHotEncoder 的 handle_unknown 作用？IterativeImputer 为何需 enable_iterative_imputer？

**required_facts:**
1. StandardScaler 标准化(均值0方差1)、MinMaxScaler 归一化(0-1)
2. handle_unknown='ignore' 处理未见类别避免报错
3. IterativeImputer 是实验性 API 需 enable_iterative_imputer 导入解锁

#### 文档视角（只看 .md）

| required_fact | 覆盖 | 出处 |
|---|---|---|
| StandardScaler 标准化(均值0方差1) | ✓ | 01-scaling-distribution.md(修复后)："标准化（Standardization）：按列把特征变换到均值 0、标准差 1（StandardScaler）" + "StandardScaler() # z=(x-mean)/std → 均值0,标准差1" |
| MinMaxScaler 归一化(0-1) | ✓ | (修复后)："归一化（Min-Max Scaling）：按列把特征压缩到 [0,1] 区间（MinMaxScaler）" + "MinMaxScaler() # z=(x-min)/(max-min) → [0,1]" |
| handle_unknown='ignore' 处理未见类别避免报错 | ✓ | 02-encoding-function.md 第 34 行："handle_unknown='ignore'：测试集出现新类别时，该列全输出 0（不报错）" |
| IterativeImputer 是实验性 API | ✓ | 03-imputation-polynomial-binning.md 第 37 行："仍是实验性 API" |
| 需 enable_iterative_imputer 导入解锁 | ✓ | 第 37 行："需先 from sklearn.experimental import enable_iterative_imputer" |

文档视角：全部 required_facts 覆盖。 ✓

#### 代码视角（只看 .py）

| required_fact | 覆盖 | 出处 |
|---|---|---|
| StandardScaler 标准化(均值0方差1) | ✓ | 01-scaling-distribution.py(修复后) 第 27 行："# 1. StandardScaler（标准化）：z=(x-mean)/std → 均值0、标准差1" + 输出均值≈0 标准差≈1 |
| MinMaxScaler 归一化(0-1) | ✓ | (修复后) 第 37 行："# 2. MinMaxScaler（归一化）：z=(x-min)/(max-min) → 压缩到 [0,1]" + 输出 min=0 max=1 |
| handle_unknown='ignore' 处理未见类别避免报错 | ✓ | 02-encoding-function.py 第 32 行："handle_unknown='ignore'" + 第 42 行新类别深圳编码未见类别位=0 |
| IterativeImputer 是实验性 API | ✓ | 03-imputation-polynomial-binning.py 第 8 行："from sklearn.experimental import enable_iterative_imputer"（experimental 路径即实验性） |
| 需 enable_iterative_imputer 导入解锁 | ✓ | 第 8 行注释："必须显式 import 才能解锁 IterativeImputer" |

代码视角：全部 required_facts 覆盖。 ✓

---

## 三、最终判定

**通过** — 章内互验冲突全部修复，层2两视角全部 required_facts 覆盖，全部 .py 重运行通过。
