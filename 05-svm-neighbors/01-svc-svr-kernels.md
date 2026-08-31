# 01 SVC/SVR 与核函数及调参

> 配对代码：`01-svc-svr-kernels.py`（可运行，输出与 `# 预期输出:` 一致）

## 一句话比喻

> **比喻师**：SVM 找的是一条"最宽走廊"把不同类分开（最大间隔），核函数是"把卷不起来的纸团揉到高维空间里再一刀切开"——`linear` 是直尺切平面，`rbf` 是柔韧的曲面，`poly` 是多项式弯曲面；`C` 控制"容忍多少越界样本"，`gamma` 控制"一个样本的影响力半径"。

## 定义

- **SVC（支持向量分类）**：寻找最大间隔超平面，决策边界只由少数"支持向量"决定。`kernel` 参数把数据映射到高维空间使其线性可分。
- **SVR（支持向量回归）**：在 $\epsilon$-不敏感损失下找回归函数，只有偏差 $> \epsilon$ 的样本（支持向量）贡献损失。
- **核函数**：
  - `linear`：$K(x,z)=x^\top z$，线性可分数据
  - `rbf`（默认）：$K(x,z)=\exp(-\gamma\|x-z\|^2)$，最常用，能处理非线性
  - `poly`：$K(x,z)=(\gamma x^\top z + r)^d$，多项式映射
- **C**：正则化参数。C 大→惩罚误分类重→间隔窄→过拟合风险；C 小→间隔宽→欠拟合风险。
- **gamma**（rbf/poly）：核宽度。gamma 大→单个样本影响范围小→边界复杂→过拟合；gamma 小→影响范围大→边界平滑。
- **LinearSVC**：线性 SVM 的专用高效实现（基于 liblinear），不支持核函数但速度快、内存省，适合大规模线性数据。

## 为什么需要它

> **动机师**：
> 1. 数据线性不可分时（如环形分布），线性分类器无能为力。核技巧把数据隐式映射到高维空间，在高维中线性可分——且无需显式计算高维坐标（"核技巧"省掉了映射开销）。
> 2. C 和 gamma 是 SVM 的两个核心超参，直接决定过拟合/欠拟合。C=100+gamma=1 时训练集 100% 但测试下降——经典过拟合信号。调参通常用 GridSearchCV 搜索 C∈{0.1,1,10,100}×gamma∈{0.01,0.1,1}。
> 3. SVC 的预测只依赖支持向量（`n_support_`），模型紧凑。但训练复杂度 $O(n^2)$~$O(n^3)$，大数据集慢。线性可分大数据用 LinearSVC（$O(n)$ 级别）。

## 何时用

| 场景 | 推荐 |
|------|------|
| 中小样本 + 非线性 | `SVC(kernel='rbf')` 调 C/gamma |
| 线性可分 + 大样本 | `LinearSVC`（远快于 SVC linear） |
| 回归 + 非线性 | `SVR(kernel='rbf')` |
| 特征数 >> 样本数 | 线性核通常更好 |

## 逐字拆解

> **拆解师**：对应 `01-svc-svr-kernels.py`。

```python
clf = SVC(kernel="rbf", C=1.0, gamma=0.1, random_state=42)
clf.fit(X_train_s, y_train)
clf.n_support_  # 各类的支持向量数量
```
- `n_support_` 返回数组如 `[10, 15, 12]`，表示 3 类各有这么多支持向量。支持向量越少→模型越简洁→泛化通常越好。
- **必须标准化**：rbf 核用欧氏距离 $\|x-z\|$，特征量纲不一致会让大量纲特征主导距离。

```python
for C in [0.1, 1.0, 100.0]:
    for gamma in [0.01, 0.1, 1.0]:
```
- 网格搜索的经典配置。观察输出：C=100,gamma=0.1 时测试准确率最高（0.9556），支持向量最少（16）；C=100,gamma=1.0 时训练 100% 但测试掉到 0.9111（过拟合）。

```python
svr = SVR(kernel="linear", C=1.0)
svr.n_support_.sum()  # 回归也支持 SVR
```
- SVR 的 `epsilon` 参数控制不敏感带宽度（默认 0.1），带内样本不贡献损失。标准化 y 也很重要（本例做了 y 标准化）。

```python
lsvc = LinearSVC(random_state=42, max_iter=10000, dual="auto")
```
- `dual="auto"`（1.3+）让 sklearn 自动选对偶/原始问题（n_samples > n_features 时原始更省）。`max_iter` 调大防不收敛警告。LinearSVC 不输出 `n_support_`（实现不同），不支持核函数。

## 易错点

> **易错师**：
> 1. **SVC 不标准化特征**：rbf/poly 核依赖距离计算，量纲差异会让结果极差。永远先 `StandardScaler`。
> 2. **C 和 gamma 方向搞反**：C 大=过拟合（容忍度低），gamma 大=过拟合（影响范围小）。两者都大=严重过拟合；都小=欠拟合。
> 3. **大数据用 SVC(kernel='linear')**：SVC 的线性核仍走 libsvm（$O(n^2)$），万级样本就很慢。线性大数据必须用 `LinearSVC`（liblinear，$O(n)$）。
> 4. **SVR 忘记标准化 y**：SVR 的 epsilon 是绝对值，若 y 范围在 0~1000，默认 epsilon=0.1 等于无容忍→所有样本都是支持向量。标准化 y 或调 epsilon。
> 5. **poly 核不调 degree/coef0**：`poly` 默认 `degree=3, coef0=0`，常不如 rbf。需配合 GridSearch 调 degree∈{2,3,4}、coef0∈{0,1}。
> 6. **SVC 预测概率不校准**：`SVC(probability=True)` 用 Platt scaling 内部交叉验证生成概率，耗时翻倍且可能不精确。如需可靠概率，用 `CalibratedClassifierCV`（ch03/ch11）。
