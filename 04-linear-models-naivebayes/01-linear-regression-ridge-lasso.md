# 01 LinearRegression 与 Ridge/Lasso 正则化

> 配对代码：`01-linear-regression-ridge-lasso.py`（可运行，输出与 `# 预期输出:` 一致）

## 一句话比喻

> **比喻师**：LinearRegression 是给每个特征"随意伸手的自由"，Ridge 是"给每个手指戴上橡皮筋让它收一点但不松手"，Lasso 是"直接砍掉不重要特征的手指"——前者全留、中者全缩、后者稀疏。

## 定义

- **LinearRegression**：求解 $\hat\theta = \arg\min_\theta \|X\theta - y\|^2$，即普通最小二乘（OLS），无正则化。API：`fit(X, y)` → `coef_`（权重）+ `intercept_`（截距）→ `predict(X)`。
- **Ridge（L2 正则化）**：$\hat\theta = \arg\min_\theta \|X\theta - y\|^2 + \alpha\|\theta\|_2^2$。`alpha` 越大，系数整体收缩越强，但**不会精确为 0**。API：`Ridge(alpha=...)`。
- **Lasso（L1 正则化）**：$\hat\theta = \arg\min_\theta \frac{1}{2n}\|X\theta - y\|^2 + \alpha\|\theta\|_1$。`alpha` 越大，越多系数被**精确压到 0**，自带特征选择。API：`Lasso(alpha=...)`。

## 为什么需要它

> **动机师**：
> 1. OLS 在特征高度相关（共线性）时系数方差极大、对训练集轻微扰动极敏感；Ridge 加 L2 惩罚"压住"系数幅度，用一点点偏差换取大幅方差降低，测试集表现更稳。
> 2. 当特征远多于真正有用的特征时（如 10 个里只有 3 个有用），OLS 会给噪声特征分配非零系数，过拟合；Lasso 的 L1 惩罚让无用特征的系数精确归零，天然做特征选择，模型更可解释。
> 3. `alpha` 是偏差-方差权衡的旋钮：alpha=0 退化为 OLS，alpha→∞ 系数全归零。选 alpha 的标准做法是交叉验证（见 ch08 `RidgeCV`/`LassoCV`）。

## 何时用

| 场景 | 推荐 |
|------|------|
| 特征少、无共线性、要无偏估计 | `LinearRegression` |
| 特征多、有共线性、要稳定预测 | `Ridge` |
| 想做特征选择 / 要稀疏可解释模型 | `Lasso` |
| 既想要稀疏又想要稳定性 | `ElasticNet`（l1_ratio 混合 L1/L2） |

## 逐字拆解

> **拆解师**：对应 `01-linear-regression-ridge-lasso.py`。

```python
lr = LinearRegression()
lr.fit(X_train, y_train)
```
- 一步求解（解析解 $\hat\theta=(X^\top X)^{-1}X^\top y$）。`coef_` 是权重向量，`intercept_` 是截距。无正则化时噪声特征也会拿到非零系数（见输出 x3~x9 都有小值）。

```python
ridge = Ridge(alpha=alpha, random_state=42)
ridge.fit(X_train, y_train)
```
- `alpha` 是 L2 惩罚强度。alpha 增大 → 系数 L2 范数减小（4.055→3.681 级别）→ 收缩更强，但**非零系数始终是 10**（L2 不产生稀疏）。

```python
lasso = Lasso(alpha=alpha, random_state=42, max_iter=10000)
lasso.fit(X_train, y_train)
```
- `max_iter=10000` 防止不收敛警告（Lasso 用坐标下降法，迭代式）。alpha=1.0 时 8/10 个系数为 0，只保留 x0、x1——L1 的几何特性（菱形等高线与 loss 椭圆交点落在坐标轴上）导致精确稀疏。

```python
np.sum(np.abs(lasso.coef_) < 1e-8)  # 统计精确为零的系数个数
```
- Lasso 的零是数值精确零（坐标下降法直接归零），不需要设阈值去"近似判断"。

## 易错点

> **易错师**：
> 1. **混淆 Ridge 和 Lasso 的稀疏能力**：Ridge（L2）永不产生精确零系数，只做收缩；只有 Lasso（L1）和 ElasticNet（含 L1 成分）才能做特征选择。
> 2. **Lasso 不收敛就增大 max_iter**：`ConvergenceWarning` 时调大 `max_iter`（默认 1000 可能不够），或对特征做标准化（L1 对量纲敏感）。
> 3. **正则化前忘记标准化**：Ridge/Lasso 的惩罚对所有系数一视同仁，若特征量纲差异大（如 x0 范围 0~1, x1 范围 0~10000），大量纲特征的系数天然小、被惩罚得轻，结果不公平。应先 `StandardScaler`。
> 4. **alpha 含义因模型而异**：Ridge 的 loss 是 $\|X\theta-y\|^2 + \alpha\|\theta\|^2$（无 1/n），Lasso 是 $\frac{1}{2n}\|X\theta-y\|^2 + \alpha\|\theta\|_1$（有 1/n）。同样的 alpha 值在两者间不直接可比。
> 5. **以为 alpha 越大越好**：alpha=1.0 时 Lasso 训练 R² 掉到 0.595——过度惩罚把有用特征也砍了。用 `LassoCV` 自动选最优 alpha。
