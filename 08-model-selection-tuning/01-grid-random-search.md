# 01 GridSearchCV/RandomizedSearchCV 网格与随机搜索 + Pipeline 内调参(param_name 前缀)

> 配对代码：`01-grid-random-search.py`（可运行，输出与 `# 预期输出:` 一致）

## 一句话比喻

GridSearchCV 像地毯式搜查——把每条街每个门牌都敲一遍；RandomizedSearchCV 像撒网抽样——城里随机撒 10 网，往往能捞到接近最优的那条街，但只用一小部分时间。两者都靠交叉验证给每组超参打分。

## 定义

- **GridSearchCV(estimator, param_grid, cv)**：穷举 `param_grid` 里所有超参组合，每组用 `cv` 折交叉验证，选 `mean_test_score` 最高的为 `best_params_` / `best_estimator_`。总 fit 次数 = 组合数 × cv。
- **RandomizedSearchCV(estimator, param_distributions, n_iter, cv)**：从分布里随机抽 `n_iter` 组超参，同样交叉验证。适合参数空间大、想快速逼近最优。
- **Pipeline 内调参的 param_name 前缀**：调 Pipeline 中某步骤的参数，参数名写成 `步骤名__参数名`（双下划线），例如 `"svc__C"`、`"svc__gamma"`。

## 为什么需要它

1. **超参不能从数据里学**：SVM 的 `C`、`gamma`，随机森林的 `n_estimators` 都是人为设的，没有解析最优解，只能靠搜索 + 交叉验证比较。
2. **穷举保证不漏，但贵**：3×3×2=18 组 ×5 折 = 90 次 fit。组合爆炸时改用 RandomizedSearchCV，`n_iter=10` 就能覆盖空间。
3. **Pipeline 包好后整条调参**：把预处理和模型都放进 Pipeline，调参时用前缀同时调预处理参数（如 `scaler__with_mean`）和模型参数，且交叉验证内每折独立 fit，不泄露。
4. **`cv_results_` 可分析**：每组参数的均值/标准差/各折分数都在里面，能画验证曲线、看参数敏感度。

## 何时用

- 参数空间小（几组离散值）：GridSearchCV。
- 参数空间大或含连续分布（如 `loguniform`）：RandomizedSearchCV。
- 想快速找方向：先 RandomizedSearchCV 粗扫，再在最优附近 GridSearchCV 细搜。
- 永远配合 Pipeline，避免泄露。

## 逐字拆解

> 对应 `01-grid-random-search.py`。

Pipeline 包装后用前缀调参：

```python
pipe = Pipeline([("scaler", StandardScaler()),
                 ("svc", SVC(kernel="rbf", random_state=42))])
param_grid = {
    "svc__C": [0.1, 1.0, 10.0],     # 调 SVC 的 C，前缀 svc__
    "svc__gamma": ["scale", 0.1, 1.0],
    "svc__kernel": ["rbf", "linear"],
}
grid = GridSearchCV(pipe, param_grid, cv=5, n_jobs=-1)
grid.fit(X_train, y_train)
print(grid.best_params_, grid.best_score_)
```

- `n_jobs=-1` 用全部 CPU 核并行各组。
- `best_estimator_` 是用全部训练数据 + best_params 重 fit 的 Pipeline，可直接 `predict` / `joblib.dump`。
- 注意 `best_score_` 是 CV 验证折均值，略乐观于真实测试集，仍要单独留测试集评估。

RandomizedSearchCV 用连续分布：

```python
from scipy.stats import loguniform
param_dist = {"svc__C": loguniform(1e-2, 1e2),   # 对数均匀采样
              "svc__gamma": ["scale", 0.01, 0.1, 1.0, 10.0]}
rand = RandomizedSearchCV(pipe, param_dist, n_iter=10, cv=5, random_state=42)
```

`random_state=42` 保证每次采样相同组合，结果可复现。

## 易错点

1. **忘了前缀**：Pipeline 里调 SVC 的 C 要写 `"svc__C"`，写 `"C"` 会报 `Invalid parameter C`。步骤名必须和 Pipeline 定义里的一致。
2. **用测试集调参**：调参只能看 CV 验证折分数（`best_score_`）。测试集只在最后评估 `best_estimator_` 用一次，不能反复调参再测，否则过拟合测试集。
3. **`best_score_` 不是测试分数**：它是交叉验证验证折的均值，比真实泛化分数略高；务必用独立测试集 `grid.score(X_test, y_test)` 报告。
4. **GridSearchCV 组合爆炸**：每多一个参数 ×3 值，fit 次数 ×3。大空间改用 RandomizedSearchCV 或 HalvingGridSearchCV。
5. **RandomizedSearchCV 不设 random_state**：不设则每次跑抽到的组合不同，结果不可复现。设 `random_state=42`。
6. **数据泄露**：若不把预处理放进 Pipeline，而是先对全数据标准化再 GridSearchCV，验证折会泄露。务必 Pipeline 化。
