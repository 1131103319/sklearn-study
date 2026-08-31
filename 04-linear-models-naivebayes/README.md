# 第 04 章：线性模型与朴素贝叶斯（进阶）

> 全章 has_code: true。从线性回归正则化，到逻辑回归多分类与朴素贝叶斯，再到 SGD 增量学习。

## 章节目标

学完本章你应当能：
1. 区分 Ridge（L2 收缩不稀疏）与 Lasso（L1 稀疏/特征选择），并知道何时用哪个。
2. 用 LogisticRegression 的 ovr/multinomial 策略做多分类，并选择合适的朴素贝叶斯变体（Gaussian/Multinomial/Bernoulli）。
3. 用 SGDClassifier/SGDRegressor 的 `partial_fit` 做增量学习，理解 `loss` 参数的等价模型映射。

## 子主题

| 序号 | 代码 | 文档 | 主题 |
|------|------|------|------|
| 01 | [01-linear-regression-ridge-lasso.py](01-linear-regression-ridge-lasso.py) | [01-linear-regression-ridge-lasso.md](01-linear-regression-ridge-lasso.md) | LinearRegression 与 Ridge/Lasso 正则化 |
| 02 | [02-logistic-multiclass-naivebayes.py](02-logistic-multiclass-naivebayes.py) | [02-logistic-multiclass-naivebayes.md](02-logistic-multiclass-naivebayes.md) | LogisticRegression 多分类 + 朴素贝叶斯 |
| 03 | [03-sgd-incremental-learning.py](03-sgd-incremental-learning.py) | [03-sgd-incremental-learning.md](03-sgd-incremental-learning.md) | SGDClassifier/SGDRegressor 增量学习 |

## 运行方式

```bash
cd 04-linear-models-naivebayes
python3 01-linear-regression-ridge-lasso.py   # 生成 01-ridge-lasso-coef.png
python3 02-logistic-multiclass-naivebayes.py
python3 03-sgd-incremental-learning.py
```

每个脚本固定 `random_state=42`，输出可复现，与文件内 `# 预期输出:` 注释逐行一致。

## 学习路径

```
01 线性回归 + Ridge(L2收缩) / Lasso(L1稀疏) —— 正则化是偏差-方差的旋钮
        │
        ▼
02 LogisticRegression(ovr/multinomial) + 朴素贝叶斯三兄弟 —— 分类视角
        │
        ▼
03 SGD partial_fit 增量学习 —— 大数据/流式场景的线性模型
        │
        ▼
  → 进入第 05 章：SVM 与近邻
```

## 关键结论速查

- **Ridge vs Lasso**：Ridge = $\|y-X\theta\|^2 + \alpha\|\theta\|_2^2$（收缩不稀疏）；Lasso = $\frac{1}{2n}\|y-X\theta\|^2 + \alpha\|\theta\|_1$（精确稀疏/特征选择）。
- **多分类策略**：ovr = K 个二分类器取最高分；multinomial = softmax 全局优化（1.7 默认）。
- **朴素贝叶斯选型**：连续→GaussianNB，词频→MultinomialNB(alpha 平滑)，0/1→BernoulliNB。
- **SGD loss 映射**：`hinge`→SVM(无概率)，`log_loss`→逻辑回归，`modified_huber`→鲁棒+概率。
- **partial_fit 要点**：第一批传 `classes`，SGD 必须标准化，增量不如全量精确但内存恒定。
