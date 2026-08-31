# 02 验证曲线 validation_curve 与学习曲线 learning_curve

> 配对代码：`02-validation-learning-curve.py`（可运行，输出与 `# 预期输出:` 一致；图片存 `validation_curve.png` / `learning_curve.png`）

## 一句话比喻

验证曲线像"调焦距"——固定相机，转动一个旋钮（某个超参），看照片清不清晰；学习曲线像"加练习量"——固定相机，只增加练习题数量（训练样本），看分数还涨不涨，不涨了说明题目难度到顶（模型能力到头）或已经够了。

## 定义

- **validation_curve(estimator, X, y, param_name, param_range, cv)**：只让**一个超参** `param_name` 在 `param_range` 上取不同值（其他参数固定），对每个值做 cv 折交叉验证，返回 `train_scores` 和 `val_scores`，形状都是 `(len(param_range), cv)`。看训练分 vs 验证分随参数的走势。
- **learning_curve(estimator, X, y, train_sizes, cv)**：固定模型，让训练集大小从少到多，对每个大小做 cv，返回 `train_sizes`、`train_scores`、`val_scores`。看"加数据还有没有用"。

## 为什么需要它

1. **选超参 + 判过拟合/欠拟合**：验证曲线上训练分高但验证分低 → 过拟合（参数太复杂）；两者都低 → 欠拟合（参数太简单）。最佳参数在验证分最高处。
2. **判要不要加数据**：学习曲线上验证分还在随样本数上升 → 加数据有用；两条线都已收敛且差距大 → 过拟合，加数据帮助有限，该简化模型；两条线都低且收敛 → 欠拟合，该换更强模型/加特征。
3. **比 GridSearchCV 更直观**：GridSearchCV 只给你最佳点；曲线给你"整条趋势"，能看出参数敏感度、是否已饱和。

## 何时用

- 想看某个超参的"敏感度曲线" → validation_curve。
- 想判断"瓶颈是数据不够还是模型不够" → learning_curve。
- 选定大方向后再用 GridSearchCV 精调。

## 逐字拆解

> 对应 `02-validation-learning-curve.py`。

验证曲线——变 `n_estimators`：

```python
train_scores, val_scores = validation_curve(
    RandomForestClassifier(random_state=42), X, y,
    param_name="n_estimators", param_range=[2,5,10,20,50,100,200],
    cv=5, n_jobs=-1)
train_mean = train_scores.mean(axis=1)   # 每组参数沿 cv 折取均值
val_mean = val_scores.mean(axis=1)
```

本例结果：`n_estimators` 到 10 后验证分就稳定在 0.9667，再增树数验证分不升——说明 iris 上 10 棵树已够，更多树只增加成本不增性能。训练分很快到 1.0（RF 在训练集几乎必满分），所以单看训练分会误判，必须看验证分。

学习曲线——变训练样本数：

```python
sizes, tr, va = learning_curve(
    RandomForestClassifier(n_estimators=50, random_state=42), X, y,
    train_sizes=np.linspace(0.1, 1.0, 6), cv=5)
```

本例验证分从 0.3333（12 样本，3 类只记住一类）一路升到 0.9667，末尾训练-验证差距 0.0333 已很小，说明模型已收敛、加更多数据收益递减。

画图时用 `fill_between` 画均值 ± 标准差的带状区域，直观反映波动。

## 易错点

1. **只看训练分**：训练分随参数单调上升不代表验证分上升，过拟合时训练分高验证分反而降。永远以验证分为准。
2. **validation_curve 一次只能变一个参数**：要同时看两个参数交互，用 GridSearchCV 的 `cv_results_` 画热力图，而非 validation_curve。
3. **learning_curve 小样本分数抖动大**：训练样本很少时（如 12 个），cv 验证分可能极低甚至 0，是正常的——说明数据不够。看趋势而非绝对值。
4. **混淆两者横轴**：validation_curve 横轴是**超参值**，learning_curve 横轴是**训练样本数**。名字像但含义相反。
5. **中文字体缺失**：matplotlib 默认 DejaVu Sans 不含中文，plot 标签用中文会丢字并刷屏警告。代码里用英文标签避免，或在全局注册中文字体。
