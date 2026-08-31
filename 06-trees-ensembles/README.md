# 第 06 章：决策树与集成学习（进阶→高级）

> 全章 has_code: true。从单棵决策树的可解释性，到 Bagging/随机森林的方差降低，再到 Boosting 的偏差降低与模型堆叠。

## 章节目标

学完本章你应当能：
1. 用 DecisionTreeClassifier 训练决策树，用 plot_tree/export_text 可视化规则，读 feature_importances_ 排序。
2. 用 RandomForest（oob 评估）和 Voting/Stacking 组合模型，理解 Bagging 降方差 vs Boosting 降偏差。
3. 区分 GradientBoosting/HistGradientBoosting/AdaBoost 的机制与适用场景，调 learning_rate/n_estimators。

## 子主题

| 序号 | 代码 | 文档 | 主题 |
|------|------|------|------|
| 01 | [01-decision-tree-visualization.py](01-decision-tree-visualization.py) | [01-decision-tree-visualization.md](01-decision-tree-visualization.md) | DecisionTreeClassifier 与树可视化/特征重要性 |
| 02 | [02-randomforest-bagging-voting-stacking.py](02-randomforest-bagging-voting-stacking.py) | [02-randomforest-bagging-voting-stacking.md](02-randomforest-bagging-voting-stacking.md) | RandomForest/Bagging + oob + Voting/Stacking |
| 03 | [03-gradient-boosting-hist-adaboost.py](03-gradient-boosting-hist-adaboost.py) | [03-gradient-boosting-hist-adaboost.md](03-gradient-boosting-hist-adaboost.md) | GradientBoosting/HistGradientBoosting 与 AdaBoost |

## 运行方式

```bash
cd 06-trees-ensembles
python3 01-decision-tree-visualization.py  # 生成 01-decision-tree-plot.png, 01-feature-importance.png
python3 02-randomforest-bagging-voting-stacking.py
python3 03-gradient-boosting-hist-adaboost.py
```

每个脚本固定 `random_state=42`，输出可复现，与文件内 `# 预期输出:` 注释逐行一致。

## 学习路径

```
01 决策树（可解释、易过拟合）→ plot_tree / feature_importances_
        │
        ▼
02 随机森林（Bagging 降方差 + oob 免验证集）+ Voting/Stacking 异质组合
        │
        ▼
03 Boosting（串行降偏差）→ GB / HistGB（大数据加速）/ AdaBoost
        │
        ▼
  → 进入第 07 章：Pipeline 与 ColumnTransformer
```

## 关键结论速查

- **决策树核心**：`max_depth` 控过拟合，`feature_importances_` 排特征，`plot_tree`/`export_text` 可解释。
- **Bagging vs Boosting**：Bagging（RF）并行降方差，Boosting（GB/Ada）串行降偏差。
- **oob 评估**：`oob_score=True` 用袋外样本免验证集评估随机森林泛化。
- **Voting vs Stacking**：Voting 等权组合（hard=多数投票，soft=平均概率）；Stacking 用元学习器学习最优组合权重。
- **HistGradientBoosting**：大数据（>万级）首选，原生 NaN 支持，比 GB 快 10~100 倍；小数据不如 GB。
- **Boosting 调参**：`learning_rate` 小（0.01~0.1）+ `n_estimators` 大 + early_stopping = 最稳策略。
