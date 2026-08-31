# 类别不平衡处理 ① class_weight + 采样法（SMOTE / RandomUnderSampler）

> 配套代码：`01-class-imbalance.py`（95:5 不平衡数据上对比 4 种策略，可直接运行）

## 一句话比喻

**类别不平衡像"考试 95% 是送分题、5% 是难题，学生只学送分题也能考 95 分"**——accuracy 95% 看着高，其实那 5% 难题（少数类）全错了。处理方法：要么告诉学生"难题分值翻倍"（class_weight），要么把送分题扔掉一半让题型平衡（欠采样），要么照难题样子多造几道（SMOTE 过采样）。

## 定义

- **类别不平衡**：某类样本远少于其他类（如欺诈 0.1%、罕见病 1%）。模型按"总错误率最小"优化，倾向于把少数类全预测成多数类，accuracy 高但少数类 recall≈0。
- **class_weight='balanced'**：在损失函数里给少数类更大权重。权重 = 总样本 / (类别数 × 该类样本数)。不改数据，只改"猜错少数类的代价"。
- **RandomUnderSampler（imblearn）**：随机删除多数类样本直到两类 1:1。丢信息但训练快。
- **SMOTE（Synthetic Minority Over-sampling，imblearn）**：对少数类样本，在它和它的 k 近邻连线上随机取点，合成新样本。不是简单复制，是在特征空间插值。

## 为什么需要它

- **accuracy 在不平衡数据上是谎言**：95:5 数据里，全预测多数类就有 95% 准确率，但少数类 recall=0。本课默认模型 accuracy 0.95，但少数类 recall 仅 0.26（漏掉约 3/4 的少数类）。
- **class_weight 零成本**：只改一个参数 `class_weight='balanced'`，少数类 recall 从 0.26 → 0.87，无需改数据、无需额外包。
- **采样法能改变决策边界几何**：欠采样让多数类边界更"干净"；SMOTE 让少数类区域更"充实"，决策边界更合理。本课 SMOTE 少数类 f1=0.40，四种策略里最好。
- **不同策略 recall/precision 权衡不同**：要"宁可误报不漏报"（如癌症筛查）→ 拉高 recall，用 class_weight/采样；要"少误报"（如广告精准投放）→ 保护 precision。

## 何时用

- **第一选择永远是 class_weight='balanced'**：不改数据、不引依赖、一行参数，先试它。
- 少数类样本极少（<几十）且 class_weight 不够 → SMOTE 造样本补密度。
- 多数类样本极多、训练慢 → RandomUnderSampler 先砍规模。
- 极端不平衡（1:10000）→ 组合：先欠采样多数类到 1:20，再 SMOTE 少数类到 1:2。
- **评估用 recall/f1/PR-AUC，别用 accuracy**。

## 逐字拆解

**1) 默认模型：accuracy 假象**
95:5 数据，默认 LogisticRegression 少数类 recall=0.26、precision=0.80。它只在"非常确定"时才预测正类，所以 precision 高但漏掉大部分。accuracy=0.95 因为多数类太多，掩盖了少数类的灾难。

**2) class_weight='balanced'**
权重计算：类 0 有 470 样本、类 1 有 30 样本。类 0 权重 = 500/(2×470)≈0.53，类 1 权重 = 500/(2×30)≈8.33。猜错一个少数类的代价是猜错多数类的 16 倍。效果：少数类 recall 0.26→0.87，但 precision 0.80→0.23（误报增多，因为模型被逼着多猜正类）。

**3) RandomUnderSampler**
`rus.fit_resample(X_train, y_train)` 把多数类从 470 随机删到 30，训练集变成 30:30=60 样本。少数类 recall=0.90（最高），但 precision=0.18（最低）——丢了大量多数类信息，决策边界粗糙。优点：训练快、适合多数类巨大时。

**4) SMOTE**
`smote.fit_resample` 把少数类从 30 合成到 470，训练集变成 470:470=940。合成方法：对每个少数类样本找 5 个最近邻，在连线随机取点。少数类 f1=0.40（最高），因为它既保留了多数类全部信息（不像欠采样丢信息），又让少数类区域更密集（不像 class_weight 只改权重不补数据）。

## 易错点

- **SMOTE 必须只在训练集上 fit，绝不能在划分前对全量数据重采样**：否则合成样本会泄露到测试集，评估虚高。正确：`train_test_split` → `smote.fit_resample(X_train, y_train)`。imblearn 提供 `imblearn.pipeline.Pipeline`（不是 sklearn 的）才能在 CV 里正确采样。
- **SMOTE 在 CV 里要用 imblearn.pipeline.Pipeline**：sklearn 的 Pipeline 会在 fit 时 fit_resample、predict 时只 transform——但 SMOTE 在 predict 时不应做任何事。imblearn 的 Pipeline 处理了这个区别。
- **accuracy 不该用于不平衡数据评估**：用 `balanced_accuracy`、`f1(pos_label=1)`、`recall`、`precision`、`PR-AUC`（`average_precision_score`）。
- **class_weight 不是万能**：当少数类极少（如 5 个样本），加权也学不出有效模式，此时需要 SMOTE 或收集更多数据。
- **SMOTE 对高维稀疏数据（如文本 TF-IDF）效果差**：插值在稀疏空间会造出"不像真实样本"的点。改用 SMOTEN（类别特征）或 SMOTENC（混合）。
- **chi2/卡方与不平衡无关**：别混淆"类别不平衡处理"和"特征选择的卡方检验"。
