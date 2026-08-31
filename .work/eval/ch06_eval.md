# ch06 评估报告：决策树与集成学习

## 一、章内角色互验

### 1. 比喻与定义一致性

| 知识点 | 比喻师 | 定义 | 一致? |
|--------|--------|------|-------|
| 决策树 | "二十问猜物游戏书" | 递归二分特征空间，每节点选最优分裂 | 一致 |
| Bagging | "100 个学生独立做题取平均" | 有放回抽样训练多基估计器，降方差 | 一致 |
| RandomForest | "还规定每题只许看部分提示" | Bagging + 随机选特征子集，双重随机 | 一致 |
| Voting | "三个专家会诊投票" | hard=多数投票，soft=平均概率 | 一致 |
| Stacking | "先各自出结论，再请主任学习该信谁" | 元学习器学习最优组合 | 一致 |
| Boosting | "接力赛"每棵补前一棵犯错处 | 串行纠错降偏差 | 一致 |
| GradientBoosting | "每棵树拟合残差" | F_m = F_{m-1} + lr * h_m | 一致 |
| AdaBoost | "把猜错样本权重调高" | 错分样本加权，按准确率加权投票 | 一致 |

### 2. 代码行为/输出与 md 定义对得上

- max_depth=3 训练 0.981 测试 0.978 → md "最优"一致。
- max_depth=None 训练 100% 测试 0.933 → md "过拟合"一致。
- feature_importances_=[0,0,0.55,0.45] → md "sepal 完全没用"一致。
- export_text 第一层 petal length <= 2.45 → md 文本规则一致。
- RF oob=0.9524 vs test=0.8889 → md "oob 比测试高，iris 太小"一致。
- n_estimators 50→200 oob 不变 0.9524 → md "边际递减"一致。
- Voting hard/soft 均 0.9556 → md 定义一致。
- Stacking coef_.shape=(3,9) → md "3 类×9 元特征"一致。
- GB 第 1 棵 0.9778 第 100 棵 0.9333 → md "过多迭代过拟合"一致。
- HistGB 0.867 不如 GB 0.933 → md "小数据 HistGB 不如 GB"一致。
- lr=1.0+50 树测试 0.889 最差 → md "步子太大跳过最优"一致。

### 3. 易错点与代码实际行为相关

- "不限制 max_depth→必过拟合" → 代码 depth=None 训练 100% 测试 0.933 印证。
- "feature_importances_ 不等于特征相关性" → 代码 sepal 重要性=0 但并非无用印证。
- "Voting soft 要求所有模型有 predict_proba" → 代码 SVC(probability=True) 印证。
- "oob 和 test_acc 不一致正常" → 代码 oob=0.9524 vs test=0.8889 印证。
- "Stacking 不用 cv 会泄漏" → 代码 cv=5 印证。
- "HistGB 没有 feature_importances_" → 代码未调用（GB 有）印证。
- "HistGB 小数据更差" → 代码 HistGB=0.867 < GB=0.933 印证。
- "Boosting 不能并行" → 代码无 n_jobs 参数印证。

### 4. 预期输出与实际运行一致性

三个脚本全部 python3 重运行通过，输出与 `# 预期输出:` 逐行一致。

### 5. 冲突修复

| 文件 | 冲突 | 修复 |
|------|------|------|
| 02-randomforest-bagging-voting-stacking.py L121 | Stacking coef_.shape 标签 "(n_classes × n_base_estimators)" 错误——shape (3,9) 中 9=3 基模型×3 类元特征，不是 n_base_estimators(=3) | 改为 "(n_classes × n_meta_features)"；同步更新预期输出注释 |
| 03-gradient-boosting-hist-adaboost.py L1-12 | 代码视角缺少"Bagging 降方差 vs Boosting 降偏差"显式说明（层2代码视角 required_fact 缺失） | 添加注释 "Bagging 并行独立有放回采样→降方差；Boosting 串行纠正前一轮错误→降偏差" |

## 二、层2答题（两视角）

### Q: RandomForest 为何叫随机(两个随机)？Voting vs Stacking 区别？Boosting vs Bagging 区别？

**required_facts:**
1. RandomForest 两随机=随机选样本(Bagging)+随机选特征
2. Voting 投票/加权平均组合、Stacking 用元模型学习组合
3. Bagging 并行独立有放回采样降方差、Boosting 串行纠正前一轮错误降偏差

#### 文档视角（只凭 .md）

| required_fact | 覆盖 | 出处 |
|---------------|------|------|
| RF 两随机=样本随机+特征随机 | PASS | 02.md "双重随机（样本随机+特征随机）让树去相关" |
| Voting 投票/加权平均组合 | PASS | 02.md "hard=多数类投票，soft=平均 predict_proba 概率" |
| Stacking 用元模型学习组合 | PASS | 02.md "用 final_estimator（元学习器）学习如何最优组合" |
| Bagging 并行独立有放回采样降方差 | PASS | 03.md "Bagging 降方差（树独立并行）" |
| Boosting 串行纠正前一轮错误降偏差 | PASS | 03.md "Boosting 降偏差（树串行纠错）" |

文档视角：3/3 required_facts PASS

#### 代码视角（只凭 .py）

| required_fact | 覆盖 | 出处 |
|---------------|------|------|
| RF 两随机=样本随机+特征随机 | PASS | 02.py 注释 "RandomForest = Bagging + 在分裂时只考虑特征子集"（Bagging=样本随机，特征子集=特征随机） |
| Voting 投票/加权平均组合 | PASS | 02.py VotingClassifier voting="hard"(多数投票)/"soft"(平均概率) |
| Stacking 用元模型学习组合 | PASS | 02.py StackingClassifier + final_estimator=LogisticRegression + 注释 "用元学习器学习如何组合" |
| Bagging 并行独立有放回采样降方差 | PASS(修复后) | 03.py 注释 "Bagging 并行独立有放回采样→降方差"；02.py BaggingClassifier n_estimators=100 |
| Boosting 串行纠正前一轮错误降偏差 | PASS(修复后) | 03.py 注释 "Boosting 串行纠正前一轮错误→降偏差"；GradientBoosting "逐步拟合残差" |

代码视角：3/3 required_facts PASS（修复后）

## 三、结论

ch06 互验通过，层2两视角全部 required_facts 覆盖。修复 2 处冲突后全部 python3 重运行确认通过。
