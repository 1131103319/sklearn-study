# ch04 评估报告：线性模型与朴素贝叶斯

## 一、章内角色互验

### 1. 比喻与定义一致性

| 知识点 | 比喻师 | 定义 | 一致? |
|--------|--------|------|-------|
| Ridge | "戴橡皮筋收一点但不松手" | L2 正则，系数缩小不归零 | 一致 |
| Lasso | "直接砍掉不重要特征的手指" | L1 正则，系数精确归零做特征选择 | 一致 |
| LogisticRegression ovr | "请三个家教各管一门" | K 个二分类器取最高分 | 一致 |
| LogisticRegression multinomial | "一个老师教三门课一起考" | softmax 全局优化 | 一致 |
| 朴素贝叶斯 | "只看单科成绩就拍板" | 假设特征条件独立 | 一致 |
| SGD partial_fit | "做完一批题就学一批" | 增量训练，内存恒定 | 一致 |

### 2. 代码行为/输出与 md 定义对得上

- Ridge 输出非零系数=10（L2 不稀疏）→ md 定义"不会精确为 0"一致。
- Lasso 输出零系数个数=8/10（alpha=1.0）→ md 定义"精确压到 0"一致。
- GaussianNB 输出 theta_/var_（闭式解）→ md 定义"无需迭代"一致。
- SGD hinge loss predict_proba=False → md 定义"hinge 不支持 predict_proba"一致。
- SGD 增量准确率 0.69→0.80 → md 描述"随批次递增"一致。

### 3. 易错点与代码实际行为相关

- "Ridge 永不产生精确零" → 代码输出非零系数=10 印证。
- "Lasso 不收敛增大 max_iter" → 代码 max_iter=10000 印证。
- "alpha 含义因模型而异" → md 给出 Ridge(无 1/n) vs Lasso(有 1/n) 公式差异，与 sklearn 文档一致。
- "partial_fit 第一次忘记传 classes" → 代码 classes=np.unique(y) 印证。
- "hinge loss 调 predict_proba 报错" → 代码 hasattr 检查输出 False 印证。

### 4. 预期输出与实际运行一致性

三个脚本全部 python3 重运行通过，输出与 `# 预期输出:` 逐行一致。

### 5. 冲突修复

| 文件 | 冲突 | 修复 |
|------|------|------|
| 01-linear-regression-ridge-lasso.md L45 | L2 范数数值 "3.844→3.051" 与实际输出 "4.055→3.681" 不符 | 改为 "4.055→3.681" |
| 02-logistic-multiclass-naivebayes.py L59-61 | 代码视角缺少"朴素=条件独立"显式说明（层2代码视角 required_fact 缺失） | 添加注释说明 "朴素=假设特征条件独立，P(x1,...,xd|y)=∏P(xj|y)" |

## 二、层2答题（两视角）

### Q: Ridge vs Lasso 正则化区别？朴素贝叶斯为何"朴素"？SGD 增量学习 partial_fit 用途？

**required_facts:**
1. Ridge L2 正则(系数缩小不归零)
2. Lasso L1 正则(产生稀疏可归零做特征选择)
3. 朴素贝叶斯假设特征条件独立(朴素)
4. partial_fit 增量训练支持流式/大数据不全装入内存

#### 文档视角（只凭 .md）

| required_fact | 覆盖 | 出处 |
|---------------|------|------|
| Ridge L2 收缩不归零 | PASS | 01.md 定义 "alpha 越大系数整体收缩越强，但不会精确为 0" |
| Lasso L1 稀疏可归零做特征选择 | PASS | 01.md 定义 "越多系数被精确压到 0，自带特征选择" |
| 朴素贝叶斯假设特征条件独立 | PASS | 02.md "朴素指假设特征条件独立" |
| partial_fit 增量/流式/大数据 | PASS | 03.md "数据量>内存...来一批学一批，内存恒定" + "在线学习场景" |

文档视角：4/4 PASS

#### 代码视角（只凭 .py）

| required_fact | 覆盖 | 出处 |
|---------------|------|------|
| Ridge L2 收缩不归零 | PASS | 01.py Ridge 输出非零系数=10；代码注释 "alpha 越大收缩越强" |
| Lasso L1 稀疏可归零 | PASS | 01.py Lasso 输出零系数个数=8/10；代码注释 "压到精确 0" |
| 朴素贝叶斯假设特征条件独立 | PASS(修复后) | 02.py 注释 "朴素=假设特征条件独立，P(x1,...,xd|y)=∏P(xj|y)" |
| partial_fit 增量/流式/大数据 | PASS | 03.py 分批 partial_fit 循环 + 注释 "天然支持增量学习" |

代码视角：4/4 PASS（修复后）

## 三、结论

ch04 互验通过，层2两视角全部 required_facts 覆盖。修复 2 处冲突后全部 python3 重运行确认通过。
