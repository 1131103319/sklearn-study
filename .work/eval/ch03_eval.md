# ch03 模型评估与交叉验证 — 综合验证报告

## 一、章内角色互验

### 1. 比喻与定义一致性
- 分类指标比喻"accuracy 像考试总分，precision 像'我说你不及格你真不及格了吗'，recall 像'真正不及格的人抓到了多少'"与定义一致。 ✓
- 交叉验证比喻"单次 train_test_split 像只考一次试，交叉验证像考 5 次取平均分"与定义一致。 ✓
- ROC 比喻"调安检门灵敏度——AUC 是曲线下面积，校准像给温度计标定"与定义一致。 ✓

### 2. 代码行为/输出与 md 定义对齐
- 01-classification-metrics: md 说 micro=全局算、macro=各类等权、weighted=按样本数加权；代码输出 micro=0.9333, macro=0.9345, weighted=0.9345。 ✓
- md 说 Dummy(most_frequent) 预测最多类；代码输出 accuracy=0.3333（iris 三类均等，猜最多类 1/3）。 ✓
- 02-regression-cross-validation: md 说 cross_val_score 返回每折分数、cross_val_predict 返回预测值；代码输出 5 个 R² 分数 + 预测值 shape=(200,)。 ✓
- md 说 scoring 用负值（neg_mean_squared_error）；代码 -cv_results['test_neg_mean_squared_error'] 取负还原。 ✓
- 03-roc-auc-calibration: md 说 AUC 与阈值无关、roc_curve 第一个阈值是 inf；代码输出 AUC=0.9889、thresholds[0]=inf。 ✓
- md 说 CalibratedClassifierCV 默认 method='sigmoid'(Platt scaling)；代码 CalibratedClassifierCV(svm, cv=3) 使用默认值，sklearn 1.7.2 默认确为 sigmoid。 ✓

### 3. 易错点与代码实际行为相关性
- "不平衡数据只看 accuracy" — 代码演示 Dummy 在平衡数据上 accuracy=0.3333 做基线对比。 ✓
- "多分类忘加 average 参数" — 代码 precision_score 显式传 average='weighted'/'micro'/'macro'。 ✓
- "scoring 的负号" — 代码用 neg_mean_squared_error 并取负还原。 ✓
- "roc_curve 第一个阈值是 inf" — 代码输出 thresholds[:5] 首值为 inf。 ✓
全部易错点与代码行为直接相关。 ✓

### 4. # 预期输出 注释与实际运行一致性
全部 3 个 .py 文件的预期输出注释与 `python3` 实际运行结果逐行匹配。 ✓

### 5. 同章无事实矛盾、术语统一
- average 参数 micro/macro/weighted 在 md 和 code 中定义一致。 ✓
- cross_val_score/cross_val_predict/cross_validate 三者区别在 md 和 code 中描述统一。 ✓

### 6. 发现并修复的冲突
| # | 文件 | 冲突 | 修复 |
|---|------|------|------|
| 1 | 02-regression-cross-validation.md | cross_val_predict 用途仅写"画图、残差分析"，未提 ROC/AUC，required_facts 要求"可用于ROC" | 添加"计算 ROC/AUC（可用 method='predict_proba' 取交叉验证概率）" |
| 2 | 02-regression-cross-validation.py | cross_val_predict 注释未提 ROC，代码视角无法覆盖 required_facts"可用于ROC" | 注释添加"用于画图/计算整体指标/ROC 曲线（可用 method='predict_proba' 取概率）" |

修复后全部 `python3` 重运行通过。 ✓

---

## 二、层2答题（两视角）

### Q: 多分类 average 参数 micro/macro/weighted 区别？cross_val_predict vs cross_val_score 区别？Dummy 基线作用？

**required_facts:**
1. micro 全局算、macro 各类算后平均(不加权)、weighted 按各类样本数加权
2. cross_val_score 返回每折分数、cross_val_predict 返回交叉验证预测可用于ROC
3. Dummy 建立随机基线判断模型是否有意义

#### 文档视角（只看 .md）

| required_fact | 覆盖 | 出处 |
|---|---|---|
| micro 全局算 | ✓ | 01-classification-metrics-dummy.md 第 44,48 行："micro：所有样本一起算，大类主导" |
| macro 各类算后平均(不加权) | ✓ | 第 45,49 行："macro：每类等权"（等权=不加权） |
| weighted 按各类样本数加权 | ✓ | 第 46,50 行："weighted：按样本数加权" |
| cross_val_score 返回每折分数 | ✓ | 02-regression-cross-validation.md 第 38 行："返回 5 个 R² 分数，取 mean±std 评估" |
| cross_val_predict 返回交叉验证预测可用于ROC | ✓ | (修复后) 第 49 行："用于画图、残差分析、计算 ROC/AUC（可用 method='predict_proba' 取交叉验证概率）" |
| Dummy 建立随机基线判断模型是否有意义 | ✓ | 01-classification-metrics-dummy.md 第 13 行："提供性能下界基线" + 第 18 行："没有 Dummy 基线，你不知道 0.9 的准确率到底好不好" |

文档视角：全部 required_facts 覆盖。 ✓

#### 代码视角（只看 .py）

| required_fact | 覆盖 | 出处 |
|---|---|---|
| micro 全局算 | ✓ | 01-classification-metrics-dummy.py 第 48 行："# micro: 全局算（所有样本一起）" |
| macro 各类算后平均(不加权) | ✓ | 第 49 行："# macro: 各类独立算后取平均（每类等权）" |
| weighted 按各类样本数加权 | ✓ | 第 50 行："# weighted: 各类独立算后按样本数加权平均" |
| cross_val_score 返回每折分数 | ✓ | 02-regression-cross-validation.py 第 36 行："# 2. cross_val_score：K 折交叉验证，返回每折的分数" + 输出 5 个 R² |
| cross_val_predict 返回交叉验证预测可用于ROC | ✓ | (修复后) 第 45-46 行："# 用于画图/计算整体指标/ROC 曲线（可用 method='predict_proba' 取概率）" |
| Dummy 建立随机基线判断模型是否有意义 | ✓ | 01-classification-metrics-dummy.py 第 66 行："# 5. Dummy 基线：用最简单策略的'傻'模型做下界参考" + 第 72 行："→ 模型必须显著超过 Dummy 才有意义" |

代码视角：全部 required_facts 覆盖。 ✓

---

## 三、最终判定

**通过** — 章内互验冲突全部修复，层2两视角全部 required_facts 覆盖，全部 .py 重运行通过。
