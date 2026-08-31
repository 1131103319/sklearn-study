# sklearn-study 层2综合验证汇总（12 章全）

验证方式：4 个隔离子 agent 分批负责（ch01-03 / ch04-06 / ch07-09 / ch10-12），每个 agent 读完所负责各章全部 .md + .py 后完成：① 章内角色互验查一致性、② 层2两视角答题（看文档视角 + 看代码视角对照 required_facts 判分）、③ 冲突直接修复并 `python3` 重运行确认。

## 总览

| 章节 | 主题 | 判定 | 冲突修复数 | required_facts 覆盖 |
|---|---|---|---|---|
| ch01 | api-design-estimator | 通过 | 3 | 全覆盖两视角 |
| ch02 | preprocessing | 通过 | 4 | 全覆盖两视角 |
| ch03 | model-evaluation | 通过 | 2 | 全覆盖两视角 |
| ch04 | linear-models-naivebayes | 通过 | 2 | 全覆盖两视角 |
| ch05 | svm-neighbors | 通过 | 2 | 全覆盖两视角 |
| ch06 | trees-ensembles | 通过 | 2 | 全覆盖两视角 |
| ch07 | pipeline-column-transformer | 通过 | 1 | 全覆盖两视角 |
| ch08 | model-selection-tuning | 通过 | 1 | 全覆盖两视角 |
| ch09 | unsupervised | 通过 | 0 | 全覆盖两视角 |
| ch10 | feature-selection | 通过 | 2 | 全覆盖两视角 |
| ch11 | imbalance-calibration-multioutput | 通过 | 5 | 全覆盖两视角 |
| ch12 | persistence-custom | 通过 | 0 | 全覆盖两视角 |

**合计修复 24 处冲突，12 章全部通过。**

## 修复明细

### ch01
- `01-unified-api-estimator.md/.py`: 补 get_params/set_params 与 GridSearchCV 关联说明
- `02-data-representation-datasets.md`: 拼写"特文名列表"→"特征名列表"

### ch02
- `01-scaling-distribution.md/.py`: 术语冲突——"归一化"原指 Normalizer(按行)，与 MinMaxScaler 矛盾；改为标准化=StandardScaler、归一化=MinMaxScaler
- `02-encoding-function.py`: print 标签"全0"与实际输出矛盾→"未见类别位=0"
- `03-imputation-polynomial-binning.py`: PolynomialFeatures 注释与 include_bias=False 不一致

### ch03
- `02-regression-cross-validation.md/.py`: cross_val_predict 用途缺"可用于ROC"

### ch04
- `01-linear-regression-ridge-lasso.md`: Ridge L2 范数数值错误修正
- `02-logistic-multiclass-naivebayes.py`: 补"朴素=特征条件独立"注释

### ch05
- `03-svm-kernel-visualization.md`: markdown 格式损坏 + 内容与代码实际做法矛盾
- `01-svc-svr-kernels.py`: 补"核函数映射高维"注释

### ch06
- `02-randomforest-bagging-voting-stacking.py`: Stacking coef_.shape 标签错误
- `03-gradient-boosting-hist-adaboost.py`: 补"Bagging降方差/Boosting降偏差"注释

### ch07
- `01-pipeline-basic.py`: 补 param_name 前缀(步骤名__参数名)注释使代码视角自洽

### ch08
- `03-multimetric-halving.py`: 抑制 HalvingGridSearchCV 小样本 CV 折的预期内 roc_auc_ovr 警告

### ch10
- `01-variance-univariate.md`: SelectPercentile 计算示例 20特征33%≈6→≈7
- `03-embedded-pipeline.md`: L1 C 阈值 C=0.05→C=0.01 才选0

### ch11
- `02-calibration-target-transform.md/.py`: CalibratedClassifierCV ensemble 参数描述错误 5 处（据 sklearn 1.7 源码修正：ensemble=False 用 CV 无偏预测+全量重训，不要求预训练）

## 重运行确认

全部 36 个 .py 文件修复后 `python3 文件.py` 重运行通过，预期输出注释与实际输出逐行一致。
