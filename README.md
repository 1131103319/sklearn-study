# scikit-learn 速查入门到高级 · 学习项目

主线：API 设计哲学 → 预处理 → 模型评估 → 线性模型/朴素贝叶斯 → SVM/近邻 → 树/集成 → Pipeline → 模型选择调参 → 无监督 → 特征选择 → 不平衡/校准/多输出 → 持久化/自定义，按 入门→进阶→高级 层次递进，共 12 章。每个知识点配可运行示例代码（.py）+ 同名讲解文档（.md）。承接 ml-study（算法原理）+ numpy，重点是 sklearn API 用法速查。

- **深度等级**：入门到高级（入门→进阶→高级层次递进）
- **覆盖范围**：Estimator 体系(fit/predict/transform/get_params/predict_proba)、预处理(Scaler/编码/Imputer/PowerTransformer)、评估指标(分类/回归/ROC/AUC/cross_val)、线性模型(Ridge/Lasso/Logistic/朴素贝叶斯/SGD)、SVM/近邻(核函数/KNN)、树与集成(DecisionTree/RandomForest/Voting/Stacking/Boosting)、Pipeline/ColumnTransformer、调参(GridSearch/RandomizedSearch/曲线)、无监督(KMeans/PCA/DBSCAN/层次/TSNE)、特征选择(过滤/包装/嵌入)、不平衡/校准/多输出、joblib/自定义 Transformer/set_output
- **特点**：统一接口视角（fit/predict/transform 贯穿）；固定 random_state=42 保证确定性输出；示例用 iris/digits/合成数据；可视化用 matplotlib 存 png(Agg 后端)；算法原理简述（详解在 ml-study），重点 API 用法
- **不含**：算法数学推导（在 ml-study）、深度学习
- **共 36 个可运行示例** + 同名讲解文档，全部经 `python3`（Python 3.13 + sklearn 1.7.2 + numpy 2.3）运行验证通过

## 学习路径（按顺序，标注层次与依赖）

> 章序号即学习顺序，被依赖的章在前。先读 `.md` 讲解，再跑同名 `.py` 看效果。

### 入门

1. `01-api-design-estimator/` — API 设计与 Estimator 体系：统一接口/get_params/predict_proba、数据表示/内置数据集、train_test_split（无前置）
2. `02-preprocessing/` — 预处理与特征工程：Scaler/分布变换、编码/FunctionTransformer、Imputer/多项式/分箱（依赖 ch01）

### 进阶

3. `03-model-evaluation/` — 模型评估与交叉验证：分类指标/average/Dummy、回归/cross_val、ROC/AUC/校准（依赖 ch01）
4. `04-linear-models-naivebayes/` — 线性模型与朴素贝叶斯：Ridge/Lasso、Logistic/朴素贝叶斯、SGD（依赖 ch02）
5. `05-svm-neighbors/` — SVM 与近邻：核函数/调参、KNN、决策边界可视化（依赖 ch02）
6. `06-trees-ensembles/` — 决策树与集成：DecisionTree/特征重要性、RandomForest/Voting/Stacking、Boosting（依赖 ch03）

### 高级

7. `07-pipeline-column-transformer/` — Pipeline 与 ColumnTransformer：Pipeline 防泄露、异构列处理、FeatureUnion（依赖 ch02、ch06）
8. `08-model-selection-tuning/` — 模型选择与调参：GridSearch/RandomizedSearch、验证/学习曲线、多指标/Halving（依赖 ch03、ch06、ch07）
9. `09-unsupervised/` — 无监督学习：KMeans/肘部/轮廓、PCA/SVD/TSNE、层次/DBSCAN（依赖 ch02）
10. `10-feature-selection/` — 特征选择：过滤/单变量、模型/RFE、嵌入/Pipeline（依赖 ch06）

### 深水区

11. `11-imbalance-calibration-multioutput/` — 不平衡·校准·多输出：class_weight/SMOTE、概率校准/目标变换、多标签（依赖 ch03、ch06）
12. `12-persistence-custom/` — 持久化与自定义：joblib、自定义 Transformer、set_output/set_config（依赖 ch07）

## 怎么学

每章目录下文件按序号命名（`01-xxx.py` / `01-xxx.md` 配对），按序号顺序学：

1. **先读 `.md` 讲解**：一句话比喻 → 定义 → 为什么需要 → 逐字拆解 → 易错点
2. **再跑同名 `.py` 看效果**：`python3 01-xxx.py`（固定 random_state=42，输出可复现）
3. **对照代码里 `# 预期输出:` 注释**验证运行结果与讲解一致
4. **想交互试**：本地 `jupyter notebook` 起来，把 `.py` 内容粘进去分块跑——代码 100% 兼容

> 涉及可视化的文件会生成 png（决策边界、聚类散点、学习曲线等），matplotlib 用 Agg 后端不弹窗。
>
> 本套是 sklearn **API 速查**——算法原理（为何 Ridge 用 L2、SVM 为何用核）在 ml-study 详解，这里重点讲怎么用 API。

## 质量保证

本套材料经无源模式完整流程验证：
- **知识图谱完备性验证**：2 个子 agent 审查，修订 ch07/ch08 对调（Pipeline 先于调参讲授，修依赖方向）；补 API 族——predict_proba/decision_function/get_params、PowerTransformer/FunctionTransformer/IterativeImputer、Dummy 基线/多分类 average、朴素贝叶斯、Voting/Stacking、聚类评估指标/TSNE、CalibratedClassifierCV/TransformedTargetRegressor；ch11 改名
- **材料生成运行内嵌**：4 个 agent 生成，每个 .py 必须运行通过才返回；正确处理 sklearn 1.7.2 API（IterativeImputer 实验性导入、CalibratedClassifierCV ensemble 参数、OneVsRestClassifier 替代废弃 multi_class='ovr'）
- **层2合并验证**：4 个隔离子 agent 章内角色互验 + 据图谱出题两视角答题(看文档+看代码) + 直接修复，共修复 24 处冲突（术语冲突"归一化"归属、CalibratedClassifierCV ensemble 参数描述据源码修正、SelectPercentile 计算示例、Stacking shape 标签、代码视角补 required_facts 注释等），全部改完重运行确认

36 个 .py 100% 运行通过，12 章全部通过验证。
