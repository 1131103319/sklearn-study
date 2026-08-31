# ch11 类别不平衡·概率校准·多输出评估报告

## 一、章内角色互验

### 1. 比喻与定义一致性
- 01 md：类别不平衡="考试 95% 送分题 5% 难题"，accuracy 假象与定义一致。
- 02 md：概率校准="体温计刻度修正"，TransformedTargetRegressor="戴凸透镜量身高再摘掉换算"，与定义一致。
- 03 md：多标签="一张图同时贴多个标签"，MultiOutputClassifier 每列独立训练，与定义一致。
- 全部通过。

### 2. 代码行为/输出与 md 定义对齐
- 01：默认模型少数类 recall=0.26/precision=0.80，md 一致；class_weight recall 0.26→0.87、precision 0.80→0.23，md 一致；SMOTE f1=0.40 最高，md 一致；不平衡比 15.7:1 匹配。
- 02：Brier 0.0867→0.0835(sigmoid)→0.0803(isotonic)，md 一致；可靠性曲线数值逐行匹配；R² 0.4535→0.8946 匹配。
- 03：Y.shape=(300,4)，各列正例比例 [0.36,0.63,0.56,0.53] 匹配；训练准确率 [0.90,0.88,0.86,0.88] 匹配；子集准确率 0.4778 匹配；各列 f1 [0.82,0.83,0.84,0.89] 匹配；各列 R² [0.57,0.76,0.90] 匹配。
- 全部通过。

### 3. 易错点与代码相关
- 01：SMOTE 只在训练集做——代码 smote.fit_resample(X_train, y_train) 只用训练集，相关；imblearn.pipeline.Pipeline 在 CV 里使用——md 提醒，相关。
- 02：校准用独立数据——CalibratedClassifierCV 内部 CV 划分，相关；isotonic 小数据过拟合——数据 2000 样本用 isotonic，相关。
- 03：y 必须 2D——代码 Y.shape=(300,4)，相关；predict_proba 返回列表——md 提醒，相关。
- 全部通过。

### 4. 预期输出与实际运行
- 三个脚本全部运行通过，预期输出与实际输出逐行一致。

### 5. 同章无矛盾
- 修复前发现 02 md/py 关于 ensemble 参数的描述有误：
  1. md 定义说"ensemble=False 在单个预训练模型上校准"——实际 ensemble=False 用 CV 获取无偏预测后重训，不要求预训练。
  2. md 逐字拆解说"ensemble=False 要求传入已 fit 的 base"和"ensemble='auto': base 已 fit 时选 False"——实际 auto 只对 FrozenEstimator 选 False，对普通已 fit 仍选 True。
  3. md 易错点说"传错状态会报错"——实测 ensemble=False/True 对已 fit/未 fit 都不报错。
  4. py 注释说"base 必须预训练"——不准确。
  已修正 md 3 处 + py 注释和预期输出。修复后重运行确认通过。
- 修复后无矛盾。

## 二、层2答题（两视角）

### 文档视角（只凭 .md）
- **为何不平衡不该看 accuracy**：95:5 数据全预测多数类就有 95% 准确率但少数类 recall≈0，accuracy 被多数类主导误导。01 md 明确阐述。覆盖。
- **SMOTE 为何只在训练集做**：在划分前重采样会数据泄露，合成样本进入测试集导致评估虚高。01 md 易错点明确。覆盖。
- **CalibratedClassifierCV 校准什么**：调整 predict_proba 使其数值等于真实条件概率（频率）。02 md 定义明确。覆盖。
- **TransformedTargetRegressor 用途**：对回归目标做变换（如 log）改善偏态，fit 时 transform、predict 时 inverse_transform。02 md 定义明确。覆盖。
- 全部 required_facts 覆盖。通过。

### 代码视角（只凭 .py）
- **accuracy 被主导**：01 py 默认模型 accuracy=0.95 但少数类 recall=0.26，classification_report 清楚显示。覆盖。
- **SMOTE 只在训练集**：01 py smote.fit_resample(X_train, y_train) 只用训练数据。覆盖。
- **CalibratedClassifierCV 校准**：02 py CalibratedClassifierCV(GaussianNB(), method='sigmoid'/'isotonic') 修正 predict_proba，Brier 分数下降。覆盖。
- **TransformedTargetRegressor**：02 py TransformedTargetRegressor(LinearRegression(), FunctionTransformer(np.log, np.exp))，R² 从 0.45→0.89。覆盖。
- 全部 required_facts 覆盖。通过。

## 三、修复记录
1. 02 md 定义：ensemble=False 描述从"在单个预训练模型上校准"改为"用交叉验证获取无偏预测再在全量数据上训练 base 并校准"。
2. 02 md 逐字拆解 3：ensemble=False 不再要求"已 fit"的 base；ensemble='auto' 从"base 已 fit 时选 False"改为"FrozenEstimator 时选 False"。
3. 02 md 易错点：从"传错状态会报错"改为"都不要求预训练，要校准已训练模型用 FrozenEstimator"。
4. 02 py 注释：从"base 必须预训练"改为"base 不需预训练"。
5. 02 py 预期输出/打印：ensemble=False 描述改为"用CV无偏预测+全量重训校准"。
- 修复后重运行 02 脚本确认通过。

## 四、结论
ch11 通过。8 个 required_facts 两视角全覆盖，3 个脚本输出与预期一致，5 处 ensemble 参数描述错误已修复。
