# 概率校准 + 目标变换 ② CalibratedClassifierCV + TransformedTargetRegressor

> 配套代码：`02-calibration-target-transform.py`（Brier 分数 + 可靠性曲线 + sigmoid/isotonic 校准 + 目标变换回归，可直接运行）

## 一句话比喻

- **概率校准像"体温计刻度修正"**：模型说"80% 是正类"就像体温计显示 38°C——但你这体温计常年偏高，实际 37°C 才对应真实 80% 发烧率。校准就是拿一批已知答案的样本，把"模型说的概率"映射到"实际发生的频率"，让 80% 真的意味着 80%。
- **目标变换像"戴着凸透镜量身高再摘掉换算"**：回归目标 y 是右偏长尾（少数极大值拽歪模型），先 log 把它压成接近正态，模型在 log 空间学得舒服，预测时 exp 换回原空间。

## 定义

- **概率校准（Probability Calibration）**：调整 `predict_proba` 的输出，使其数值等于真实条件概率。模型分对类≠概率准（SVM/朴素贝叶斯/随机森林的概率常失真）。
- **Brier 分数**：`mean((prob - label)²)`，衡量概率预测的均方误差。越低越准。accuracy 只看 argmax，Brier 看概率数值本身。
- **可靠性曲线（calibration_curve）**：把预测概率分桶，每桶算"平均预测概率"vs"实际正例频率"。完美校准 = 对角线 y=x。
- **CalibratedClassifierCV**：元估计器。用交叉验证在原始模型输出上拟合一个校准映射：
  - `method='sigmoid'`（Platt Scaling）：拟合 `P = sigmoid(a·f + b)`，2 个参数，适合中量数据。
  - `method='isotonic'`（保序回归）：非参数单调映射，更灵活但需更多数据（>1000 样本）。
- **ensemble 参数（sklearn 1.7）**：`ensemble=False` 用交叉验证获取无偏预测再在全量数据上训练 base 并校准，最终 1 个模型+1 个校准器；`ensemble=True` 每折各训一个新模型+校准器集成。1.7 默认 `'auto'`。
- **TransformedTargetRegressor**：回归元估计器。`fit` 时对 y 做 `transform`（如 log），在变换空间拟合 regressor；`predict` 时对输出做 `inverse_transform`（如 exp）还原。

## 为什么需要它

- **很多模型概率不可信**：朴素贝叶斯把概率推向 0/1（过度自信）；SVM 到超平面距离不是概率；随机森林的"投票比例"在叶子纯时偏向 0/1。本课 GaussianNB 未校准时预测概率出现 0.0 和 1.0，但实际频率是 0.07 和 0.94——过度自信。
- **概率数值影响决策阈值**：风控系统说"违约概率 3%"才触发拒绝，如果模型实际是 7% 却报 3%，会漏掉风险。校准让概率数值可被业务直接使用。
- **校准不改变准确率但改善概率**：`predict`（argmax）通常不变，但 `predict_proba` 数值变可信。本课 Brier 0.0867→0.0803（isotonic），概率更准。
- **目标变换让线性模型胜任偏态回归**：y 是指数分布时直接线性回归 R²=0.45，log 变换后 R²=0.89——因为 log 让残差更接近正态、方差更稳定，线性模型假设得到满足。

## 何时用

- 模型概率要被业务直接使用（风控阈值、医疗风险、排序）→ 必须校准。
- 用 SVM/朴素贝叶斯/随机森林且需要概率 → 校准（LogisticRegression 通常已校准，可不校准）。
- 数据少（<1000）用 sigmoid；数据多用 isotonic。
- 回归目标明显右偏/长尾（如收入、价格、计数）→ TransformedTargetRegressor + log。
- 校准的评估用 Brier / 可靠性曲线 / log_loss，**不是 accuracy**。

## 逐字拆解

**1) Brier 分数对比**
未校准 0.0867 → sigmoid 0.0835 → isotonic 0.0803。isotonic 降得最多（更灵活）。注意 Brier 衡量的是概率值，accuracy 可能完全不变（因为 argmax 没变）。

**2) 可靠性曲线**
未校准预测概率 [0.0, 0.05, 0.54, 0.93, 1.0]，实际频率 [0.07, 0.09, 0.51, 0.9, 0.94]——第一桶预测 0.0 但实际 0.07（过度自信说"绝不可能"），末桶预测 1.0 但实际 0.94。校准后预测 [0.08, 0.1, 0.55, 0.89, 0.92]，与实际 [0.06, 0.1, 0.51, 0.91, 0.93] 更贴对角线。

**3) ensemble=True vs ensemble=False（sklearn 1.7）**
- `ensemble=False`：用交叉验证获取无偏预测（`cross_val_predict`），再在全量数据上训练 base 模型并拟合校准器，最终是"1 个模型 + 1 个校准器"。base 不需要预训练（内部会重训）。
- `ensemble=True`：cv 每折各训一个 base 模型 + 各自校准器，预测时取平均。更稳但更慢（重训 N 个模型）。
- 1.7 默认 `ensemble='auto'`：base 是 `FrozenEstimator` 时选 False，否则 True。

**4) TransformedTargetRegressor**
- `transformer=FunctionTransformer(np.log, np.exp)`：fit 时 `y'=log(y)`，LinearRegression 拟合 `X→y'`；predict 时 `y=exp(y')`。
- `check_inverse=False` 关掉"log/exp 严格互逆"检查（避免对 y≤0 报警告；本课 y>0 安全）。
- R² 从 0.45→0.89，因为 log 把指数尺度的 y 压成加性尺度，线性模型的"加性误差"假设成立。
- 也可传自定义 transformer（如 PowerTransformer）实现 Box-Cox 变换。

## 易错点

- **校准要用独立数据，不能在训练集自校准**：CalibratedClassifierCV 内部用 cv 划分，自动避免此问题。但若手动 `fit` 校准器，务必用未参与训练的数据。
- **isotonic 在小数据上过拟合**：<1000 样本时 isotonic 可能比 sigmoid 差（非参数拟合噪声）。经验法则：<1000 用 sigmoid，>1000 才用 isotonic。
- **ensemble 参数不要求 base 预训练**：`ensemble=False` 和 `ensemble=True` 都不要求 base 预训练——前者内部用 CV 获取无偏预测后重训，后者每折 clone 重训。若 base 已 fit 也不报错，只是内部会重新训练。要校准已训练好的模型，用 `FrozenEstimator` 包裹后再传给 `ensemble='auto'`（会自动选 False）。
- **TransformedTargetRegressor 的 y 不能有非正值（用 log 时）**：log(0)=−∞、log(负)报错。需先 `np.log1p` 或保证 y>0，或用 `QuantileTransformer(output_distribution='normal')` 做无约束变换。
- **校准后 predict 不一定变但 predict_proba 一定变**：别用 accuracy 验证校准是否生效，要用 Brier/log_loss/可靠性曲线。
- **CalibratedClassifierCV 不支持多标签**：它面向二分类/多分类。多标签需对每个标签列分别校准（配合 MultiOutputClassifier）。
