# ch11 类别不平衡·概率校准·多输出（高级·深水区）

> 前置：ch03 模型评估（recall/f1/PR 曲线）、ch06 集成。本章是 sklearn 深水区：处理现实数据最棘手的三个问题——标签不均、概率失真、多目标输出。

## 章节地图

| 小节 | 主题 | 核心类 | 一句话 |
|------|------|--------|--------|
| 01 类别不平衡 | class_weight + 采样 | `class_weight='balanced'` / `SMOTE` / `RandomUnderSampler` | accuracy 在不平衡数据上是谎言，用 recall/f1 评估 |
| 02 概率校准+目标变换 | 概率可信度 + 偏态回归 | `CalibratedClassifierCV` / `TransformedTargetRegressor` | 让 predict_proba 数值=真实频率；log 变换救偏态回归 |
| 03 多标签/多输出 | 一样本多标签 | `MultiOutputClassifier` / `MultiOutputRegressor` | 每个标签列各训一个独立模型 |

## 核心结论

1. **不平衡数据第一选择是 `class_weight='balanced'`**：零成本一行参数，先试它，不够再上 SMOTE。
2. **accuracy 在不平衡数据上是谎言**：默认模型 accuracy 0.95 但少数类 recall 仅 0.26。评估用 recall/f1/PR-AUC。
3. **校准让概率数值可信**：朴素贝叶斯/SVM 概率失真，CalibratedClassifierCV 用 sigmoid/isotonic 修正。评估用 Brier/可靠性曲线不是 accuracy。
4. **多标签评估别用子集准确率**：太严格（4列全对才算对），用各列 f1 或 samples-average f1。
5. **SMOTE 必须只在训练集做**：在划分前重采样会数据泄露。CV 里要用 `imblearn.pipeline.Pipeline`。

## 速查 API

```python
# 不平衡
LogisticRegression(class_weight='balanced')          # 零成本
from imblearn.over_sampling import SMOTE             # imblearn 包，非 sklearn
from imblearn.under_sampling import RandomUnderSampler
X_res, y_res = SMOTE(random_state=42).fit_resample(X_train, y_train)

# 校准
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
CalibratedClassifierCV(base, method='sigmoid'|'isotonic', cv=5, ensemble=False)  # 1.7
from sklearn.metrics import brier_score_loss

# 目标变换
from sklearn.compose import TransformedTargetRegressor
TransformedTargetRegressor(regressor, transformer=FunctionTransformer(np.log, np.exp))

# 多输出
from sklearn.multioutput import MultiOutputClassifier, MultiOutputRegressor
MultiOutputClassifier(LogisticRegression()).fit(X, Y)   # Y 是 2D (n, n_labels)
```

## 运行

```bash
python3 01-class-imbalance.py          # 需 imblearn（已装）；未装则跳过采样部分
python3 02-calibration-target-transform.py
python3 03-multioutput.py
```
