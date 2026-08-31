# ROC/AUC 与概率校准

## 一句话比喻
ROC 曲线像调安检门的灵敏度——门越灵敏（阈值低），真坏人都能抓住（recall 高），但好人也被误拦（FPR 高）。AUC 是这条曲线下的面积，衡量"不调灵敏度时的整体辨别力"。概率校准则像给温度计标定——让模型说的"80%可能是坏人"真的接近 80%。

## 定义
- **ROC 曲线**：以不同阈值画 TPR（真正例率）vs FPR（假正例率）的曲线。
- **AUC（曲线下面积）**：ROC 曲线下面积，1=完美分类，0.5=随机猜测，与阈值无关。
- **classification_report**：一键输出每类的 precision/recall/f1 + 全局汇总。
- **概率校准**：让 `predict_proba` 输出的概率更接近真实频率（如预测 0.8 的样本中真的有 80% 是正例）。
- **CalibratedClassifierCV**：用交叉验证校准模型概率输出的包装器。

## 为什么需要它
- accuracy 只看硬标签（阈值固定在 0.5），AUC 评估所有阈值下的整体辨别力。
- 很多场景需要概率而非标签：设自定义阈值、排序、风险评估。
- SVM 等模型的 `predict_proba` 未必校准（Platt scaling 拟合的），校准后概率更可信。

## 何时用
- 二分类评估 → ROC/AUC（尤其不平衡数据）
- 需要概率输出而非硬标签 → `predict_proba` + 校准
- 需要全面诊断 → classification_report
- 模型概率不可信 → CalibratedClassifierCV

## 逐字拆解

### ROC 曲线与 AUC
```python
y_proba = clf.predict_proba(X_test)[:, 1]    # 取正类概率
fpr, tpr, thresholds = roc_curve(y_test, y_proba)  # 三组数组
auc = roc_auc_score(y_test, y_proba)         # 标量
```
- `roc_curve` 返回 FPR、TPR、对应阈值三组数组，可用于画 ROC 曲线。
- `roc_auc_score` 直接算 AUC，只需 y_true 和正类概率。
- AUC 与阈值无关，评估的是**概率排序质量**。

### classification_report
```python
print(classification_report(y_test, y_pred, target_names=class_names))
# 输出每类 precision/recall/f1/support + macro/weighted 平均
```
- `support`：每类真实样本数。
- `macro avg`：各类等权平均；`weighted avg`：按样本数加权平均。

### 概率校准
```python
# SVM 默认不给概率，需 probability=True 或用 CalibratedClassifierCV
svm = SVC(probability=True)
calibrated = CalibratedClassifierCV(svm, cv=3, method='sigmoid')  # Platt scaling
calibrated.fit(X_train, y_train)
calibrated.predict_proba(X_test)  # 校准后的概率
```
- `method='sigmoid'`：Platt scaling，用 sigmoid 拟合（适合大多数场景）。
- `method='isotonic'`：保序回归，更灵活但需更多数据。
- 校准用交叉验证做，不会过拟合训练集。
- 校准改变概率值但不改变排序（AUC 基本不变），改善的是概率的**绝对值准确性**。

## 易错点
1. **多分类直接用 roc_auc_score**：需指定 `multi_class` 参数和 `average`，或用 `ovo`/`ovr` 策略。
2. **AUC 高不等于校准好**：AUC 评估排序，校准评估绝对值，两者独立。
3. **predict_proba 不等于真概率**：尤其是 SVM/朴素贝叶斯，需校准后才能当概率用。
4. **roc_curve 的第一个阈值是 inf**：对应"全部预测为负"的起点，正常现象。
5. **校准用训练集数据**：CalibratedClassifierCV 内部用 CV 防泄露，但最终评估仍需独立测试集。
