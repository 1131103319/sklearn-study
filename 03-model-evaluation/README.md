# ch03 模型评估与交叉验证（进阶）

> 假设已掌握 ch01 的 train_test_split 和 ch02 的预处理。本章讲怎么科学地评估模型好坏。

## 学习目标
- 掌握分类指标（accuracy/precision/recall/f1/confusion_matrix）与多分类 average 参数
- 掌握回归指标（MSE/MAE/R²）与交叉验证（cross_val_score/cross_val_predict/cross_validate）
- 理解 ROC/AUC 与概率校准（CalibratedClassifierCV）概念

## 知识点

| 文件 | 主题 |
|------|------|
| [01-classification-metrics-dummy](01-classification-metrics-dummy.py) | accuracy/precision/recall/f1/confusion_matrix + average(micro/macro/weighted) + Dummy 基线 |
| [02-regression-cross-validation](02-regression-cross-validation.py) | MSE/MAE/R² + cross_val_score/cross_val_predict/cross_validate |
| [03-roc-auc-calibration](03-roc-auc-calibration.py) | ROC/AUC + classification_report + CalibratedClassifierCV |

## 核心心法
1. **没有万能指标**：accuracy 骗人（不平衡数据），需看 precision/recall/f1 全套。
2. **交叉验证 > 单次划分**：K 折 CV 评估更稳健，是模型选择的标配。
3. **永远设基线**：先跑 DummyClassifier，模型必须显著超过它才有意义。

## 运行方式
```bash
python3 01-classification-metrics-dummy.py
python3 02-regression-cross-validation.py
python3 03-roc-auc-calibration.py
```

## 下一章
→ [ch04 线性模型与朴素贝叶斯](../04-linear-models-naivebayes/README.md)
