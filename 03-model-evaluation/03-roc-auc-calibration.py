# -*- coding: utf-8 -*-
"""
ch03-3: ROC/AUC 与分类报告 classification_report
        + 概率校准 CalibratedClassifierCV 概念
重点：ROC/AUC 评估概率排序质量；概率校准让 predict_proba 更接近真实概率。
"""
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import roc_curve, roc_auc_score, classification_report
from sklearn.calibration import CalibratedClassifierCV

# ──────────────────────────────────────────────
# 准备数据：乳腺癌二分类（正例=恶性=1）
# ──────────────────────────────────────────────
data = load_breast_cancer()
X, y = data.data, data.target
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

# ──────────────────────────────────────────────
# 1. ROC 曲线与 AUC
#    ROC: 以不同阈值画 TPR(召回) vs FPR(误报率)
#    AUC: ROC 曲线下面积，1=完美，0.5=随机，与阈值无关
# ──────────────────────────────────────────────
clf = LogisticRegression(max_iter=5000, random_state=42)
clf.fit(X_tr, y_tr)
y_proba = clf.predict_proba(X_te)[:, 1]  # 取正类概率

fpr, tpr, thresholds = roc_curve(y_te, y_proba)
auc = roc_auc_score(y_te, y_proba)
print("=== ROC / AUC ===")
print(f"AUC: {auc:.4f}  (1.0=完美, 0.5=随机)")
print(f"ROC 前 5 个阈值: {thresholds[:5].round(3)}")
print(f"对应 FPR: {fpr[:5].round(3)}")
print(f"对应 TPR: {tpr[:5].round(3)}")

# ──────────────────────────────────────────────
# 2. classification_report：完整分类报告
# ──────────────────────────────────────────────
print("\n=== classification_report ===")
y_pred = clf.predict(X_te)
print(classification_report(y_te, y_pred, target_names=data.target_names))

# ──────────────────────────────────────────────
# 3. 概率校准 CalibratedClassifierCV
#    SVM 的 decision_function 不直接给概率，predict_proba 是后拟合的，未必校准
#    CalibratedClassifierCV 用交叉验证校准概率输出
# ──────────────────────────────────────────────
print("=== 概率校准 ===")
# 原始 SVM（probability=True 启用 predict_proba，但可能未校准）
svm = SVC(probability=True, random_state=42)
svm.fit(X_tr, y_tr)
svm_proba = svm.predict_proba(X_te)[:, 1]
print(f"SVM 原始 AUC: {roc_auc_score(y_te, svm_proba):.4f}")

# 校准后的 SVM（默认 method='sigmoid' 即 Platt scaling）
svm_calibrated = CalibratedClassifierCV(svm, cv=3)
svm_calibrated.fit(X_tr, y_tr)
svm_cal_proba = svm_calibrated.predict_proba(X_te)[:, 1]
print(f"SVM 校准后 AUC: {roc_auc_score(y_te, svm_cal_proba):.4f}")

# 查看校准前后的概率分布差异（取前 5 个样本）
print("\n前 5 个样本正类概率:")
print("  原始 SVM :", svm_proba[:5].round(4))
print("  校准 SVM :", svm_cal_proba[:5].round(4))

# 预期输出:
# === ROC / AUC ===
# AUC: 0.9889  (1.0=完美, 0.5=随机)
# ROC 前 5 个阈值: [  inf 1.    0.992 0.992 0.909]
# 对应 FPR: [0.    0.    0.    0.016 0.016]
# 对应 TPR: [0.    0.009 0.598 0.598 0.879]
#
# === classification_report ===
#               precision    recall  f1-score   support
#
#    malignant       0.97      0.89      0.93        64
#       benign       0.94      0.98      0.96       107
#
#     accuracy                           0.95       171
#    macro avg       0.95      0.94      0.94       171
# weighted avg       0.95      0.95      0.95       171
#
# === 概率校准 ===
# SVM 原始 AUC: 0.9692
# SVM 校准后 AUC: 0.9695
#
# 前 5 个样本正类概率:
#   原始 SVM : [0.8745 0.9391 0.9783 0.0055 0.6562]
#   校准 SVM : [0.8548 0.9212 0.967  0.0117 0.6621]
