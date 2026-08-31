# -*- coding: utf-8 -*-
"""
ch03-1: 分类指标(accuracy/precision/recall/f1/confusion_matrix)
        + 多分类 average 参数(micro/macro/weighted) + Dummy 基线
重点：不同指标看不同侧面，没有万能指标；多分类需理解 average 参数差异。
"""
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
)

# ──────────────────────────────────────────────
# 准备数据：iris 三分类
# ──────────────────────────────────────────────
iris = load_iris()
X, y = iris.data, iris.target
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

clf = LogisticRegression(max_iter=200, random_state=42)
clf.fit(X_tr, y_tr)
y_pred = clf.predict(X_te)

# ──────────────────────────────────────────────
# 1. 基础指标：accuracy / precision / recall / f1
# ──────────────────────────────────────────────
print("=== 基础指标（多分类默认 average='weighted'）===")
print("accuracy:", round(accuracy_score(y_te, y_pred), 4))
print("precision:", round(precision_score(y_te, y_pred, average='weighted'), 4))
print("recall:", round(recall_score(y_te, y_pred, average='weighted'), 4))
print("f1:", round(f1_score(y_te, y_pred, average='weighted'), 4))

# ──────────────────────────────────────────────
# 2. confusion_matrix：直观看每类预测情况
#    行=真实类别，列=预测类别
# ──────────────────────────────────────────────
print("\n=== confusion_matrix ===")
cm = confusion_matrix(y_te, y_pred)
print(cm)
print("对角线=预测正确，非对角线=错误")

# ──────────────────────────────────────────────
# 3. 多分类 average 参数对比
#    micro: 全局算（所有样本一起），类不平衡时被大类主导
#    macro: 各类独立算后取平均（每类等权），小类也重要
#    weighted: 各类独立算后按样本数加权平均
# ──────────────────────────────────────────────
print("\n=== average 参数对比 (precision) ===")
for avg in ['micro', 'macro', 'weighted']:
    print(f"  {avg:8s}: {round(precision_score(y_te, y_pred, average=avg), 4)}")

# ──────────────────────────────────────────────
# 4. classification_report：一键输出每类+全局指标
# ──────────────────────────────────────────────
print("\n=== classification_report ===")
print(classification_report(y_te, y_pred, target_names=iris.target_names))

# ──────────────────────────────────────────────
# 5. Dummy 基线：用最简单策略的"傻"模型做下界参考
#    strategy='most_frequent' 预测最多类 / 'stratified' 按比例随机猜
# ──────────────────────────────────────────────
print("=== Dummy 基线 ===")
dummy = DummyClassifier(strategy='most_frequent', random_state=42)
dummy.fit(X_tr, y_tr)
y_dummy = dummy.predict(X_te)
print("Dummy(most_frequent) accuracy:", round(accuracy_score(y_te, y_dummy), 4))
print("你的模型 accuracy:", round(accuracy_score(y_te, y_pred), 4))
print("→ 模型必须显著超过 Dummy 才有意义")

# 预期输出:
# === 基础指标（多分类默认 average='weighted'）===
# accuracy: 0.9333
# precision: 0.9345
# recall: 0.9333
# f1: 0.9333
#
# === confusion_matrix ===
# [[15  0  0]
#  [ 0 14  1]
#  [ 0  2 13]]
# 对角线=预测正确，非对角线=错误
#
# === average 参数对比 (precision) ===
#   micro   : 0.9333
#   macro   : 0.9345
#   weighted: 0.9345
#
# === classification_report ===
#               precision    recall  f1-score   support
#
#       setosa       1.00      1.00      1.00        15
#   versicolor       0.88      0.93      0.90        15
#    virginica       0.93      0.87      0.90        15
#
#     accuracy                           0.93        45
#    macro avg       0.93      0.93      0.93        45
# weighted avg       0.93      0.93      0.93        45
#
# === Dummy 基线 ===
# Dummy(most_frequent) accuracy: 0.3333
# 你的模型 accuracy: 0.9333
# → 模型必须显著超过 Dummy 才有意义
