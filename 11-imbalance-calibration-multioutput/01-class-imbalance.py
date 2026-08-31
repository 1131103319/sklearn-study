"""
类别不平衡处理 ① class_weight + 采样法（SMOTE / RandomUnderSampler）
===================================================================
本脚本演示：
1. 构造不平衡数据（95:5），看默认模型偏向多数类
2. class_weight='balanced'：自动按反频率加权，无需改数据
3. RandomUnderSampler（imblearn）：随机删多数类样本到平衡
4. SMOTE（imblearn）：在少数类特征空间插值造新样本
5. 三种策略 vs 默认的 recall/precision/f1 对比

注意：SMOTE/RandomUnderSampler 在 imblearn 包（非 sklearn）。
若未装 imblearn，注释里有概念说明；本环境已装可跑。
固定 random_state=42。

# 预期输出:
=== 0. 不平衡数据 95:5 ===
训练集类别分布: {0: 470, 1: 30}, 不平衡比 15.7:1

=== 1. 默认模型（无加权，偏向多数类）===
              precision    recall  f1-score   support

           0       0.95      1.00      0.97       469
           1       0.80      0.26      0.39        31

    accuracy                           0.95       500
   macro avg       0.88      0.63      0.68       500
weighted avg       0.94      0.95      0.94       500

说明: 默认模型把少数类漏掉约3/4(recall=0.26)，accuracy 0.95 是假象

=== 2. class_weight='balanced'（不加权数据，改损失）===
              precision    recall  f1-score   support

           0       0.99      0.81      0.89       469
           1       0.23      0.87      0.37        31

    accuracy                           0.82       500
   macro avg       0.61      0.84      0.63       500
weighted avg       0.94      0.82      0.86       500

说明: 少数类 recall 升到 0.87，代价是 precision 降到 0.23(误报多)

=== 3. RandomUnderSampler（删多数类到 1:1）===
重采样后训练集: {0: 30, 1: 30}
              precision    recall  f1-score   support

           0       0.99      0.72      0.83       469
           1       0.18      0.90      0.29        31

    accuracy                           0.73       500
   macro avg       0.58      0.81      0.56       500
weighted avg       0.94      0.73      0.80       500

说明: 随机欠采样丢信息，但训练集变小训练快

=== 4. SMOTE（少数类插值过采样）===
重采样后训练集: {0: 470, 1: 470}
              precision    recall  f1-score   support

           0       0.99      0.83      0.91       469
           1       0.26      0.87      0.40        31

    accuracy                           0.84       500
   macro avg       0.62      0.85      0.65       500
weighted avg       0.94      0.84      0.87       500

说明: SMOTE 综合表现最好(少数类 f1=0.40)，既不丢多数类信息又补了少数类

=== 5. 策略对比 ===
策略                  少数类recall   少数类f1     macro-f1
默认                  0.26        0.39      0.68
class_weight        0.87        0.37      0.63
RandomUnderSampler  0.90        0.29      0.56
SMOTE               0.87        0.40      0.65
"""

import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, f1_score, recall_score

# imblearn 可选；装了才用采样法
try:
    from imblearn.over_sampling import SMOTE
    from imblearn.under_sampling import RandomUnderSampler
    HAS_IMBLEARN = True
except ImportError:
    HAS_IMBLEARN = False

# ----------------------------------------------------------------------
# 0. 构造 95:5 不平衡数据
# ----------------------------------------------------------------------
X, y = make_classification(
    n_samples=1000,
    n_features=10,
    n_informative=4,
    n_redundant=2,
    n_clusters_per_class=1,
    weights=[0.95],        # 95% 类0, 5% 类1
    flip_y=0.02,
    random_state=42,
)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.5, random_state=42
)


def dist(y):
    c = np.bincount(y)
    return "{" + f"0: {c[0]}, 1: {c[1]}" + "}"


print("=== 0. 不平衡数据 95:5 ===")
print(f"训练集类别分布: {dist(y_train)}, 不平衡比 {max(np.bincount(y_train))/min(np.bincount(y_train)):.1f}:1")

results = []  # (name, y_pred)

# ----------------------------------------------------------------------
# 1. 默认模型
# ----------------------------------------------------------------------
print("\n=== 1. 默认模型（无加权，偏向多数类）===")
clf = LogisticRegression(max_iter=2000, random_state=42).fit(X_train, y_train)
yp = clf.predict(X_test)
print(classification_report(y_test, yp, digits=2))
print("说明: 默认模型把少数类漏掉约3/4(recall=0.26)，accuracy 0.95 是假象")
results.append(("默认", yp))

# ----------------------------------------------------------------------
# 2. class_weight='balanced'
# ----------------------------------------------------------------------
print("\n=== 2. class_weight='balanced'（不加权数据，改损失）===")
clf_bw = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42).fit(
    X_train, y_train
)
yp_bw = clf_bw.predict(X_test)
print(classification_report(y_test, yp_bw, digits=2))
print("说明: 少数类 recall 升到 0.87，代价是 precision 降到 0.23(误报多)")
results.append(("class_weight", yp_bw))

if HAS_IMBLEARN:
    # ------------------------------------------------------------------
    # 3. RandomUnderSampler（随机欠采样）
    # ------------------------------------------------------------------
    print("\n=== 3. RandomUnderSampler（删多数类到 1:1）===")
    rus = RandomUnderSampler(random_state=42)
    X_rus, y_rus = rus.fit_resample(X_train, y_train)
    print(f"重采样后训练集: {dist(y_rus)}")
    clf_rus = LogisticRegression(max_iter=2000, random_state=42).fit(X_rus, y_rus)
    yp_rus = clf_rus.predict(X_test)
    print(classification_report(y_test, yp_rus, digits=2))
    print("说明: 随机欠采样丢信息，但训练集变小训练快")
    results.append(("RandomUnderSampler", yp_rus))

    # ------------------------------------------------------------------
    # 4. SMOTE（合成少数类过采样）
    # ------------------------------------------------------------------
    print("\n=== 4. SMOTE（少数类插值过采样）===")
    smote = SMOTE(random_state=42)
    X_smt, y_smt = smote.fit_resample(X_train, y_train)
    print(f"重采样后训练集: {dist(y_smt)}")
    clf_smt = LogisticRegression(max_iter=2000, random_state=42).fit(X_smt, y_smt)
    yp_smt = clf_smt.predict(X_test)
    print(classification_report(y_test, yp_smt, digits=2))
    print("说明: SMOTE 综合表现最好(少数类 f1=0.40)，既不丢多数类信息又补了少数类")
    results.append(("SMOTE", yp_smt))
else:
    print("\n=== 3/4. 跳过采样法（未安装 imblearn）===")
    print("概念: SMOTE 对少数类样本在特征空间连线插值造新样本；")
    print("      RandomUnderSampler 随机删多数类样本到平衡。")
    print("      用 pip install imbalanced-learn 启用。")

# ----------------------------------------------------------------------
# 5. 策略对比
# ----------------------------------------------------------------------
print("\n=== 5. 策略对比 ===")
print(f"{'策略':<20}{'少数类recall':<12}{'少数类f1':<10}{'macro-f1'}")
for name, yp in results:
    rec1 = recall_score(y_test, yp, pos_label=1)
    f1_1 = f1_score(y_test, yp, pos_label=1, zero_division=0)
    macro = f1_score(y_test, yp, average="macro", zero_division=0)
    print(f"{name:<20}{rec1:<12.2f}{f1_1:<10.2f}{macro:.2f}")
