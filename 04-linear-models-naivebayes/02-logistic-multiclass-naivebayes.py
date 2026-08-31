"""
LogisticRegression 多分类策略 + 朴素贝叶斯（GaussianNB/MultinomialNB/BernoulliNB）
==============================================================================
本脚本演示：
1. LogisticRegression 的多分类策略：multiclass=ovr（一对多）vs multinomial（softmax）
2. 三种朴素贝叶斯的适用数据类型与用法对比
   - GaussianNB：连续特征，假设高斯分布（iris）
   - MultinomialNB：计数/频次特征（文本词频）
   - BernoulliNB：0/1 二值特征（文本二值化）
3. 在 iris 上对比 LogisticRegression vs GaussianNB 的准确率与 predict_proba

固定 random_state=42。
"""

import warnings
warnings.filterwarnings("ignore")  # 抑制 multi_class 弃用告警

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.naive_bayes import GaussianNB, MultinomialNB, BernoulliNB
from sklearn.metrics import accuracy_score

# ----------------------------------------------------------------------
# 1. 加载 iris（3 分类，4 个连续特征）
# ----------------------------------------------------------------------
iris = load_iris()
X, y = iris.data, iris.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)
print("iris: X_train =", X_train.shape, "X_test =", X_test.shape, "类别 =", iris.target_names)

# ----------------------------------------------------------------------
# 2. LogisticRegression 多分类策略对比
#    ovr: 训练 K 个二分类器，每个"类 vs 其余"，取最高分
#    multinomial: 直接用 softmax 训练一个多分类器（loss=最小化交叉熵）
# ----------------------------------------------------------------------
print("\n=== LogisticRegression 多分类策略 ===")
# ovr: 用 OneVsRestClassifier 包装（1.7 推荐写法，原 multi_class='ovr' 将在 1.8 移除）
ovr_clf = OneVsRestClassifier(
    LogisticRegression(solver="lbfgs", max_iter=1000, random_state=42)
)
ovr_clf.fit(X_train, y_train)
ovr_acc = accuracy_score(y_test, ovr_clf.predict(X_test))
ovr_proba0 = ovr_clf.predict_proba(X_test[:1])[0]
print(f"  策略=          ovr  准确率={ovr_acc:.4f}  样本0概率={np.round(ovr_proba0, 4)}")

# multinomial: 默认行为，直接 softmax 多分类
multi_clf = LogisticRegression(solver="lbfgs", max_iter=1000, random_state=42)
multi_clf.fit(X_train, y_train)
multi_acc = accuracy_score(y_test, multi_clf.predict(X_test))
multi_proba0 = multi_clf.predict_proba(X_test[:1])[0]
print(f"  策略= multinomial  准确率={multi_acc:.4f}  样本0概率={np.round(multi_proba0, 4)}")

# ----------------------------------------------------------------------
# 3. GaussianNB：连续特征，假设各类内特征服从高斯分布
#    "朴素"= 假设特征条件独立，即 P(x1,...,xd|y) = ∏ P(xj|y)
#    因此每个特征可独立用一维高斯（均值 theta_ + 方差 var_）建模
#    无需调参，训练极快（闭式解），是强基线
# ----------------------------------------------------------------------
print("\n=== GaussianNB（连续特征）===")
gnb = GaussianNB()
gnb.fit(X_train, y_train)
gnb_acc = accuracy_score(y_test, gnb.predict(X_test))
print(f"  准确率={gnb_acc:.4f}")
print(f"  各类先验 prior={np.round(gnb.class_prior_, 4)}")
print(f"  各类各特征均值 theta=\n  {np.round(gnb.theta_, 3)}")
print(f"  各类各特征方差 var=\n  {np.round(gnb.var_, 3)}")

# ----------------------------------------------------------------------
# 4. MultinomialNB：计数/频次特征（如文本词频）
#    iris 特征全是正数，可以直接用（但不典型；典型场景是文本 TF）
#    alpha 是拉普拉斯平滑参数（防零概率）
# ----------------------------------------------------------------------
print("\n=== MultinomialNB（计数特征，alpha=1.0 拉普拉斯平滑）===")
mnb = MultinomialNB(alpha=1.0)
mnb.fit(X_train, y_train)
mnb_acc = accuracy_score(y_test, mnb.predict(X_test))
print(f"  准确率={mnb_acc:.4f}")

# ----------------------------------------------------------------------
# 5. BernoulliNB：0/1 二值特征
#    先把 iris 特征二值化（>均值记为 1），再训练
# ----------------------------------------------------------------------
print("\n=== BernoulliNB（二值特征，按各列中位数二值化）===")
median = np.median(X_train, axis=0)  # 每列单独的中位数阈值
X_train_bin = (X_train > median).astype(int)
X_test_bin = (X_test > median).astype(int)
bnb = BernoulliNB()
bnb.fit(X_train_bin, y_train)
bnb_acc = accuracy_score(y_test, bnb.predict(X_test_bin))
print(f"  准确率={bnb_acc:.4f}  （二值化丢失信息，准确率下降属正常）")

# ----------------------------------------------------------------------
# 6. 汇总对比表
# ----------------------------------------------------------------------
print("\n=== 汇总对比 ===")
print(f"  LogisticRegression(ovr)          准确率={ovr_acc:.4f}")
print(f"  LogisticRegression(multinomial)  准确率={multi_acc:.4f}")
print(f"  GaussianNB                       准确率={gnb_acc:.4f}")
print(f"  MultinomialNB                    准确率={mnb_acc:.4f}")
print(f"  BernoulliNB                      准确率={bnb_acc:.4f}")

# 预期输出:
# iris: X_train = (105, 4) X_test = (45, 4) 类别 = ['setosa' 'versicolor' 'virginica']
#
# === LogisticRegression 多分类策略 ===
#   策略=          ovr  准确率=0.8889  样本0概率=[0.     0.3523 0.6477]
#   策略= multinomial  准确率=0.9333  样本0概率=[0.     0.0323 0.9677]
#
# === GaussianNB（连续特征）===
#   准确率=0.9111
#   各类先验 prior=[0.3333 0.3333 0.3333]
#   各类各特征均值 theta=
#   [[4.989 3.426 1.486 0.24 ]
#  [5.949 2.731 4.237 1.309]
#  [6.683 3.009 5.631 2.069]]
#   各类各特征方差 var=
#   [[0.103 0.174 0.023 0.009]
#  [0.241 0.086 0.211 0.036]
#  [0.425 0.117 0.323 0.064]]
#
# === MultinomialNB（计数特征，alpha=1.0 拉普拉斯平滑）===
#   准确率=0.9778
#
# === BernoulliNB（二值特征，按各列中位数二值化）===
#   准确率=0.7333  （二值化丢失信息，准确率下降属正常）
#
# === 汇总对比 ===
#   LogisticRegression(ovr)          准确率=0.8889
#   LogisticRegression(multinomial)  准确率=0.9333
#   GaussianNB                       准确率=0.9111
#   MultinomialNB                    准确率=0.9778
#   BernoulliNB                      准确率=0.7333
