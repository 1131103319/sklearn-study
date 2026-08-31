"""
Pipeline 串联预处理+模型与 fit/predict 流程
============================================
本脚本演示：
1. 手动按步骤做预处理+训练（容易漏 transform / 数据泄露）
2. 用 Pipeline 把 StandardScaler + SVC 串成单一 Estimator
3. Pipeline 的 fit / predict / score 一次完成
4. 用 named_steps 访问内部步骤、查看已学参数
5. Pipeline 用于 cross_val_score —— 交叉验证里预处理在每折内部完成

固定 random_state=42，示例用 iris。
"""

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline

# ----------------------------------------------------------------------
# 0. 加载数据并划分
# ----------------------------------------------------------------------
iris = load_iris()
X, y = iris.data, iris.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)
print("训练集:", X_train.shape, "测试集:", X_test.shape)

# ----------------------------------------------------------------------
# 1.【反面教材】手动分步：先 fit scaler 再 transform，再 fit 模型
#    缺点：步骤多了容易漏掉 transform；写到一半换数据容易泄露测试集信息；
#          无法直接交给 cross_val_score / GridSearchCV。
# ----------------------------------------------------------------------
scaler_manual = StandardScaler()
X_train_scaled = scaler_manual.fit_transform(X_train)   # 只在训练集上 fit
X_test_scaled = scaler_manual.transform(X_test)         # 测试集只能 transform
clf_manual = SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42)
clf_manual.fit(X_train_scaled, y_train)
acc_manual = clf_manual.score(X_test_scaled, y_test)
print(f"[手动分步] 测试准确率 = {acc_manual:.4f}")

# ----------------------------------------------------------------------
# 2.【正解】Pipeline：把 (名字, 步骤) 列表串成单一 Estimator
#    关键：fit 时按顺序依次 fit_transform，predict 时按顺序依次 transform。
# ----------------------------------------------------------------------
pipe = Pipeline([
    ("scaler", StandardScaler()),                       # 第 1 步：标准化
    ("svc", SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42)),  # 第 2 步：分类器
])

# 整条流水线一次 fit：内部自动 scaler.fit_transform -> svc.fit
# 步骤名 "scaler"/"svc" 也是调参前缀：GridSearchCV 里写 "svc__C"、"scaler__with_mean"（步骤名__参数名）
pipe.fit(X_train, y_train)

# 整条流水线一次 predict：内部自动 scaler.transform -> svc.predict
acc_pipe = pipe.score(X_test, y_test)
print(f"[Pipeline ] 测试准确率 = {acc_pipe:.4f}")

# ----------------------------------------------------------------------
# 3. 访问内部步骤与已学参数
#    named_steps 用步骤名字取出对应对象（也可用 pipe[0], pipe["scaler"]）
# ----------------------------------------------------------------------
print("Pipeline 步骤:", pipe.named_steps.keys())
scaler_in_pipe = pipe.named_steps["scaler"]
print("标准化器均值(前2维):", np.round(scaler_in_pipe.mean_[:2], 4))
print("标准化器方差(前2维):", np.round(scaler_in_pipe.var_[:2], 4))
svc_in_pipe = pipe.named_steps["svc"]
print("SVC 支持向量个数:", svc_in_pipe.n_support_, "总和 =", svc_in_pipe.n_support_.sum())

# ----------------------------------------------------------------------
# 4. Pipeline 直接喂给 cross_val_score：每折内部独立 fit/transform，杜绝泄露
#    （手动写交叉验证时，scaler 必须在每折的训练折内重新 fit）
# ----------------------------------------------------------------------
scores = cross_val_score(pipe, X, y, cv=5)
print(f"[5 折 CV] 每折准确率 = {np.round(scores, 4)}")
print(f"[5 折 CV] 均值 = {scores.mean():.4f}  标准差 = {scores.std():.4f}")

# 预期输出:
# 训练集: (105, 4) 测试集: (45, 4)
# [手动分步] 测试准确率 = 0.9333
# [Pipeline ] 测试准确率 = 0.9333
# Pipeline 步骤: dict_keys(['scaler', 'svc'])
# 标准化器均值(前2维): [5.8733 3.0552]
# 标准化器方差(前2维): [0.7376 0.207 ]
# SVC 支持向量个数: [ 6 18 16] 总和 = 40
# [5 折 CV] 每折准确率 = [0.9667 0.9667 0.9667 0.9333 1.    ]
# [5 折 CV] 均值 = 0.9667  标准差 = 0.0211
