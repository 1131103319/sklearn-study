"""
FeatureUnion 与 make_pipeline/make_column_transformer
=====================================================
本脚本演示：
1. FeatureUnion 并行做特征抽取再横向拼接(PCA 降维 + SelectKBest 选特征)
2. make_pipeline 简写：自动用类名小写作步骤名
3. make_column_transformer 简写：自动给列变换起名
4. FeatureUnion(横向并联) vs Pipeline(纵向串联) 的区别
5. 三者嵌套：Pipeline[ ColumnTransformer / FeatureUnion , 模型 ]

固定 random_state=42，示例用 iris。
"""

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.pipeline import Pipeline, FeatureUnion, make_pipeline
from sklearn.compose import ColumnTransformer, make_column_transformer
from sklearn.svm import SVC

# ----------------------------------------------------------------------
# 0. 数据
# ----------------------------------------------------------------------
iris = load_iris()
X, y = iris.data, iris.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# ----------------------------------------------------------------------
# 1. FeatureUnion：两条特征抽取线并行，输出横向拼接
#    线A: StandardScaler -> PCA(2维)        产出 2 列
#    线B: StandardScaler -> SelectKBest(2)  产出 2 列
#    拼接后共 4 列。
#    注意：两条线各自独立 fit，StandardScaler 会被学两次(无所谓，参数相同)。
# ----------------------------------------------------------------------
combined = FeatureUnion([
    ("pca", Pipeline([("scaler", StandardScaler()), ("pca", PCA(n_components=2, random_state=42))])),
    ("kbest", Pipeline([("scaler", StandardScaler()),
                        ("kbest", SelectKBest(f_classif, k=2))])),
])
combined.fit(X_train, y_train)
X_train_feat = combined.transform(X_train)
print(f"[FeatureUnion] 变换后形状: {X_train_feat.shape}  (PCA 2列 + KBest 2列 = 4列)")

# 嵌进总 Pipeline
clf_union = Pipeline([
    ("features", combined),
    ("svc", SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42)),
])
clf_union.fit(X_train, y_train)
print(f"[FeatureUnion + SVC] 测试准确率 = {clf_union.score(X_test, y_test):.4f}")

# ----------------------------------------------------------------------
# 2. make_pipeline 简写：步骤名自动用类名小写
#    等价于 Pipeline([("standardscaler", StandardScaler()), ("svc", SVC(...))])
# ----------------------------------------------------------------------
pipe_quick = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42))
pipe_quick.fit(X_train, y_train)
print(f"[make_pipeline] 测试准确率 = {pipe_quick.score(X_test, y_test):.4f}")
print("[make_pipeline] 步骤名:", pipe_quick.named_steps.keys())

# ----------------------------------------------------------------------
# 3. make_column_transformer 简写：等价于 ColumnTransformer 但少打字
#    演示：对 iris 前2列标准化、后2列标准化(此处仅演示 API，无类别列)
# ----------------------------------------------------------------------
ct = make_column_transformer(
    (StandardScaler(), [0, 1]),
    (StandardScaler(), [2, 3]),
    remainder="drop",
    verbose_feature_names_out=False,
)
ct.fit(X_train)
print(f"[make_column_transformer] 变换后形状: {ct.transform(X_train).shape}")
print("[make_column_transformer] 列名:", list(ct.get_feature_names_out()))

# ----------------------------------------------------------------------
# 4. 对比：FeatureUnion(横向并联) vs Pipeline(纵向串联)
#    - FeatureUnion: 多个 Transformer 并行，各自 transform 后 hstack，列数 = 各路之和
#    - Pipeline:     Transformer 串联，前者输出喂给后者，最终列数由最后一步决定
# ----------------------------------------------------------------------
print()
print("=== FeatureUnion vs Pipeline 关键区别 ===")
print("FeatureUnion: 并行, 输出 = 各路输出横向拼接 (列数相加)")
print("Pipeline:     串联, 输出 = 最后一步的输出   (数据流过每一步)")
print(f"本例 FeatureUnion 输出列数 = {X_train_feat.shape[1]} (2+2)")
print(f"本例 Pipeline 输出列数 = 2 (PCA 最后一步降到 2 维)")

# 5. 用 make_pipeline 拼一个完整流程做交叉验证
final = make_pipeline(StandardScaler(), PCA(n_components=2, random_state=42), SVC(random_state=42))
scores = cross_val_score(final, X, y, cv=5)
print(f"\n[make_pipeline(S+PCA+SVC) 5折CV] 均值={scores.mean():.4f} 标准差={scores.std():.4f}")

# 预期输出:
# [FeatureUnion] 变换后形状: (105, 4)  (PCA 2列 + KBest 2列 = 4列)
# [FeatureUnion + SVC] 测试准确率 = 0.9333
# [make_pipeline] 测试准确率 = 0.9333
# [make_pipeline] 步骤名: dict_keys(['standardscaler', 'svc'])
# [make_column_transformer] 变换后形状: (105, 4)
# [make_column_transformer] 列名: ['x0', 'x1', 'x2', 'x3']
#
# === FeatureUnion vs Pipeline 关键区别 ===
# FeatureUnion: 并行, 输出 = 各路输出横向拼接 (列数相加)
# Pipeline:     串联, 输出 = 最后一步的输出   (数据流过每一步)
# 本例 FeatureUnion 输出列数 = 4 (2+2)
# 本例 Pipeline 输出列数 = 2 (PCA 最后一步降到 2 维)
#
# [make_pipeline(S+PCA+SVC) 5折CV] 均值=0.9133 标准差=0.0452
