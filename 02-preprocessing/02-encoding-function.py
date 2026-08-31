# -*- coding: utf-8 -*-
"""
ch02-2: 编码(OrdinalEncoder/OneHotEncoder handle_unknown/LabelEncoder)
        + FunctionTransformer 自定义变换
重点：sklearn 不接受字符串特征，必须先编码成数值。
"""
import numpy as np
from sklearn.preprocessing import (
    OrdinalEncoder, OneHotEncoder, LabelEncoder, FunctionTransformer,
)

# ──────────────────────────────────────────────
# 1. OrdinalEncoder：把类别字符串编码为整数（每列独立编码）
#    适合有序类别（如"低/中/高"），无序类别用它会让模型以为有大小关系
# ──────────────────────────────────────────────
X_cat = np.array([
    ['低', '北京'],
    ['高', '上海'],
    ['中', '广州'],
    ['高', '北京'],
])
oe = OrdinalEncoder()
X_oe = oe.fit_transform(X_cat)
print("=== OrdinalEncoder ===")
print("编码结果:\n", X_oe)
print("类别映射:", oe.categories_)

# ──────────────────────────────────────────────
# 2. OneHotEncoder：把每个类别变成一列 0/1（独热编码）
#    适合无序类别。handle_unknown='ignore' 可处理测试集新类别
# ──────────────────────────────────────────────
ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
X_ohe = ohe.fit_transform(X_cat)
print("\n=== OneHotEncoder ===")
print("编码结果 shape:", X_ohe.shape)
print("编码结果:\n", X_ohe)
print("特征名:", ohe.get_feature_names_out())

# 测试集出现训练集没有的新类别"深圳"
X_new = np.array([['低', '深圳']])
X_new_ohe = ohe.transform(X_new)
print("新类别'深圳'编码(handle_unknown=ignore → 未见类别位=0):", X_new_ohe)

# ──────────────────────────────────────────────
# 3. LabelEncoder：把目标标签 y 编码为整数（只对一维 y 用，不对 X 用）
# ──────────────────────────────────────────────
y_str = np.array(['cat', 'dog', 'bird', 'dog', 'cat'])
le = LabelEncoder()
y_enc = le.fit_transform(y_str)
print("\n=== LabelEncoder ===")
print("原始标签:", y_str)
print("编码后:", y_enc)
print("反向解码:", le.inverse_transform([0, 1, 2]))
print("类别:", le.classes_)

# ──────────────────────────────────────────────
# 4. FunctionTransformer：把任意函数包装成 sklearn Transformer
#    使其能放入 Pipeline（ch07 讲），遵循 fit/transform 接口
# ──────────────────────────────────────────────
# 例1：对数变换（要求输入>0）
log_transformer = FunctionTransformer(np.log1p, validate=True)
X_pos = np.array([[1.0], [10.0], [100.0]])
X_log = log_transformer.fit_transform(X_pos)
print("\n=== FunctionTransformer (log1p) ===")
print("原始:", X_pos.flatten())
print("log1p 变换后:", X_log.flatten().round(4))

# 例2：自定义函数
def double_if_positive(X):
    return np.where(X > 0, X * 2, X)

custom_t = FunctionTransformer(double_if_positive, validate=True)
X_test = np.array([[-1.0], [2.0], [0.0]])
print("自定义变换(正数×2):", custom_t.fit_transform(X_test).flatten())

# 预期输出:
# === OrdinalEncoder ===
# 编码结果:
#  [[1. 1.]
#  [2. 0.]
#  [0. 2.]
#  [2. 1.]]
# 类别映射: [array(['中', '低', '高'], dtype='<U2'), array(['上海', '北京', '广州'], dtype='<U2')]
#
# === OneHotEncoder ===
# 编码结果 shape: (4, 6)
# 编码结果:
#  [[0. 1. 0. 0. 1. 0.]
#  [0. 0. 1. 1. 0. 0.]
#  [1. 0. 0. 0. 0. 1.]
#  [0. 0. 1. 0. 1. 0.]]
# 特征名: ['x0_中' 'x0_低' 'x0_高' 'x1_上海' 'x1_北京' 'x1_广州']
# 新类别'深圳'编码(handle_unknown=ignore → 未见类别位=0): [[0. 1. 0. 0. 0. 0.]]
#
# === LabelEncoder ===
# 原始标签: ['cat' 'dog' 'bird' 'dog' 'cat']
# 编码后: [1 2 0 2 1]
# 反向解码: ['bird' 'cat' 'dog']
# 类别: ['bird' 'cat' 'dog']
#
# === FunctionTransformer (log1p) ===
# 原始: [  1.  10. 100.]
# log1p 变换后: [0.6931 2.3979 4.6151]
# 自定义变换(正数×2): [-1.  4.  0.]
