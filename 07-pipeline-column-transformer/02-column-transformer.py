"""
ColumnTransformer 异构列分别处理(数值/类别)
==========================================
本脚本演示：
1. 构造一张含「数值列 + 类别列」的合成 DataFrame(含缺失值)
2. ColumnTransformer 对数值列走「中位数填补 + 标准化」，对类别列走「众数填补 + 独热编码」
3. remainder='drop'(默认) vs 'passthrough' 的区别
4. 嵌进 Pipeline：预处理(列变换) + 分类器，一次 fit/predict
5. 用 get_feature_names_out 看变换后的列名

固定 random_state=42。
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(42)

# ----------------------------------------------------------------------
# 0. 构造合成表格：4 列数值 + 2 列类别(字符串)，故意注入少量缺失值
#    目标 y：数值列加权和 > 阈值 → 1，否则 0
# ----------------------------------------------------------------------
n = 200
num1 = rng.normal(0, 1, n)
num2 = rng.normal(2, 1.5, n)
num3 = rng.uniform(-1, 1, n)
num4 = rng.normal(-3, 0.8, n)
city = rng.choice(["北京", "上海", "广州", "深圳"], n)
color = rng.choice(["红", "绿", "蓝"], n)

df = pd.DataFrame({"num1": num1, "num2": num2, "num3": num3, "num4": num4,
                   "city": city, "color": color})
y = (0.6 * num1 + 0.4 * num2 - 0.3 * num4 + rng.normal(0, 0.3, n) > 0).astype(int)

# 注入缺失值：数值列 num2 与类别列 city 各挖 8 个空
miss_num = rng.choice(n, 8, replace=False)
miss_cat = rng.choice(n, 8, replace=False)
df.loc[miss_num, "num2"] = np.nan
df.loc[miss_cat, "city"] = np.nan
print("数据形状:", df.shape, "  含缺失值总数:", int(df.isna().sum().sum()))

X_train, X_test, y_train, y_test = train_test_split(df, y, test_size=0.3, random_state=42)

# ----------------------------------------------------------------------
# 1. 定义两套列处理流水线：数值列 / 类别列
# ----------------------------------------------------------------------
numeric_features = ["num1", "num2", "num3", "num4"]
numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),   # 数值缺失用中位数填
    ("scaler", StandardScaler()),
])
categorical_features = ["city", "color"]
categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),  # 类别缺失用众数填
    ("onehot", OneHotEncoder(handle_unknown="ignore")),    # 未知类别在测试集忽略
])

# ColumnTransformer：给不同列指定不同 transformer
preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features),
    ],
    remainder="drop",   # 其余列丢弃(默认)；'passthrough' 则原样保留
)

# ----------------------------------------------------------------------
# 2. 把 preprocessor 和分类器再串成总 Pipeline
# ----------------------------------------------------------------------
clf = Pipeline([
    ("preprocess", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
])
clf.fit(X_train, y_train)
acc = clf.score(X_test, y_test)
print(f"[ColumnTransformer + LR] 测试准确率 = {acc:.4f}")

# ----------------------------------------------------------------------
# 3. 看变换后的特征形状与列名
#    preprocessor 也可单独 fit_transform 检查中间产物
# ----------------------------------------------------------------------
preprocessor.fit(X_train)
X_train_t = preprocessor.transform(X_train)
print("变换后训练集形状:", X_train_t.shape, " (4 数值 + 4 城市 + 3 颜色 = 11)")
names = preprocessor.get_feature_names_out()
print("变换后列名:", list(names))

# ----------------------------------------------------------------------
# 4. remainder 对比：把 num4 排除在显式处理后，用 passthrough 原样保留
# ----------------------------------------------------------------------
preprocessor_pt = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, ["num1", "num2", "num3"]),
        ("cat", categorical_transformer, ["city", "color"]),
    ],
    remainder="passthrough",   # num4 不进 num 流水线，原样追加到末尾
)
preprocessor_pt.fit(X_train)
X_pt = preprocessor_pt.transform(X_train)
print(f"[remainder=passthrough] 变换后形状: {X_pt.shape} (3标准化 + 4城市 + 3颜色 + 1原样num4 = 11)")

# 预期输出:
# 数据形状: (200, 6)   含缺失值总数: 16
# [ColumnTransformer + LR] 测试准确率 = 0.9500
# 变换后训练集形状: (140, 11)  (4 数值 + 4 城市 + 3 颜色 = 11)
# 变换后列名: ['num__num1', 'num__num2', 'num__num3', 'num__num4', 'cat__city_上海', 'cat__city_北京', 'cat__city_广州', 'cat__city_深圳', 'cat__color_红', 'cat__color_绿', 'cat__color_蓝']
# [remainder=passthrough] 变换后形状: (140, 11) (3标准化 + 4城市 + 3颜色 + 1原样num4 = 11)
