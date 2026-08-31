"""
set_output 输出容器 + set_config 全局配置 ③
=============================================
本脚本演示：
1. 默认输出：numpy ndarray
2. set_output(transform='pandas')：transform 输出 pandas DataFrame（带列名）
3. set_config 全局配置：transform_output / assume_finite / display
4. 全局配置 vs 实例级 set_output 的作用域区别
5. DataFrame 输出在 Pipeline 里的好处：列名保留、调试友好

set_output 是实例级配置（只影响该 transformer）；
set_config 是全局配置（影响此后所有 transformer）。
sklearn 1.4+ 引入 set_output，1.7 稳定。
固定 random_state=42。

# 预期输出:
=== 1. 默认输出：numpy ndarray ===
StandardScaler.transform 输出类型: <class 'numpy.ndarray'>
输出形状: (4, 3), 无列名

=== 2. set_output(transform='pandas') ===
StandardScaler.set_output(transform='pandas') 输出类型: <class 'pandas.core.frame.DataFrame'>
输出列名: Index(['feat_a', 'feat_b', 'feat_c'], dtype='object')
前3行:
   feat_a  feat_b  feat_c
0    0.35    1.18    0.52
1   -1.50   -1.52   -1.15
2   -0.12   -0.17   -0.73

=== 3. set_config 全局配置 ===
当前全局配置 transform_output: default
set_config(transform_output='pandas') 后: pandas
新建 StandardScaler(未调 set_output) 输出类型: <class 'pandas.core.frame.DataFrame'>
说明: 全局配置影响此后所有新建 transformer，无需逐个 set_output

=== 4. 全局 vs 实例级作用域 ===
实例级 set_output('default') 覆盖全局 'pandas': <class 'numpy.ndarray'>
恢复全局 default 后新建 transformer: <class 'numpy.ndarray'>
说明: 实例级 set_output 优先于全局 set_config；最后恢复 default 避免污染后续代码

=== 5. DataFrame 输出在 Pipeline 里的好处 ===
Pipeline(scaler + model) 用 pandas 输出:
  transform 后类型: <class 'pandas.core.frame.DataFrame'>
  列名保留: ['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)']
说明: DataFrame 输出让 Pipeline 中间步骤带列名，调试与列选择更直观
"""

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn import set_config, get_config, config_context

# ----------------------------------------------------------------------
# 0. 数据
# ----------------------------------------------------------------------
X_df = pd.DataFrame(
    np.array([[1.0, 10.0, 100.0], [-1.0, -10.0, -100.0],
              [0.5, 0.0, -50.0], [2.0, 5.0, 200.0]]),
    columns=["feat_a", "feat_b", "feat_c"],
)

# ----------------------------------------------------------------------
# 1. 默认输出：numpy ndarray
# ----------------------------------------------------------------------
print("=== 1. 默认输出：numpy ndarray ===")
sc = StandardScaler().fit(X_df)
out_default = sc.transform(X_df)
print(f"StandardScaler.transform 输出类型: {type(out_default)}")
print(f"输出形状: {out_default.shape}, 无列名")

# ----------------------------------------------------------------------
# 2. set_output(transform='pandas')：实例级，输出 DataFrame
# ----------------------------------------------------------------------
print("\n=== 2. set_output(transform='pandas') ===")
sc_pd = StandardScaler().set_output(transform="pandas").fit(X_df)
out_pd = sc_pd.transform(X_df)
print(f"StandardScaler.set_output(transform='pandas') 输出类型: {type(out_pd)}")
print(f"输出列名: {out_pd.columns}")
print("前3行:")
print(out_pd.head(3).round(2))

# ----------------------------------------------------------------------
# 3. set_config 全局配置
# ----------------------------------------------------------------------
print("\n=== 3. set_config 全局配置 ===")
print(f"当前全局配置 transform_output: {get_config()['transform_output']}")
set_config(transform_output="pandas")
print(f"set_config(transform_output='pandas') 后: {get_config()['transform_output']}")
# 新建 transformer 不调 set_output 也自动输出 DataFrame
sc_global = StandardScaler().fit(X_df)
print(f"新建 StandardScaler(未调 set_output) 输出类型: {type(sc_global.transform(X_df))}")
print("说明: 全局配置影响此后所有新建 transformer，无需逐个 set_output")

# ----------------------------------------------------------------------
# 4. 全局 vs 实例级作用域
# ----------------------------------------------------------------------
print("\n=== 4. 全局 vs 实例级作用域 ===")
# 实例级 set_output('default') 覆盖全局 'pandas'
sc_override = StandardScaler().set_output(transform="default").fit(X_df)
print(f"实例级 set_output('default') 覆盖全局 'pandas': {type(sc_override.transform(X_df))}")
# 恢复全局 default
set_config(transform_output="default")
sc_after = StandardScaler().fit(X_df)
print(f"恢复全局 default 后新建 transformer: {type(sc_after.transform(X_df))}")
print("说明: 实例级 set_output 优先于全局 set_config；最后恢复 default 避免污染后续代码")

# ----------------------------------------------------------------------
# 5. DataFrame 输出在 Pipeline 里的好处
# ----------------------------------------------------------------------
print("\n=== 5. DataFrame 输出在 Pipeline 里的好处 ===")
iris = load_iris()
X_iris = pd.DataFrame(iris.data, columns=iris.feature_names)
y_iris = iris.target

pipe = Pipeline([
    ("scaler", StandardScaler().set_output(transform="pandas")),
    ("clf", LogisticRegression(max_iter=2000, random_state=42)),
])
pipe.fit(X_iris, y_iris)
print("Pipeline(scaler + model) 用 pandas 输出:")
# 用切片看 scaler 的 transform 输出
trans_out = pipe[:-1].transform(X_iris)  # 取除最后一步外的 transform
print(f"  transform 后类型: {type(trans_out)}")
print(f"  列名保留: {list(trans_out.columns)}")
print("说明: DataFrame 输出让 Pipeline 中间步骤带列名，调试与列选择更直观")
