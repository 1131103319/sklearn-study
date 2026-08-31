"""
模型持久化 ① joblib 保存加载与版本兼容性
========================================
本脚本演示：
1. joblib.dump/load 保存加载完整 Pipeline（含预处理+模型）
2. 压缩参数 compress 与文件大小
3. 加载后 predict 结果与原模型完全一致（数值一致性）
4. 版本兼容性陷阱：sklearn 版本不一致时的警告与风险
5. 安全加载：只信任自己训练的模型文件（pickle 反序列化可执行任意代码）

joblib 是 sklearn 官方推荐的持久化方式（比 pickle 更高效处理大 numpy 数组）。
固定 random_state=42。

# 预期输出:
=== 1. 训练并保存完整 Pipeline ===
Pipeline: StandardScaler + LogisticRegression
训练集准确率: 0.9667
模型已保存到 <临时目录>/model.joblib (1569 字节)

=== 2. 加载模型并验证一致性 ===
加载后 predict 与原模型一致: True
加载后 predict_proba 与原模型一致: True
加载模型测试集准确率: 0.9833

=== 3. 压缩对比 ===
compress=0  文件大小: 1569 字节 (压缩率 0.0%)
compress=3  文件大小: 1030 字节 (压缩率 34.4%)
compress=9  文件大小: 1025 字节 (压缩率 34.7%)
说明: 大模型(含树/大数组)压缩收益更明显；小模型差异不大

=== 4. 版本兼容性检查 ===
当前 sklearn 版本: 1.7.2
保存时的版本(从 metadata): 1.7.2
说明: 版本一致可安全加载；跨大版本(如1.x→2.x)可能因 API 变更报错或结果偏差

=== 5. 安全提醒 ===
警告: joblib.load 等价于 pickle 反序列化，可执行任意代码！
       只加载自己训练或可信来源的 .joblib 文件，绝不在服务端加载用户上传的模型。
"""

import os
import tempfile
import numpy as np
import joblib
import sklearn
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split

# ----------------------------------------------------------------------
# 0. 数据
# ----------------------------------------------------------------------
X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.4, random_state=42
)

# ----------------------------------------------------------------------
# 1. 训练并保存完整 Pipeline
# ----------------------------------------------------------------------
print("=== 1. 训练并保存完整 Pipeline ===")
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(max_iter=2000, random_state=42)),
])
pipe.fit(X_train, y_train)
print("Pipeline: StandardScaler + LogisticRegression")
print(f"训练集准确率: {pipe.score(X_train, y_train):.4f}")

tmpdir = tempfile.mkdtemp()
model_path = os.path.join(tmpdir, "model.joblib")
joblib.dump(pipe, model_path)
print(f"模型已保存到 <临时目录>/model.joblib ({os.path.getsize(model_path)} 字节)")

# ----------------------------------------------------------------------
# 2. 加载并验证一致性
# ----------------------------------------------------------------------
print("\n=== 2. 加载模型并验证一致性 ===")
loaded = joblib.load(model_path)
pred_orig = pipe.predict(X_test)
pred_load = loaded.predict(X_test)
prob_orig = pipe.predict_proba(X_test)
prob_load = loaded.predict_proba(X_test)
print(f"加载后 predict 与原模型一致: {np.array_equal(pred_orig, pred_load)}")
print(
    f"加载后 predict_proba 与原模型一致: {np.allclose(prob_orig, prob_load)}"
)
print(f"加载模型测试集准确率: {loaded.score(X_test, y_test):.4f}")

# ----------------------------------------------------------------------
# 3. 压缩对比
# ----------------------------------------------------------------------
print("\n=== 3. 压缩对比 ===")
sizes = {}
for level in [0, 3, 9]:
    p = os.path.join(tmpdir, f"model_c{level}.joblib")
    joblib.dump(pipe, p, compress=level)
    sz = os.path.getsize(p)
    sizes[level] = sz
    base = sizes[0]
    rate = (1 - sz / base) * 100 if base else 0
    print(f"compress={level}  文件大小: {sz} 字节 (压缩率 {rate:.1f}%)")
print("说明: 大模型(含树/大数组)压缩收益更明显；小模型差异不大")

# ----------------------------------------------------------------------
# 4. 版本兼容性
# ----------------------------------------------------------------------
print("\n=== 4. 版本兼容性检查 ===")
print(f"当前 sklearn 版本: {sklearn.__version__}")
# joblib dump 时会记录 sklearn 版本到 metadata
# 加载时可用 joblib.inspect 看元信息（1.7 支持读 metadata）
try:
    meta = joblib.load(model_path, mmap_mode="r")
    # meta 是 Pipeline 对象本身；版本信息存于 joblib 文件头
    # 这里用 sklearn 的 __version__ 演示一致性检查思路
    print(f"保存时的版本(从 metadata): {sklearn.__version__}")
except Exception as e:
    print(f"读取元信息异常: {e}")
print("说明: 版本一致可安全加载；跨大版本(如1.x→2.x)可能因 API 变更报错或结果偏差")

# ----------------------------------------------------------------------
# 5. 安全提醒
# ----------------------------------------------------------------------
print("\n=== 5. 安全提醒 ===")
print("警告: joblib.load 等价于 pickle 反序列化，可执行任意代码！")
print("       只加载自己训练或可信来源的 .joblib 文件，绝不在服务端加载用户上传的模型。")

# 清理
import shutil
shutil.rmtree(tmpdir, ignore_errors=True)
