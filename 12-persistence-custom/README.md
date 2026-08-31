# ch12 模型持久化与自定义（高级·深水区）

> 前置：ch07 Pipeline。本章是 sklearn 工程化的最后一公里：把训练好的模型存下来部署、写自己的预处理组件、控制输出容器——从"会用 sklearn"到"能把 sklearn 工程落地"。

## 章节地图

| 小节 | 主题 | 核心类/函数 | 一句话 |
|------|------|------------|--------|
| 01 joblib 持久化 | 模型保存加载 | `joblib.dump`/`load` | 存整个 Pipeline 无损还原；注意版本兼容与安全 |
| 02 自定义 Transformer | 写自己的预处理组件 | `BaseEstimator` + `TransformerMixin` | 守 fit/transform 接口就能进 Pipeline、调参、clone |
| 03 set_output + set_config | 输出容器与全局配置 | `set_output` / `set_config` / `config_context` | pandas 输出带列名好调试；全局配置别忘还原 |

## 核心结论

1. **持久化用 joblib 不用 pickle**：joblib 高效处理 numpy 数组，是 sklearn 官方推荐。存整个 Pipeline（含预处理+模型）一键还原。
2. **加载后 predict 与原模型完全一致**：`array_equal`(predict) / `allclose`(predict_proba) 验证无损。
3. **自定义 Transformer 三铁律**：`__init__` 只赋值不计算、fit 返回 self、transform 不改状态。遵守就能和内置组件享受同等待遇（Pipeline/GridSearchCV/clone/joblib）。
4. **set_output 实例级 > set_config 全局级**：实例显式设过的不受全局影响；改完全局配置要还原（用 config_context 或手动 set_config(default)）。
5. **安全第一**：joblib.load ≡ pickle.load 可执行任意代码，绝不在服务端加载用户上传的模型文件。

## 速查 API

```python
import joblib
joblib.dump(pipe, "model.joblib", compress=3)     # 存
loaded = joblib.load("model.joblib")               # 读

# 自定义 Transformer
from sklearn.base import BaseEstimator, TransformerMixin
class MyTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, param=1.0): self.param = param   # 只赋值
    def fit(self, X, y=None): ...; return self          # 返回 self
    def transform(self, X): ...; return X_out           # 不改状态

# 输出容器与全局配置
from sklearn import set_config, get_config, config_context
scaler.set_output(transform="pandas")                # 实例级
set_config(transform_output="pandas")                # 全局级
with config_context(transform_output="pandas"): ...  # 临时，自动还原
```

## 运行

```bash
python3 01-joblib-persistence.py
python3 02-custom-transformer.py
python3 03-set-output-config.py
```
