# 自定义 Transformer ② BaseEstimator + TransformerMixin

> 配套代码：`02-custom-transformer.py`（ClipOutlier 无状态 + OutlierCounter 有状态 + Pipeline + GridSearchCV，可直接运行）

## 一句话比喻

**自定义 Transformer 像"按自己规格造一个零件，装进标准流水线"**：sklearn 的 Pipeline 是标准流水线，所有零件（Transformer）只要遵守同一套接口（fit/transform）就能插进去。你按 `BaseEstimator + TransformerMixin` 的图纸造一个自己的零件（如"裁剪离群值"），它就能和 StandardScaler、LogisticRegression 一样进流水线、参与网格调参、被 clone/持久化——和官方零件享受同等待遇。

## 定义

- **BaseEstimator**：提供 `get_params`/`set_params`/`clone` 的基类。靠反射 `__init__` 的参数签名实现参数管理，要求 `__init__` 只赋值不计算。
- **TransformerMixin**：提供 `fit_transform`（默认 = fit 后 transform）的 mixin。你只需实现 `fit` 和 `transform`。
- **自定义 Transformer 三件套**：
  1. `__init__(self, param=...)`：只做 `self.param = param`，不计算。
  2. `fit(self, X, y=None)`：学统计量（有状态）或啥也不干（无状态），`return self`。
  3. `transform(self, X)`：用学到的参数变换 X，不改状态。
- **无状态 vs 有状态**：
  - 无状态：fit 不学东西，transform 只依赖 `__init__` 参数（如 ClipOutlier 按 clip 裁剪）。
  - 有状态：fit 从训练集学参数存为属性（如 OutlierCounter 学 mean_/std_），transform 用这些属性。

## 为什么需要它

- **内置预处理不够用**：sklearn 没有"按业务规则裁剪离群值""提取领域特征""调用外部 API 补数据"的 Transformer，需要自己写。
- **复用与组合**：自定义 Transformer 进 Pipeline 后，能和内置组件混用、参与 GridSearchCV 调参、被 joblib 持久化——一次实现处处可用。
- **数据泄露防护**：把"从训练集学阈值"的逻辑封进 Transformer 的 fit，放进 Pipeline 后交叉验证自动只在训练折 fit，杜绝手动操作的数据泄露。
- **可测试可维护**：Transformer 是独立类，单元测试 fit/transform 即可，比散落在脚本里的函数更规范。

## 何时用

- 预处理逻辑是自定义的（领域特征、业务裁剪规则、外部数据增强）→ 写 Transformer 进 Pipeline。
- 需要在 GridSearchCV 里调自定义参数 → Transformer 的 `__init__` 参数会自动成为可调超参（`步骤名__参数名`）。
- 简单无状态变换也可用 `FunctionTransformer(lambda x: ...)` 一行搞定，不必写类；但 `FunctionTransformer` 不支持有状态 fit。

## 逐字拆解

**1) ClipOutlier（无状态）**
- `__init__(self, clip=3.0)`：只赋值。
- `fit`：`return self`，啥也不学。
- `transform`：`np.clip(X, -self.clip, self.clip)`，裁剪到 ±clip。
- 效果：5.0→3.0、-4.0→-3.0、3.9→3.0。无状态意味着 fit/transform 可随时调用，不依赖训练数据。

**2) OutlierCounter（有状态）**
- `fit`：学 `self.mean_`、`self.std_`、`self.lower_=mean-2σ`、`self.upper_=mean+2σ`（带下划线后缀是 sklearn 约定：fit 学到的属性名加 `_`）。
- `transform`：`(|x-mean|>2σ)` 标记离群，每行求和输出离群特征个数。
- 本课训练集 mean=[-0.14,-0.07]、std=[0.83,0.97]，新数据 [0,0]/[5,0]/[0.5,0.5]/[6,5]/[0,4] 离群个数 [0,1,0,2,1]。

**3) 进 Pipeline**
`Pipeline([('clip', ClipOutlier(3.0)), ('scaler', StandardScaler()), ('clf', LogisticRegression())])`。clip 先裁掉注入的极端值（50.0、-30.0），再标准化，再分类。测试准确率 0.9833。自定义 Transformer 与内置组件无缝协作。

**4) GridSearchCV 调自定义参数**
`param_grid={'clip__clip': [1.0,2.0,3.0,5.0]}`。`clip__clip` = 步骤名 `clip` + 双下划线 + 参数名 `clip`。最优 clip=5.0（裁剪最少，因为 iris 离群值是人工注入的极端点，clip=5 已足够去掉它们而不误伤正常值）。

**5) get_params/clone**
`ClipOutlier(clip=2.5).get_params()` → `{'clip': 2.5}`（BaseEstimator 反射 `__init__` 签名）。`clone(c)` → 新实例 `ClipOutlier(clip=2.5)`（未 fit 状态，参数相同）。clone 是 GridSearchCV 内部复制估计算器的机制。

## 易错点

- **`__init__` 绝不能做计算或改参数**：只能 `self.param = param`。不能 `self.param = param * 2` 或 `self.scale_ = compute()`。否则 get_params 反射失真、clone 行为异常。计算放 fit 里。
- **参数名必须与属性名一致**：`__init__(self, clip=...)` → `self.clip = clip`。BaseEstimator 靠名字一致来 get_params/set_params。写成 `self._clip = clip` 会导致参数丢失。
- **fit 必须返回 self**：`return self` 不能忘，否则 Pipeline 拿不到变换器对象。
- **transform 不能改 fit 学到的状态**：transform 应是纯函数（对 self 只读不写）。在 transform 里改 `self.xxx_` 会破坏交叉验证复用。
- **fit 学到的属性名加下划线后缀**：如 `self.mean_`。这是 sklearn 约定，区分"学到的"vs"用户传的"参数，也让 `get_params` 不把它们当超参。
- **不继承 TransformerMixin 会缺 fit_transform**：只继承 BaseEstimator 没有 fit_transform，Pipeline 需要它。两个都继承最省心。
- **numpy 输入要 copy**：`X.copy()` 再改，避免修改调用者的原数组（transform 约定为无副作用）。
