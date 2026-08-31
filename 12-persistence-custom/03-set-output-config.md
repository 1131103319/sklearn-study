# set_output 输出容器 + set_config 全局配置 ③

> 配套代码：`03-set-output-config.py`（pandas 输出 + 全局配置 + 作用域 + Pipeline 列名保留，可直接运行）

## 一句话比喻

- **set_output 像"给传送带出口装个贴标签机"**：默认 transform 吐出的是光秃秃的 numpy 数组（没列名），调试时不知道哪列是哪列。`set_output(transform='pandas')` 给出口装上贴标机，吐出带列名的 DataFrame，像快递贴了面单一样可读。
- **set_config 像"工厂总开关"**：set_output 是某台机器（实例）的开关；set_config 是全厂总开关，一拧所有新机器都按新设置出料。

## 定义

- **set_output(transform=...)**：实例级方法。`transform='pandas'` 让该 transformer 的 transform/fit_transform 输出 pandas DataFrame；`transform='default'` 输出 numpy ndarray。只影响调用它的那个实例。
- **set_config(\*\*kwargs)**：全局配置函数。`transform_output='pandas'` 让此后所有新建 transformer 默认输出 DataFrame。还支持 `assume_finite`（跳过 finite 检查加速）、`display`（diagram/text 打印风格）等。
- **get_config()**：读取当前全局配置。
- **config_context(\*\*kwargs)**：上下文管理器，临时改全局配置，with 块退出自动恢复。
- **作用域优先级**：实例级 set_output > 全局 set_config。实例显式设过 set_output 的，全局配置不影响它。

## 为什么需要它

- **列名是调试利器**：Pipeline 中间步骤输出 numpy 时，你不知道第 3 列是"年龄"还是"收入"。DataFrame 带列名，调试 `pipe[:-1].transform(X)` 一眼看清每列含义。本课 iris Pipeline 中间输出列名 `['sepal length (cm)', ...]` 保留。
- **下游列选择更安全**：ColumnTransformer 或自定义逻辑按列名操作时，DataFrame 输出让列名贯穿整个 Pipeline，不会因列顺序变化出错。
- **与 pandas 生态无缝**：输出 DataFrame 可直接喂给接受 DataFrame 的下游（可视化、特征工程、pandas 操作）。
- **全局配置省去逐个设置**：几十个 transformer 逐个 set_output 繁琐；`set_config(transform_output='pandas')` 一行全搞定。

## 何时用

- 调试 Pipeline 中间输出、需要列名 → `set_output(transform='pandas')` 或全局 set_config。
- 下游按列名操作 → DataFrame 输出。
- 生产推理追求速度、不需要列名 → 保持默认 ndarray（DataFrame 有额外开销）。
- 临时切换全局配置用 `with config_context(transform_output='pandas'): ...`，避免污染全局状态。

## 逐字拆解

**1) 默认 ndarray 输出**
`StandardScaler().fit(X_df).transform(X_df)` → `numpy.ndarray`，形状 (4,3)，无列名。这是 sklearn 1.4 之前的唯一行为。

**2) set_output(transform='pandas')**
`StandardScaler().set_output(transform='pandas').fit(X_df)` → transform 输出 `pandas.DataFrame`，列名 `['feat_a','feat_b','feat_c']` 保留。值是标准化后的 z-score（如 feat_a 行0=0.35）。set_output 要在 fit 前调用（它配置 fit 时记录列名的逻辑）。

**3) set_config 全局**
`get_config()['transform_output']` 默认 `'default'`。`set_config(transform_output='pandas')` 后，新建的 `StandardScaler()` 不调 set_output 也自动输出 DataFrame。全局开关影响此后所有新建实例。

**4) 实例级覆盖全局**
全局设为 pandas 后，`StandardScaler().set_output(transform='default')` 的实例仍输出 ndarray——实例级优先。本课最后 `set_config(transform_output='default')` 恢复全局默认，避免污染后续代码。这是良好习惯：改完全局配置要还原。

**5) Pipeline 列名保留**
iris DataFrame（列名 = feature_names）进 Pipeline，scaler 设了 pandas 输出。`pipe[:-1].transform(X_iris)` 输出 DataFrame，列名完整保留 `['sepal length (cm)', ...]`。中间步骤带列名让调试和列选择直观。

## 易错点

- **set_output 要在 fit 前调用**：fit 时才记录输入列名，fit 后再 set_output 不影响已 fit 的实例。正确顺序：`StandardScaler().set_output(transform='pandas').fit(X)`。
- **不是所有 transformer 都支持 pandas 输出**：1.7 下大多数内置 transformer 支持；某些特殊 estimator（如 TruncatedSVD 输出降维后无原始列名）输出列名会是 0,1,2...。自定义 Transformer 要支持 pandas 输出需在 fit 时记 `self.feature_names_in_` 并在 transform 用 pandas 构造（或继承 TransformerMixin 在 1.4+ 自动处理）。
- **改完全局配置不恢复会污染**：`set_config(transform_output='pandas')` 后不还原，同进程后续所有 sklearn 代码都受影响。用 `with config_context(...)` 或记得 `set_config(transform_output='default')` 还原。
- **DataFrame 输出有性能开销**：构造 DataFrame 比 ndarray 慢，大规模推理且不需列名时用 ndarray。生产环境通常 default，开发调试用 pandas。
- **set_output('polars')**：1.4+ 也支持 polars DataFrame 输出，需安装 polars。同理实例级。
- **全局 set_config 影响新建实例，不影响已创建实例**：已 fit 的 transformer 不会因 set_config 改变输出类型，除非重新 set_output+fit。
