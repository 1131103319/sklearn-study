# 模型持久化 ① joblib 保存加载与版本兼容性

> 配套代码：`01-joblib-persistence.py`（dump/load + 压缩 + 一致性验证 + 版本兼容 + 安全，可直接运行）

## 一句话比喻

**joblib 持久化像"把训练好的厨师团队整体速冻保存"**：训练一个 Pipeline 就像培养一支默契的厨师团队（预处理+模型各有分工）。joblib 把整支团队连同他们记住的所有"手感"（拟合参数、系数、统计量）速冻成一个文件；加载时原地解冻，立刻能上菜（predict），结果和训练完那一刻一模一样。

## 定义

- **joblib.dump(obj, path, compress=0)**：把 Python 对象（含 numpy 数组）序列化到磁盘。`compress` 0-9 控制压缩级别。
- **joblib.load(path)**：反序列化恢复对象。返回的对象与保存时状态完全一致。
- **为什么不用 pickle**：pickle 对大 numpy 数组效率低（逐元素序列化）；joblib 用特殊格式高效处理数组（支持 mmap 内存映射），是 sklearn 官方推荐。
- **版本兼容性**：joblib 文件本质是 pickle，绑定具体的 sklearn 类结构与版本。跨 sklearn 大版本（如 1.x→2.x）可能因类内部属性变化而加载失败或行为偏差。

## 为什么需要它

- **训练昂贵、推理廉价**：训练一个模型可能要几小时几天，推理只要毫秒。把训练成果存下来，部署时直接加载推理，不必重训。
- **可复现**：固定 random_state + 保存模型，任何人加载同一文件都能得到完全一致的预测结果。本课验证 `predict` 和 `predict_proba` 加载前后 `array_equal`/`allclose` 全 True。
- **压缩省空间**：含大数组（如随机森林上千棵树）的模型可能几百 MB，`compress=3` 通常能压到一半以下。本课小模型 compress=3 压缩 34.4%。
- **整个 Pipeline 一键存取**：joblib 存的是整个 Pipeline 对象，预处理参数和模型系数一起保存，部署时不会"忘了存 scaler 导致测试数据没标准化"。

## 何时用

- 模型训练完成、要部署/分享/复现 → `joblib.dump`。
- 网格搜索找到最优模型 → 存 `gs.best_estimator_`（含完整 Pipeline）。
- 生产推理服务启动 → `joblib.load` 一次，常驻内存服务请求。
- 大模型（>100MB）→ `compress=3` 平衡速度与体积；`compress=9` 更小但保存加载更慢。

## 逐字拆解

**1) dump 整个 Pipeline**
`joblib.dump(pipe, path)`：pipe 含 StandardScaler（mean_/scale_）和 LogisticRegression（coef_/intercept_），全部序列化。文件 1569 字节。注意存的是**已 fit** 的对象，未 fit 的对象存了也没用（没参数）。

**2) 一致性验证**
- `np.array_equal(pred_orig, pred_load)`：predict 是整数类别，用 array_equal 严格比对 → True。
- `np.allclose(prob_orig, prob_load)`：predict_proba 是浮点，用 allclose 容忍浮点误差 → True。
- 加载后 score=0.9833 与原模型一致。说明 joblib 是无损的。

**3) 压缩对比**
compress=0 → 1569 字节；compress=3 → 1030 字节（-34.4%）；compress=9 → 1025 字节（-34.7%）。小模型 3 和 9 差异小；大模型（含大数组）compress=3 性价比最高（压缩比 vs 速度的甜点）。compress 是 zlib 级别。

**4) 版本兼容性**
joblib 文件头记录了创建时的 sklearn 版本。版本一致（1.7.2↔1.7.2）安全加载。跨小版本（1.6↔1.7）通常兼容但可能警告；跨大版本（1.x↔2.x）风险高，类内部属性可能改名/删除，建议同版本环境训练和部署。

**5) 安全**
`joblib.load` ≡ `pickle.load`，反序列化时会执行任意代码。恶意 .joblib 文件可在加载时执行攻击代码。**绝不在服务端加载用户上传的模型文件**；只加载自己训练或可信来源的模型。

## 易错点

- **存未 fit 的对象 = 白存**：`joblib.dump(LogisticRegression(), path)` 存的是空壳，加载后没有 coef_，predict 报错。务必 `fit` 后再 dump。
- **版本不一致是隐形炸弹**：训练用 1.5、部署用 1.7，可能加载成功但某些默认参数变了（如 solver 默认值），导致预测结果偏差却不报错。生产环境应固定 sklearn 版本（pip install scikit-learn==1.7.2）。
- **不要用 pickle 存 sklearn 模型**：虽然能存，但大数组效率低且无 mmap 支持。用 joblib。
- **compress 太高拖慢加载**：compress=9 每次加载要解压，大模型可能慢几倍。compress=3 是常见甜点。
- **Pipeline 里若有自定义类，加载环境必须能 import 该类**：joblib 存的是类名引用，加载时按 import 路径重建。自定义 Transformer 必须在加载环境的相同模块路径下可导入，否则 `ModuleNotFoundError`/`AttributeError`。
- **加载后不要再 fit**：生产环境只调用 predict/transform。误调 fit 会覆盖学到的参数。
