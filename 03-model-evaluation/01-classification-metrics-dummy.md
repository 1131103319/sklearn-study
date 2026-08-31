# 分类指标与 Dummy 基线

## 一句话比喻
accuracy 就像考试总分——只看对了几道题；precision 像"我说你不及格你真不及格了吗"；recall 像"真正不及格的人我抓到了多少"。不同指标像不同角度的体检报告，要看全套才知道健康状况。

## 定义
- **accuracy**：预测正确的样本占总样本的比例。
- **precision**（精确率）：预测为正的样本中，真正为正的比例。
- **recall**（召回率）：真正为正的样本中，被预测为正的比例。
- **f1**：precision 和 recall 的调和平均，兼顾两者。
- **confusion_matrix**：以矩阵形式展示每类真实 vs 预测的样本数。
- **average 参数**：多分类时如何把每类指标合成一个值（micro/macro/weighted）。
- **DummyClassifier**：用最简单策略的"傻"模型，提供性能下界基线。

## 为什么需要它
- accuracy 在类别不平衡时会骗人：99% 都是负类时，全猜负类 accuracy=99%。
- precision/recall 互补：调高一个会降低另一个，f1 权衡两者。
- 没有 Dummy 基线，你不知道 0.9 的准确率到底好不好——如果全猜最多类也能 0.85，那你的模型没学到什么。

## 何时用
- 平衡数据 → accuracy 够用
- 不平衡数据 / 关注正类 → precision、recall、f1
- 需要全面诊断 → classification_report 一键输出
- 任何模型评估 → 先跑 Dummy 基线做下界参考

## 逐字拆解

### 基础指标
```python
accuracy_score(y_true, y_pred)                           # 默认多分类也直接用
precision_score(y_true, y_pred, average='weighted')      # 多分类需指定 average
recall_score(y_true, y_pred, average='weighted')
f1_score(y_true, y_pred, average='weighted')
```

### confusion_matrix
```python
cm = confusion_matrix(y_true, y_pred)  # 行=真实，列=预测
# 对角线=正确，非对角线=错误
```

### average 参数对比
```python
precision_score(y_true, y_pred, average='micro')    # 全局算 TP/(TP+FP)
precision_score(y_true, y_pred, average='macro')    # 各类独立算后取平均（等权）
precision_score(y_true, y_pred, average='weighted') # 各类独立算后按样本数加权
```
- **micro**：所有样本一起算，大类主导。
- **macro**：每类等权，小类也重要（不平衡数据推荐）。
- **weighted**：按样本数加权，介于两者之间。

### Dummy 基线
```python
DummyClassifier(strategy='most_frequent')  # 永远预测最多类
DummyClassifier(strategy='stratified')     # 按比例随机猜
DummyClassifier(strategy='uniform')        # 均匀随机猜
```

## 易错点
1. **不平衡数据只看 accuracy**：99:1 的数据全猜多数类 accuracy=99%，毫无意义。
2. **多分类忘加 average 参数**：precision/recall/f1 在多分类下不指定 average 会报错。
3. **混淆 macro 和 micro**：macro 给小类更大权重，micro 给大类更大权重。
4. **不设 Dummy 基线**：0.9 的准确率可能只是因为数据不平衡，Dummy 也能达到。
5. **precision 和 recall 不可兼得**：调阈值提 recall 必降 precision，f1 权衡两者。
