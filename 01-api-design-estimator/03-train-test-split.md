# train_test_split 划分与 random_state 可复现

## 一句话比喻
考试前老师把题库随机分成"练习卷"和"考试卷"——练习卷给学生练手（训练集），考试卷用来检验真实水平（测试集）。`random_state` 就是发卷前摇骰子的次数，固定了骰子，每次发的卷就一模一样。

## 定义
- **train_test_split**：把数据集按比例随机切分为训练集和测试集。
- **random_state**：随机种子，固定后切分结果完全可复现。
- **stratify**：分层抽样，保持切分后各类别比例与原数据一致。

## 为什么需要它
如果用全部数据训练又用全部数据评估，模型可能只是"死记硬背"（过拟合），测试分数虚高。留出一部分从未见过的数据做测试，才能反映模型的泛化能力。

## 何时用
- 任何监督学习任务的第一步 → 先划分训练/测试集
- 分类问题 → 必须加 `stratify=y` 保持类别比例
- 需要可复现实验 → 固定 `random_state`

## 逐字拆解

### 基本用法
```python
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.3,      # 测试集占 30%（也可用整数表示绝对数量）
    random_state=42,    # 固定种子
)
```
- `test_size`：float（比例）或 int（数量），默认 0.25。
- `train_size`：一般省略，自动取补集。
- 返回值顺序固定：`X_train, X_test, y_train, y_test`（先 X 后 y，先 train 后 test）。

### random_state 可复现
```python
# 相同 random_state → 完全相同的划分
train_test_split(X, test_size=0.3, random_state=42)  # 每次都一样
train_test_split(X, test_size=0.3, random_state=0)   # 不同种子 → 不同划分
```
- 不设 `random_state`（默认 None）→ 每次运行结果不同，不可复现。
- 固定后，不同机器、不同时间运行都得到相同结果。

### stratify 分层抽样
```python
train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
```
- 不加 `stratify`：随机切分可能导致某类在测试集中比例失衡。
- 加 `stratify=y`：保证训练集和测试集中各类别比例与原始数据一致。
- 分类问题**强烈建议**加，尤其类别不平衡时。

### 完整流程
```python
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
clf = LogisticRegression(random_state=42)
clf.fit(X_tr, y_tr)           # 只用训练集训
clf.score(X_te, y_te)         # 在测试集上评估
```

## 易错点
1. **分类问题不加 stratify**：小类别可能全进训练集或全进测试集，评估失真。
2. **返回值顺序记错**：是 `X_train, X_test, y_train, y_test`，不是 `X_train, y_train, X_test, y_test`。
3. **测试集上 fit**：测试集只能用于 `predict`/`score`，绝不能碰 `fit`。
4. **random_state 不统一**：`train_test_split` 的 `random_state` 和模型的 `random_state` 是独立的，建议都固定。
5. **数据量太小时切分不稳定**：小数据集用交叉验证更可靠（ch03 讲）。
