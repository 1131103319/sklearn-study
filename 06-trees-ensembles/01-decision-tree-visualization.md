# 01 DecisionTreeClassifier 与树可视化/特征重要性

> 配对代码：`01-decision-tree-visualization.py`（可运行，输出与 `# 预期输出:` 一致）

## 一句话比喻

> **比喻师**：决策树像一本"二十问猜物"游戏书——每次问一个最有信息量的问题（如"花瓣长度 ≤ 2.45cm 吗？"），根据回答翻到下一页，问到能确定答案为止。`feature_importances_` 是"哪个问题被问得最多/最关键"的排行榜。

## 定义

- **DecisionTreeClassifier**：通过递归二分特征空间构建树形决策规则。每个内部节点选一个特征和阈值，使分裂后子节点的"不纯度"（Gini 熵）最大程度降低。叶节点给出类别预测。
- **plot_tree**：`sklearn.tree.plot_tree(dt)` 将树画成流程图——节点显示分裂条件、Gini 值、样本数、类别分布，`filled=True` 用颜色深浅表示纯度。
- **export_text**：以缩进文本格式导出决策规则（`|---` 表示一层分裂），适合终端查看和文档化。
- **feature_importances_**：每个特征对降低全局不纯度的贡献占比，总和归一化为 1.0。值越大→该特征在树中越关键。

## 为什么需要它

> **动机师**：
> 1. 决策树是少数**完全可解释**的模型——`plot_tree`/`export_text` 让你看到每一步判断逻辑，黑盒变白盒。医疗/金融等需要审计的场景首选。
> 2. `feature_importances_` 天然做特征选择——iris 中 sepal 特征重要性为 0（树从没选它分裂），petal length/width 包揽全部重要性。这说明花瓣特征才是分类关键，花萼特征冗余。
> 3. `max_depth` 是最直观的过拟合控制器：depth=None 时训练 100% 但测试下降（0.9333 vs depth=3 的 0.9778）——树太深把训练噪声也记住了。

## 何时用

| 场景 | 推荐 |
|------|------|
| 需要可解释性、规则导出 | 单棵决策树 + plot_tree/export_text |
| 需要特征重要性排序 | 树的 `feature_importances_` |
| 要最佳预测性能 | 随机森林/GradientBoosting（单树不够强） |
| 高维稀疏数据 | 树不如线性模型 |

## 逐字拆解

> **拆解师**：对应 `01-decision-tree-visualization.py`。

```python
dt = DecisionTreeClassifier(max_depth=3, random_state=42)
dt.fit(X_train, y_train)
dt.get_depth()      # 实际树深度
dt.get_n_leaves()   # 叶节点数
```
- `max_depth=3` 限制树最多 3 层。不加限制时树会一直分裂到每个叶节点纯（训练 100%）→过拟合。
- `get_depth()`/`get_n_leaves()` 返回实际深度和叶数——限制后 depth=3, leaves=5（不是满二叉树的 8，因为有些分支提前纯了）。

```python
plot_tree(dt, feature_names=..., class_names=..., filled=True, rounded=True)
```
- `filled=True` 用颜色填充节点，颜色深浅=纯度（纯色=Gini=0）。`feature_names`/`class_names` 让图可读。

```python
export_text(dt, feature_names=list(iris.feature_names))
```
- 文本格式：`|--- petal length (cm) <= 2.45` → 第一层用花瓣长度分裂。setosa 的花瓣长度 ≤ 2.45，一步分出。

```python
dt.feature_importances_
```
- 数组长度=特征数。iris 中 `[0, 0, 0.55, 0.45]`——sepal 完全没用，petal length 最重要。归一化总和=1.0。
- **注意**：重要性是"该特征在所有用到它的节点上的不纯度下降之和"，不是"相关系数"。高度相关的特征会"分摊"重要性。

```python
for depth in [1, 2, 3, 5, 10, None]:
```
- depth=1: 只问一个问题→只能分 2 类→准确率 0.667（欠拟合）。
- depth=3: 训练 0.981，测试 0.978 → 最优。
- depth=5+: 训练 100%，测试掉到 0.933 → 过拟合。

## 易错点

> **易错师**：
> 1. **不限制 max_depth → 必过拟合**：默认 `max_depth=None`，树会分裂到每个叶纯，训练 100% 但泛化差。务必设 `max_depth`/`min_samples_leaf`/`ccp_alpha`。
> 2. **feature_importances_ 不等于特征相关性**：它衡量的是"树选了哪些特征分裂"，不是统计相关性。两个高度相关的特征，树只选一个→另一个重要性为 0，但它并非无用。
> 3. **树的决策边界是轴平行的阶梯**：树只能做 `feature <= threshold` 的分裂，边界是与坐标轴平行的阶梯。斜对角分布的数据需要很深的树才能拟合，不如线性模型/SVM。
> 4. **plot_tree 中文乱码**：`feature_names`/`class_names` 用中文时 matplotlib 默认字体可能缺字形。用英文或配置中文字体。
> 5. **小数据上树不稳定**：训练集轻微变化会导致完全不同的分裂顺序。随机森林通过集成多棵树缓解此问题（见 02 节）。
