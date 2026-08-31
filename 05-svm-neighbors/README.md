# 第 05 章：SVM 与近邻（进阶）

> 全章 has_code: true。从 SVM 核函数调参，到 KNN 的 k 值影响，再到核函数决策边界可视化。

## 章节目标

学完本章你应当能：
1. 用 SVC/SVR 的 linear/rbf/poly 核做分类与回归，调 C 和 gamma 控制偏差-方差。
2. 用 KNeighborsClassifier/Regressor 做分类回归，理解 n_neighbors 的过拟合/欠拟合效应。
3. 用 meshgrid + contourf 可视化 SVM 核函数决策边界，肉眼诊断过拟合。

## 子主题

| 序号 | 代码 | 文档 | 主题 |
|------|------|------|------|
| 01 | [01-svc-svr-kernels.py](01-svc-svr-kernels.py) | [01-svc-svr-kernels.md](01-svc-svr-kernels.md) | SVC/SVR 与核函数及调参 |
| 02 | [02-knn-n-neighbors.py](02-knn-n-neighbors.py) | [02-knn-n-neighbors.md](02-knn-n-neighbors.md) | KNeighborsClassifier/Regressor 与 n_neighbors 影响 |
| 03 | [03-svm-kernel-visualization.py](03-svm-kernel-visualization.py) | [03-svm-kernel-visualization.md](03-svm-kernel-visualization.md) | SVM 核函数可视化决策边界 |

## 运行方式

```bash
cd 05-svm-neighbors
python3 01-svc-svr-kernels.py
python3 02-knn-n-neighbors.py        # 生成 02-knn-decision-boundary.png
python3 03-svm-kernel-visualization.py # 生成 03-svm-kernels-boundary.png, 03-svm-gamma-effect.png
```

每个脚本固定 `random_state=42`，输出可复现，与文件内 `# 预期输出:` 注释逐行一致。

## 学习路径

```
01 SVC/SVR 三核函数 + C/gamma 调参 + LinearSVC 大数据提速
        │
        ▼
02 KNN 懒惰学习 + n_neighbors 偏差-方差权衡 + weights=uniform/distance
        │
        ▼
03 SVM 核函数决策边界可视化 + gamma 过拟合/欠拟合诊断
        │
        ▼
  → 进入第 06 章：决策树与集成学习
```

## 关键结论速查

- **核函数选型**：线性可分→`linear`/`LinearSVC`；非线性中小数据→`rbf`（默认）；多项式关系→`poly`（需调 degree）。
- **C/gamma 方向**：C 大=过拟合，gamma 大=过拟合。网格搜索 C×gamma 找最优组合。
- **LinearSVC vs SVC(linear)**：大数据集 LinearSVC 远快（$O(n)$ vs $O(n^2)$），但只支持线性核。
- **KNN 核心**：k 小→过拟合，k 大→欠拟合；必须标准化特征；`weights='distance'` 对不均匀数据有效。
- **决策边界可视化**：`meshgrid`→`predict`→`contourf` 三步法；`support_vectors_` 标出撑住边界的骨架点。
