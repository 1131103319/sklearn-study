"""
scorers 多指标与 HalvingGridSearchCV 概念
========================================
本脚本演示：
1. make_scorer 自定义评估指标；get_scorer_names 查内置 scorer
2. 多指标评分(GridSearchCV)：scoring=["accuracy","f1_macro","roc_auc_ovr"]，refit 按 roc_auc_ovr 选最优
3. cv_results_ 里多列 mean_test_<指标> 并存
4. HalvingGridSearchCV：逐轮淘汰, 资源(样本数)倍增, 大幅减少总 fit 次数(单指标)

固定 random_state=42，示例用 iris。小网格保证快速跑通。
"""

import warnings
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, GridSearchCV
# HalvingGridSearchCV 仍是实验性 API, 需先启用 enable_halving_search_cv
from sklearn.experimental import enable_halving_search_cv  # noqa: F401
from sklearn.model_selection import HalvingGridSearchCV

# 小样本(Halving 早期轮 35 样本)时某些 CV 折只含 2 类, roc_auc_ovr 会报 NaN 被淘汰(属正常现象, 见 md 易错点4)。
# 这两条 UserWarning 是预期的, 抑制它们以保持输出干净。
warnings.filterwarnings("ignore", message="Scoring failed")
warnings.filterwarnings("ignore", message="One or more of the test scores are non-finite")
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import make_scorer, f1_score, get_scorer_names

# ----------------------------------------------------------------------
# 0. 数据
# ----------------------------------------------------------------------
iris = load_iris()
X, y = iris.data, iris.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# ----------------------------------------------------------------------
# 1. make_scorer：把一个指标函数包成 scorer
#    needs_proba/needs_threshold 决定 scorer 调 predict 还是 predict_proba/decision_function
# ----------------------------------------------------------------------
builtin = list(get_scorer_names())
print(f"内置 scorer 共 {len(builtin)} 个, 示例: {builtin[:6]}")

# 自定义 macro F1 scorer(其实 f1_macro 已内置, 这里演示 make_scorer 用法)
custom_f1 = make_scorer(f1_score, average="macro")
print(f"自定义 scorer: {custom_f1}")

# ----------------------------------------------------------------------
# 2. 多指标评分(GridSearchCV)：scoring 传列表, refit 指定按哪个指标选最优
#    cv_results_ 会为每个指标生成 mean_test_<指标> / std_test_<指标> 列
# ----------------------------------------------------------------------
pipe = Pipeline([("scaler", StandardScaler()),
                 ("svc", SVC(kernel="rbf", probability=True, random_state=42))])

param_grid = {
    "svc__C": [0.1, 1.0, 10.0],
    "svc__gamma": ["scale", 0.1],
}
scoring = ["accuracy", "f1_macro", "roc_auc_ovr"]

grid_multi = GridSearchCV(
    pipe, param_grid,
    scoring=scoring,
    refit="roc_auc_ovr",     # 按这个指标选 best_estimator_
    cv=5,
    n_jobs=-1,
)
grid_multi.fit(X_train, y_train)

print("\n=== GridSearchCV 多指标 ===")
print("最佳参数:", grid_multi.best_params_)
print(f"最佳 roc_auc_ovr: {grid_multi.best_score_:.4f}")
print(f"测试集准确率: {grid_multi.score(X_test, y_test):.4f}")

cols = [c for c in grid_multi.cv_results_ if c.startswith("mean_test_")]
print("多指标列:", cols)
best_idx = grid_multi.best_index_
for c in cols:
    print(f"  {c}: {grid_multi.cv_results_[c][best_idx]:.4f}")

# ----------------------------------------------------------------------
# 3. HalvingGridSearchCV：逐轮淘汰, 资源倍增, 单指标
#    每轮：候选参数 × 当前资源(样本数) 交叉验证 -> 留 1/factor -> 资源×factor
#    直到剩 1 个或资源到顶。总 fit 次数远少于普通 GridSearchCV。
#    注意: HalvingGridSearchCV 的 scoring 只接受单指标(str)或 callable, 不支持多指标列表。
# ----------------------------------------------------------------------
halving = HalvingGridSearchCV(
    pipe, param_grid,
    scoring="roc_auc_ovr",   # 单指标
    factor=3,                # 每轮保留 1/3 候选, 资源×3
    cv=5,
    random_state=42,
    n_jobs=-1,
)
halving.fit(X_train, y_train)

print("\n=== HalvingGridSearchCV (单指标) ===")
print("最佳参数:", halving.best_params_)
print(f"最佳 roc_auc_ovr: {halving.best_score_:.4f}")
print(f"测试集准确率: {halving.score(X_test, y_test):.4f}")

print("\n=== Halving 各轮候选数与资源 ===")
n_resources = halving.cv_results_["n_resources"]
iter_ids = halving.cv_results_["iter"]
for it in sorted(set(iter_ids)):
    mask = iter_ids == it
    n_cand = int(mask.sum())
    print(f"  iter {int(it)}: 候选 {n_cand} 个, 每个资源 {int(n_resources[mask][0])} 样本")

total_records = halving.cv_results_["mean_fit_time"].size
print(f"cv_results_ 记录条数(各轮候选累计): {total_records}")
print("(对比: 普通 GridSearchCV 需 6 组×5 折=30 次 fit; Halving 逐轮淘汰更省)")

# 预期输出:
# 内置 scorer 共 56 个, 示例: ['accuracy', 'adjusted_mutual_info_score', 'adjusted_rand_score', 'average_precision', 'balanced_accuracy', 'completeness_score']
# 自定义 scorer: make_scorer(f1_score, response_method='predict', average=macro)
#
# === GridSearchCV 多指标 ===
# 最佳参数: {'svc__C': 1.0, 'svc__gamma': 'scale'}
# 最佳 roc_auc_ovr: 0.9986
# 测试集准确率: 0.9956
# 多指标列: ['mean_test_accuracy', 'mean_test_f1_macro', 'mean_test_roc_auc_ovr']
#   mean_test_accuracy: 0.9714
#   mean_test_f1_macro: 0.9713
#   mean_test_roc_auc_ovr: 0.9986
#
# === HalvingGridSearchCV (单指标) ===
# 最佳参数: {'svc__C': 10.0, 'svc__gamma': 'scale'}
# 最佳 roc_auc_ovr: 0.9973
# 测试集准确率: 0.9970
#
# === Halving 各轮候选数与资源 ===
#   iter 0: 候选 6 个, 每个资源 35 样本
#   iter 1: 候选 2 个, 每个资源 105 样本
# cv_results_ 记录条数(各轮候选累计): 8
# (对比: 普通 GridSearchCV 需 6 组×5 折=30 次 fit; Halving 逐轮淘汰更省)
