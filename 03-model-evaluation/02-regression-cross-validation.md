# 回归指标与交叉验证

## 一句话比喻
单次 train_test_split 像只考一次试——可能碰巧考好或考砸。交叉验证像考 5 次取平均分——更接近真实水平。MSE 像用"误差的平方"惩罚大错，MAE 像只看平均偏差，R² 像你的模型比"全猜均值"好了多少。

## 定义
- **MSE（均方误差）**：预测值与真实值差的平方的均值，对大误差敏感。
- **MAE（平均绝对误差）**：预测值与真实值差的绝对值的均值，直观易懂。
- **R²（决定系数）**：模型解释了目标变量方差的百分比，1=完美，0=等于均值预测，<0=比均值还差。
- **交叉验证（Cross-Validation）**：把数据分 K 份，轮流用 1 份测试、K-1 份训练，得到 K 个分数。

## 为什么需要它
- 单次划分的评估方差大：不同 random_state 结果差异大。
- 交叉验证用所有数据做训练和测试，评估更稳健、更可信。
- 不同指标看不同侧面：MSE 惩罚大错，MAE 抗异常值，R² 可跨数据集比较。

## 何时用
- 回归任务评估 → MSE、MAE、R² 三件套
- 需要稳健评估 → cross_val_score（K 折交叉验证）
- 需要多个指标 + 时间信息 → cross_validate
- 需要每折预测值（画图/残差分析）→ cross_val_predict

## 逐字拆解

### 回归三指标
```python
mean_squared_error(y_true, y_pred)      # MSE，越小越好
mean_absolute_error(y_true, y_pred)     # MAE，越小越好
r2_score(y_true, y_pred)                # R²，越接近1越好
# RMSE = sqrt(MSE)，与 y 同量纲，更直观
```
- MSE 对大误差敏感（平方放大），MAE 更鲁棒。
- R² = 1 - SS_res/SS_tot，可跨不同数据集比较（MSE/MAE 不行）。

### cross_val_score
```python
scores = cross_val_score(model, X, y, cv=5, scoring='r2')
# 返回 5 个 R² 分数，取 mean ± std 评估
```
- `cv=5`：5 折交叉验证（也可传 KFold/StratifiedKFold 对象）。
- `scoring`：指定评估指标，如 `'r2'`、`'neg_mean_squared_error'`。
- 注意：sklearn 的 scoring 用**负值**表示"越大越好"，MSE 取负号变成 `neg_mean_squared_error`。

### cross_val_predict
```python
y_pred = cross_val_predict(model, X, y, cv=5)
# 返回每个样本在"作为测试集时"的预测值
```
- 用于画图、残差分析、计算 ROC/AUC（可用 `method='predict_proba'` 取交叉验证概率），不是用于模型选择（有信息泄露风险）。

### cross_validate
```python
cv_results = cross_validate(model, X, y, cv=5, scoring=['r2', 'neg_mean_squared_error'])
# 返回字典：fit_time, score_time, test_r2, test_neg_mean_squared_error
```
- 比 cross_val_score 更全面：多指标 + 训练/评分时间。

## 易错点
1. **scoring 的负号**：sklearn 统一用"越大越好"，MSE/MAE 要用 `neg_` 前缀，取负还原。
2. **cross_val_predict 用于模型选择**：它有泄露风险，只用于画图/分析，不用于选模型。
3. **回归用 accuracy**：accuracy 是分类指标，回归用 R²/MSE/MAE。
4. **cv 折数太小**：cv=2 评估不稳定，一般用 5 或 10；小数据集可用 LeaveOneOut。
5. **交叉验证不能替代测试集**：CV 用于模型选择/调参，最终仍需独立测试集做最终评估。
