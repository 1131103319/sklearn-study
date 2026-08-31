# ch12 模型持久化与自定义评估报告

## 一、章内角色互验

### 1. 比喻与定义一致性
- 01 md：joblib="把厨师团队整体速冻保存"，与 dump/load 定义一致。
- 02 md：自定义 Transformer="按自己规格造零件装进标准流水线"，与 BaseEstimator+TransformerMixin 定义一致。
- 03 md：set_output="给传送带出口装贴标签机"，set_config="工厂总开关"，与实例级/全局级定义一致。
- 全部通过。

### 2. 代码行为/输出与 md 定义对齐
- 01：训练准确率 0.9667、文件 1569 字节、加载后 predict/predict_proba 一致 True、测试准确率 0.9833、compress=3→1030 字节(-34.4%)、compress=9→1025 字节(-34.7%)、sklearn 版本 1.7.2——全部与 md 逐字拆解一致。
- 02：ClipOutlier 裁剪 5.0→3.0/-4.0→-3.0/3.9→3.0 匹配；OutlierCounter mean=[-0.14,-0.07]/std=[0.83,0.97]/离群 [0,1,0,2,1] 匹配；Pipeline 准确率 0.9833 匹配；GridSearchCV 最优 clip=5.0/CV=0.9444 匹配；get_params {'clip':2.5} 匹配。
- 03：ndarray 默认输出 (4,3) 匹配；set_output pandas 输出 DataFrame 列名 [feat_a,feat_b,feat_c] 匹配；前 3 行数值 [0.35,1.18,0.52]/[-1.50,-1.52,-1.15]/[-0.12,-0.17,-0.73] 匹配；全局 set_config 影响新实例匹配；实例级覆盖全局匹配；Pipeline 列名保留 [sepal length (cm),...] 匹配。
- 全部通过。

### 3. 易错点与代码相关
- 01：存未 fit 对象=白存——代码 dump 已 fit 的 pipe，相关；版本不一致——代码检查 sklearn.__version__，相关；安全——代码打印安全警告，相关。
- 02：__init__ 只赋值不计算——ClipOutlier.__init__ 只 self.clip=clip，相关；fit 返回 self——代码 return self，相关；参数名与属性名一致——self.clip=clip，相关；fit 学到属性加_后缀——OutlierCounter 的 mean_/std_/lower_/upper_，相关。
- 03：set_output 要在 fit 前调用——代码 .set_output().fit() 顺序，相关；改完全局配置要还原——代码 set_config(transform_output='default') 恢复，相关。
- 全部通过。

### 4. 预期输出与实际运行
- 三个脚本全部运行通过，预期输出与实际输出逐行一致。

### 5. 同章无矛盾
- 未发现矛盾。三铁律（__init__只赋值/fit返回self/fit学到属性加_后缀）在 md 定义、易错点、代码中完全一致。
- README 速查 API 中提到"transform 不改状态"作为第三铁律，与 02 md 易错点"transform 不能改 fit 学到的状态"一致，表述角度不同但不矛盾。

## 二、层2答题（两视角）

### 文档视角（只凭 .md）
- **joblib vs pickle 为何选 joblib**：joblib 对 numpy 数组更高效（特殊格式+压缩+mmap），pickle 逐元素序列化效率低。01 md 定义和易错点明确。覆盖。
- **自定义 Transformer 三铁律**：__init__ 只赋值不加工、fit 返回 self、fit 学到的属性加_后缀。02 md 定义"自定义 Transformer 三件套"和易错点明确列出。覆盖。（注：README 概括为"__init__只赋值不计算/fit返回self/transform不改状态"，与 02 md 的"fit 学到的属性加_后缀"是从不同角度描述同一约定，两者互补不矛盾。）
- **set_output(pandas) 作用**：让 transform 输出 DataFrame 带列名，便于调试。03 md 定义和"为什么需要它"明确。覆盖。
- 全部 required_facts 覆盖。通过。

### 代码视角（只凭 .py）
- **joblib 高效**：01 py joblib.dump/load 存取整个 Pipeline，compress 参数控制压缩，加载后预测完全一致。compress=3 压缩 34.4% 展示压缩能力。覆盖。
- **三铁律**：02 py ClipOutlier.__init__ 只 self.clip=clip（铁律1）；fit return self（铁律2）；OutlierCounter.fit 学 mean_/std_/lower_/upper_ 带_后缀（铁律3）。覆盖。
- **set_output(pandas)**：03 py StandardScaler().set_output(transform='pandas') 输出 DataFrame 带列名 [feat_a,feat_b,feat_c]，Pipeline 中间步骤列名保留。覆盖。
- 全部 required_facts 覆盖。通过。

## 三、修复记录
- 无需修复。ch12 全部内容一致无冲突。

## 四、结论
ch12 通过。6 个 required_facts 两视角全覆盖，3 个脚本输出与预期一致，无冲突。
