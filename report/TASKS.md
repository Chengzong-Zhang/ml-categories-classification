# Spambase 垃圾邮件分类 — 任务清单

> AI 工具声明：本作业使用 **Claude Sonnet 4.6**（Anthropic，2025）辅助生成代码框架。
> 数据集：`spambase.data`（57个特征 + 1个标签，共4601条样本）

---

## 并行执行建议

```
[Wave 1] 必须先完成
  └─ Task 1：数据加载与探索

[Wave 2] Task 1 完成后，以下可同时开启 3 个对话框并行执行
  ├─ Task 2：预处理 + 数据集划分        （其他 Task 的基础，优先完成）
  ├─ Task 5：PR-AUC 绘图工具函数        （纯绘图逻辑，不依赖具体模型结果）
  └─ Task 6A：SMOTE不平衡处理方案调研   （附加题前置研究）

[Wave 3] Task 2 完成后，以下可同时开启 3 个对话框并行执行
  ├─ Task 3A：Logistic Regression 训练评估
  ├─ Task 3B：Random Forest 训练评估
  └─ Task 3C：SVM 训练评估

[Wave 4] Task 3A/B/C 全部完成后
  └─ Task 4：汇总指标对比表 + 调用 Task5 绘图

[Wave 5] Task 4 完成后（或与 Wave 4 并行）
  └─ Task 6B：5折交叉验证（附加）

[Wave 6] 所有代码任务完成后
  └─ Task 7：撰写实验报告
```

---

## Task 1 — 数据加载与探索性分析

**依赖**：无（第一个执行）
**输出文件**：`eda.py` / `eda_output.txt`

### 提示词

```
我有一个垃圾邮件二分类数据集文件 spambase.data，位于当前目录。
该文件是 CSV 格式，无表头，共58列：前57列是数值特征，第58列是标签（1=垃圾邮件，0=正常邮件）。

请帮我编写 Python 脚本 eda.py，完成以下任务：
1. 用 pandas 加载数据，为列命名（feature_0 到 feature_56，label）
2. 打印数据集基本信息：样本总数、特征数、缺失值统计
3. 打印标签分布（正负类数量和比例），判断是否存在类别不平衡
4. 打印所有特征的统计摘要（describe()）
5. 用 matplotlib 绘制标签分布柱状图，保存为 eda_label_dist.png
6. 用 matplotlib 绘制前10个特征的箱线图，保存为 eda_feature_boxplot.png

要求：代码结构清晰，每步打印说明信息，使用 random_state=42。
```

---

## Task 2 — 数据预处理与数据集划分

**依赖**：Task 1（了解数据结构后执行）
**输出文件**：`preprocess.py`，生成 `X_train.npy`, `X_test.npy`, `y_train.npy`, `y_test.npy`

### 提示词

```
我有垃圾邮件数据集 spambase.data，无表头CSV，前57列为特征，第58列为标签（0/1）。

请帮我编写 Python 脚本 preprocess.py，完成以下任务：
1. 加载数据
2. 分离特征 X 和标签 y
3. 使用 StandardScaler 对特征进行标准化
4. 使用 train_test_split 按 80:20 比例划分训练集和测试集，random_state=42，stratify=y（保持类别比例）
5. 将划分结果保存为 numpy 数组：X_train.npy, X_test.npy, y_train.npy, y_test.npy
6. 同时将 scaler 用 joblib 保存为 scaler.pkl
7. 打印划分后训练集和测试集的样本数及正负类分布

要求：代码可被其他脚本 import，封装成 load_data() 函数，也可直接运行。
```

---

## Task 3A — Logistic Regression 训练与评估

**依赖**：Task 2 已生成 npy 文件
**输出文件**：`model_lr.py`，生成 `model_lr.pkl`, `results_lr.json`

### 提示词

```
已有预处理好的数据文件：X_train.npy, X_test.npy, y_train.npy, y_test.npy（由 StandardScaler 标准化，80:20划分，random_state=42）。

请帮我编写 Python 脚本 model_lr.py，训练 Logistic Regression 模型：
1. 加载上述 npy 文件
2. 定义并训练 LogisticRegression，参数设置：C=1.0, solver='lbfgs', max_iter=1000, random_state=42
3. 打印并记录训练集准确率
4. 在测试集上计算并打印：Accuracy, Precision, Recall, F1-score（weighted）
5. 获取测试集的预测概率（predict_proba），用于后续绘制PR曲线
6. 用 joblib 保存模型为 model_lr.pkl
7. 将所有指标和预测概率保存到 results_lr.json（包含字段：model_name, train_acc, test_acc, precision, recall, f1, y_prob列表）
8. 打印分类报告（classification_report）

要求：代码清晰，参数写成变量方便修改，打印所有关键信息。
```

---

## Task 3B — Random Forest 训练与评估

**依赖**：Task 2 已生成 npy 文件
**输出文件**：`model_rf.py`，生成 `model_rf.pkl`, `results_rf.json`

### 提示词

```
已有预处理好的数据文件：X_train.npy, X_test.npy, y_train.npy, y_test.npy（由 StandardScaler 标准化，80:20划分，random_state=42）。

请帮我编写 Python 脚本 model_rf.py，训练 Random Forest 模型：
1. 加载上述 npy 文件
2. 定义并训练 RandomForestClassifier，参数设置：n_estimators=100, max_depth=None, min_samples_split=2, random_state=42, n_jobs=-1
3. 打印并记录训练集准确率
4. 在测试集上计算并打印：Accuracy, Precision, Recall, F1-score（weighted）
5. 获取测试集的预测概率（predict_proba[:,1]），用于后续绘制PR曲线
6. 打印特征重要性前10名
7. 用 joblib 保存模型为 model_rf.pkl
8. 将所有指标和预测概率保存到 results_rf.json（字段同 results_lr.json：model_name, train_acc, test_acc, precision, recall, f1, y_prob列表）
9. 打印分类报告（classification_report）

要求：代码清晰，参数写成变量，打印所有关键信息。
```

---

## Task 3C — SVM 训练与评估

**依赖**：Task 2 已生成 npy 文件
**输出文件**：`model_svm.py`，生成 `model_svm.pkl`, `results_svm.json`

### 提示词

```
已有预处理好的数据文件：X_train.npy, X_test.npy, y_train.npy, y_test.npy（由 StandardScaler 标准化，80:20划分，random_state=42）。

请帮我编写 Python 脚本 model_svm.py，训练 SVM 模型：
1. 加载上述 npy 文件
2. 定义并训练 SVC，参数设置：C=1.0, kernel='rbf', gamma='scale', probability=True, random_state=42
3. 打印并记录训练集准确率
4. 在测试集上计算并打印：Accuracy, Precision, Recall, F1-score（weighted）
5. 获取测试集的预测概率（predict_proba[:,1]），用于后续绘制PR曲线
6. 用 joblib 保存模型为 model_svm.pkl
7. 将所有指标和预测概率保存到 results_svm.json（字段：model_name, train_acc, test_acc, precision, recall, f1, y_prob列表）
8. 打印分类报告（classification_report）

注意：SVM训练较慢，请确保数据已标准化。如样本量大导致速度慢，可先用LinearSVC测试，再换RBF核。
要求：代码清晰，参数写成变量，打印所有关键信息。
```

---

## Task 4 — 汇总指标对比表

**依赖**：Task 3A + 3B + 3C 全部完成
**输出文件**：`compare.py`，生成 `comparison_table.csv`, `comparison_table.png`

### 提示词

```
已有三个模型的评估结果文件：results_lr.json, results_rf.json, results_svm.json。
每个 JSON 文件包含字段：model_name, train_acc, test_acc, precision, recall, f1, y_prob（列表）。
同时有 y_test.npy 文件。

请帮我编写 Python 脚本 compare.py，完成以下任务：
1. 读取三个 json 文件和 y_test.npy
2. 用 pandas 生成对比表格，列为：Model, Train Accuracy, Test Accuracy, Precision, Recall, F1-score
3. 打印对比表格，保存为 comparison_table.csv
4. 用 matplotlib 绘制对比条形图（每个指标一组柱子），保存为 comparison_bar.png
5. 用 sklearn.metrics.precision_recall_curve 和 average_precision_score，
   为三个模型各自计算PR曲线和PR-AUC值
6. 在同一张图中绘制三条PR曲线，图例标注模型名和PR-AUC值，保存为 pr_auc_curves.png

要求：图表美观，有标题、坐标轴标签、图例，使用不同颜色区分模型。
```

---

## Task 5 — PR-AUC 绘图工具函数（可与 Task 2 并行）

**依赖**：无（纯工具代码）
**输出文件**：`plot_utils.py`

### 提示词

```
请帮我编写一个 Python 工具模块 plot_utils.py，提供以下函数：

1. plot_pr_curves(models_data, y_true, save_path='pr_auc_curves.png')
   - models_data: list of dict，每个dict含 {'name': str, 'y_prob': array}
   - 计算每个模型的 precision_recall_curve 和 average_precision_score
   - 在同一张图绘制所有PR曲线，图例显示模型名和AUC值
   - 保存图片到 save_path

2. plot_metrics_bar(df_metrics, save_path='comparison_bar.png')
   - df_metrics: pandas DataFrame，行为模型，列为指标（Accuracy/Precision/Recall/F1）
   - 绘制分组条形图对比各模型指标
   - 保存图片到 save_path

3. plot_confusion_matrix(y_true, y_pred, model_name, save_path=None)
   - 绘制混淆矩阵热力图
   - 保存图片

要求：每个函数有清晰的 docstring，图表有标题、坐标轴标签、图例，风格统一（可用 seaborn 或 matplotlib）。
```

---

## Task 6A — 不平衡处理（附加题）

**依赖**：Task 2
**输出文件**：`model_balanced.py`

### 提示词

```
已有预处理数据：X_train.npy, y_train.npy, X_test.npy, y_test.npy。
训练集中存在类别不平衡（垃圾邮件约39%，正常邮件约61%）。

请帮我编写 Python 脚本 model_balanced.py，使用两种方案处理不平衡，并对比效果：

方案A：class_weight='balanced'
- 训练 LogisticRegression(class_weight='balanced', C=1.0, max_iter=1000)
- 训练 RandomForestClassifier(class_weight='balanced', n_estimators=100, random_state=42)

方案B：SMOTE 过采样（需安装 imbalanced-learn）
- 对训练集应用 SMOTE(random_state=42) 生成平衡训练集
- 用平衡后的数据训练 LogisticRegression 和 RandomForest

对每种方案在测试集上输出：Accuracy, Precision, Recall, F1-score
最终汇总成对比表格，与原始不平衡训练结果对比，分析哪种方案更优。

要求：结构清晰，方案可独立运行，打印每步说明。
```

---

## Task 6B — 5折交叉验证（附加题）

**依赖**：Task 3A/3B/3C 完成（参考模型参数）
**输出文件**：`cross_validation.py`

### 提示词

```
有垃圾邮件数据集 spambase.data，无表头CSV，前57列特征，第58列标签。
已知三个模型的最优参数：
- LogisticRegression: C=1.0, solver='lbfgs', max_iter=1000
- RandomForestClassifier: n_estimators=100, random_state=42
- SVC: C=1.0, kernel='rbf', gamma='scale', probability=True

请帮我编写 Python 脚本 cross_validation.py，对全量数据做5折交叉验证：
1. 加载并标准化数据（Pipeline内嵌StandardScaler，避免数据泄露）
2. 对三个模型分别用 StratifiedKFold(n_splits=5, shuffle=True, random_state=42) 做交叉验证
3. 每折计算 Accuracy, Precision, Recall, F1-score（weighted）
4. 输出每个模型的5折均值 ± 标准差
5. 汇总成表格并打印，保存为 cv_results.csv

注意：StandardScaler 必须放在 Pipeline 中，不能在划分之前对全数据fit，防止数据泄露。
要求：代码清晰，打印每折结果和最终汇总。
```

---

## Task 7 — 实验报告撰写

**依赖**：所有代码任务完成
**输出**：实验报告（Word/PDF）

### 提示词

```
我完成了 Spambase 垃圾邮件二分类实验，请帮我生成实验报告的 Markdown 模板，包含以下章节：

1. 实验概述（数据集介绍、任务描述）
2. AI工具声明（Claude Sonnet 4.6，Anthropic，2025年）
3. 数据加载与探索（样本数、特征数、类别分布，插入 eda_label_dist.png）
4. 数据预处理（标准化方法、划分比例、stratify策略）
5. 模型构建与参数设置（三个模型的参数表格）
6. 训练结果（训练集准确率对比）
7. 测试集评估结果（Accuracy/Precision/Recall/F1 对比表，插入 comparison_bar.png）
8. PR-AUC曲线对比（插入 pr_auc_curves.png，分析各模型曲线差异）
9. 附加题结果（不平衡处理对比、5折交叉验证均值±标准差表格）
10. 结论与分析（各模型优劣对比，给出推荐模型及理由）

请为每个章节提供写作框架和占位符，我将填入实际数值和图片。
```

---

## 文件依赖总览

```
spambase.data
    │
    ├── eda.py              ← Task 1（独立）
    │
    ├── preprocess.py       ← Task 2
    │       ↓ 生成 X_train/test.npy, y_train/test.npy
    │
    ├── model_lr.py         ← Task 3A ──┐
    ├── model_rf.py         ← Task 3B ──┤── 并行
    ├── model_svm.py        ← Task 3C ──┘
    │       ↓ 生成 results_*.json
    │
    ├── compare.py          ← Task 4（汇总）
    │       ↓ 生成对比表格 + pr_auc_curves.png
    │
    ├── plot_utils.py       ← Task 5（工具，与Task2并行）
    ├── model_balanced.py   ← Task 6A（附加）
    ├── cross_validation.py ← Task 6B（附加）
    │
    └── 实验报告.md          ← Task 7（最后）
```
