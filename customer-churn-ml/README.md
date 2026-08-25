# Customer Churn Prediction / 客户流失预测

一个可重复运行的端到端表格机器学习项目。代码会下载公开的 IBM Telco Customer Churn 数据，比较三个独立模型，通过五折交叉验证选择模型，在未参与选择的测试集上评估，并生成 SHAP 全局解释。

An end-to-end, reproducible tabular machine-learning project. It downloads the public IBM Telco Customer Churn dataset, compares three independent models, selects a model through five-fold cross-validation, evaluates it on an untouched test set, and produces a global SHAP explanation.

## 运行方法 / How to run

建议使用 Python 3.11 或更高版本，并为项目创建独立虚拟环境。

```bash
cd customer-churn-ml
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python src/train.py
```

如果 Mac 上的命令是 `python3`，将 `python3.11` 替换为 `python3`。第一次运行会从代码中记录的 IBM GitHub 地址下载约 1 MB 的 CSV 文件。

## 项目步骤 / Project steps

### Step 1 — 下载数据 / Download data

`step_1_download_data()` 下载公开数据；如果本地已经存在，则直接复用。

- Source: IBM Telco Customer Churn
- Rows: 7,043 customers
- Target: `Churn` (`Yes` or `No`)
- Task: binary classification / 二分类

### Step 2 — 清洗与审计 / Clean and audit

`step_2_load_and_clean()`：

1. 检查关键字段是否存在；
2. 检查重复的客户编号；
3. 将 `TotalCharges` 从文本转换为数值；
4. 将无法转换的空白值设为缺失值，之后由训练 Pipeline 填补；
5. 将 `Churn` 映射为 0/1；
6. 删除没有预测意义的 `customerID`。

`TotalCharges` 的填补器只在训练数据上学习中位数，避免测试信息进入训练流程。

### Step 3 — 探索性分析 / Exploratory analysis

`step_3_create_eda_outputs()`生成：

- `eda_churn_distribution.png`
- `eda_churn_by_contract.png`

图表用于发现关联，不用于证明因果关系。`Contract` 与流失有关联，不代表合同类型一定造成流失。

### Step 4 — 数据划分 / Train-test split

`step_4_split_data()`使用：

```text
test_size=0.20
stratify=y
random_state=42
```

- 训练集用于交叉验证、模型选择和阈值选择；
- 测试集保持不变，只在最终模型确定后评估；
- `stratify`让两个集合保持相近的流失比例；
- 固定随机种子使划分可以复现。

### Step 5 — 预处理与模型 / Preprocessing and models

数值特征：

```text
Median imputation → StandardScaler
```

类别特征：

```text
Most-frequent imputation → One-Hot Encoding
```

预处理和模型被放入同一个 Scikit-learn `Pipeline`，保证每个交叉验证折只使用当前训练折学习填补、缩放和编码规则。

三个模型是并列候选模型，不是依次连接：

```text
Same training data
├── Logistic Regression
├── Random Forest
└── XGBoost
```

- Logistic Regression：可解释的线性基线；
- Random Forest：多棵相对独立的树投票；
- XGBoost：后续树逐步修正已有集成模型的错误。

### Step 6 — 五折交叉验证 / Five-fold cross-validation

`step_6_cross_validate_models()`对每个模型使用完全相同的五个分层折：

```text
Fold 1: train on 2–5, validate on 1
Fold 2: train on 1,3–5, validate on 2
...
Fold 5: train on 1–4, validate on 5
```

每个模型产生五组验证指标，代码保存平均值和标准差。最终模型按训练集上的平均 ROC-AUC 选择，测试集没有参与选择。

结果保存在 `outputs/cross_validation_results.csv`。

### Step 7 — 阈值选择与最终测试 / Threshold selection and final test

`select_f1_threshold()`使用训练集的 out-of-fold predictions（折外预测）选择使 F1 最大的阈值。它不读取测试集答案。

选定模型随后在完整训练集上重新训练，并在测试集上评估一次：

- ROC-AUC：风险排序能力，不依赖单个固定阈值；
- Precision：预测会流失的客户中，实际流失的比例；
- Recall：实际流失客户中，被模型识别出的比例；
- F1：Precision 与 Recall 的调和平均；
- Accuracy：所有预测中正确的比例。

代码同时保存默认阈值 0.5 和训练数据所选阈值的结果：

- `final_test_metrics.json`
- `confusion_matrix.png`
- `roc_curve.png`

### Step 8 — SHAP解释 / SHAP explanation

SHAP不会训练或提高模型，它用于解释最终模型。代码计算每个转换后特征的平均绝对 SHAP 值：

- 数值越大：模型整体越依赖该特征；
- 正负方向：特征将预测推向流失或非流失的方向；
- SHAP解释模型行为，不证明现实中的因果关系。

输出：

- `shap_feature_importance.csv`
- `shap_feature_importance.png`

## 结果文件 / Generated artifacts

运行后，`outputs/`应包含：

```text
data_audit.json
cross_validation_results.csv
final_test_metrics.json
eda_churn_distribution.png
eda_churn_by_contract.png
confusion_matrix.png
roc_curve.png
shap_feature_importance.csv
shap_feature_importance.png
```

简历和面试只能引用 `final_test_metrics.json` 中实际生成的测试结果，不应使用示例数字。

## 本次可复现实验结果 / Reproduced results

环境：Python 3.12.3，依赖版本见 `requirements.txt`。

五折交叉验证结果：

| Model | Mean ROC-AUC | Mean F1 | Mean Recall | Mean Precision |
|---|---:|---:|---:|---:|
| XGBoost | 0.8462 | 0.6306 | 0.7953 | 0.5224 |
| Logistic Regression | 0.8459 | 0.6279 | 0.8013 | 0.5165 |
| Random Forest | 0.8442 | 0.6321 | 0.7645 | 0.5390 |

代码按照“平均交叉验证 ROC-AUC 最高”的预设规则选择 XGBoost。XGBoost 与 Logistic Regression 的差距只有约 0.0003，小于折间波动，因此不能据此声称 XGBoost 明显优于其他模型。

训练集折外预测选出的阈值为 0.5505。最终独立测试集结果为：

```text
ROC-AUC:  0.8467
Accuracy: 0.7608
Precision: 0.5355
Recall:    0.7460
F1-score:  0.6235
```

These are held-out test results from the committed workflow, not target or example values. The previously discussed `0.84 ROC-AUC / 0.64 F1 / 72% recall` figures are not the exact outputs of this implementation.

## 面试回答 / Interview explanation

### Why not accuracy alone?

> Churn is an imbalanced target. A model that predicts every customer as non-churned can still obtain superficially high accuracy while having zero recall for churned customers.

### How did you prevent data leakage?

> I split the test set before model development and placed all learned preprocessing steps inside a pipeline. Cross-validation was performed only on the training set, and the final test set was used once.

### Why three models?

> Logistic Regression provided an interpretable baseline, Random Forest represented bagging-based nonlinear models, and XGBoost represented boosting. I compared them under identical folds rather than assuming the most complex model would win.

### Why can ROC-AUC be high while F1 is moderate?

> ROC-AUC evaluates ranking across all thresholds, whereas F1 is calculated at one selected threshold. A model may rank customers well but still have a moderate precision-recall trade-off at that threshold.

### What does SHAP prove?

> SHAP explains how the fitted model uses features. It can reveal predictive associations, but it does not establish that a feature causes churn.

## 项目局限 / Limitations

- 数据规模较小且为公开快照，不能代表真实生产环境；
- 缺少时间字段，无法进行更符合生产场景的 out-of-time validation；
- 模型预测关联而非因果；
- 实际部署还需要概率校准、业务成本分析、漂移监控和干预实验。
