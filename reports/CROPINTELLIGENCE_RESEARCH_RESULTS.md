# CropIntelligence
## Research Results and Reproducibility Record

### 1. Project Overview

CropIntelligence is an agricultural crop-classification platform using Sentinel-2 satellite time-series observations from the BreizhCrops dataset.

Dataset:
- Dataset: BreizhCrops
- Region: frh01
- Year: 2017
- Processing level: L2A
- Source: Original Sentinel-2 HDF5 observations
- Total records: 177,684
- Selected classes: 6

### 2. Crop Classes

| Class ID | Crop |
|---|---|
| 0 | Barley |
| 1 | Wheat |
| 2 | Rapeseed |
| 3 | Corn |
| 7 | Permanent meadows |
| 8 | Temporary meadows |

### 3. Dataset Partitioning

| Partition | Records |
|---|---:|
| Training | 126,916 |
| Validation | 25,383 |
| Reserved test | 25,385 |
| Total | 177,684 |

The selected model was refitted using training and validation records, giving 152,299 records for final fitting.

### 4. Model Selection

Selected experiment: RF-06B_105_balanced

Algorithm: RandomForestClassifier

Hyperparameters:
- Number of estimators: 150
- Maximum depth: 18
- Minimum samples per leaf: 2
- Class weight: balanced
- Random state: 42
- Number of jobs: 2

Selected features: 105

Model selection metric: Validation Macro F1.

### 5. Validation Results

| Metric | Result |
|---|---:|
| Accuracy | 74.41% |
| Macro F1 | 73.98% |
| Weighted F1 | 74.30% |

RF-06B achieved the highest validation Macro F1 among the five RF-06 configurations.

### 6. Final Test Evaluation

Test records: 25,385

| Metric | Result |
|---|---:|
| Accuracy | 74.53% |
| Macro F1 | 74.21% |
| Weighted F1 | 74.42% |

The saved RF-06 model was loaded for evaluation without retraining.

Important limitation:
The reserved test partition had previously been evaluated during RF-04. RF-06 did not use test results for model tuning or feature selection. However, this partition is not a pristine project-wide holdout. This historical exposure must be disclosed in research publications.

### 7. RF-07 Error Analysis

Total test records: 25,385

- Correct predictions: 18,919
- Incorrect predictions: 6,466
- Error rate: 25.47%

Major confusion patterns:

| Actual | Predicted | Errors |
|---|---|---:|
| Permanent meadows | Temporary meadows | 1,634 |
| Temporary meadows | Permanent meadows | 2,122 |
| Barley | Wheat | 588 |
| Wheat | Barley | 366 |

The major diagnostic finding is the difficulty of distinguishing permanent and temporary meadows.

RF-07 used existing RF-06 test predictions. It did not train or tune a model.

### 8. RF-08 Batch Prediction

- Fields requested: 100
- Successful predictions: 100
- Failed predictions: 0
- Descriptive accuracy: 92.00%
- Descriptive Macro F1: 92.85%
- Processing time: approximately 15.26 seconds

These batch metrics are descriptive dataset-comparison results, not independent evaluation results. They must not be substituted for the final test metrics.

### 9. Selected Model Artifact

Path:
models/rf06/rf06_selected_model.joblib

Size: 78,962,817 bytes

Selected experiment: RF-06B_105_balanced

### 10. Research Limitations

1. The reserved test partition was previously evaluated during RF-04.
2. RF-08 batch metrics are not independent test results.
3. Meadow-class confusion remains a significant classification challenge.
4. Random Forest impurity-based feature importance is descriptive and does not establish causality.
5. External geographic and temporal generalization has not yet been established.

### 11. Reproducibility Artifacts

RF-06:
- reports/rf06/rf06_experiment_metadata.json
- reports/rf06/rf06_validation_comparison.csv
- reports/rf06/rf06_validation_classification_report.csv
- reports/rf06/rf06_validation_confusion_matrix.csv
- reports/rf06/rf06_validation_predictions.csv
- reports/rf06/rf06_feature_importance.csv

Test evaluation:
- reports/rf06_test_evaluation/rf06_test_summary.json
- reports/rf06_test_evaluation/rf06_test_classification_report.csv
- reports/rf06_test_evaluation/rf06_test_confusion_matrix.csv
- reports/rf06_test_evaluation/rf06_test_predictions.csv

Error analysis:
- reports/rf07_error_analysis/rf07_summary.json
- reports/rf07_error_analysis/rf07_class_error_analysis.csv
- reports/rf07_error_analysis/rf07_confusion_pairs.csv
- reports/rf07_error_analysis/rf07_error_predictions.csv

Batch prediction:
- reports/batch_predictions/rf08_batch_summary_20261211_101657.json
- reports/batch_predictions/rf08_batch_predictions_20261211_101657.csv
