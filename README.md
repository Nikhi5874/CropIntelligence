# CropIntelligence

## Cross-Region Agricultural Crop Classification and Model Robustness Analysis

CropIntelligence is an agricultural AI/ML research platform that investigates crop classification using Sentinel-2 satellite time-series data.

The project combines machine learning, spectral and temporal feature engineering, geographic external evaluation, feature-distribution analysis, and error-conditioned diagnostics to investigate model performance and cross-region generalization.

Built using the **BreizhCrops dataset (2017, Sentinel-2 L2A)**, the project studies six crop and land-cover classes across two geographic regions: FRH01 and FRH02.

---

## Research Highlights

- Six-class agricultural crop classification using Random Forest.
- 105 selected spectral, vegetation-index, seasonal and temporal features.
- FRH01 reserved-test accuracy: **74.53%**.
- FRH02 external-region accuracy: **70.49%**.
- Cross-region analysis of 114 features using SMD and KS statistics.
- Class-wise feature-shift investigation across 630 comparisons.
- Error-conditioned analysis of 5,943 successfully extracted FRH02 fields.
- Interactive Streamlit research dashboard.

## 1. Research Objectives

- Develop a six-class crop classification model using Sentinel-2 time-series observations.
- Engineer spectral, vegetation-index, seasonal and temporal features.
- Evaluate model performance using validation and reserved-test partitions.
- Assess geographic generalization using FRH02 as an external evaluation region.
- Investigate cross-region feature-distribution shifts.
- Identify features associated with correct and incorrect predictions.
- Build an interactive dashboard for model evaluation and research exploration.

## 2. Dataset

| Property | Description |
|---|---|
| Dataset | BreizhCrops |
| Satellite | Sentinel-2 |
| Processing level | L2A |
| Year | 2017 |
| Development region | FRH01 |
| External evaluation region | FRH02 |

### Classification Categories

| Class ID | Crop / Land-cover class |
|---:|---|
| 0 | Barley |
| 1 | Wheat |
| 2 | Rapeseed |
| 3 | Corn |
| 7 | Permanent meadows |
| 8 | Temporary meadows |

The feature-engineering pipeline includes spectral bands, vegetation indices, seasonal statistics and temporal characteristics.

## 3. Selected Machine Learning Model

The selected model is **RF-06B_105_balanced**, a Random Forest classifier.

| Parameter | Configuration |
|---|---|
| Algorithm | Random Forest |
| Number of estimators | 150 |
| Maximum depth | 18 |
| Minimum samples per leaf | 2 |
| Class weighting | Balanced |
| Random state | 42 |
| Selected features | 105 |

Model selection was based on validation Macro F1. The final model was fitted using the training and validation records.

The selected model artifact is generated locally and is excluded from Git because of its size.

## 4. Model Evaluation Results

### 4.1 FRH01 Reserved-Test Evaluation

| Metric | Result |
|---|---:|
| Test records | 25,385 |
| Accuracy | 74.53% |
| Macro F1 | 74.21% |
| Weighted F1 | 74.42% |

**Research note:** The FRH01 reserved-test partition was established during an earlier experiment (RF04). Although its results were not used for RF06 model selection, the partition had been evaluated previously within the project. It should therefore not be considered a pristine project-wide holdout.

### 4.2 FRH02 External-Region Evaluation

| Metric | Result |
|---|---:|
| External records | 140,410 |
| Accuracy | 70.49% |
| Macro F1 | 71.64% |
| Weighted F1 | 69.71% |

The external evaluation uses the selected FRH01 model without retraining it on FRH02.

The results indicate a difference in performance between the development and external regions. Meadow categories were particularly challenging in the external region, motivating further investigation of geographic feature shift and class-specific prediction errors.

## 5. Research Experiments

### RF-07 - Error Analysis and Spring-Feature Ablation

Analyzed existing RF-06 test predictions to investigate class-wise classification errors and the contribution of spring spectral features.

- 25,385 existing test predictions analyzed.
- 18,919 correct predictions and 6,466 incorrect predictions.
- Major confusion patterns included barley-wheat and permanent-temporary meadow misclassifications.
- Meadow-to-meadow confusion accounted for 3,756 errors (58.1% of all errors).

Spring-feature ablation results:

| Experiment | Features | Accuracy | Macro F1 |
|---|---:|---:|---:|
| Baseline | 105 | 0.74412 | 0.73976 |
| Remove spring B6/B7/B8/B8A means | 101 | 0.73147 | 0.72628 |
| Remove all spring seasonal mean features | 95 | 0.73147 | 0.72532 |

The results indicate that spring features contribute predictive information. These findings are exploratory and do not establish causation.

**Evaluation limitation:** RF-07 analyzed existing RF-06 test predictions. It did not train a new model or create an independent test evaluation. The test partition had also been evaluated during RF-04.

### RF-09 - External Geographic Evaluation

Evaluated the selected FRH01 model on FRH02 to investigate geographic generalization without retraining on the external region.

### RF-10 - Cross-Region Feature Distribution Analysis

Compared 114 extracted features between FRH01 and FRH02.

- 1,000 sampled fields per class per region.
- 12,000 sampled fields in total.
- Standardized Mean Difference (SMD).
- Kolmogorov-Smirnov (KS) statistic.

The largest overall shifts were observed in temporal vegetation-index change features, particularly NDVI and NDRE first-to-last change.

### RF-11B - Importance-Weighted Distribution Shift

Combined RF-06 feature importance with normalized distribution-shift statistics to prioritize features for further investigation.

`NDMI_mean` ranked first in the global exploratory combined score.

### RF-12 - Class-Wise Importance-Weighted Shift

Extended the RF-11B analysis across six individual classes, producing 630 class-feature comparisons.

`NDMI_slope_per_day` ranked first in four classes.

### RF-13 - Error-Conditioned Feature Analysis

Compared features from correctly and incorrectly classified FRH02 fields within each actual class.

- 5,943 successful feature extractions.
- Zero extraction failures.
- Up to 500 correct and 500 incorrect fields per class.
- 630 class-feature comparisons.

Spring NIR features, particularly B7, B8 and B8A, showed notable differences between correct and incorrect meadow predictions.

These results represent statistical associations, not evidence of causation.

## 6. Interactive Research Dashboard

CropIntelligence includes an interactive Streamlit dashboard for exploring model performance, geographic evaluation and research findings.

Main dashboard sections include:

- Overview and model metrics.
- Model performance and confusion matrix.
- Cross-region research.
- Feature importance and feature intelligence.
- Error analysis.
- External-region evaluation.
- Batch prediction demonstrations.
- Research methodology and experiment history.

### Dashboard Preview

![CropIntelligence Dashboard](reports/cropintelligence_dashboard.png)

### Model Performance

![Model Performance](reports/model_performance.png)

### Classification Report

Class-wise precision, recall, F1-score and support across the six crop classes.

![Classification Report](reports/classification_report.png)

### Confusion Matrix

Visual analysis of correct and incorrect crop-class predictions.

![Confusion Matrix](reports/confusion_matrix.png)

### Launch the Dashboard

From the project root:

```powershell
streamlit run dashboard/app.py
```

## 7. Project Architecture

```text
CropIntelligence/
|
|-- dashboard/
|   \-- app.py
|
|-- data/
|   |-- raw/
|   |-- processed/
|   \-- external/
|
|-- models/
|   \-- rf06/
|
|-- notebooks/
|
|-- reports/
|   |-- frh02_external_evaluation/
|   |-- rf04/
|   |-- rf05/
|   |-- rf06/
|   |-- rf06_test_evaluation/
|   |-- rf07_error_analysis/
|   |-- rf09/
|   |-- rf10/
|   |-- rf11b/
|   |-- rf12/
|   |-- rf13/
|   \-- CROPINTELLIGENCE_RF10_RF13_CONSOLIDATED_RESEARCH_REPORT (3).md
|
|-- src/
|   |-- data/
|   |-- evaluation/
|   |-- features/
|   \-- training/
|
|-- requirements.txt
|-- .gitignore
\-- README.md
```

**Directory responsibilities:**

- `dashboard/` - interactive Streamlit application.
- `data/` - raw, processed and external datasets.
- `models/` - locally generated model artifacts.
- `notebooks/` - exploratory analysis.
- `reports/` - experiment reports, evaluation outputs and research findings.
- `src/` - reusable data, feature-engineering, training and evaluation code.

Large datasets, virtual environments and model artifacts are excluded from the Git repository.

## 8. Installation and Setup

### Requirements

- Python 3.11.9
- Windows, Linux or a compatible Python environment.
- Sufficient storage for the satellite dataset and locally generated model artifacts.

### Create a virtual environment

```powershell
python -m venv .venv
```

Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

PyTorch installation may require an appropriate CPU or CUDA-specific configuration.

### Dataset and Model Prerequisites

Obtain the BreizhCrops dataset through its official distribution and place the required files in the expected project data directories.

The selected model and large research artifacts are generated or maintained locally rather than distributed through Git.

Consult the experiment scripts and metadata for expected input paths and preprocessing requirements before running individual experiments.

## 9. Reproducibility and Research Artifacts

The repository includes:

- Python scripts for dataset inspection and preparation.
- Training and evaluation scripts for RF experiments.
- Classification reports and confusion matrices.
- External-region evaluation summaries.
- Feature-distribution and importance-weighted analysis outputs.
- Error-conditioned feature comparisons.
- Selected experiment reports and supporting research documentation.

### RF-04 Split Generation and Reproducibility

The RF-04 split is generated by `src/training/create_rf04_split.py` using a two-stage, group-aware `StratifiedGroupKFold` procedure:

- Outer split: 7 folds, shuffled with random seed 42, to reserve the test partition.
- Inner split: 6 folds, shuffled with random seed 43, to divide the remaining data into training and validation partitions.
- Grouping is performed using `field_id` to prevent fields from appearing in more than one partition.
- The split manifest is saved at `reports/rf04/rf04_split_manifest.csv`.
- Split metadata is saved at `reports/rf04/rf04_split_metadata.json`.

The generated manifest contains 126,916 training records, 25,383 validation records and 25,385 test records.

### Feature Ablation Artifact Distinction

RF-03 feature-ablation results are saved in `reports/rf03_feature_ablation_results.csv`. The RF-07 spring-feature ablation was an exploratory analysis using existing RF-06 test predictions; its results were held in memory and are not the RF-03 saved artifact.

The consolidated RF10-RF13 research report is available at:

`reports/CROPINTELLIGENCE_RF10_RF13_CONSOLIDATED_RESEARCH_REPORT (3).md`

Large datasets and model binaries are excluded from the repository. Reproducing the experiments requires obtaining the dataset and generating the corresponding local artifacts.

## 10. Research Limitations

1. The FRH01 reserved-test partition was previously evaluated during RF04. RF06 did not use its results for model tuning, but this partition is not a pristine project-wide holdout.
2. External evaluation currently covers FRH02 within the same dataset year and processing level.
3. Generalization across additional years, countries, sensors and agricultural systems remains untested.
4. RF-11B and RF-12 use exploratory combined ranking scores, not validated causal measures.
5. RF-13 compares feature distributions and identifies associations; it does not establish the causes of classification errors.
6. No domain-adaptation intervention was tested in RF-10 to RF-13.

## 11. Future Research Directions

- Evaluate additional geographic regions and years.
- Investigate temporal normalization and domain adaptation.
- Study class-specific modelling strategies for meadow discrimination.
- Compare Random Forest with temporal deep-learning architectures.
- Investigate explainability and feature interactions.
- Evaluate whether distribution-shift correction improves external-region performance.
- Develop a more comprehensive agricultural decision-support interface.

## 12. Research Integrity

CropIntelligence distinguishes model evaluation from exploratory analysis and demonstration predictions.

Reported performance metrics are tied to their specified evaluation partitions. Distribution-shift and error-conditioned findings are interpreted as statistical associations rather than causal explanations.

---

**Project:** CropIntelligence

**Research domain:** Agricultural AI / Machine Learning / Remote Sensing

**Primary methods:** Sentinel-2 time-series feature engineering, Random Forest classification, geographic external evaluation, distribution-shift analysis and error analysis.
