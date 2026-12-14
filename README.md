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

### RF-09 â€” External Geographic Evaluation

Evaluated the selected FRH01 model on FRH02 to investigate geographic generalization without retraining on the external region.

### RF-10 â€” Cross-Region Feature Distribution Analysis

Compared 114 extracted features between FRH01 and FRH02.

- 1,000 sampled fields per class per region.
- 12,000 sampled fields in total.
- Standardized Mean Difference (SMD).
- Kolmogorov-Smirnov (KS) statistic.

The largest overall shifts were observed in temporal vegetation-index change features, particularly NDVI and NDRE first-to-last change.

### RF-11B â€” Importance-Weighted Distribution Shift

Combined RF-06 feature importance with normalized distribution-shift statistics to prioritize features for further investigation.

`NDMI_mean` ranked first in the global exploratory combined score.

### RF-12 â€” Class-Wise Importance-Weighted Shift

Extended the RF-11B analysis across six individual classes, producing 630 class-feature comparisons.

`NDMI_slope_per_day` ranked first in four classes.

### RF-13 â€” Error-Conditioned Feature Analysis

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
â”‚
â”œâ”€â”€ dashboard/
â”‚   â””â”€â”€ app.py
â”‚
â”œâ”€â”€ data/
â”‚   â”œâ”€â”€ raw/
â”‚   â”œâ”€â”€ processed/
â”‚   â””â”€â”€ external/
â”‚
â”œâ”€â”€ models/
â”‚   â””â”€â”€ rf06/
â”‚
â”œâ”€â”€ notebooks/
â”‚
â”œâ”€â”€ reports/
â”‚   â”œâ”€â”€ frh02_external_evaluation/
â”‚   â”œâ”€â”€ rf04/
â”‚   â”œâ”€â”€ rf05/
â”‚   â”œâ”€â”€ rf06/
â”‚   â”œâ”€â”€ rf06_test_evaluation/
â”‚   â”œâ”€â”€ rf07_error_analysis/
â”‚   â”œâ”€â”€ rf09/
â”‚   â”œâ”€â”€ rf10/
â”‚   â”œâ”€â”€ rf11b/
â”‚   â”œâ”€â”€ rf12/
â”‚   â”œâ”€â”€ rf13/
â”‚   â””â”€â”€ CROPINTELLIGENCE_RF10_RF13_CONSOLIDATED_RESEARCH_REPORT.md
â”‚
â”œâ”€â”€ src/
â”‚   â”œâ”€â”€ data/
â”‚   â”œâ”€â”€ evaluation/
â”‚   â”œâ”€â”€ features/
â”‚   â””â”€â”€ training/
â”‚
â”œâ”€â”€ requirements.txt
â”œâ”€â”€ .gitignore
â””â”€â”€ README.md
```

**Directory responsibilities:**

- `dashboard/` â€” interactive Streamlit application.
- `data/` â€” raw, processed and external datasets.
- `models/` â€” locally generated model artifacts.
- `notebooks/` â€” exploratory analysis.
- `reports/` â€” experiment reports, evaluation outputs and research findings.
- `src/` â€” reusable data, feature-engineering, training and evaluation code.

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

The consolidated RF10â€“RF13 research report is available at:

`reports/CROPINTELLIGENCE_RF10_RF13_CONSOLIDATED_RESEARCH_REPORT.md`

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
