# CropIntelligence
## Cross-Region Agricultural Crop Classification and Model Robustness Analysis

CropIntelligence is an agricultural machine learning research project that investigates crop classification using Sentinel-2 satellite time-series data. It combines Random Forest classification, temporal and spectral feature engineering, geographic external evaluation, feature-distribution analysis, and error-conditioned diagnostics.

The project uses the **BreizhCrops dataset (2017, Sentinel-2 L2A)** to study six crop and land-cover classes across two geographic regions: FRH01 and FRH02.

## 1. Research Objectives

- Develop a six-class crop classification model using Sentinel-2 time-series observations.
- Engineer spectral, vegetation-index, seasonal, and temporal features.
- Evaluate model performance using validation and reserved-test partitions.
- Assess geographic generalization using FRH02 as an external evaluation region.
- Investigate cross-region feature-distribution shifts.
- Identify features associated with correct and incorrect predictions.
- Build an interactive dashboard for model evaluation and research exploration.

## 2. Dataset

**Dataset:** BreizhCrops
**Satellite:** Sentinel-2
**Processing level:** L2A
**Year:** 2017
**Source region:** FRH01
**External evaluation region:** FRH02

### Classification categories

| Class ID | Class |
|---:|---|
| 0 | Barley |
| 1 | Wheat |
| 2 | Rapeseed |
| 3 | Corn |
| 7 | Permanent meadows |
| 8 | Temporary meadows |

The feature-engineering pipeline includes spectral bands, vegetation indices, seasonal statistics, and temporal characteristics.

## 3. Selected Machine Learning Model

The selected model is **RF-06B_105_balanced**, a Random Forest classifier.

| Parameter | Configuration |
|---|---|
| Algorithm | Random Forest |
| Estimators | 150 |
| Maximum depth | 18 |
| Minimum samples per leaf | 2 |
| Class weighting | Balanced |
| Random state | 42 |
| Selected features | 105 |

Model selection was based on validation Macro F1. The final model was fitted using the training and validation records.

**Selected model artifact:**

`models/rf06/rf06_selected_model.joblib`

## 4. Evaluation Results

### FRH01 reserved-test evaluation

| Metric | Result |
|---|---:|
| Test records | 25,385 |
| Accuracy | 74.53% |
| Macro F1 | 74.21% |
| Weighted F1 | 74.42% |
**Research note:** The FRH01 reserved-test partition was established during an earlier experiment (RF04). Although it was not used for RF06 model selection, it had been evaluated previously within the project.

### FRH02 external-region evaluation

| Metric | Result |
|---|---:|
| External records | 140,410 |
| Accuracy | 70.49% |
| Macro F1 | 71.64% |
| Weighted F1 | 69.71% |

The external evaluation uses the selected FRH01 model without retraining it on FRH02.

The meadow categories were particularly challenging in the external region, motivating further investigation of geographic feature shift and class-specific prediction errors.

## 5. Research Experiments

### RF-09 — External Geographic Evaluation

Evaluated the selected model on FRH02 to investigate geographic generalization.

### RF-10 — Cross-Region Feature Distribution Analysis

Compared 114 extracted features between FRH01 and FRH02.

- 1,000 sampled fields per class per region.
- 12,000 sampled fields in total.
- Standardized Mean Difference (SMD).
- Kolmogorov-Smirnov (KS) statistic.

The largest overall shifts were observed in temporal vegetation-index change features, particularly NDVI and NDRE first-to-last change.

### RF-11B — Importance-Weighted Distribution Shift

Combined RF-06 feature importance with normalized distribution-shift statistics to prioritize features for further investigation.

`NDMI_mean` ranked first in the global exploratory combined score.

### RF-12 — Class-Wise Importance-Weighted Shift

Extended the RF-11B analysis across six individual classes, producing 630 class-feature comparisons.

`NDMI_slope_per_day` ranked first in four classes.

### RF-13 — Error-Conditioned Feature Analysis

Compared features from correctly and incorrectly classified FRH02 fields within each actual class.

- 5,943 successful feature extractions.
- Zero extraction failures.
- Up to 500 correct and 500 incorrect fields per class.
- 630 class-feature comparisons.

Spring NIR features, particularly B7, B8, and B8A, showed notable differences between correct and incorrect meadow predictions.

These results are statistical associations, not evidence of causation.

## 6. Interactive Research Dashboard

The Streamlit dashboard provides an interface for exploring model performance and research outputs.

Main sections include:

- Overview and model metrics
- Model performance and confusion matrix
- Cross-region research
- Feature importance and feature intelligence
- Error analysis
- External-region evaluation
- Batch prediction demonstrations
- Research methodology and experiment history

Launch the dashboard from the project root:

```powershell
streamlit run dashboard/app.py
```

## 7. Project Structure

```text
CropIntelligence/
│
├── dashboard/
│   └── app.py
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── external/
│
├── models/
│   ├── rf04/
│   ├── rf05/
│   └── rf06/
│
├── notebooks/
│
├── reports/
│   ├── frh02_external_evaluation/
│   ├── rf04/
│   ├── rf05/
│   ├── rf06/
│   ├── rf06_test_evaluation/
│   ├── rf07_error_analysis/
│   ├── rf09/
│   ├── rf10/
│   ├── rf11b/
│   ├── rf12/
│   └── rf13/
│
├── src/
│   ├── data/
│   ├── evaluation/
│   ├── features/
│   └── training/
│
├── requirements.txt
├── .gitignore
└── README.md
```

## 8. Installation and Setup

### Requirements

- Python 3.11.9
- Windows, Linux, or compatible Python environment
- Sufficient storage for the satellite dataset and model artifacts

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

The dependency file records the package versions used in the development environment. PyTorch installation may require an appropriate CPU or CUDA-specific configuration.

### Dataset and model prerequisites

Obtain the BreizhCrops dataset through its official distribution and place the required files in the expected project data directories.

The selected model and research artifacts are maintained separately from Git because the dataset and model files can be large.

Consult the experiment scripts and metadata for the expected input paths and preprocessing requirements before running individual experiments.

## 9. Reproducibility and Research Artifacts

The repository includes:

- Python scripts for dataset inspection and preparation.
- Training and evaluation scripts for RF experiments.
- Selected Random Forest model artifacts.
- Classification reports and confusion matrices.
- External-region predictions and evaluation summaries.
- Feature-distribution and importance-weighted analysis outputs.
- Error-conditioned feature comparisons.
- Experiment metadata and split manifests.

The consolidated research report is available at:

`reports/CROPINTELLIGENCE_RF10_RF13_CONSOLIDATED_RESEARCH_REPORT.md`

## 10. Limitations

1. The FRH01 reserved-test partition was previously evaluated during RF-04. RF-06 did not use its results for model tuning, but this partition is not a pristine project-wide holdout.
2. External evaluation currently covers FRH02 within the same dataset year and processing level.
3. Generalization across additional years, countries, sensors, and agricultural systems remains untested.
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
**Primary methods:** Sentinel-2 time-series feature engineering, Random Forest classification, geographic external evaluation, distribution-shift analysis, and error analysis. 
## Dashboard Preview

![CropIntelligence Dashboard](reports/cropintelligence_dashboard.png)

## Model Performance

The selected Random Forest model was evaluated on a reserved FRH01 test partition and an independent FRH02 geographical region.

![Model Performance](reports/model_performance.png)

## Classification Report

Class-wise precision, recall, F1-score and support across the six crop classes.

![Classification Report](reports/classification_report.png)

## Confusion Matrix

Visual analysis of correct and incorrect crop-class predictions.

![Confusion Matrix](reports/confusion_matrix.png)