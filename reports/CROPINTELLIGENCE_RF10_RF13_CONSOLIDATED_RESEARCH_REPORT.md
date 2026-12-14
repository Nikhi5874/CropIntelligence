# CropIntelligence
## Consolidated Research Report: RF-10 to RF-13

**Document purpose:** Research synthesis and reproducibility record for the cross-region feature-shift and error-conditioned analyses.
**Dataset:** BreizhCrops Sentinel-2 time-series, 2017, L2A
**Regions:** FRH01 (model development/source region) and FRH02 (external evaluation region)
**Selected classifier:** RF-06B_105_balanced Random Forest

---

## 1. Executive Summary

CropIntelligence investigates six-class crop classification from Sentinel-2 time-series observations. The RF-06 selected Random Forest achieved 74.53% accuracy and 74.21% macro F1 on the FRH01 reserved test partition. When evaluated in the geographically separate FRH02 region, it achieved 70.49% accuracy, 71.64% macro F1, and 69.71% weighted F1.

Experiments RF-10 through RF-13 were designed to investigate the difference in performance across regions and characterize features associated with classification errors. They did not retrain or replace the selected RF-06 model.

The main findings are:

1. RF-10 identified substantial FRH01-to-FRH02 feature-distribution differences. The largest overall shifts were in temporal vegetation-index change features, particularly `NDVI_first_to_last_change` (SMD -1.904; KS 0.744) and `NDRE_first_to_last_change` (SMD -1.845; KS 0.728).
2. RF-11B combined RF-06 feature importance with RF-10 distribution-shift statistics to produce an exploratory ranking. `NDMI_mean` ranked first in the combined score, although some features with the largest raw distribution shifts were not among the 105 RF-06 selected features.
3. RF-12 extended the combined ranking within each crop class. `NDMI_slope_per_day` ranked first for four classes: corn, permanent meadows, temporary meadows, and wheat. The top feature differed for barley and rapeseed.
4. RF-13 compared feature distributions between correct and incorrect FRH02 predictions within each actual class. It extracted 5,943 fields successfully, with no extraction failures. NIR-related features, especially spring B7, B8, and B8A means, showed strong differences for both meadow classes, with opposite directions for permanent and temporary meadows.

Together, these analyses provide a diagnostic account of cross-region distribution shift and its association with prediction errors. They do not establish that the observed feature shifts cause the errors.

## 2. Dataset and Class Definition

The analyses use the BreizhCrops dataset and Sentinel-2 L2A observations from 2017. FRH01 is the source/model-development region; FRH02 is used for external geographic evaluation.

| Class ID | Class name |
|---:|---|
| 0 | Barley |
| 1 | Wheat |
| 2 | Rapeseed |
| 3 | Corn |
| 7 | Permanent meadows |
| 8 | Temporary meadows |

RF-10 sampled 1,000 fields per class in each region, giving 6,000 fields per region and 12,000 total. RF-10 extracted 114 features using the same feature-extraction implementation as RF-06. RF-11B and RF-12 focus on the 105 features selected by RF-06.

## 3. Selected Model and Evaluation Context

The selected classifier is `RF-06B_105_balanced`, a Random Forest with 150 estimators, maximum depth 18, minimum samples per leaf 2, balanced class weights, random state 42, and 105 selected features. The saved model artifact is:

`models/rf06/rf06_selected_model.joblib`

The model was selected using validation Macro F1. The FRH01 reserved-test results were:

| Metric | FRH01 reserved test |
|---|---:|
| Records | 25,385 |
| Accuracy | 74.53% |
| Macro F1 | 74.21% |
| Weighted F1 | 74.42% |

The FRH02 external evaluation results were:

| Metric | FRH02 external evaluation |
|---|---:|
| Records | 140,410 |
| Accuracy | 70.49% |
| Macro F1 | 71.64% |
| Weighted F1 | 69.71% |

The FRH02 class-level results show substantial variation:

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Barley | 0.5845 | 0.6413 | 0.6116 | 10,736 |
| Wheat | 0.7415 | 0.8106 | 0.7745 | 15,026 |
| Rapeseed | 0.8543 | 0.8114 | 0.8323 | 2,349 |
| Corn | 0.9101 | 0.9483 | 0.9288 | 36,620 |
| Permanent meadows | 0.6604 | 0.4219 | 0.5148 | 36,536 |
| Temporary meadows | 0.5749 | 0.7119 | 0.6361 | 39,143 |

The two meadow classes account for a substantial share of external-region errors. In the FRH02 confusion analysis, 19,398 permanent-meadow fields were predicted as temporary meadows and 7,349 temporary-meadow fields were predicted as permanent meadows. These two directions total 26,747 errors.

**Evaluation caveat:** The FRH01 reserved-test partition had previously been evaluated during RF-04. RF-06 did not use its test results for model tuning or feature selection, but the partition is not a pristine project-wide holdout. This historical exposure should be disclosed in any publication. FRH02 is a geographically external evaluation within the same dataset/year/processing level; it does not establish generalization across all years, countries, sensors, or agricultural systems.

## 4. Statistical Measures

The analyses use two complementary distribution-comparison statistics:

- **Standardized mean difference (SMD):** expresses the difference between group means relative to a pooled standard deviation. The sign indicates direction; the absolute value indicates magnitude.
- **Kolmogorov-Smirnov (KS) statistic:** measures the maximum distance between two empirical cumulative distribution functions. Larger values indicate greater distributional separation.

For RF-10, the reported direction is FRH02 minus FRH01. For RF-13, the direction is incorrect fields minus correct fields within the same actual class. These sign conventions are different and must not be conflated.

## 5. RF-10: Cross-Region Feature Distribution Analysis

### Objective

Identify which of the 114 extracted features exhibit distribution differences between FRH01 and FRH02.

### Method

- Regions: FRH01 and FRH02.
- Year and level: 2017, L2A.
- Sample: 1,000 fields per class per region (6,000 per region; 12,000 total).
- Feature set: 114 features, extracted with the RF-06 feature implementation.
- Sampling random state: 42.
- Extraction: 6,000 successful fields per region; zero failures.
- Statistics: SMD and KS statistic.

### Main findings

The strongest overall shifts included:

| Feature | SMD (FRH02 - FRH01) | KS |
|---|---:|---:|
| `NDVI_first_to_last_change` | -1.9035 | 0.7440 |
| `NDRE_first_to_last_change` | -1.8451 | 0.7277 |
| `summer_B12_mean` | +0.4686 | 0.2005 |
| `summer_B11_mean` | +0.4164 | 0.1785 |

The first-to-last NDVI and NDRE change features show particularly large cross-region differences. Their shifts were also prominent across the meadow classes, but the overall analysis indicates that temporal vegetation-index changes are not a meadow-only phenomenon.

For permanent meadows, the strongest class-wise shifts included `NDVI_first_to_last_change` (SMD -2.180; KS 0.769) and `NDRE_first_to_last_change` (SMD -2.113; KS 0.751). For temporary meadows, the corresponding values were -2.132 (KS 0.768) and -2.063 (KS 0.749).

### Interpretation

The sampled FRH02 feature distributions differ from FRH01 for several temporal vegetation-index and seasonal spectral features. This establishes measurable distribution shift in the sampled regions. It does not identify the physical or operational cause of the shift and does not, by itself, show that a particular shift caused a model error.

## 6. RF-11B: Importance-Weighted Cross-Region Shift Ranking

### Objective

Prioritize cross-region shifts among the 105 features selected by RF-06, taking account of both model feature importance and distribution difference.

### Method

RF-11B joined RF-06 feature importance with the RF-10 global distribution statistics. It normalized RF-06 importance and the absolute SMD and KS values, averaged the normalized shift measures with equal weighting, and multiplied that result by normalized RF-06 importance.

The ranking is exploratory. It is a prioritization score defined for this analysis, not a standard statistical test, validated domain-adaptation metric, or causal measure.

### Main findings

The highest-ranked features included:

| Rank | Feature | RF-06 importance | SMD | KS | Combined score |
|---:|---|---:|---:|---:|---:|
| 1 | `NDMI_mean` | 0.032991 | -0.207679 | 0.087333 | 0.011634 |
| 2 | `NDVI_mean` | 0.052376 | +0.071595 | 0.065167 | 0.009384 |
| 3 | `NDVI_slope_per_day` | 0.022747 | -0.218874 | 0.106500 | 0.008994 |
| 4 | `NDMI_peak_elapsed_day` | 0.023825 | +0.165888 | 0.127833 | 0.008984 |
| 5 | `NDMI_min` | 0.040239 | -0.054367 | 0.100000 | 0.008814 |
| 6 | `NDRE_std` | 0.019766 | -0.255067 | 0.114333 | 0.008790 |
| 7 | `summer_B11_mean` | 0.011825 | +0.416365 | 0.178500 | 0.008426 |
| 8 | `spring_B4_mean` | 0.016301 | -0.286028 | 0.114000 | 0.007749 |
| 9 | `summer_B12_mean` | 0.009427 | +0.468608 | 0.200500 | 0.007554 |
| 10 | `summer_B5_mean` | 0.010975 | +0.354596 | 0.172500 | 0.007030 |

### Interpretation

`NDMI_mean` ranked first because it combines model importance with a measurable, though moderate, cross-region shift. Some seasonal spectral features have larger raw shifts but lower model importance. Conversely, an important model feature can rank highly even when its global distribution shift is comparatively small. This ranking is useful for exploratory prioritization, not proof of model sensitivity or causal influence.

## 7. RF-12: Class-Wise Importance-Weighted Shift Analysis

### Objective

Identify which RF-06 selected features combine model importance and distribution shift within each actual crop class.

### Method

RF-12 computed class-specific normalized absolute SMD and KS values, averaged the two shift measures with equal weighting, and multiplied the result by normalized RF-06 feature importance. There are 105 selected features across six classes, producing 630 class-feature comparisons.

Scores are normalized within each class. Therefore, the score magnitude should not be used to compare the absolute amount of shift between different classes. SMD and KS should be consulted for the underlying distribution differences.

### Top-ranked feature by class

| Class | Top-ranked feature | Combined score |
|---|---|---:|
| Barley | `NDMI_mean` | 0.021900 |
| Corn | `NDMI_slope_per_day` | 0.038787 |
| Permanent meadows | `NDMI_slope_per_day` | 0.024682 |
| Rapeseed | `NDVI_mean` | 0.021564 |
| Temporary meadows | `NDMI_slope_per_day` | 0.029469 |
| Wheat | `NDMI_slope_per_day` | 0.042267 |

`NDMI_slope_per_day` appears as the top-ranked feature in four of the six classes. Other recurring features among the class-wise rankings include `NDVI_slope_per_day`, `NDMI_std`, `NDVI_mean`, and seasonal spectral-band means.

### Interpretation

The class-wise results suggest that temporal moisture- and vegetation-index features are relevant candidates for further investigation across several classes. The strongest feature differs by class, supporting class-specific diagnostics rather than relying exclusively on a single global ranking. As with RF-11B, the combined score is an exploratory ranking and does not establish causation.

## 8. RF-13: Error-Conditioned Feature Analysis

### Objective

Compare the feature distributions of correctly and incorrectly classified FRH02 fields, within each actual class, to identify feature patterns associated with prediction errors.

### Method

- Model: saved RF-06 selected model; no retraining.
- Prediction source: full FRH02 external prediction file.
- Features: the 105 selected RF-06 features, extracted using the corresponding feature implementation.
- Sampling: up to 500 correct and 500 incorrect fields per actual class, random state 42.
- Total sampled fields: 5,943.
- Successful extractions: 5,943; failed extractions: 0.
- Comparisons: 630 class-feature rows.
- Direction: incorrect fields minus correct fields, within each actual class.

The groups were sampled independently up to the per-group limit. The resulting balanced samples are suitable for comparing feature distributions but are not representative of the population proportions of correct and incorrect predictions. Population error rates are calculated separately from the full prediction set.

### Population error rates in FRH02

| Class | Population error rate | Sampled correct | Sampled incorrect |
|---|---:|---:|---:|
| Barley | 35.87% | 500 | 500 |
| Wheat | 18.94% | 500 | 500 |
| Rapeseed | 18.86% | 500 | 443 |
| Corn | 5.17% | 500 | 500 |
| Permanent meadows | 57.81% | 500 | 500 |
| Temporary meadows | 28.81% | 500 | 500 |

Rapeseed had 443 incorrect fields available in the full evaluation, so all 443 were included rather than sampling 500.

### Meadow-class findings

The most prominent RF-13 differences for permanent meadows were:

| Feature | SMD (incorrect - correct) | KS | Correct mean | Incorrect mean |
|---|---:|---:|---:|---:|
| `spring_B8_mean` | +1.118 | 0.514 | 0.3631 | 0.4368 |
| `spring_B8A_mean` | +1.112 | 0.518 | 0.3811 | 0.4543 |
| `spring_B7_mean` | +1.076 | 0.520 | 0.3459 | 0.4169 |
| `B8A_mean` | +0.917 | 0.406 | 0.3934 | 0.4299 |
| `B8_mean` | +0.915 | 0.410 | 0.3739 | 0.4106 |

For permanent meadows, incorrectly classified fields had higher mean NIR reflectance in these features than correctly classified fields.

The most prominent differences for temporary meadows were:

| Feature | SMD (incorrect - correct) | KS | Correct mean | Incorrect mean |
|---|---:|---:|---:|---:|
| `spring_B8A_mean` | -1.168 | 0.498 | 0.4716 | 0.3903 |
| `spring_B8_mean` | -1.139 | 0.486 | 0.4538 | 0.3742 |
| `B8A_mean` | -1.114 | 0.446 | 0.4376 | 0.3940 |
| `spring_B7_mean` | -1.111 | 0.490 | 0.4359 | 0.3582 |
| `B8_mean` | -1.079 | 0.436 | 0.4182 | 0.3758 |

For temporary meadows, incorrectly classified fields had lower mean NIR reflectance in these features than correctly classified fields.

### Other class-level observations

The top feature by absolute SMD in the RF-13 class summary was:

| Class | Top feature | Absolute SMD |
|---|---|---:|
| Barley | `spring_B8_mean` | 1.1884 |
| Wheat | `spring_B8A_mean` | 0.9955 |
| Rapeseed | `NDMI_slope_per_day` | 2.5656 |
| Corn | `spring_B8_mean` | 1.0668 |
| Permanent meadows | `spring_B8_mean` | 1.1177 |
| Temporary meadows | `spring_B8A_mean` | 1.1676 |

The rapeseed result has 443 incorrect samples, fewer than the 500 incorrect samples available for the other classes. Its large SMD should be interpreted with that sample-size difference in mind.

### Interpretation

NIR-related features, especially spring B7, B8, and B8A means, distinguish the sampled correct and incorrect groups for both meadow classes. The direction is opposite between permanent and temporary meadows: the incorrect permanent-meadow sample has higher mean NIR values, while the incorrect temporary-meadow sample has lower mean NIR values. This is a notable error-associated pattern and a candidate for further investigation.

These associations do not prove that NIR reflectance causes classification errors. Other factors, including within-class heterogeneity, field conditions, acquisition timing, label quality, and regional differences, may also contribute; these factors were not isolated by RF-13.

## 9. Integrated Findings

The four experiments form a connected diagnostic sequence:

| Experiment | Research question | Main contribution |
|---|---|---|
| RF-10 | Which features shift between FRH01 and FRH02? | Quantifies cross-region feature-distribution differences. |
| RF-11B | Which shifted features are also important to RF-06? | Creates a global exploratory importance-weighted ranking. |
| RF-12 | Which features are prioritized within each class? | Provides class-wise exploratory rankings. |
| RF-13 | How do features differ between correct and incorrect predictions? | Identifies error-associated feature patterns within each class. |

The combined evidence indicates that cross-region distribution shift is present and that temporal vegetation/moisture indices and seasonal spectral features merit further investigation. The meadow classes remain the most challenging classes in FRH02, and RF-13 identifies a strong, opposite-direction NIR pattern between correct and incorrect meadow predictions.

The analyses are diagnostic, not causal. They do not yet demonstrate that correcting the identified shifts will improve performance. A future intervention study would be required to test whether domain adaptation, calibration, temporal normalization, or class-specific modelling improves external-region performance.

## 10. Limitations and Threats to Validity

1. **Geographic scope:** The external evaluation uses FRH02 only. Generalization to other regions has not been established.
2. **Temporal scope:** The experiments use 2017 observations. Performance across years and changing seasonal conditions remains untested.
3. **Test-set history:** The FRH01 reserved test partition was previously evaluated during RF-04. This exposure must be disclosed.
4. **Sampling:** RF-10 and RF-13 use samples for feature analysis. Their sample distributions and sample sizes should be reported with results.
5. **RF-13 balancing:** Correct and incorrect groups were sampled independently up to 500 each. These samples do not estimate population correctness probabilities.
6. **Unequal rapeseed error sample:** RF-13 includes all 443 available rapeseed errors, fewer than the 500 errors sampled for other classes.
7. **Ranking-score interpretation:** RF-11B and RF-12 scores are custom exploratory combinations of normalized importance, SMD, and KS. They are not validated causal or domain-shift metrics.
8. **Feature association:** SMD and KS describe distribution differences. They do not establish mechanisms or causation.
9. **Feature importance:** Random Forest impurity-based feature importance is descriptive and can be affected by feature correlation and other model properties.
10. **No intervention test:** No domain adaptation or feature correction was tested in RF-10 to RF-13. The analyses do not demonstrate that modifying features improves model performance.

## 11. Reproducibility Artifacts

The following outputs are associated with the experiments:

### RF-10

- `reports/rf10/rf10_feature_distributions.csv`
- `reports/rf10/rf10_distribution_shift_summary.csv`
- `reports/rf10/rf10_classwise_distribution_shift.csv`
- `reports/rf10/rf10_metadata.json`

### RF-11B

- `reports/rf11b/rf11b_importance_weighted_shift.csv`
- `reports/rf11b/rf11b_summary.json`

### RF-12

- `reports/rf12/rf12_classwise_weighted_shift.csv`
- `reports/rf12/rf12_summary.json`

### RF-13

- `reports/rf13/rf13_sampled_feature_values.csv`
- `reports/rf13/rf13_correct_vs_incorrect_analysis.csv`
- `reports/rf13/rf13_class_summary.csv`
- `reports/rf13/rf13_metadata.json`

### Model and evaluation inputs

- `models/rf06/rf06_selected_model.joblib`
- `reports/frh02_external_evaluation/frh02_external_predictions.csv`
- `reports/rf06_test_evaluation/` (FRH01 reserved-test evaluation artifacts)

## 12. Conclusion

CropIntelligence's RF-10 to RF-13 analyses extend model evaluation beyond aggregate accuracy. RF-10 documents cross-region feature-distribution shifts; RF-11B and RF-12 prioritize shifted features in relation to RF-06 model importance at global and class-wise levels; RF-13 compares feature distributions for correct and incorrect external-region predictions.

The most prominent cross-region shifts occur in temporal NDVI and NDRE change features. The importance-weighted analyses repeatedly prioritize NDMI and related temporal vegetation/moisture features. The error-conditioned analysis identifies strong spring NIR differences for both meadow classes, with opposite directions between permanent and temporary meadows.

These findings provide a reproducible diagnostic basis for future work on geographic robustness and meadow-class discrimination. They should be presented as statistical associations and exploratory rankings, not causal explanations or proof of successful domain adaptation.

---

**Reporting note:** This document supplements `reports/CROPINTELLIGENCE_RESEARCH_RESULTS.md`. It is intended to be saved as a separate file and does not replace the existing research record.
