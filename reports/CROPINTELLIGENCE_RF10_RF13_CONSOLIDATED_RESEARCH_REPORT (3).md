# CropIntelligence: Consolidated Research Report (RF-10 to RF-13)

- **Project:** CropIntelligence — Agricultural AI Research & Analytics Platform
- **Dataset:** BreizhCrops, Sentinel-2, 2017, Level-2A
- **Development region:** FRH01
- **External evaluation region:** FRH02
- **Selected model referenced in RF-11B, RF-12 and RF-13:** `RF-06B_105_balanced`
- **Feature set:** 105 selected features for RF-11B, RF-12 and RF-13; 114 features for RF-10
- **Report scope:** Distribution-shift and error-conditioned analyses conducted in experiments RF-10 through RF-13.

---

## 1. Executive summary

This report consolidates four related analyses of regional feature-distribution differences and model-error associations in CropIntelligence.

- **RF-10** compared feature distributions between FRH01 and FRH02 using a balanced sample of 6,000 fields per region across six crop classes and 114 features.
- **RF-11B** combined the selected model's feature importance with cross-region distribution-shift measures to rank features that may be important to investigate under regional shift.
- **RF-12** repeated this importance-weighted analysis within each crop class to identify class-specific features associated with regional distribution differences.
- **RF-13** compared correctly and incorrectly classified FRH02 fields within each actual class, using sampled feature values and 105 features.

Across these experiments, temporal vegetation-index features and seasonal Sentinel-2 spectral features repeatedly appeared among the stronger distribution differences. RF-13 also identified class-dependent patterns: spring near-infrared features ranked highly for several classes, while vegetation-index slope features were especially prominent for rapeseed.

These findings are exploratory. They identify statistical associations and candidate areas for further investigation; they do not establish that a feature shift causes a prediction error.

## 2. Research context and objectives

CropIntelligence uses Sentinel-2 time-series information to classify agricultural fields. A model developed using one region may encounter differences when applied to another region. Such differences can arise from many factors, including regional conditions, acquisition timing, crop development, data quality, and differences in the sampled populations.

The RF-10 to RF-13 experiments were designed to investigate three questions:

1. Which engineered features show the strongest distribution differences between FRH01 and FRH02?
2. Which of those features are also important to the selected classification model, overall and by class?
3. Within FRH02, which features differ most between correctly and incorrectly classified fields of the same actual class?

The analyses are observational and diagnostic. They are not causal experiments.

## 3. Dataset, classes, and model context

### 3.1 Dataset

The experiments use the BreizhCrops Sentinel-2 time-series dataset for 2017 at Level-2A.

- FRH01 is the development region used for the model workflow.
- FRH02 is used for external-region evaluation and the RF-13 error-conditioned analysis.
- RF-10 compares sampled fields from both regions.
- RF-11B and RF-12 use the selected RF-06B model's feature-importance information together with RF-10 distribution-shift measures.
- RF-13 uses the selected RF-06B model to distinguish correct and incorrect predictions in FRH02.

### 3.2 Crop classes

The six analyzed classes and their dataset class IDs are:

| Class ID | Class |
|---:|---|
| 0 | Barley |
| 1 | Wheat |
| 2 | Rapeseed |
| 3 | Corn |
| 7 | Permanent meadows |
| 8 | Temporary meadows |

### 3.3 Model evaluation context

The selected model referenced by the analyses is `RF-06B_105_balanced`, with 105 selected features.

Previously recorded evaluation results for this model:

| Evaluation set | Fields | Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|
| FRH01 reserved-test partition | 25,385 | 74.53% | 74.21% | 74.42% |
| FRH02 external evaluation | 140,410 | 70.49% | 71.64% | 69.71% |

**Evaluation qualification:** The FRH01 reserved-test partition was established and evaluated in the earlier RF-04 workflow. It should not be described as a pristine project-wide holdout. FRH02 external evaluation was performed without retraining the FRH01 model on FRH02.

These overall model metrics provide context; they are not outcomes calculated by RF-10 to RF-13.

---

## 4. RF-10 — Cross-region feature distribution analysis

### 4.1 Objective

RF-10 measures how the engineered feature distributions differ between FRH01 and FRH02. It provides the cross-region distribution-shift measurements used by the later importance-weighted analyses.

### 4.2 Experimental configuration

| Setting | Value |
|---|---|
| Regions | FRH01 and FRH02 |
| Year / processing level | 2017 / L2A |
| Features | 114 |
| Classes | 6 |
| Sample per class per region | 1,000 fields |
| Total sampled per region | 6,000 fields |
| Total sampled across both regions | 12,000 fields |
| Random state | 42 |
| Batch size | 250 |
| FRH01 extraction | 6,000 successful; 0 failed |
| FRH02 extraction | 6,000 successful; 0 failed |
| Extraction time recorded | 5.327 minutes |

The experiment used the RF-06 feature-extraction implementation. Distribution differences were summarized using the standardized mean difference (SMD) and the Kolmogorov–Smirnov (KS) statistic.

### 4.3 Main findings

The largest observed shifts in the inspected summary were temporal vegetation-index change features:

| Feature | FRH01 mean | FRH02 mean | SMD | KS statistic |
|---|---:|---:|---:|---:|
| `NDVI_first_to_last_change` | 0.4711 | 0.0130 | -1.9035 | 0.7440 |
| `NDRE_first_to_last_change` | 0.3252 | 0.0170 | -1.8451 | 0.7277 |

Both features were categorized as very large shifts in the RF-10 summary.

Other features among the larger inspected absolute SMD values included:

| Feature | Absolute SMD |
|---|---:|
| `autumn_B2_mean` | 0.4965 |
| `autumn_B3_mean` | 0.4776 |
| `autumn_B4_mean` | 0.4759 |
| `summer_B12_mean` | 0.4686 |
| `autumn_B5_mean` | 0.4523 |
| `summer_B11_mean` | 0.4164 |
| `B8A_std` | 0.3894 |
| `B7_std` | 0.3885 |

### 4.4 Interpretation

The sampled FRH01 and FRH02 populations showed particularly strong differences in the first-to-last temporal change features for NDVI and NDRE. Several seasonal spectral-band summaries also showed moderate distribution differences.

The direction and magnitude of these differences are specific to the feature definitions, sampling design, and two regions studied. They should not be interpreted as evidence that regional shift is caused by a single environmental or acquisition factor.

**Statistical note:** A KS p-value displayed as `0.0` in a CSV may reflect numerical underflow or formatting/precision limits. It should not be interpreted as a mathematically exact zero.

---

## 5. RF-11B — Overall importance-weighted distribution-shift ranking

### 5.1 Objective and method

RF-11B combines the selected model's feature importance with the cross-region distribution-shift measures. The ranking method uses normalized RF-06 feature importance multiplied by the mean of normalized absolute SMD and normalized KS statistic.

This creates a prioritization score that considers both model importance and observed distribution shift. It is not a raw measure of distribution difference alone.

### 5.2 Top-ranked features

The leading entries from the inspected RF-11B results were:

| Rank | Feature | Combined shift score | Absolute SMD | KS statistic | Shift category |
|---:|---|---:|---:|---:|---|
| 1 | `NDMI_mean` | 0.011634 | 0.2077 | 0.0873 | Moderate |
| 2 | `NDVI_mean` | 0.009384 | 0.0716 | 0.0652 | Negligible |
| 3 | `NDVI_slope_per_day` | 0.008994 | 0.2189 | 0.1065 | Moderate |
| 4 | `NDMI_peak_elapsed_day` | 0.008984 | 0.1659 | 0.1278 | Small |
| 5 | `NDMI_min` | 0.008814 | 0.0544 | 0.1000 | Negligible |
| 6 | `NDRE_std` | 0.008790 | 0.2551 | 0.1143 | Moderate |
| 7 | `summer_B11_mean` | 0.008426 | 0.4164 | 0.1785 | Moderate |
| 8 | `spring_B4_mean` | 0.007749 | 0.2860 | 0.1140 | Moderate |
| 9 | `summer_B12_mean` | 0.007554 | 0.4686 | 0.2005 | Moderate |
| 10 | `summer_B5_mean` | 0.007030 | 0.3546 | 0.1725 | Moderate |

### 5.3 Interpretation

`NDMI_mean` received the highest combined score. This does **not** mean it had the largest raw cross-region difference. For example, `summer_B12_mean` had a larger absolute SMD among the inspected top-ranked features, but the RF-11B ranking also accounts for model feature importance and normalized shift measures.

The ranking is best interpreted as a shortlist of features for further investigation, rather than a definitive explanation of regional model performance.

---

## 6. RF-12 — Class-wise importance-weighted distribution-shift analysis

### 6.1 Objective and method

RF-12 applies the importance-weighted distribution-shift approach within each of the six classes. It uses the selected model's 105 features and ranks features separately for each class.

The class-wise method combines normalized absolute SMD and normalized KS statistic, with equal weighting, and multiplies the result by normalized RF-06 feature importance.

### 6.2 Top feature by class

| Class | Top-ranked feature | Class-weighted shift score |
|---|---|---:|
| Barley | `NDMI_mean` | 0.021900 |
| Corn | `NDMI_slope_per_day` | 0.038787 |
| Permanent meadows | `NDMI_slope_per_day` | 0.024682 |
| Rapeseed | `NDVI_mean` | 0.021564 |
| Temporary meadows | `NDMI_slope_per_day` | 0.029469 |
| Wheat | `NDMI_slope_per_day` | 0.042267 |

`NDMI_slope_per_day` ranked first in four of the six classes: corn, permanent meadows, temporary meadows, and wheat. Barley was led by `NDMI_mean`, while rapeseed was led by `NDVI_mean`.

### 6.3 Interpretation

The class-wise rankings indicate that the features most relevant to cross-region distribution differences are not identical across crop classes. The repeated high ranking of `NDMI_slope_per_day` suggests that temporal moisture-index dynamics are a useful candidate for further class-specific investigation.

The scores are ranking outputs from the specified combined method. They should not be compared as if they were direct estimates of error probability or causal impact.

---

## 7. RF-13 — Error-conditioned feature analysis

### 7.1 Objective

RF-13 investigates feature differences between correctly and incorrectly classified FRH02 fields, comparing fields within the same actual class. This helps identify feature distributions associated with model errors without mixing different actual classes in a single comparison.

### 7.2 Experimental configuration

| Setting | Value |
|---|---|
| Region | FRH02 |
| Year / processing level | 2017 / L2A |
| Model | `RF-06B_105_balanced` |
| Features analyzed | 105 |
| Sample limit per class and correctness group | 500 |
| Random state | 42 |
| Requested sample count | 5,943 |
| Successful extractions | 5,943 |
| Failed extractions | 0 |
| Saved sampled records | 5,943 |
| Class-feature analysis rows | 630 |

The comparison is **incorrect fields minus correct fields**, within each actual class. For most classes, 500 correct and 500 incorrect fields were sampled. Rapeseed had 443 incorrect fields in the population, so all 443 were sampled in that group.

### 7.3 Population error rates and sampling

| Actual class | Population fields | Correct | Incorrect | Population error rate | Sampled correct | Sampled incorrect |
|---|---:|---:|---:|---:|---:|---:|
| Barley | 10,736 | 6,885 | 3,851 | 35.87% | 500 | 500 |
| Wheat | 15,026 | 12,180 | 2,846 | 18.94% | 500 | 500 |
| Rapeseed | 2,349 | 1,906 | 443 | 18.86% | 500 | 443 |
| Corn | 36,620 | 34,728 | 1,892 | 5.17% | 500 | 500 |
| Permanent meadows | 36,536 | 15,413 | 21,123 | 57.81% | 500 | 500 |
| Temporary meadows | 39,143 | 27,867 | 11,276 | 28.81% | 500 | 500 |

The class summary confirms 105 analyzed features for each of the six classes, giving 630 class-feature comparison rows.

### 7.4 Strongest feature differences by class

The leading feature by absolute SMD in each class was:

| Actual class | Top feature | Absolute SMD |
|---|---|---:|
| Barley | `spring_B8_mean` | 1.1884 |
| Wheat | `spring_B8A_mean` | 0.9955 |
| Rapeseed | `NDMI_slope_per_day` | 2.5656 |
| Corn | `spring_B8_mean` | 1.0668 |
| Permanent meadows | `spring_B8_mean` | 1.1177 |
| Temporary meadows | `spring_B8A_mean` | 1.1676 |

For barley, the first four inspected features were:

| Feature | Absolute SMD | KS statistic |
|---|---:|---:|
| `spring_B8_mean` | 1.1884 | 0.532 |
| `spring_B8A_mean` | 1.1809 | 0.536 |
| `spring_B7_mean` | 1.1572 | 0.524 |
| `spring_B6_mean` | 0.8551 | 0.458 |

For the first three barley features, the mean values in the incorrect sample were lower than those in the correct sample. For example, `spring_B8_mean` had a correct-sample mean of approximately 0.4452 and an incorrect-sample mean of approximately 0.3570.

### 7.5 Interpretation

Spring near-infrared features (`spring_B8_mean`, `spring_B8A_mean`, and `spring_B7_mean`) ranked prominently for barley, wheat, corn, permanent meadows, and temporary meadows. Rapeseed showed a different pattern, with `NDMI_slope_per_day` as its leading feature by absolute SMD.

Permanent meadows had the highest population error rate (57.81%), while corn had the lowest (5.17%). These rates describe model performance by actual class in the FRH02 evaluation population; they do not by themselves explain why the errors occurred.

The RF-13 results identify feature-distribution differences associated with correctness status. They do not establish that these features independently cause errors. The class-wise sampling design and the use of sampled comparisons should also be considered when interpreting the results.

---

## 8. Cross-experiment synthesis

Several patterns recur across the four experiments:

1. **Temporal vegetation-index behaviour matters for further investigation.** RF-10 found very large regional shifts in `NDVI_first_to_last_change` and `NDRE_first_to_last_change`. RF-11B and RF-12 also ranked NDVI/NDMI means and slopes among the important combined features.
2. **NDMI slope is repeatedly prominent in class-wise regional analysis.** It ranked first in RF-12 for four classes and was the leading RF-13 error-conditioned feature for rapeseed.
3. **Seasonal spectral features are prominent in error-conditioned comparisons.** Spring B8, B8A, and B7 summaries repeatedly ranked highly in RF-13 for several classes.
4. **The patterns are class-dependent.** No single feature is the leading feature for every class across the analyses.
5. **High error rate and large feature difference are different concepts.** Permanent meadows had the highest FRH02 population error rate, while rapeseed had the largest top-feature absolute SMD in RF-13. A large SMD is not itself an error-rate measure.

Taken together, the experiments provide complementary diagnostic views: RF-10 measures regional distribution differences; RF-11B and RF-12 prioritize those differences using model importance; RF-13 examines feature differences associated with correctness within actual classes.

## 9. Limitations and interpretation safeguards

The following limitations should accompany any presentation or publication of these findings:

- **Association is not causation.** SMD and KS statistics describe differences between observed distributions. They do not identify the mechanism producing those differences.
- **Regional comparisons are observational.** FRH01 and FRH02 may differ in multiple unmeasured or confounded ways.
- **Sampling affects the estimates.** RF-10 uses 1,000 sampled fields per class per region. RF-13 uses up to 500 records per correctness group and class, with fewer incorrect rapeseed samples because only 443 were available.
- **Combined ranking scores are method-dependent.** RF-11B and RF-12 scores depend on normalization, weighting, feature-importance values, and the chosen feature set.
- **Feature rankings are not causal explanations.** A top-ranked feature should be treated as a candidate for further investigation, not as proof of a model failure mechanism.
- **Statistical significance is not practical importance.** Large samples can produce small p-values for differences that may not be operationally important. Effect sizes and domain context should be considered alongside p-values.
- **Feature engineering and data quality matter.** Temporal coverage, observation availability, cloud masking, preprocessing, and feature definitions may affect the values being compared.
- **The FRH01 reserved-test partition has a defined project history.** It was established and evaluated in the earlier RF-04 workflow and should not be represented as a pristine project-wide holdout.

## 10. Recommended next research steps

1. **Validate feature stability.** Repeat the key RF-10 and RF-13 comparisons with alternative random samples or resampling to assess ranking stability.
2. **Inspect class-specific temporal profiles.** Visualize correct and incorrect distributions over time for spring B8/B8A/B7 and NDMI/NDVI slope features.
3. **Investigate regional data conditions.** Check observation counts, acquisition dates, missing observations, cloud-related filtering, and seasonal coverage in both regions.
4. **Run controlled ablation experiments.** Remove or group selected feature families and measure the effect on class-wise and external-region performance. Treat this as a new experiment with a documented protocol.
5. **Evaluate calibration and uncertainty.** Examine confidence distributions and class-wise error patterns, not only hard predicted labels.
6. **Test generalization on additional regions or years.** A finding from FRH01 and FRH02 in 2017 should not be assumed to generalize to all regions or years.
7. **Document experiment provenance.** Preserve scripts, configuration, random seeds, input metadata, output tables, and model identifiers alongside each new experiment.

## 11. Conclusion

RF-10 to RF-13 provide a connected diagnostic analysis of cross-region feature distribution differences and error-conditioned feature patterns in CropIntelligence.

RF-10 identified especially large regional shifts in temporal NDVI and NDRE change features. RF-11B prioritized features by combining model importance with cross-region shift measures, with `NDMI_mean` ranking first overall. RF-12 showed that `NDMI_slope_per_day` ranked first in four of six classes. RF-13 found prominent spring near-infrared feature differences for several classes and a distinct NDMI-slope pattern for rapeseed.

The strongest contribution of this work is the combination of regional distribution analysis, model-aware feature prioritization, class-wise analysis, and error-conditioned comparisons. The findings provide testable hypotheses and practical directions for further experiments, while remaining appropriately cautious about causal interpretation.

---

## 12. Reproducibility and source outputs

The following experiment output directories and files were used as the basis for this report.

### RF-10
- `reports/rf10/rf10_metadata.json`
- `reports/rf10/rf10_distribution_shift_summary.csv`
- `reports/rf10/rf10_classwise_distribution_shift.csv`
- `reports/rf10/rf10_feature_distributions.csv`

### RF-11B
- `reports/rf11b/rf11b_summary.json`
- `reports/rf11b/rf11b_importance_weighted_shift.csv`

### RF-12
- `reports/rf12/rf12_summary.json`
- `reports/rf12/rf12_classwise_weighted_shift.csv`

### RF-13
- `reports/rf13/rf13_metadata.json`
- `reports/rf13/rf13_class_summary.csv`
- `reports/rf13/rf13_correct_vs_incorrect_analysis.csv`
- `reports/rf13/rf13_sampled_feature_values.csv`

**Report preparation note:** This consolidated document summarizes the inspected metadata and result excerpts from the above outputs. The original experiment files remain the authoritative detailed records. No model or experiment output is modified by creating this report.
