# Experimental Report: EmoSense Facial Emotion Recognition
## Evaluation and Explainability

**Project:** EmoSense – Facial Emotion Recognition  
**Component:** Evaluation & Explainability  
**Evaluation date:** 24 December 2026

---

## 1. Introduction

This report presents the evaluation and explainability work for the EmoSense facial emotion recognition project. Five trained models were evaluated using a fixed test split. The evaluation includes overall classification metrics, per-class performance, confusion-matrix analysis, error analysis, and Grad-CAM visual explanations.

The goal is to compare the models fairly, identify the strongest model, and examine which emotion classes remain difficult to distinguish.

## 2. Dataset and Evaluation Setup

The project uses seven emotion classes in the following fixed order:

1. Anger
2. Disgust
3. Fear
4. Happiness
5. Sadness
6. Surprise
7. Neutrality

The dataset split is stratified and uses `random_state=42`. The original test set contains 803 images.

### 2.1 Clean test set

A clean test set was created to reduce exact duplicate and label-conflict contamination. The resulting clean test set contains **717 images**.

| Cleaning operation | Images removed |
|---|---:|
| Exact MD5 overlap with training or validation data | 75 |
| Conflicting labels | 6 |
| Repeated exact files within the test set | 5 |
| **Total removed** | **86** |
| **Clean test images** | **717** |

The cleaning process uses exact MD5 matching. It does **not** detect visually similar or near-duplicate images whose file contents differ.

All five models were evaluated using the same clean test set and fixed class order.

## 3. Evaluation Metrics

The following metrics were used:

- **Accuracy:** proportion of all test images classified correctly.
- **Precision:** among images predicted as a class, the proportion that truly belongs to that class.
- **Recall:** among images belonging to a class, the proportion correctly identified.
- **F1-score:** harmonic mean of precision and recall.
- **Macro average:** computes the metric independently for each class and then gives every class equal weight.
- **Weighted F1:** averages class F1-scores while weighting each class by its number of test samples.
- **Loss:** model prediction loss on the evaluation data.

Macro F1 is particularly useful when class distribution is imbalanced because it gives each emotion class equal importance.

## 4. Model Comparison

The five evaluated models are:

1. Baseline CNN
2. Class-Weighted CNN
3. CNN with learning rate 0.0003
4. MobileNetV2
5. ResNet50V2 Class-Weighted

### 4.1 Clean test results

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | Loss |
|---|---:|---:|---:|---:|---:|---:|
| Baseline CNN | 0.3236 | 0.2626 | 0.2586 | 0.2028 | 0.2421 | 1.6823 |
| Class-Weighted CNN | 0.3278 | 0.3287 | 0.3228 | 0.2911 | 0.3050 | 1.6413 |
| CNN Learning Rate 0.0003 | 0.3403 | 0.3191 | 0.2836 | 0.2123 | 0.2580 | 1.7313 |
| MobileNetV2 | 0.4393 | 0.4356 | 0.3724 | 0.3715 | 0.4054 | 1.4989 |
| **ResNet50V2 Class-Weighted** | **0.7001** | **0.6858** | **0.6942** | **0.6790** | **0.7002** | **0.8648** |

### 4.2 Comparison findings

ResNet50V2 Class-Weighted achieved the strongest results across the reported clean-test metrics. Its accuracy was **70.01%**, and its macro F1-score was **67.90%**.

MobileNetV2 was the second-best model by accuracy and macro F1, with an accuracy of 43.93% and macro F1 of 37.15%.

The three CNN configurations had lower performance on this clean test set. Class weighting improved the baseline CNN's macro F1 from 0.2028 to 0.2911. The CNN learning-rate configuration achieved a slightly higher accuracy than the other two CNN configurations, but its macro F1 was lower than the class-weighted CNN.

Overall, ResNet50V2 Class-Weighted is the best-performing model among the five evaluated models on this test set.

## 5. Detailed Analysis of ResNet50V2 Class-Weighted

The clean test classification report contains 717 images.

| Metric | Result |
|---|---:|
| Accuracy | 70.01% |
| Macro Precision | 68.58% |
| Macro Recall | 69.42% |
| Macro F1 | 67.90% |
| Weighted F1 | 70.02% |
| Loss | 0.8648 |

### 5.1 Per-class performance

| Emotion | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Anger | 0.7419 | 0.7077 | 0.7244 | 130 |
| Disgust | 0.5974 | 0.7302 | 0.6571 | 63 |
| Fear | 0.6282 | 0.7000 | 0.6622 | 70 |
| Happiness | 0.8537 | 0.7778 | 0.8140 | 180 |
| Sadness | 0.7414 | 0.4300 | 0.5443 | 100 |
| Surprise | 0.7426 | 0.7732 | 0.7576 | 97 |
| Neutrality | 0.4957 | 0.7403 | 0.5938 | 77 |

Happiness achieved the highest F1-score (0.8140), followed by Surprise (0.7576) and Anger (0.7244).

Sadness had the lowest recall (0.4300), meaning that the model failed to identify a substantial portion of the actual sadness samples.

Neutrality had a relatively high recall (0.7403) but lower precision (0.4957). This indicates that many images predicted as neutrality belonged to other actual classes.

## 6. Error Analysis

The ResNet50V2 Class-Weighted model misclassified **215 out of 717** clean-test images. Therefore, 502 images were classified correctly.

The most frequent true-to-predicted confusion pairs were:

| Actual emotion | Predicted emotion | Number of errors |
|---|---|---:|
| Sadness | Neutrality | 21 |
| Happiness | Neutrality | 16 |
| Surprise | Fear | 13 |
| Fear | Surprise | 13 |
| Anger | Neutrality | 12 |
| Sadness | Happiness | 11 |
| Sadness | Anger | 11 |
| Anger | Disgust | 10 |
| Happiness | Surprise | 9 |
| Sadness | Disgust | 8 |

The most frequent error was classifying Sadness as Neutrality. The model also confused Fear with Surprise in both directions.

These results are consistent with the per-class metrics: Sadness has the lowest recall, while Neutrality has relatively low precision. The confusion pairs identify specific class combinations that could benefit from further data inspection and model improvement.

## 7. Confusion Matrix Analysis

A clean-test confusion matrix was generated for each of the five models. The matrices provide a class-by-class view of correct predictions and misclassifications.

The ResNet50V2 confusion matrix should be considered together with its classification report and error-analysis file. In particular, the frequent Sadness-to-Neutrality errors and the Fear/Surprise confusion are important patterns to inspect.

**Generated file:** `resnet50v2_class_weighted_clean_confusion_matrix.png`

The other model confusion matrices are also saved in the evaluation output folder for comparison.

## 8. Grad-CAM Explainability

Grad-CAM (Gradient-weighted Class Activation Mapping) was applied to all five evaluated models.

The generated output contains:

- 5 model folders.
- 7 selected clean-test samples per model, covering the seven emotion classes.
- 35 Grad-CAM visualization images in total.
- A `gradcam_results.csv` file containing the recorded sample predictions and confidence values.

Each visualization presents the original image, a Grad-CAM heatmap, and an overlay of the heatmap on the original image.

Grad-CAM provides a qualitative indication of image regions that influence a model's prediction. It does not prove that the model uses only meaningful facial features, nor does it establish the cause of a wrong prediction.

One inspected ResNet50V2 example had:
- True label: Neutrality
- Predicted label: Happiness
- Prediction confidence: 80.34%

This example illustrates that a confident prediction can still be incorrect. The Grad-CAM visualization can help inspect the regions associated with that prediction.

## 9. Limitations

The evaluation has the following limitations:

1. The clean-test filtering detects exact duplicates using MD5 hashes; it does not detect near-duplicate images.
2. The clean test set contains 717 images, so results may vary on a different test sample or external dataset.
3. The class-level results show uneven performance, especially the low recall for Sadness and low precision for Neutrality.
4. Grad-CAM is a qualitative explanation method and should not be interpreted as proof of causal reasoning.
5. The report evaluates the available trained checkpoints; it does not establish performance on unseen external datasets or real-world deployment conditions.

## 10. Conclusion

Five models were evaluated on the same 717-image clean test set. ResNet50V2 Class-Weighted achieved the best overall performance, with 70.01% accuracy and a 67.90% macro F1-score.

The detailed analysis shows that Happiness was the strongest class by F1-score, while Sadness had the lowest recall. The most frequent confusion was Sadness being predicted as Neutrality. Fear and Surprise were also frequently confused.

The evaluation outputs include comparison metrics, classification reports, confusion matrices, misclassified-image CSV files, error-analysis summaries, and Grad-CAM visualizations. Together, these results provide both quantitative model comparison and qualitative insight into model predictions.

---

## 11. Generated Evaluation Artifacts

All evaluation artifacts are stored under `reports/evaluation/`:

- `evaluation_summary.md`
- `model_comparison.png`
- `*_classification_report.txt`
- `*_clean_confusion_matrix.png`
- `*_error_analysis.txt`
- `*_misclassified_images.csv`
- `gradcam/` – 35 visualization images organized by model
- `gradcam/gradcam_results.csv`

The evaluation and Grad-CAM scripts are located in the project's `src/` directory.
