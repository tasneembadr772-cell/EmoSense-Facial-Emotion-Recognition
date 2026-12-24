# Evaluation & Error Analysis

Evaluation uses the project's fixed class order and stratified split (seed=42).
Clean test images exclude exact MD5 duplicates across splits, conflicting labels, and repeated files inside the test set. Near-duplicates are not detected.

Original test images: 803
Clean test images: 717
Removed counts:
- overlap with train or validation: 75
- conflicting labels: 6
- duplicate inside test: 5

## Clean test results

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | Loss |
|---:|---:|---:|---:|---:|---:|---:|
| Baseline CNN | 0.3236 | 0.2626 | 0.2586 | 0.2028 | 0.2421 | 1.6823 |
| Class-Weighted CNN | 0.3278 | 0.3287 | 0.3228 | 0.2911 | 0.3050 | 1.6413 |
| CNN Learning Rate 0.0003 | 0.3403 | 0.3191 | 0.2836 | 0.2123 | 0.2580 | 1.7313 |
| MobileNetV2 | 0.4393 | 0.4356 | 0.3724 | 0.3715 | 0.4054 | 1.4989 |
| ResNet50V2 Class-Weighted | 0.7001 | 0.6858 | 0.6942 | 0.6790 | 0.7002 | 0.8648 |

## Generated outputs

- `model_comparison.png`: comparison of five metrics.
- `*_clean_confusion_matrix.png`: clean-test confusion matrix per available model.
- `*_classification_report.txt`: per-class precision, recall and F1.
- `*_misclassified_images.csv`: paths and predicted labels for incorrect cases.
- `*_error_analysis.txt`: most frequent true-to-predicted class confusions.
