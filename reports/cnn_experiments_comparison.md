# CNN Experiments Comparison Report

## 1. Objective

This report compares three Custom CNN experiments for the seven-class facial emotion recognition task:

1. Baseline CNN.
2. CNN with class weighting.
3. CNN with a reduced learning rate of 0.0003.

The goal is to document the observed results and explain the trade-offs between the experiments.

## 2. Experimental Setup

- Task: Facial emotion classification.
- Number of classes: 7.
- Image size: 224 x 224 RGB.
- Dataset size: 5,350 images.
- Training set: 3,744 images.
- Validation set: 803 images.
- Test set: 803 images.
- Random seed: 42.
- Batch size: 16.
- Maximum epochs: 30.
- Evaluation metrics: accuracy, loss, and, where available, F1-score.

The experiments use the project's existing data pipeline and saved training histories. The learning-rate experiment changes the learning rate to 0.0003 while keeping the other documented training settings unchanged.

## 3. Validation Results

The best epoch for each experiment is selected using the lowest validation loss recorded in its training history.

| Experiment | Best Epoch (1-based) | Training Accuracy | Validation Accuracy | Validation Loss |
|---|---:|---:|---:|---:|
| Baseline CNN | 20 | 32.53% | 32.25% | 1.7493 |
| CNN with class weighting | 28 | 29.14% | 30.14% | 1.7366 |
| CNN with learning rate 0.0003 | 14 | 30.98% | 30.01% | 1.7903 |

Note: Epoch numbers in this report are 1-based. The CSV histories store epoch indices starting at 0.

## 4. Class-Weighting Results

The recorded validation metrics for the class-weighted model are:

- Accuracy: 30.14%.
- Loss: 1.7366.
- Macro F1-score: 0.2655.
- Weighted F1-score: 0.2839.

The recorded baseline macro F1-score is approximately 0.193. The class-weighted experiment therefore improved macro F1-score, although its overall validation accuracy was lower than the baseline.

This suggests that class weighting may help improve class-wise balance. Per-class results should also be reviewed before selecting a final model.

## 5. Learning-Rate Experiment: Test Evaluation

The saved model from the learning-rate experiment was evaluated on the test set:

- Test accuracy: 34.74%.
- Test loss: 1.7598.

These test metrics are reported for the learning-rate experiment only. A fair comparison of test performance requires evaluating the baseline and class-weighted models on the same test set using the same evaluation procedure.

The test result should not be used to tune hyperparameters; model selection should rely on validation results.

## 6. Interpretation

- **Baseline CNN:** Achieved the highest validation accuracy (32.25%) among the three experiments.
- **Class-weighted CNN:** Achieved the lowest validation loss (1.7366) and a higher macro F1-score than the baseline, but lower validation accuracy.
- **Learning-rate CNN:** Did not improve validation accuracy or validation loss over the baseline.

The lower learning rate did not demonstrate an improvement on the validation metrics in this experiment.

## 7. Recommendation

Keep all three experiments as documented comparison points.

If the main selection criterion is overall validation accuracy, the baseline is the current leading candidate. If balanced performance across emotion classes is important, the class-weighted model deserves further consideration because of its improved macro F1-score.

Do not declare a final winner until the assignment rubric is checked and all candidate models have been evaluated consistently on the test set. The test set should remain separate from hyperparameter tuning.

## 8. Limitations and Next Steps

1. Evaluate the baseline and class-weighted saved models on the same test set.
2. Record a consistent set of test metrics for every candidate, including accuracy, loss, macro F1-score, weighted F1-score, and a confusion matrix if required.
3. Review per-class performance, especially for underrepresented emotions.
4. Select the final model based on the project requirements and documented evidence.

## 9. Artifacts

- Baseline training history: `reports/cnn_training_history.csv`
- Class-weighted training history: `reports/cnn_weighted_training_history.csv`
- Learning-rate training history: `reports/cnn_lr3e4_training_history.csv`
- Learning-rate training curves: `reports/cnn_lr3e4_training_curves.png`
- Learning-rate training script: `src/train_cnn_tuning_lr.py`
- Learning-rate saved model: `models/best_custom_cnn_lr3e4.keras`
