# EmoSense – Facial Emotion Recognition

Facial emotion classification from images using deep learning (TensorFlow/Keras).

## Status
- ✅ Data pipeline (stratified split, batching, augmentation)
- ✅ Custom CNN experiments (baseline, class weights, learning-rate tuning)
- ✅ MobileNetV2 transfer learning
- ✅ ResNet50V2 transfer learning and class-weighted training
- ✅ Duplicate-image audit and clean test-set evaluation
- ✅ Model evaluation and comparison
- ✅ Confusion matrix and error analysis
- ✅ Grad-CAM explainability visualizations
- 🔄 Further model experiments and improvements

## Dataset

- 5,350 image files (5,089 unique), 224×224 RGB images.
- 7 emotion classes: anger, disgust, fear, happiness, sadness, surprise, neutrality.
- Original stratified split (seed 42): 3,744 training / 803 validation / 803 test images.
- The dataset is imbalanced.
- A duplicate-image audit identified exact duplicate images, including images with conflicting labels.
- A clean split was introduced to reduce duplicate-image leakage and conflicting-label issues.

## Results

### Previous Test Split Results

ResNet50V2 (Class-Weighted) achieved the highest recorded accuracy among the evaluated models on the original test set.

| Evaluation | Test Images | Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|
| Original Test Set | 803 | **71.23%** | 68.73% | 70.02% |
| Clean Test Set | 717 | **70.01%** | **67.90%** | 70.02% |

### Latest Evaluation – Separate Clean Test Split

ResNet50V2 with class weighting was evaluated on a separate clean test set containing 758 images.

| Metric | Score |
|---|---:|
| Accuracy | **58.18%** |
| Macro F1 | **54.16%** |
| Weighted F1 | **58.15%** |

#### Class-wise Performance

| Emotion | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Anger | 43.81% | 65.89% | 52.63% |
| Disgust | 47.83% | 34.38% | 40.00% |
| Fear | 53.73% | 46.75% | 50.00% |
| Happiness | 82.16% | 76.77% | 79.37% |
| Sadness | 44.94% | 37.38% | 40.82% |
| Surprise | 66.33% | 61.90% | 64.04% |
| Neutrality | 51.90% | 52.56% | 52.23% |

The model achieved its highest class-wise F1-score on Happiness (79.37%), while Disgust had the lowest F1-score (40.00%).

**Note:** The original test set, the 717-image clean test set, and the separate 758-image clean test set belong to different evaluation splits. Their results should not be treated as a direct like-for-like comparison.

### Evaluation and Explainability

The project includes:
- Accuracy, Precision, Recall, and F1-score evaluation.
- Classification reports for evaluated models.
- Confusion matrices.
- Misclassification and error analysis.
- CNN and transfer-learning model comparisons.
- Grad-CAM visualizations to interpret model attention.

Detailed evaluation outputs are available in:
- `reports/evaluation/`
- `reports/resnet50v2_weighted_clean_test_metrics.txt`
- `reports/evaluation/experimental_report.md`
- `reports/evaluation/gradcam/`

## Project Structure

```text
src/        Data pipeline, model training, evaluation and Grad-CAM scripts
reports/    Evaluation reports, metrics, confusion matrices and visualizations
models/     Trained models
check_*.py  Pipeline and data validation scripts
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

```bash
python -m src.train_cnn
python -m src.train_mobilenetv2
python -m src.evaluate_all_models
python -m src.evaluate_clean_test
```

## Documentation

See `src/DATA_PIPELINE_GUIDE.md`.

## Team

- Haneen Mohamed
- Tasneen Yasser
- Basmala Essam
- Raghdaa Ayman
- Ayat Nassar
- Mariem Atef
- Naira Shreif