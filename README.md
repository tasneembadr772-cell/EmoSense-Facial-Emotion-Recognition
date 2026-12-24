# EmoSense – Facial Emotion Recognition

Facial emotion classification from images using deep learning (TensorFlow/Keras).

## Status
- ✅ Data pipeline (stratified split, batching, augmentation)
- ✅ Custom CNN experiments (baseline, class weights, learning-rate tuning)
- ✅ MobileNetV2 transfer learning
- ✅ Duplicate-image audit and clean test-set evaluation
- 🔄 Re-splitting the data without duplicates, then fine-tuning MobileNetV2
- 📋 Planned: face detection, Grad-CAM, Streamlit demo

## Dataset
- 5,350 image files (5,089 unique), 224×224 RGB, 7 classes:
  anger, disgust, fear, happiness, sadness, surprise, neutrality
- Stratified split (seed 42): 3,744 train / 803 validation / 803 test
- The dataset is imbalanced (see `reports/class_distribution.png`)
- Known issue: the audit found exact duplicate images, including some
  with conflicting labels (see `check_duplicates.py`). Results below use
  a cleaned test set.

## Results
Evaluated on a cleaned test set of 717 images (no image shared with
train/validation, no conflicting labels, no duplicates inside the test set).

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Baseline Custom CNN | 32.36% | 0.2028 |
| Class-Weighted CNN | 32.78% | 0.2911 |
| CNN (LR 0.0003) | 34.03% | 0.2123 |
| MobileNetV2 | 43.93% | 0.3715 |

MobileNetV2 is clearly the best model. The differences between the
three custom CNNs are within the margin of error for this test size.
Details: `reports/clean_test_comparison.md`.

## Project Structure
```
src/        pipeline, models, training and evaluation scripts
reports/    dataset report, training curves, test metrics
models/     trained models
check_*.py  pipeline and data validation scripts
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