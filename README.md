# EmoSense – Facial Emotion Recognition

Facial emotion classification from images using deep learning (TensorFlow/Keras).

## Status
- ✅ Data pipeline (stratified split, batching, augmentation)
- ✅ Custom CNN experiments (baseline, class weights, learning-rate tuning)
- ✅ MobileNetV2 transfer learning (frozen base)
- ✅ ResNet50V2 transfer learning and fine-tuning
- ✅ Duplicate-image audit and a clean split (no duplicates or conflicting labels)
- 🔄 Retraining the other models on the clean split
- 📋 Planned: face detection, Grad-CAM, Streamlit demo

## Dataset
- 5,350 image files (5,089 unique), 224×224 RGB, 7 classes:
  anger, disgust, fear, happiness, sadness, surprise, neutrality
- The dataset is imbalanced (see `reports/class_distribution.png`)

### Known data issue and the clean split
An audit found exact duplicate images, and some images that appear under
different labels (mostly happiness vs surprise). `python -m src.build_clean_list`
writes `reports/excluded_images.csv` (303 files: 214 duplicate copies and 89
files with conflicting labels), leaving 5,047 images.

- Original split: `split_dataset()` gives 3,744 train / 803 validation / 803 test.
- Clean split: `split_dataset(clean=True)` gives 3,532 train / 757 validation /
  758 test, with no identical image shared between splits.

The audit detects exact duplicates only. Near-duplicates (for example frames
from the same video) are not detected.

## Results
Two different test sets are used, so rows from different tables should not be
compared directly.

**Original split, cleaned test set (717 images):**

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Baseline Custom CNN | 32.36% | 0.2028 |
| Class-Weighted CNN | 32.78% | 0.2911 |
| CNN (LR 0.0003) | 34.03% | 0.2123 |
| MobileNetV2 (frozen base) | 43.93% | 0.3715 |

**Clean split, test set (758 images):**

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| ResNet50V2 (class-weighted, fine-tuned) | 58.18% | 0.5416 |

On the clean validation set, extra regularization (higher dropout, fewer
unfrozen layers, stronger augmentation, label smoothing) did not improve on
this model (about 52–54% accuracy in all runs).

The weakest classes are sadness and disgust, and many other classes are
predicted as anger. See `reports/resnet50v2_weighted_clean_test_metrics.txt`.

A ResNet50V2 model shared on Drive was trained on the original split, so it was
not evaluated on the clean test set (it saw images that are now in it).

## Project Structure
```
src/        pipeline, models, training and evaluation scripts
reports/    dataset report, training curves, test metrics
models/     trained models (large ResNet50V2 files are shared via Drive)
check_*.py  pipeline and data validation scripts
```

## Setup
Tested with Python 3.14.4 and the package versions in `requirements.txt`.
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Usage
```bash
python -m src.build_clean_list
python -m src.train_resnet --clean-split --class-weights --tag my_run
python -m src.evaluate_clean_resnet
python -m src.evaluate_clean_test
```

## Documentation
See `src/DATA_PIPELINE_GUIDE.md`.

## Team
- Haneen Mohamed 
- Tasneen Yasser
- Basmala Essam
- Ragdaa Ayman
- Ayat Nassar
- Mariem Atef
- Naira Shreif 