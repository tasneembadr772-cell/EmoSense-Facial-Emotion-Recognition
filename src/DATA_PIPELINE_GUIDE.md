# EmoSense — Data Pipeline Guide

## 1. Overview

The data pipeline collects image paths, assigns class labels, creates reproducible train/validation/test splits, loads and preprocesses images, provides TensorFlow datasets in batches, and supports data augmentation for training.

## 2. Dataset Summary

- Total image files: 5,350 (5,089 unique images by content)
- Number of classes: 7
- Image format: PNG
- Image size: 224 × 224
- Color format: RGB
- Pixel range from `load_image`: [0, 1]
- Split ratios: approximately 70% train, 15% validation, 15% test
- Split method: stratified sampling with `random_state=42`
- Corrupted images found during the scan: 0

## 3. Class Label Mapping

| Label | Class |
|---:|---|
| 0 | anger |
| 1 | disgust |
| 2 | fear |
| 3 | happiness |
| 4 | sadness |
| 5 | surprise |
| 6 | neutrality |

Use this mapping consistently across training, evaluation, and inference.

## 4. Main Files

- `src/data_pipeline.py`: collects image paths, creates dataset splits, and loads individual images.
- `src/batches_data_pipeline.py`: creates TensorFlow datasets and groups samples into batches.
- `src/data_augmentation.py`: defines image augmentation layers.
- `src/create_dataset_report.py`: generates the dataset report and class distribution chart.
- `src/evaluate_clean_test.py`: evaluates the models on a deduplicated test set.
- `reports/dataset_report.md`: dataset summary and class counts.
- `reports/class_distribution.png`: class distribution visualization.
- `reports/clean_test_comparison.md`: model comparison on the clean test set.
- `check_pipeline.py`: validates data loading, labels, batch shapes, and pixel values.
- `check_batches.py`: checks batch creation.
- `check_splits.py`: checks for overlapping image paths and identical image content between splits.
- `check_duplicates.py`: measures duplicate images and label conflicts.
- `check_augmentation.py`: tests augmentation on a training batch.

## 5. Creating Dataset Splits

```python
from src.data_pipeline import split_dataset

# Original split (default)
splits = split_dataset()

# Clean split (recommended for new training and evaluation)
splits = split_dataset(clean=True)

train_paths, train_labels = splits["train"]
val_paths, val_labels = splits["validation"]
test_paths, test_labels = splits["test"]
```

| Split | `split_dataset()` | `split_dataset(clean=True)` |
|---|---:|---:|
| Training | 3,744 | 3,532 |
| Validation | 803 | 757 |
| Test | 803 | 758 |
| Total | 5,350 | 5,047 |

The splits use stratified sampling to preserve approximate class proportions. The random seed makes the split reproducible as long as the dataset contents and ordering remain unchanged.

### Clean split

An audit found exact duplicate images, and images that appear under different labels (mostly happiness vs surprise). With the original split, 75 test images also appear in the training or validation set.

`split_dataset(clean=True)` excludes the files listed in `reports/excluded_images.csv` (303 files: 214 duplicate copies and 89 files with conflicting labels), leaving 5,047 images. No image files are deleted or moved.

To regenerate the exclusion list and verify the result:

```bash
python -m src.build_clean_list
python check_splits.py --clean
```

The default is still the original split, so existing scripts and results are unchanged. Results from the two splits are not directly comparable, because the test sets differ. A model trained on the original split has seen images that are in the clean test set.

The audit detects exact duplicates only. Near-duplicates, such as frames from the same video, are not detected.

## 6. Creating TensorFlow Batches

```python
from src.batches_data_pipeline import create_tf_dataset

train_ds = create_tf_dataset(
    train_paths,
    train_labels,
    batch_size=32,
    shuffle=True,
    augment=True,
)

val_ds = create_tf_dataset(
    val_paths,
    val_labels,
    batch_size=32,
    shuffle=False,
    augment=False,
)

test_ds = create_tf_dataset(
    test_paths,
    test_labels,
    batch_size=32,
    shuffle=False,
    augment=False,
)
```

Each image batch has shape `(batch_size, 224, 224, 3)`. Its labels have shape `(batch_size,)`.

The final batch may contain fewer than 32 images if the split size is not divisible by the batch size.

## 7. Data Augmentation

The `build_augmentation()` function in `src/data_augmentation.py` defines these transformations:

- Random horizontal flip.
- Small random rotation.
- Small random zoom.

Augmentation is optional and disabled by default in `create_tf_dataset()`.

Set `augment=True` for the training dataset only. Keep `augment=False` for validation and test datasets.

Augmentation is applied after batching. Labels are unchanged because these transformations do not change the expression class.

## 8. Image Preprocessing and Model Compatibility

The current `load_image()` function converts images to RGB, resizes them to 224 × 224, and scales pixel values to [0, 1].

The MobileNetV2 training script converts these values to [-1, 1] inside the model. Before using any other pretrained model, confirm its required preprocessing. The Custom CNN and pretrained models do not have to use identical input normalization.

## 9. Validation and Limitations

- The dataset contains seven classes; contempt is excluded because its folder is not present.
- The class distribution is imbalanced.
- The image corruption scan found no unreadable images.
- Pipeline tests confirmed expected batch shapes, valid labels, and pixel values within [0, 1].
- The split test found no overlapping image paths between train, validation, and test.
- A content-level (MD5) check found exact duplicate images: 5,350 files contain 5,089 unique images, and 42 duplicate groups carry conflicting labels, mostly happiness versus surprise.
- 75 test images also appear in train or validation. Reported results use a cleaned test set of 717 images (see `reports/clean_test_comparison.md`).
- The MD5 check detects exact duplicates only. Near-duplicates, such as frames from the same video, are not detected.
- The training and validation sets still contain duplicates and conflicting labels until the data is re-split.
- Keep the test set separate from model training and hyperparameter tuning.