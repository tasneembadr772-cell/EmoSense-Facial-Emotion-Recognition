# FaceSense-AI — Data Pipeline Guide

## 1. Overview

The data pipeline collects image paths, assigns class labels, creates reproducible train/validation/test splits, loads and preprocesses images, and provides TensorFlow datasets in batches.

## 2. Dataset Summary

- Total images: 5,350
- Number of classes: 7
- Image format: PNG
- Image size: 224 × 224
- Color format: RGB
- Pixel range from `load_image`: [0, 1]
- Split ratios: approximately 70% train, 15% validation, 15% test
- Split method: stratified sampling with `random_state=42`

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
- `src/create_dataset_report.py`: generates the dataset report and class distribution chart.
- `reports/dataset_report.md`: dataset summary and class counts.
- `reports/class_distribution.png`: class distribution visualization.

## 5. Creating Dataset Splits

```python
from src.data_pipeline import split_dataset

splits = split_dataset()

train_paths, train_labels = splits["train"]
val_paths, val_labels = splits["validation"]
test_paths, test_labels = splits["test"]
```

The current split contains 3,744 training images, 803 validation images, and 803 test images.

## 6. Creating TensorFlow Batches

```python
from src.batches_data_pipeline import create_tf_dataset

train_ds = create_tf_dataset(
    train_paths,
    train_labels,
    batch_size=32,
    shuffle=True,
)

val_ds = create_tf_dataset(
    val_paths,
    val_labels,
    batch_size=32,
    shuffle=False,
)

test_ds = create_tf_dataset(
    test_paths,
    test_labels,
    batch_size=32,
    shuffle=False,
)
```

Each image batch has shape `(batch_size, 224, 224, 3)`. Its labels have shape `(batch_size,)`.

The final batch may contain fewer than 32 images if the split size is not divisible by the batch size.

## 7. Model-Specific Preprocessing

The current `load_image` function converts images to RGB, resizes them to 224 × 224, and scales pixel values to [0, 1].

Before using a pretrained ResNet, confirm the specific ResNet implementation and its required preprocessing. Do not assume that the Custom CNN and ResNet must use identical input normalization.

## 8. Notes and Limitations

- The dataset currently contains seven classes; contempt is excluded because its folder is not present.
- The class distribution is imbalanced.
- The image corruption scan found no unreadable images.
- The split test found no overlapping image paths between train, validation, and test.
- Verify labels and inspect duplicates at the image-content level if required.
- Keep the test set separate from model training and hyperparameter tuning.
