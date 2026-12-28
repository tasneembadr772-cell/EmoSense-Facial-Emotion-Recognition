from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from src.data_pipeline import CLASS_NAMES, split_dataset
from src.batches_data_pipeline import create_tf_dataset

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "best_resnet50v2_weighted_clean.keras"
REPORT_PATH = ROOT / "reports" / "resnet50v2_weighted_clean_test_metrics.txt"
LABELS = np.arange(len(CLASS_NAMES))


def main():
    splits = split_dataset(
        test_size=0.15, val_size=0.15, random_state=42, clean=True
    )
    test_paths, test_labels = splits["test"]
    test_labels = np.asarray(test_labels)
    print("Clean test images:", len(test_paths))

    test_ds = create_tf_dataset(
        test_paths, test_labels,
        batch_size=16, shuffle=False, augment=False,
    )

    model = tf.keras.models.load_model(MODEL_PATH)
    predictions = model.predict(test_ds, verbose=0).argmax(axis=1)

    accuracy = accuracy_score(test_labels, predictions)
    macro_f1 = f1_score(
        test_labels, predictions, labels=LABELS,
        average="macro", zero_division=0,
    )
    report = classification_report(
        test_labels, predictions, labels=LABELS,
        target_names=CLASS_NAMES, digits=4, zero_division=0,
    )
    matrix = confusion_matrix(test_labels, predictions, labels=LABELS)

    text = (
        "ResNet50V2 (class-weighted, clean split) - Test Results\n\n"
        f"Test images: {len(test_paths)}\n"
        f"Accuracy: {accuracy:.4f}\n"
        f"Macro F1: {macro_f1:.4f}\n\n"
        f"{report}\n"
        "Confusion Matrix (rows=true, columns=predicted):\n"
        f"{np.array2string(matrix)}\n"
    )
    REPORT_PATH.write_text(text, encoding="utf-8")
    print(text)
    print("Saved:", REPORT_PATH)


if __name__ == "__main__":
    main()
