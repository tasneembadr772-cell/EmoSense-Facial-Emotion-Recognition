
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.metrics import f1_score, accuracy_score

from src.data_pipeline import CLASS_NAMES, split_dataset
from src.batches_data_pipeline import create_tf_dataset


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "best_mobilenetv2.keras"
REPORT_DIR = PROJECT_ROOT / "reports"

BATCH_SIZE = 16
SEED = 42


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading reproducible dataset splits...")
    splits = split_dataset(
        test_size=0.15,
        val_size=0.15,
        random_state=SEED,
    )

    test_paths, test_labels = splits["test"]
    print("Test images:", len(test_paths))
    print("Classes:", CLASS_NAMES)

    test_ds = create_tf_dataset(
        test_paths,
        test_labels,
        batch_size=BATCH_SIZE,
        shuffle=False,
        seed=SEED,
        augment=False,
    )

    print("\nLoading saved MobileNetV2...")
    model = tf.keras.models.load_model(MODEL_PATH)

    print("\nEvaluating test set...")
    loss, accuracy = model.evaluate(test_ds, verbose=1)

    print("\nPredicting test set...")
    probabilities = model.predict(test_ds, verbose=1)
    predictions = np.argmax(probabilities, axis=1)

    report = classification_report(
        test_labels,
        predictions,
        labels=np.arange(len(CLASS_NAMES)),
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0,
    )

    macro_f1 = f1_score(
        test_labels,
        predictions,
        labels=np.arange(len(CLASS_NAMES)),
        average="macro",
        zero_division=0,
    )

    matrix = confusion_matrix(
        test_labels,
        predictions,
        labels=np.arange(len(CLASS_NAMES)),
    )

    report_path = REPORT_DIR / "mobilenetv2_test_metrics.txt"

    with open(report_path, "w", encoding="utf-8") as file:
        file.write("MobileNetV2 Test Results\n\n")
        file.write(f"Test Loss: {loss:.4f}\n")
        file.write(f"Test Accuracy: {accuracy:.4f}\n")
        file.write(f"Test Macro F1-score: {macro_f1:.4f}\n\n")
        file.write("Classification Report:\n")
        file.write(report)
        file.write("\n\nConfusion Matrix (rows=true, columns=predicted):\n")
        file.write(np.array2string(matrix))

    print("\nTest Accuracy:", f"{accuracy:.4f}")
    print("Test Loss:", f"{loss:.4f}")
    print("Test Macro F1-score:", f"{macro_f1:.4f}")
    print("\nTest classification report:\n")
    print(report)
    print("\nConfusion matrix:\n")
    print(matrix)
    print("\nReport saved to:", report_path)


if __name__ == "__main__":
    main()
