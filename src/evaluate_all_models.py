from pathlib import Path

import gc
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
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
BATCH_SIZE = 16
SEED = 42

MODELS = {
    "Baseline CNN": "best_custom_cnn.keras",
    "Class-Weighted CNN": "best_custom_cnn_weighted.keras",
    "CNN Learning Rate 0.0003": "best_custom_cnn_lr3e4.keras",
    "MobileNetV2": "best_mobilenetv2.keras",
}


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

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

    summary = [
        "# Four-Model Test Set Comparison",
        "",
        f"- Test images: {len(test_paths)}",
        f"- Classes: {', '.join(CLASS_NAMES)}",
        "- All models evaluated on the same deterministic test split.",
        "",
        "| Model | Loss | Accuracy | Macro F1 | Weighted F1 |",
        "|---|---:|---:|---:|---:|",
    ]

    for name, filename in MODELS.items():
        model_path = MODEL_DIR / filename
        if not model_path.exists():
            raise FileNotFoundError(f"Missing model: {model_path}")

        print(f"\nEvaluating {name}: {filename}")
        model = tf.keras.models.load_model(model_path)

        loss, keras_accuracy = model.evaluate(test_ds, verbose=1)
        probabilities = model.predict(test_ds, verbose=1)
        predictions = np.argmax(probabilities, axis=1)

        accuracy = accuracy_score(test_labels, predictions)
        macro_f1 = f1_score(
            test_labels, predictions,
            labels=np.arange(len(CLASS_NAMES)),
            average="macro", zero_division=0,
        )
        weighted_f1 = f1_score(
            test_labels, predictions,
            labels=np.arange(len(CLASS_NAMES)),
            average="weighted", zero_division=0,
        )

        report = classification_report(
            test_labels, predictions,
            labels=np.arange(len(CLASS_NAMES)),
            target_names=CLASS_NAMES,
            digits=4, zero_division=0,
        )
        matrix = confusion_matrix(
            test_labels, predictions,
            labels=np.arange(len(CLASS_NAMES)),
        )

        output_path = REPORT_DIR / f"{Path(filename).stem}_test_metrics.txt"
        with open(output_path, "w", encoding="utf-8") as file:
            file.write(f"{name} - Test Results\n\n")
            file.write(f"Model file: {filename}\n")
            file.write(f"Test Loss: {loss:.4f}\n")
            file.write(f"Keras Test Accuracy: {keras_accuracy:.4f}\n")
            file.write(f"Accuracy: {accuracy:.4f}\n")
            file.write(f"Macro F1-score: {macro_f1:.4f}\n")
            file.write(f"Weighted F1-score: {weighted_f1:.4f}\n\n")
            file.write("Classification Report:\n")
            file.write(report)
            file.write("\n\nConfusion Matrix (rows=true, columns=predicted):\n")
            file.write(np.array2string(matrix))
            file.write("\n")

        summary.append(
            f"| {name} | {loss:.4f} | {accuracy:.4f} "
            f"| {macro_f1:.4f} | {weighted_f1:.4f} |"
        )

        print(f"Test loss: {loss:.4f}")
        print(f"Test accuracy: {accuracy:.4f}")
        print(f"Macro F1: {macro_f1:.4f}")
        print(f"Weighted F1: {weighted_f1:.4f}")
        print("Detailed report:", output_path)

        del model, probabilities, predictions
        tf.keras.backend.clear_session()
        gc.collect()

    summary_path = REPORT_DIR / "all_models_test_comparison.md"
    summary_path.write_text("\n".join(summary) + "\n", encoding="utf-8")
    print("\nComparison saved to:", summary_path)


if __name__ == "__main__":
    main()
