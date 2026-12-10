
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix

from src.data_pipeline import CLASS_NAMES, split_dataset
from src.batches_data_pipeline import create_tf_dataset
from src.cnn_model import build_custom_cnn


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"

BEST_MODEL_PATH = MODEL_DIR / "best_custom_cnn_weighted.keras"
HISTORY_PATH = REPORT_DIR / "cnn_weighted_training_history.csv"
PLOT_PATH = REPORT_DIR / "cnn_weighted_training_curves.png"
METRICS_PATH = REPORT_DIR / "cnn_weighted_validation_metrics.txt"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 1e-3
RANDOM_SEED = 42


def main():
    tf.keras.utils.set_random_seed(RANDOM_SEED)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load the same reproducible data split
    print("Loading dataset splits...")

    splits = split_dataset(
        test_size=0.15,
        val_size=0.15,
        random_state=RANDOM_SEED,
    )

    train_paths, train_labels = splits["train"]
    val_paths, val_labels = splits["validation"]

    train_labels = np.asarray(train_labels, dtype=np.int32)
    val_labels = np.asarray(val_labels, dtype=np.int32)

    print(f"Training images:   {len(train_paths)}")
    print(f"Validation images: {len(val_paths)}")
    print(f"Classes: {CLASS_NAMES}")

    # 2. Calculate balanced class weights from training labels only
    classes = np.arange(len(CLASS_NAMES))

    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=train_labels,
    )

    class_weights = {
        int(class_id): float(weight)
        for class_id, weight in zip(classes, weights)
    }

    print("\nClass weights:")
    for class_id, weight in class_weights.items():
        print(f"{CLASS_NAMES[class_id]}: {weight:.4f}")

    # 3. Build the same training and validation datasets
    print("\nBuilding TensorFlow datasets...")

    train_ds = create_tf_dataset(
        train_paths,
        train_labels,
        batch_size=BATCH_SIZE,
        shuffle=True,
        seed=RANDOM_SEED,
        augment=True,
    )

    val_ds = create_tf_dataset(
        val_paths,
        val_labels,
        batch_size=BATCH_SIZE,
        shuffle=False,
        augment=False,
    )

    # 4. Build the same CNN architecture
    print("\nBuilding Custom CNN...")

    model = build_custom_cnn(
        input_shape=(*IMAGE_SIZE, 3),
        num_classes=len(CLASS_NAMES),
        learning_rate=LEARNING_RATE,
    )

    model.summary()

    # 5. Configure callbacks with separate output filenames
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(BEST_MODEL_PATH),
            monitor="val_loss",
            save_best_only=True,
            mode="min",
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=7,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1,
        ),
        tf.keras.callbacks.CSVLogger(
            filename=str(HISTORY_PATH),
        ),
    ]

    # 6. Train with class weights
    print("\nStarting weighted training...")

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks,
        class_weight=class_weights,
        verbose=1,
    )

    # 7. Save training curves
    print("\nSaving training curves...")

    history_data = history.history
    epochs_completed = range(1, len(history_data["loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(
        epochs_completed,
        history_data["accuracy"],
        label="Training Accuracy",
    )
    axes[0].plot(
        epochs_completed,
        history_data["val_accuracy"],
        label="Validation Accuracy",
    )
    axes[0].set_title("Weighted CNN Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(
        epochs_completed,
        history_data["loss"],
        label="Training Loss",
    )
    axes[1].plot(
        epochs_completed,
        history_data["val_loss"],
        label="Validation Loss",
    )
    axes[1].set_title("Weighted CNN Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 8. Evaluate the best checkpoint on validation only
    print("\nLoading best weighted model...")

    best_model = tf.keras.models.load_model(BEST_MODEL_PATH)

    print("\nPredicting validation labels...")
    probabilities = best_model.predict(val_ds, verbose=1)
    predicted_labels = np.argmax(probabilities, axis=1)

    report = classification_report(
        val_labels,
        predicted_labels,
        labels=classes,
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0,
    )

    matrix = confusion_matrix(
        val_labels,
        predicted_labels,
        labels=classes,
    )

    validation_results = best_model.evaluate(
        val_ds,
        return_dict=True,
        verbose=1,
    )

    with open(METRICS_PATH, "w", encoding="utf-8") as file:
        file.write("Weighted CNN - Validation Results\n\n")

        for metric_name, metric_value in validation_results.items():
            file.write(f"{metric_name}: {metric_value:.4f}\n")

        file.write("\nClassification Report:\n")
        file.write(report)

        file.write("\nConfusion Matrix (rows=true, columns=predicted):\n")
        file.write(np.array2string(matrix))

    print("\nValidation results:")
    for metric_name, metric_value in validation_results.items():
        print(f"{metric_name}: {metric_value:.4f}")

    print("\nClassification report:")
    print(report)

    print("\nConfusion matrix (rows=true, columns=predicted):")
    print(matrix)

    print("\nWeighted training completed.")
    print(f"Best model: {BEST_MODEL_PATH}")
    print(f"Training history: {HISTORY_PATH}")
    print(f"Training curves: {PLOT_PATH}")
    print(f"Validation metrics: {METRICS_PATH}")


if __name__ == "__main__":
    main()
