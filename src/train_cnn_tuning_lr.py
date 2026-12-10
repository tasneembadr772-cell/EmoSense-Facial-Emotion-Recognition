
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import tensorflow as tf

from src.data_pipeline import CLASS_NAMES, split_dataset
from src.batches_data_pipeline import create_tf_dataset
from src.cnn_model import build_custom_cnn


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"

BEST_MODEL_PATH = MODEL_DIR / "best_custom_cnn_lr3e4.keras"
HISTORY_PATH = REPORT_DIR / "cnn_lr3e4_training_history.csv"
PLOT_PATH = REPORT_DIR / "cnn_lr3e4_training_curves.png"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 3e-4
RANDOM_SEED = 42


def main():
    # Reproducibility
    tf.keras.utils.set_random_seed(RANDOM_SEED)

    # Create output directories
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load reproducible, stratified data splits
    print("Loading dataset splits...")

    splits = split_dataset(
        test_size=0.15,
        val_size=0.15,
        random_state=RANDOM_SEED,
    )

    train_paths, train_labels = splits["train"]
    val_paths, val_labels = splits["validation"]
    test_paths, test_labels = splits["test"]

    print(f"Training images:   {len(train_paths)}")
    print(f"Validation images: {len(val_paths)}")
    print(f"Test images:       {len(test_paths)}")
    print(f"Classes: {CLASS_NAMES}")

    # 2. Build TensorFlow datasets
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

    test_ds = create_tf_dataset(
        test_paths,
        test_labels,
        batch_size=BATCH_SIZE,
        shuffle=False,
        augment=False,
    )

    # 3. Build the custom CNN
    print("\nBuilding Custom CNN...")

    model = build_custom_cnn(
        input_shape=(*IMAGE_SIZE, 3),
        num_classes=len(CLASS_NAMES),
        learning_rate=LEARNING_RATE,
    )

    model.summary()

    # 4. Configure training callbacks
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

    # 5. Train the model
    print("\nStarting training...")

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1,
    )

    # 6. Plot training and validation curves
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
    axes[0].set_title("Model Accuracy")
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
    axes[1].set_title("Model Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 7. Evaluate on the held-out test set
    # Use the best model saved by ModelCheckpoint.
    print("\nLoading best model for final evaluation...")

    best_model = tf.keras.models.load_model(BEST_MODEL_PATH)

    print("\nEvaluating on the test set...")
    test_results = best_model.evaluate(test_ds, return_dict=True, verbose=1)

    print("\nFinal test results:")
    for metric_name, metric_value in test_results.items():
        print(f"{metric_name}: {metric_value:.4f}")

    print("\nTraining completed.")
    print(f"Best model: {BEST_MODEL_PATH}")
    print(f"Training history: {HISTORY_PATH}")
    print(f"Training curves: {PLOT_PATH}")


if __name__ == "__main__":
    main()
