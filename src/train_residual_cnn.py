
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import classification_report, f1_score

from src.data_pipeline import CLASS_NAMES, split_dataset
from src.batches_data_pipeline import create_tf_dataset
from src.residual_cnn_model import build_residual_cnn


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"

BEST_MODEL_PATH = MODEL_DIR / "best_residual_cnn_fast.keras"
HISTORY_PATH = REPORT_DIR / "residual_cnn_fast_history.csv"
PLOT_PATH = REPORT_DIR / "residual_cnn_fast_curves.png"
REPORT_PATH = REPORT_DIR / "residual_cnn_fast_test_report.txt"
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 3e-4
RANDOM_SEED = 42


def main():
    tf.keras.utils.set_random_seed(RANDOM_SEED)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load the same reproducible data splits.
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

    # 2. Build datasets with the existing pipeline.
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

    # 3. Build Residual CNN.
    print("\nBuilding Residual CNN...")

    model = build_residual_cnn(
        input_shape=(*IMAGE_SIZE, 3),
        num_classes=len(CLASS_NAMES),
        learning_rate=LEARNING_RATE,
    )

    model.summary()

    # 4. Training callbacks.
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

    # 5. Train.
    print("\nStarting Residual CNN training...")

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1,
    )

    # 6. Plot training curves.
    history_data = history.history
    completed_epochs = range(1, len(history_data["loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(
        completed_epochs, history_data["accuracy"],
        label="Training Accuracy",
    )
    axes[0].plot(
        completed_epochs, history_data["val_accuracy"],
        label="Validation Accuracy",
    )
    axes[0].set_title("Residual CNN Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(
        completed_epochs, history_data["loss"],
        label="Training Loss",
    )
    axes[1].plot(
        completed_epochs, history_data["val_loss"],
        label="Validation Loss",
    )
    axes[1].set_title("Residual CNN Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 7. Evaluate the best checkpoint on the test set.
    print("\nLoading best Residual CNN checkpoint...")

    best_model = tf.keras.models.load_model(BEST_MODEL_PATH)

    results = best_model.evaluate(
        test_ds,
        return_dict=True,
        verbose=1,
    )

    y_true = list(test_labels)
    predictions = best_model.predict(test_ds, verbose=1)
    y_pred = predictions.argmax(axis=1)

    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(CLASS_NAMES))),
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0,
    )

    macro_f1 = f1_score(
        y_true, y_pred, average="macro", zero_division=0
    )
    weighted_f1 = f1_score(
        y_true, y_pred, average="weighted", zero_division=0
    )

    with open(REPORT_PATH, "w", encoding="utf-8") as file:
        file.write("Residual CNN - Test Results\n")
        file.write("=" * 40 + "\n")
        for name, value in results.items():
            file.write(f"{name}: {value:.4f}\n")
        file.write(f"macro_f1: {macro_f1:.4f}\n")
        file.write(f"weighted_f1: {weighted_f1:.4f}\n\n")
        file.write(report)

    print("\nFinal test results:")
    for name, value in results.items():
        print(f"{name}: {value:.4f}")

    print(f"Macro F1: {macro_f1:.4f}")
    print(f"Weighted F1: {weighted_f1:.4f}")
    print("\nClassification report:\n")
    print(report)

    print("\nTraining completed.")
    print(f"Best model: {BEST_MODEL_PATH}")
    print(f"History: {HISTORY_PATH}")
    print(f"Curves: {PLOT_PATH}")
    print(f"Test report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
