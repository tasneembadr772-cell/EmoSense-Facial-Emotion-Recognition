
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
)

from src.data_pipeline import CLASS_NAMES, split_dataset
from src.batches_data_pipeline import create_tf_dataset
from src.cnn_model import build_custom_cnn


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"

BEST_MODEL_PATH = MODEL_DIR / "best_custom_cnn_happiness1000.keras"
HISTORY_PATH = REPORT_DIR / "cnn_happiness1000_history.csv"
PLOT_PATH = REPORT_DIR / "cnn_happiness1000_curves.png"
RESULTS_PATH = REPORT_DIR / "cnn_happiness1000_test_report.txt"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 1e-3
RANDOM_SEED = 42
TARGET_TOTAL_HAPPINESS = 1000
HAPPINESS_LABEL = CLASS_NAMES.index("happiness")


def main():
    tf.keras.utils.set_random_seed(RANDOM_SEED)
    rng = np.random.default_rng(RANDOM_SEED)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading original dataset splits...")

    splits = split_dataset(
        test_size=0.15,
        val_size=0.15,
        random_state=RANDOM_SEED,
    )

    train_paths, train_labels = splits["train"]
    val_paths, val_labels = splits["validation"]
    test_paths, test_labels = splits["test"]

    train_paths = np.asarray(train_paths)
    train_labels = np.asarray(train_labels)
    val_labels = np.asarray(val_labels)
    test_labels = np.asarray(test_labels)

    val_happiness = int(np.sum(val_labels == HAPPINESS_LABEL))
    test_happiness = int(np.sum(test_labels == HAPPINESS_LABEL))

    # Preserve validation/test completely; reduce training only.
    train_happiness_target = (
        TARGET_TOTAL_HAPPINESS - val_happiness - test_happiness
    )

    happiness_indices = np.flatnonzero(
        train_labels == HAPPINESS_LABEL
    )
    other_indices = np.flatnonzero(
        train_labels != HAPPINESS_LABEL
    )

    if not 0 < train_happiness_target < len(happiness_indices):
        raise ValueError(
            f"Cannot reduce training Happiness to "
            f"{train_happiness_target} images. "
            f"Current training count: {len(happiness_indices)}."
        )

    selected_happiness = rng.choice(
        happiness_indices,
        size=train_happiness_target,
        replace=False,
    )

    selected_indices = np.concatenate(
        [other_indices, selected_happiness]
    )
    rng.shuffle(selected_indices)

    train_paths = train_paths[selected_indices]
    train_labels = train_labels[selected_indices]

    retained_total_happiness = (
        int(np.sum(train_labels == HAPPINESS_LABEL))
        + val_happiness
        + test_happiness
    )

    print("\nHappiness counts:")
    print(
        "Training:",
        int(np.sum(train_labels == HAPPINESS_LABEL)),
    )
    print("Validation:", val_happiness)
    print("Test:", test_happiness)
    print("Total retained Happiness:", retained_total_happiness)

    if retained_total_happiness != TARGET_TOTAL_HAPPINESS:
        raise ValueError("Retained Happiness count is not 1000.")

    print("\nTraining class counts after reduction:")
    for class_id, class_name in enumerate(CLASS_NAMES):
        print(
            f"{class_name}: "
            f"{int(np.sum(train_labels == class_id))}"
        )

    print(f"\nTraining images: {len(train_paths)}")
    print(f"Validation images: {len(val_labels)}")
    print(f"Test images: {len(test_labels)}")

    train_ds = create_tf_dataset(
        train_paths,
        train_labels,
        batch_size=BATCH_SIZE,
        shuffle=True,
        seed=RANDOM_SEED,
        augment=True,
    )

    val_ds = create_tf_dataset(
        splits["validation"][0],
        val_labels,
        batch_size=BATCH_SIZE,
        shuffle=False,
        augment=False,
    )

    test_ds = create_tf_dataset(
        splits["test"][0],
        test_labels,
        batch_size=BATCH_SIZE,
        shuffle=False,
        augment=False,
    )

    model = build_custom_cnn(
        input_shape=(*IMAGE_SIZE, 3),
        num_classes=len(CLASS_NAMES),
        learning_rate=LEARNING_RATE,
    )

    model.summary()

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

    print("\nStarting Happiness-1000 experiment...")

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1,
    )

    history_data = history.history
    epochs_completed = range(1, len(history_data["loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(
        epochs_completed, history_data["accuracy"],
        label="Training Accuracy",
    )
    axes[0].plot(
        epochs_completed, history_data["val_accuracy"],
        label="Validation Accuracy",
    )
    axes[0].set_title("Happiness-1000: Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(
        epochs_completed, history_data["loss"],
        label="Training Loss",
    )
    axes[1].plot(
        epochs_completed, history_data["val_loss"],
        label="Validation Loss",
    )
    axes[1].set_title("Happiness-1000: Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Evaluate only after training/model selection is complete.
    print("\nEvaluating the final model on the unchanged test set...")
    test_loss, test_accuracy = model.evaluate(test_ds, verbose=1)

    probabilities = model.predict(test_ds, verbose=1)
    predictions = np.argmax(probabilities, axis=1)

    test_macro_f1 = f1_score(
        test_labels,
        predictions,
        average="macro",
        zero_division=0,
    )
    test_weighted_f1 = f1_score(
        test_labels,
        predictions,
        average="weighted",
        zero_division=0,
    )

    report = classification_report(
        test_labels,
        predictions,
        labels=list(range(len(CLASS_NAMES))),
        target_names=CLASS_NAMES,
        zero_division=0,
    )

    with open(RESULTS_PATH, "w", encoding="utf-8") as file:
        file.write("Happiness-1000 Experiment\n")
        file.write(f"Test loss: {test_loss:.4f}\n")
        file.write(f"Test accuracy: {test_accuracy:.4f}\n")
        file.write(f"Test macro F1: {test_macro_f1:.4f}\n")
        file.write(f"Test weighted F1: {test_weighted_f1:.4f}\n\n")
        file.write(report)

    print("\nTest results:")
    print(f"Accuracy: {accuracy_score(test_labels, predictions):.4f}")
    print(f"Macro F1: {test_macro_f1:.4f}")
    print(f"Weighted F1: {test_weighted_f1:.4f}")
    print("\nClassification report:\n")
    print(report)

    print("\nExperiment completed.")
    print(f"Best model: {BEST_MODEL_PATH}")
    print(f"History: {HISTORY_PATH}")
    print(f"Curves: {PLOT_PATH}")
    print(f"Test report: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
