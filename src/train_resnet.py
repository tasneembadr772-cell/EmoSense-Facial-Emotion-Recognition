import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, f1_score
from sklearn.utils.class_weight import compute_class_weight

from src.batches_data_pipeline import create_tf_dataset
from src.data_augmentation import build_augmentation
from src.data_pipeline import CLASS_NAMES, split_dataset
from src.resnet_model import (
    DEFAULT_FINE_TUNE_FROM,
    build_resnet_model,
    unfreeze_for_fine_tuning,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
SEED = 42


def build_strong_augmentation():
    """Stronger augmentation (used only with --strong-aug).

    Runs inside the model on images in [0, 1], and is active only
    during training.
    """
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip(mode="horizontal"),
            tf.keras.layers.RandomRotation(factor=0.10),
            tf.keras.layers.RandomZoom(height_factor=0.15, width_factor=0.15),
            tf.keras.layers.RandomTranslation(
                height_factor=0.10, width_factor=0.10
            ),
            tf.keras.layers.RandomContrast(factor=0.20),
        ],
        name="strong_data_augmentation",
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train ResNet50V2 with transfer learning + fine-tuning."
    )
    parser.add_argument("--head-epochs", type=int, default=10)
    parser.add_argument("--finetune-epochs", type=int, default=15)
    parser.add_argument("--clean-split", action="store_true",
                        help="Exclude duplicate and conflicting-label images.")
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--finetune-lr", type=float, default=1e-5)
    parser.add_argument("--fine-tune-from", default=DEFAULT_FINE_TUNE_FROM)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--label-smoothing", type=float, default=0.0,
                        help="Label smoothing factor (0 disables it).")
    parser.add_argument("--strong-aug", action="store_true",
                        help="Use stronger augmentation inside the model.")
    parser.add_argument("--class-weights", action="store_true")
    parser.add_argument("--tag", default="resnet50v2")
    parser.add_argument("--weights", default="imagenet",
                        choices=["imagenet", "none"])
    parser.add_argument("--max-samples", type=int, default=0)
    return parser.parse_args()


def run_phase(model, name, epochs, learning_rate, train_ds, val_ds,
              model_path, class_weight, initial_best, label_smoothing=0.0):
    if label_smoothing > 0:
        # Labels are one-hot in this mode (see main()).
        loss = tf.keras.losses.CategoricalCrossentropy(
            label_smoothing=label_smoothing
        )
    else:
        loss = "sparse_categorical_crossentropy"

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=loss,
        metrics=["accuracy"],
    )

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(model_path),
            monitor="val_loss",
            mode="min",
            save_best_only=True,
            initial_value_threshold=initial_best,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-7,
            verbose=1,
        ),
    ]

    print(f"\n=== {name}: {epochs} epochs, lr={learning_rate} ===")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        class_weight=class_weight,
        verbose=1,
    )

    best = min(history.history["val_loss"])
    if initial_best is not None:
        best = min(best, initial_best)

    return history.history, best


def save_history(path, phases):
    keys = ["loss", "accuracy", "val_loss", "val_accuracy"]
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", "phase"] + keys)
        epoch = 0
        for phase_name, history in phases:
            for i in range(len(history["loss"])):
                writer.writerow(
                    [epoch, phase_name] + [history[k][i] for k in keys]
                )
                epoch += 1


def save_curves(path, phases, title):
    merged = {k: [] for k in ["loss", "accuracy", "val_loss", "val_accuracy"]}
    split_at = None
    for phase_name, history in phases:
        if phase_name == "fine_tune":
            split_at = len(merged["loss"])
        for k in merged:
            merged[k].extend(history[k])

    epochs = range(1, len(merged["loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, (train_key, val_key, label) in zip(
        axes,
        [("accuracy", "val_accuracy", "Accuracy"), ("loss", "val_loss", "Loss")],
    ):
        ax.plot(epochs, merged[train_key], label=f"Training {label}")
        ax.plot(epochs, merged[val_key], label=f"Validation {label}")
        if split_at:
            ax.axvline(split_at + 0.5, color="gray", linestyle="--",
                       label="Start of fine-tuning")
        ax.set_title(f"{title} {label}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(label)
        ax.legend()
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    args = parse_args()
    tf.keras.utils.set_random_seed(SEED)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    model_path = MODEL_DIR / f"best_{args.tag}.keras"
    history_path = REPORT_DIR / f"{args.tag}_training_history.csv"
    plot_path = REPORT_DIR / f"{args.tag}_training_curves.png"
    metrics_path = REPORT_DIR / f"{args.tag}_validation_metrics.txt"

    print("Loading dataset splits...")
    splits = split_dataset(
        test_size=0.15, val_size=0.15, random_state=SEED,
        clean=args.clean_split,
    )
    train_paths, train_labels = splits["train"]
    val_paths, val_labels = splits["validation"]

    if args.max_samples:
        train_paths = train_paths[: args.max_samples]
        train_labels = train_labels[: args.max_samples]
        val_paths = val_paths[: args.max_samples // 2]
        val_labels = val_labels[: args.max_samples // 2]

    print("Training images:", len(train_paths))
    print("Validation images:", len(val_paths))
    print("Classes:", CLASS_NAMES)

    train_ds = create_tf_dataset(train_paths, train_labels,
                                 batch_size=BATCH_SIZE, shuffle=True,
                                 seed=SEED, augment=False)
    val_ds = create_tf_dataset(val_paths, val_labels,
                               batch_size=BATCH_SIZE, shuffle=False,
                               augment=False)

    if args.label_smoothing > 0:
        # CategoricalCrossentropy needs one-hot labels. Class weights and
        # the validation report below still use the integer labels.
        num_classes = len(CLASS_NAMES)

        def to_one_hot(images, labels):
            return images, tf.one_hot(labels, num_classes)

        train_ds = train_ds.map(to_one_hot)
        val_ds = val_ds.map(to_one_hot)

    class_weight = None
    if args.class_weights:
        classes = np.arange(len(CLASS_NAMES))
        weights = compute_class_weight(
            "balanced", classes=classes, y=train_labels
        )
        class_weight = {int(c): float(w) for c, w in zip(classes, weights)}
        print("Class weights:", class_weight)

    print("Building ResNet50V2...")
    augmentation = (
        build_strong_augmentation() if args.strong_aug else build_augmentation()
    )
    model, base_model = build_resnet_model(
        input_shape=(*IMAGE_SIZE, 3),
        num_classes=len(CLASS_NAMES),
        weights=None if args.weights == "none" else "imagenet",
        dropout_rate=args.dropout,
        augmentation=augmentation,
    )
    model.summary()

    phases = []

    # Phase 1: transfer learning (ResNet frozen, only the new head trains)
    history, best = run_phase(
        model, "Phase 1 - transfer learning (frozen base)",
        args.head_epochs, args.head_lr, train_ds, val_ds,
        model_path, class_weight, initial_best=None,
        label_smoothing=args.label_smoothing,
    )
    phases.append(("transfer", history))

    # Phase 2: fine-tuning (top ResNet blocks unfrozen, very low LR)
    if args.finetune_epochs > 0:
        trainable = unfreeze_for_fine_tuning(base_model, args.fine_tune_from)
        print(f"\nUnfroze {trainable} ResNet layers from '{args.fine_tune_from}'.")
        history, best = run_phase(
            model, "Phase 2 - fine-tuning",
            args.finetune_epochs, args.finetune_lr, train_ds, val_ds,
            model_path, class_weight, initial_best=best,
            label_smoothing=args.label_smoothing,
        )
        phases.append(("fine_tune", history))

    print("\nLoading best saved model...")
    best_model = tf.keras.models.load_model(model_path)

    print("Predicting validation set...")
    probabilities = best_model.predict(val_ds, verbose=1)
    predictions = np.argmax(probabilities, axis=1)

    labels = np.arange(len(CLASS_NAMES))
    report = classification_report(
        val_labels, predictions, labels=labels, target_names=CLASS_NAMES,
        digits=4, zero_division=0,
    )
    macro_f1 = f1_score(val_labels, predictions, labels=labels,
                        average="macro", zero_division=0)

    with open(metrics_path, "w", encoding="utf-8") as file:
        file.write("ResNet50V2 Validation Results\n\n")
        file.write(f"Run name: {args.tag}\n")
        file.write(f"Head LR: {args.head_lr} | Fine-tune LR: {args.finetune_lr}"
                   f" | Class weights: {args.class_weights}\n")
        file.write(f"Dropout: {args.dropout} | Fine-tune from: "
                   f"{args.fine_tune_from} | Label smoothing: "
                   f"{args.label_smoothing} | Strong augmentation: "
                   f"{args.strong_aug} | Clean split: {args.clean_split}\n")
        file.write(f"Macro F1-score: {macro_f1:.4f}\n\n")
        file.write(report)

    save_history(history_path, phases)
    save_curves(plot_path, phases, "ResNet50V2")

    print("\nValidation Macro F1:", f"{macro_f1:.4f}")
    print("\nValidation classification report:\n")
    print(report)
    print("\nSaved artifacts:")
    for path in (model_path, history_path, plot_path, metrics_path):
        print(path)
    print("\nTraining completed. Test set was not evaluated.")


if __name__ == "__main__":
    main()
