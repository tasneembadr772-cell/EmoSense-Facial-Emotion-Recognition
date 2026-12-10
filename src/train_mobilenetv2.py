from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, f1_score

from src.data_pipeline import CLASS_NAMES, split_dataset
from src.batches_data_pipeline import create_tf_dataset
from src.data_augmentation import build_augmentation


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"

MODEL_PATH = MODEL_DIR / "best_mobilenetv2.keras"
HISTORY_PATH = REPORT_DIR / "mobilenetv2_training_history.csv"
PLOT_PATH = REPORT_DIR / "mobilenetv2_training_curves.png"
METRICS_PATH = REPORT_DIR / "mobilenetv2_validation_metrics.txt"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 15
LEARNING_RATE = 1e-3
SEED = 42


def main():
    tf.keras.utils.set_random_seed(SEED)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading dataset splits...")
    splits = split_dataset(
        test_size=0.15,
        val_size=0.15,
        random_state=SEED,
    )

    train_paths, train_labels = splits["train"]
    val_paths, val_labels = splits["validation"]

    print("Training images:", len(train_paths))
    print("Validation images:", len(val_paths))
    print("Classes:", CLASS_NAMES)

    train_ds = create_tf_dataset(
        train_paths,
        train_labels,
        batch_size=BATCH_SIZE,
        shuffle=True,
        seed=SEED,
        augment=False,
    )

    val_ds = create_tf_dataset(
        val_paths,
        val_labels,
        batch_size=BATCH_SIZE,
        shuffle=False,
        augment=False,
    )

    print("Building MobileNetV2...")
    inputs = tf.keras.Input(
        shape=(*IMAGE_SIZE, 3),
        name="image",
    )

    augmentation = build_augmentation()
    x = augmentation(inputs)

    # Pipeline images are [0, 1]; MobileNetV2 expects [-1, 1].
    x = tf.keras.layers.Rescaling(
        scale=2.0,
        offset=-1.0,
        name="mobilenet_preprocessing",
    )(x)

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(*IMAGE_SIZE, 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    # Keep BatchNormalization in inference mode.
    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)

    outputs = tf.keras.layers.Dense(
        len(CLASS_NAMES),
        activation="softmax",
        name="emotion_probabilities",
    )(x)

    model = tf.keras.Model(
        inputs=inputs,
        outputs=outputs,
        name="EmoSense_MobileNetV2",
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=LEARNING_RATE,
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    model.summary()

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(MODEL_PATH),
            monitor="val_loss",
            mode="min",
            save_best_only=True,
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
            min_lr=1e-6,
            verbose=1,
        ),
        tf.keras.callbacks.CSVLogger(
            filename=str(HISTORY_PATH),
        ),
    ]

    print("\nStarting MobileNetV2 training...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1,
    )

    print("\nLoading best saved model...")
    best_model = tf.keras.models.load_model(MODEL_PATH)

    print("Predicting validation set...")
    probabilities = best_model.predict(val_ds, verbose=1)
    predictions = np.argmax(probabilities, axis=1)

    report = classification_report(
        val_labels,
        predictions,
        labels=np.arange(len(CLASS_NAMES)),
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0,
    )
    macro_f1 = f1_score(
        val_labels,
        predictions,
        labels=np.arange(len(CLASS_NAMES)),
        average="macro",
        zero_division=0,
    )

    with open(METRICS_PATH, "w", encoding="utf-8") as file:
        file.write("MobileNetV2 Validation Results\n\n")
        file.write(f"Macro F1-score: {macro_f1:.4f}\n\n")
        file.write(report)

    epochs_completed = range(1, len(history.history["loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(
        epochs_completed,
        history.history["accuracy"],
        label="Training Accuracy",
    )
    axes[0].plot(
        epochs_completed,
        history.history["val_accuracy"],
        label="Validation Accuracy",
    )
    axes[0].set_title("MobileNetV2 Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(
        epochs_completed,
        history.history["loss"],
        label="Training Loss",
    )
    axes[1].plot(
        epochs_completed,
        history.history["val_loss"],
        label="Validation Loss",
    )
    axes[1].set_title("MobileNetV2 Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print("\nValidation Macro F1:", f"{macro_f1:.4f}")
    print("\nValidation classification report:\n")
    print(report)
    print("\nSaved artifacts:")
    print(MODEL_PATH)
    print(HISTORY_PATH)
    print(PLOT_PATH)
    print(METRICS_PATH)
    print("\nTraining completed. Test set was not evaluated.")


if __name__ == "__main__":
    main()
