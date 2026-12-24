from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score

from src.data_pipeline import split_dataset
from src.batches_data_pipeline import create_tf_dataset

MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "models" / "best_resnet50v2_weighted.keras"
)

splits = split_dataset(test_size=0.15, val_size=0.15, random_state=42)
val_paths, val_labels = splits["validation"]

val_ds = create_tf_dataset(
    val_paths, val_labels, batch_size=16, shuffle=False, augment=False
)

model = tf.keras.models.load_model(MODEL_PATH)
predictions = model.predict(val_ds, verbose=0).argmax(axis=1)

print("Validation accuracy:", round(accuracy_score(val_labels, predictions), 4))
print("Validation macro F1:", round(f1_score(val_labels, predictions, average="macro"), 4))