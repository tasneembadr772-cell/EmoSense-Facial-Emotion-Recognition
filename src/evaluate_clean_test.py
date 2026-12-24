import gc
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score, log_loss

from src.data_pipeline import CLASS_NAMES, split_dataset
from src.batches_data_pipeline import create_tf_dataset


ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
BATCH_SIZE = 16
SEED = 42
LABELS = np.arange(len(CLASS_NAMES))

MODELS = {
    "Baseline CNN": "best_custom_cnn.keras",
    "Class-Weighted CNN": "best_custom_cnn_weighted.keras",
    "CNN Learning Rate 0.0003": "best_custom_cnn_lr3e4.keras",
    "MobileNetV2": "best_mobilenetv2.keras",
    "ResNet50V2 Class-Weighted": "best_resnet50v2_weighted.keras",
}


def file_hash(path):
    with open(path, "rb") as file:
        return hashlib.md5(file.read()).hexdigest()


def build_clean_mask(splits):
    """Mark test images that are safe to use for an honest evaluation."""
    digest_of = {}
    hash_splits = defaultdict(set)
    hash_labels = defaultdict(set)

    for split_name, (paths, labels) in splits.items():
        for path, label in zip(paths, labels):
            digest = file_hash(path)
            digest_of[path] = digest
            hash_splits[digest].add(split_name)
            hash_labels[digest].add(int(label))

    test_paths, _ = splits["test"]
    mask = np.zeros(len(test_paths), dtype=bool)
    removed = {
        "also in train/validation": 0,
        "conflicting labels": 0,
        "duplicate inside test": 0,
    }
    seen = set()

    for i, path in enumerate(test_paths):
        digest = digest_of[path]

        if hash_splits[digest] != {"test"}:
            removed["also in train/validation"] += 1
        elif len(hash_labels[digest]) > 1:
            removed["conflicting labels"] += 1
        elif digest in seen:
            removed["duplicate inside test"] += 1
        else:
            seen.add(digest)
            mask[i] = True

    return mask, removed


def compute_metrics(y_true, probabilities):
    y_pred = probabilities.argmax(axis=1)
    return {
        "loss": log_loss(y_true, probabilities, labels=LABELS),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(
            y_true, y_pred, labels=LABELS,
            average="macro", zero_division=0,
        ),
        "weighted_f1": f1_score(
            y_true, y_pred, labels=LABELS,
            average="weighted", zero_division=0,
        ),
    }


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    splits = split_dataset(
        test_size=0.15, val_size=0.15, random_state=SEED
    )
    test_paths, test_labels = splits["test"]
    test_labels = np.asarray(test_labels)

    print("Hashing images...")
    mask, removed = build_clean_mask(splits)

    print(f"\nOriginal test images: {len(test_paths)}")
    for reason, count in removed.items():
        print(f"  removed ({reason}): {count}")
    print(f"Clean test images: {int(mask.sum())}")

    clean_labels = test_labels[mask]
    print("Clean class counts:")
    for class_id, class_name in enumerate(CLASS_NAMES):
        print(f"  {class_name}: {int(np.sum(clean_labels == class_id))}")

    # Same order as the original test set (shuffle=False)
    test_ds = create_tf_dataset(
        test_paths, test_labels,
        batch_size=BATCH_SIZE, shuffle=False,
        seed=SEED, augment=False,
    )

    rows = []
    for name, filename in MODELS.items():
        model_path = MODEL_DIR / filename
        if not model_path.exists():
            raise FileNotFoundError(f"Missing model: {model_path}")

        print(f"\nEvaluating {name}...")
        model = tf.keras.models.load_model(model_path)
        probabilities = model.predict(test_ds, verbose=0)

        full = compute_metrics(test_labels, probabilities)
        clean = compute_metrics(clean_labels, probabilities[mask])

        print(f"  full : acc {full['accuracy']:.4f} | macro F1 {full['macro_f1']:.4f}")
        print(f"  clean: acc {clean['accuracy']:.4f} | macro F1 {clean['macro_f1']:.4f}")

        rows.append(
            f"| {name} | {full['accuracy']:.4f} | {clean['accuracy']:.4f} "
            f"| {full['macro_f1']:.4f} | {clean['macro_f1']:.4f} "
            f"| {clean['weighted_f1']:.4f} | {clean['loss']:.4f} |"
        )

        del model, probabilities
        tf.keras.backend.clear_session()
        gc.collect()

    lines = [
        "# Clean Test Set Comparison",
        "",
        f"- Original test images: {len(test_paths)}",
        f"- Clean test images: {int(mask.sum())}",
        "- Removed from test:",
    ]
    for reason, count in removed.items():
        lines.append(f"  - {reason}: {count}")
    lines += [
        "- Clean = no identical image in train/validation, no conflicting "
        "labels, no duplicate inside the test set (exact MD5 match only).",
        "",
        "| Model | Acc (full) | Acc (clean) | Macro F1 (full) "
        "| Macro F1 (clean) | Weighted F1 (clean) | Loss (clean) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    lines += rows

    output_path = REPORT_DIR / "clean_test_comparison.md"
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\nSaved:", output_path)


if __name__ == "__main__":
    main()