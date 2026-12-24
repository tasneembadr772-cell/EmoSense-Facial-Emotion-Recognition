"""Evaluate available EmoSense models on the reproducible clean test set.

Run from the project root:
    python -m src.evaluate

The script skips model files that are not present (for example, the pending
ResNet50V2 checkpoint) and records them in the summary.
"""

import gc
import hashlib
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)

from src.batches_data_pipeline import create_tf_dataset
from src.data_pipeline import CLASS_NAMES, split_dataset

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports" / "evaluation"
BATCH_SIZE = 16
SEED = 42
LABEL_IDS = np.arange(len(CLASS_NAMES))

MODELS = {
    "Baseline CNN": "best_custom_cnn.keras",
    "Class-Weighted CNN": "best_custom_cnn_weighted.keras",
    "CNN Learning Rate 0.0003": "best_custom_cnn_lr3e4.keras",
    "MobileNetV2": "best_mobilenetv2.keras",
    "ResNet50V2 Class-Weighted": "best_resnet50v2_weighted.keras",
}


def md5_file(path):
    digest = hashlib.md5()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_clean_test_mask(splits):
    """Remove exact duplicates across splits, conflicting labels and test repeats."""
    hash_splits = defaultdict(set)
    hash_labels = defaultdict(set)
    test_hashes = []

    for split_name, (paths, labels) in splits.items():
        for path, label in zip(paths, labels):
            digest = md5_file(path)
            hash_splits[digest].add(split_name)
            hash_labels[digest].add(int(label))
            if split_name == "test":
                test_hashes.append(digest)

    keep = np.zeros(len(test_hashes), dtype=bool)
    removed = {
        "overlap_with_train_or_validation": 0,
        "conflicting_labels": 0,
        "duplicate_inside_test": 0,
    }
    seen = set()

    for index, digest in enumerate(test_hashes):
        if hash_splits[digest] != {"test"}:
            removed["overlap_with_train_or_validation"] += 1
        elif len(hash_labels[digest]) > 1:
            removed["conflicting_labels"] += 1
        elif digest in seen:
            removed["duplicate_inside_test"] += 1
        else:
            keep[index] = True
            seen.add(digest)

    return keep, removed


def calculate_metrics(y_true, probabilities):
    y_pred = np.argmax(probabilities, axis=1)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(
            y_true, y_pred, labels=LABEL_IDS, average="macro", zero_division=0
        ),
        "recall_macro": recall_score(
            y_true, y_pred, labels=LABEL_IDS, average="macro", zero_division=0
        ),
        "macro_f1": f1_score(
            y_true, y_pred, labels=LABEL_IDS, average="macro", zero_division=0
        ),
        "weighted_f1": f1_score(
            y_true, y_pred, labels=LABEL_IDS, average="weighted", zero_division=0
        ),
        "loss": log_loss(y_true, probabilities, labels=LABEL_IDS),
        "predictions": y_pred,
    }


def save_confusion_matrix(y_true, y_pred, model_name, suffix):
    matrix = confusion_matrix(y_true, y_pred, labels=LABEL_IDS)
    fig, ax = plt.subplots(figsize=(9, 7))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax, label="Number of images")
    ax.set(
        xticks=LABEL_IDS,
        yticks=LABEL_IDS,
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        xlabel="Predicted emotion",
        ylabel="True emotion",
        title=f"{model_name} - {suffix.replace('_', ' ').title()} Confusion Matrix",
    )
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")
    threshold = matrix.max() / 2 if matrix.size else 0
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            ax.text(
                col, row, str(matrix[row, col]), ha="center", va="center",
                color="white" if matrix[row, col] > threshold else "black",
                fontsize=8,
            )
    fig.tight_layout()
    safe_name = "".join(c.lower() if c.isalnum() else "_" for c in model_name).strip("_")
    output = REPORT_DIR / f"{safe_name}_{suffix}_confusion_matrix.png"
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return matrix, output


def save_comparison_chart(rows):
    metrics = ["accuracy", "precision_macro", "recall_macro", "macro_f1", "weighted_f1"]
    labels = ["Accuracy", "Macro Precision", "Macro Recall", "Macro F1", "Weighted F1"]
    x = np.arange(len(metrics))
    width = 0.8 / len(rows)
    fig, ax = plt.subplots(figsize=(13, 6))
    for index, row in enumerate(rows):
        values = [row[key] for key in metrics]
        ax.bar(x - 0.4 + width / 2 + index * width, values, width, label=row["model"])
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)
    ax.set_xticks(x, labels)
    ax.set_title("Clean Test Set - Model Performance Comparison")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "model_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    tf.keras.utils.set_random_seed(SEED)

    print("Creating the same stratified train/validation/test split (seed=42)...")
    splits = split_dataset(test_size=0.15, val_size=0.15, random_state=SEED)
    test_paths, test_labels = splits["test"]
    test_labels = np.asarray(test_labels, dtype=np.int64)

    print("Checking exact duplicate images to create the clean test set...")
    clean_mask, removed = make_clean_test_mask(splits)
    clean_labels = test_labels[clean_mask]
    print(f"Original test images: {len(test_labels)}")
    print(f"Clean test images: {int(clean_mask.sum())}")
    for reason, count in removed.items():
        print(f"Removed ({reason}): {count}")

    test_ds = create_tf_dataset(
        test_paths, test_labels, batch_size=BATCH_SIZE,
        shuffle=False, seed=SEED, augment=False,
    )

    rows = []
    missing = []
    for model_name, filename in MODELS.items():
        model_path = MODEL_DIR / filename
        if not model_path.is_file():
            print(f"\nSKIPPED {model_name}: missing {filename}")
            missing.append(f"{model_name} ({filename})")
            continue

        print(f"\nEvaluating {model_name}...")
        model = tf.keras.models.load_model(model_path)
        probabilities = model.predict(test_ds, verbose=1)
        if probabilities.shape != (len(test_labels), len(CLASS_NAMES)):
            raise ValueError(
                f"Unexpected output shape for {model_name}: {probabilities.shape}"
            )

        for subset_name, subset_mask, subset_labels in (
            ("full", np.ones(len(test_labels), dtype=bool), test_labels),
            ("clean", clean_mask, clean_labels),
        ):
            subset_probabilities = probabilities[subset_mask]
            result = calculate_metrics(subset_labels, subset_probabilities)
            y_pred = result.pop("predictions")
            result["model"] = model_name
            result["subset"] = subset_name
            if subset_name == "clean":
                rows.append(result.copy())

                _, matrix_path = save_confusion_matrix(
                    subset_labels, y_pred, model_name, "clean"
                )
                report = classification_report(
                    subset_labels, y_pred, labels=LABEL_IDS,
                    target_names=CLASS_NAMES, digits=4, zero_division=0,
                )
                safe_name = "".join(
                    c.lower() if c.isalnum() else "_" for c in model_name
                ).strip("_")
                (REPORT_DIR / f"{safe_name}_classification_report.txt").write_text(
                    f"{model_name} - Clean Test Set\n"
                    f"Images: {len(subset_labels)}\n"
                    f"Accuracy: {result['accuracy']:.4f}\n"
                    f"Macro Precision: {result['precision_macro']:.4f}\n"
                    f"Macro Recall: {result['recall_macro']:.4f}\n"
                    f"Macro F1: {result['macro_f1']:.4f}\n"
                    f"Weighted F1: {result['weighted_f1']:.4f}\n"
                    f"Loss: {result['loss']:.4f}\n\n{report}",
                    encoding="utf-8",
                )

                # One row per incorrectly classified clean-test image.
                clean_paths = np.asarray([str(path) for path in test_paths])[clean_mask]
                wrong = np.flatnonzero(y_pred != subset_labels)
                error_lines = ["image_path,true_label,predicted_label,confidence"]
                for item in wrong:
                    confidence = float(subset_probabilities[item, y_pred[item]])
                    error_lines.append(
                        f'"{clean_paths[item]}",{CLASS_NAMES[subset_labels[item]]},'
                        f'{CLASS_NAMES[y_pred[item]]},{confidence:.6f}'
                    )
                (REPORT_DIR / f"{safe_name}_misclassified_images.csv").write_text(
                    "\n".join(error_lines) + "\n", encoding="utf-8"
                )

                matrix = confusion_matrix(subset_labels, y_pred, labels=LABEL_IDS)
                confusion_pairs = []
                for true_id in LABEL_IDS:
                    for pred_id in LABEL_IDS:
                        if true_id != pred_id and matrix[true_id, pred_id] > 0:
                            confusion_pairs.append(
                                (int(matrix[true_id, pred_id]), CLASS_NAMES[true_id], CLASS_NAMES[pred_id])
                            )
                confusion_pairs.sort(reverse=True)
                pair_text = "\n".join(
                    f"{count}: {true_name} predicted as {pred_name}"
                    for count, true_name, pred_name in confusion_pairs[:10]
                ) or "No classification errors."
                (REPORT_DIR / f"{safe_name}_error_analysis.txt").write_text(
                    f"Error analysis for {model_name}\n"
                    f"Misclassified clean-test images: {len(wrong)} / {len(subset_labels)}\n\n"
                    f"Most frequent confusion pairs:\n{pair_text}\n",
                    encoding="utf-8",
                )

            print(
                f"  {subset_name}: accuracy={result['accuracy']:.4f}, "
                f"macro-F1={result['macro_f1']:.4f}, "
                f"weighted-F1={result['weighted_f1']:.4f}"
            )

        del model, probabilities
        tf.keras.backend.clear_session()
        gc.collect()

    if not rows:
        raise RuntimeError("No available model files were evaluated.")

    save_comparison_chart(rows)
    headers = [
        "Model", "Accuracy", "Macro Precision", "Macro Recall",
        "Macro F1", "Weighted F1", "Loss",
    ]
    table = ["| " + " | ".join(headers) + " |", "|" + "---:|" * len(headers)]
    for row in rows:
        table.append(
            "| " + " | ".join([
                row["model"], f"{row['accuracy']:.4f}",
                f"{row['precision_macro']:.4f}", f"{row['recall_macro']:.4f}",
                f"{row['macro_f1']:.4f}", f"{row['weighted_f1']:.4f}",
                f"{row['loss']:.4f}",
            ]) + " |"
        )

    summary = [
        "# Evaluation & Error Analysis", "",
        "Evaluation uses the project's fixed class order and stratified split (seed=42).",
        "Clean test images exclude exact MD5 duplicates across splits, conflicting labels, "
        "and repeated files inside the test set. Near-duplicates are not detected.", "",
        f"Original test images: {len(test_labels)}",
        f"Clean test images: {int(clean_mask.sum())}",
        "Removed counts:",
    ]
    summary.extend(f"- {key.replace('_', ' ')}: {value}" for key, value in removed.items())
    summary.extend(["", "## Clean test results", "", *table, ""])
    if missing:
        summary.extend(["## Models not evaluated", ""])
        summary.extend(f"- {item} - checkpoint file was not present." for item in missing)
        summary.append("")
    summary.extend([
        "## Generated outputs", "",
        "- `model_comparison.png`: comparison of five metrics.",
        "- `*_clean_confusion_matrix.png`: clean-test confusion matrix per available model.",
        "- `*_classification_report.txt`: per-class precision, recall and F1.",
        "- `*_misclassified_images.csv`: paths and predicted labels for incorrect cases.",
        "- `*_error_analysis.txt`: most frequent true-to-predicted class confusions.",
    ])
    (REPORT_DIR / "evaluation_summary.md").write_text(
        "\n".join(summary) + "\n", encoding="utf-8"
    )
    print(f"\nDone. Evaluation files saved in: {REPORT_DIR}")


if __name__ == "__main__":
    main()
