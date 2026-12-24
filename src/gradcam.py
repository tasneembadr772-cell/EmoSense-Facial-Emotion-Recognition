
import csv
import gc
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from src.data_pipeline import CLASS_NAMES, load_image, split_dataset
from src.evaluate import MODELS, make_clean_test_mask, SEED


ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "reports" / "evaluation" / "gradcam"


def build_gradcam_models(model, model_name):
    if model_name in (
        "Baseline CNN",
        "Class-Weighted CNN",
        "CNN Learning Rate 0.0003",
    ):
        target_layer = model.get_layer("activation_5")

        grad_model = tf.keras.Model(
            inputs=model.inputs,
            outputs=[target_layer.output, model.output],
        )

        return {
            "type": "direct",
            "model": grad_model,
        }

    if model_name == "MobileNetV2":
        backbone_name = "mobilenetv2_1.00_224"
        target_name = "out_relu"
    else:
        backbone_name = "resnet50v2"
        target_name = "post_relu"

    backbone = model.get_layer(backbone_name)
    target_layer = backbone.get_layer(target_name)

    feature_model = tf.keras.Model(
        inputs=backbone.input,
        outputs=[
            target_layer.output,
            backbone.output,
        ],
    )

    backbone_index = next(
        index
        for index, layer in enumerate(model.layers)
        if layer.name == backbone_name
    )

    prefix_layers = model.layers[1:backbone_index]
    head_layers = model.layers[backbone_index + 1:]

    return {
        "type": "nested",
        "features": feature_model,
        "prefix_layers": prefix_layers,
        "head_layers": head_layers,
    }


def generate_heatmap(image, components):
    image_tensor = tf.convert_to_tensor(
        image[None, ...],
        dtype=tf.float32,
    )

    with tf.GradientTape() as tape:

        if components["type"] == "direct":
            conv_outputs, predictions = components["model"](
                image_tensor,
                training=False,
            )

        else:
            x = image_tensor

            # Apply preprocessing layers before the backbone.
            for layer in components["prefix_layers"]:
                x = layer(x, training=False)

            # Get the target convolutional features and backbone output.
            conv_outputs, x = components["features"](
                x,
                training=False,
            )

            # Apply the classification head.
            for layer in components["head_layers"]:
                x = layer(x, training=False)

            predictions = x

        predicted_class = tf.argmax(predictions[0])

        class_score = predictions[:, predicted_class]

    gradients = tape.gradient(
        class_score,
        conv_outputs,
    )

    if gradients is None:
        raise RuntimeError(
            "Could not calculate Grad-CAM gradients."
        )

    weights = tf.reduce_mean(
        gradients,
        axis=(0, 1, 2),
    )

    heatmap = tf.reduce_sum(
        conv_outputs[0] * weights,
        axis=-1,
    )

    heatmap = tf.maximum(heatmap, 0)

    maximum = tf.reduce_max(heatmap)

    heatmap = tf.math.divide_no_nan(
        heatmap,
        maximum,
    )

    heatmap = tf.image.resize(
        heatmap[..., tf.newaxis],
        (224, 224),
    )

    return (
        heatmap.numpy().squeeze(),
        predictions.numpy()[0],
    )


def save_visualization(
    image,
    heatmap,
    true_name,
    predicted_name,
    confidence,
    output_path,
):
    colored_heatmap = plt.get_cmap("jet")(
        heatmap
    )[..., :3]

    overlay = (
        0.6 * image +
        0.4 * colored_heatmap
    )

    overlay = np.clip(overlay, 0, 1)

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(12, 4),
    )

    axes[0].imshow(image)
    axes[0].set_title("Original Image")

    axes[1].imshow(
        heatmap,
        cmap="jet",
    )
    axes[1].set_title("Grad-CAM Heatmap")

    axes[2].imshow(overlay)
    axes[2].set_title("Grad-CAM Overlay")

    for axis in axes:
        axis.axis("off")

    fig.suptitle(
        f"True: {true_name} | "
        f"Predicted: {predicted_name} | "
        f"Confidence: {confidence:.2%}"
    )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=160,
        bbox_inches="tight",
    )

    plt.close(fig)


def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("Creating the original test split...")

    splits = split_dataset(
        test_size=0.15,
        val_size=0.15,
        random_state=SEED,
    )

    test_paths, test_labels = splits["test"]

    test_labels = np.asarray(
        test_labels,
        dtype=np.int64,
    )

    print("Creating the clean test mask...")

    clean_mask, _ = make_clean_test_mask(splits)

    selected_indices = []

    # Select one clean test image from each emotion class.
    for class_id, class_name in enumerate(CLASS_NAMES):

        candidates = np.flatnonzero(
            clean_mask & (test_labels == class_id)
        )

        if len(candidates) == 0:
            print(
                f"Skipping {class_name}: "
                "no clean test images."
            )
            continue

        selected_indices.append(
            int(candidates[0])
        )

    csv_path = OUTPUT_DIR / "gradcam_results.csv"

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "model",
            "image",
            "true_emotion",
            "predicted_emotion",
            "confidence",
        ])

        for model_name, filename in MODELS.items():

            model_path = MODEL_DIR / filename

            if not model_path.is_file():
                print(
                    f"Skipping {model_name}: "
                    f"model file missing."
                )
                continue

            print(f"\nLoading {model_name}...")

            model = tf.keras.models.load_model(
                model_path,
                compile=False,
            )

            components = build_gradcam_models(
                model,
                model_name,
            )

            safe_name = "".join(
                c.lower() if c.isalnum() else "_"
                for c in model_name
            ).strip("_")

            model_output = OUTPUT_DIR / safe_name

            model_output.mkdir(
                parents=True,
                exist_ok=True,
            )

            for index in selected_indices:

                image_path = test_paths[index]

                true_id = int(test_labels[index])

                true_name = CLASS_NAMES[true_id]

                image = load_image(image_path)

                heatmap, probabilities = generate_heatmap(
                    image,
                    components,
                )

                predicted_id = int(
                    np.argmax(probabilities)
                )

                predicted_name = CLASS_NAMES[predicted_id]

                confidence = float(
                    probabilities[predicted_id]
                )

                output_path = model_output / (
                    f"{Path(image_path).stem}_gradcam.png"
                )

                save_visualization(
                    image,
                    heatmap,
                    true_name,
                    predicted_name,
                    confidence,
                    output_path,
                )

                writer.writerow([
                    model_name,
                    str(image_path),
                    true_name,
                    predicted_name,
                    f"{confidence:.6f}",
                ])

                print(
                    f"  {true_name}: predicted "
                    f"{predicted_name} "
                    f"({confidence:.2%})"
                )

            del model
            del components

            tf.keras.backend.clear_session()
            gc.collect()

    print(
        f"\nGrad-CAM completed. "
        f"Results saved in: {OUTPUT_DIR}"
    )

    print(f"Results table: {csv_path}")


if __name__ == "__main__":
    main()
