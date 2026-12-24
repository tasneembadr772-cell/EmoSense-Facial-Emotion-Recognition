
import numpy as np
import tensorflow as tf

from src.data_pipeline import load_image
from src.data_augmentation import build_augmentation


def create_tf_dataset(
    paths,
    labels,
    batch_size=32,
    shuffle=False,
    seed=42,
    augment=False,
):
    paths = [str(path) for path in paths]
    labels = np.asarray(labels, dtype=np.int32)

    if len(paths) != len(labels):
        raise ValueError("Number of paths and labels must match.")

    if not paths:
        raise ValueError("Dataset is empty.")

    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    # Build a TensorFlow dataset from paths and labels.
    dataset = tf.data.Dataset.from_tensor_slices(
        (np.asarray(paths, dtype=str), labels)
    )

    if shuffle:
        dataset = dataset.shuffle(
            buffer_size=len(paths),
            seed=seed,
            reshuffle_each_iteration=True,
        )

    # Load images in parallel.
    def load_image_tf(path, label):
        def load_image_numpy(path_value):
            if hasattr(path_value, "item"):
                path_value = path_value.item()

            if isinstance(path_value, bytes):
                path_value = path_value.decode("utf-8")

            return load_image(path_value)

        image = tf.numpy_function(
            func=load_image_numpy,
            inp=[path],
            Tout=tf.float32,
        )

        image.set_shape((224, 224, 3))
        label.set_shape(())

        return image, label

    dataset = dataset.map(
        load_image_tf,
        num_parallel_calls=tf.data.AUTOTUNE,
    )

    dataset = dataset.batch(batch_size)

    if augment:
        augmentation = build_augmentation()

        dataset = dataset.map(
            lambda images, batch_labels: (
                augmentation(images, training=True),
                batch_labels,
            ),
            num_parallel_calls=tf.data.AUTOTUNE,
        )

    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset
