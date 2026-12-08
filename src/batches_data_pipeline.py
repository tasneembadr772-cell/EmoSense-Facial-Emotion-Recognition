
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
    paths = list(paths)
    labels = np.asarray(labels, dtype=np.int32)

    if len(paths) != len(labels):
        raise ValueError("Number of paths and labels must match.")

    if not paths:
        raise ValueError("Dataset is empty.")

    def generator():
        indices = np.arange(len(paths))

        if shuffle:
            rng = np.random.default_rng(seed)
            rng.shuffle(indices)

        for index in indices:
            image = load_image(paths[index])
            yield image, labels[index]

    dataset = tf.data.Dataset.from_generator(
        generator,
        output_signature=(
            tf.TensorSpec(
                shape=(224, 224, 3),
                dtype=tf.float32,
            ),
            tf.TensorSpec(shape=(), dtype=tf.int32),
        ),
    )

    dataset = dataset.batch(batch_size)

    if augment:
        augmentation = build_augmentation()

        dataset = dataset.map(
            lambda images, labels: (
                augmentation(images, training=True),
                labels,
            ),
            num_parallel_calls=tf.data.AUTOTUNE,
        )

    dataset = dataset.prefetch(1)

    return dataset
