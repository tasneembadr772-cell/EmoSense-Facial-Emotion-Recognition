
import tensorflow as tf


def build_augmentation():
    """Create image augmentation layers for training data only."""
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip(
                mode="horizontal",
                seed=42,
            ),
            tf.keras.layers.RandomRotation(
                factor=0.05,
                seed=43,
            ),
            tf.keras.layers.RandomZoom(
                height_factor=0.05,
                width_factor=0.05,
                seed=44,
            ),
        ],
        name="data_augmentation",
    )
