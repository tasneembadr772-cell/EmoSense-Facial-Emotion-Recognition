
import tensorflow as tf


def build_custom_cnn(
    input_shape=(224, 224, 3),
    num_classes=7,
    learning_rate=1e-3,
    l2_strength=1e-4,
):
    """
    Build a custom CNN for facial emotion classification.

    Args:
        input_shape: RGB image dimensions.
        num_classes: Number of emotion classes.
        learning_rate: Initial learning rate for Adam.
        l2_strength: L2 regularization strength.

    Returns:
        A compiled TensorFlow Keras model.
    """

    inputs = tf.keras.Input(shape=input_shape, name="image")

    # Block 1: Low-level features such as edges and textures.
    x = tf.keras.layers.Conv2D(
        32,
        kernel_size=3,
        padding="same",
        kernel_regularizer=tf.keras.regularizers.l2(l2_strength),
        use_bias=False,
    )(inputs)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation("relu")(x)

    x = tf.keras.layers.Conv2D(
        32,
        kernel_size=3,
        padding="same",
        kernel_regularizer=tf.keras.regularizers.l2(l2_strength),
        use_bias=False,
    )(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation("relu")(x)

    x = tf.keras.layers.MaxPooling2D(pool_size=2)(x)
    x = tf.keras.layers.Dropout(0.15)(x)

    # Block 2: More complex facial patterns.
    x = tf.keras.layers.Conv2D(
        64,
        kernel_size=3,
        padding="same",
        kernel_regularizer=tf.keras.regularizers.l2(l2_strength),
        use_bias=False,
    )(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation("relu")(x)

    x = tf.keras.layers.Conv2D(
        64,
        kernel_size=3,
        padding="same",
        kernel_regularizer=tf.keras.regularizers.l2(l2_strength),
        use_bias=False,
    )(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation("relu")(x)

    x = tf.keras.layers.MaxPooling2D(pool_size=2)(x)
    x = tf.keras.layers.Dropout(0.20)(x)

    # Block 3: Higher-level emotion-related features.
    x = tf.keras.layers.Conv2D(
        128,
        kernel_size=3,
        padding="same",
        kernel_regularizer=tf.keras.regularizers.l2(l2_strength),
        use_bias=False,
    )(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation("relu")(x)

    x = tf.keras.layers.Conv2D(
        128,
        kernel_size=3,
        padding="same",
        kernel_regularizer=tf.keras.regularizers.l2(l2_strength),
        use_bias=False,
    )(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation("relu")(x)

    x = tf.keras.layers.MaxPooling2D(pool_size=2)(x)
    x = tf.keras.layers.Dropout(0.25)(x)

    # Classifier head.
    x = tf.keras.layers.GlobalAveragePooling2D()(x)

    x = tf.keras.layers.Dense(
        128,
        kernel_regularizer=tf.keras.regularizers.l2(l2_strength),
        use_bias=False,
    )(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation("relu")(x)
    x = tf.keras.layers.Dropout(0.50)(x)

    outputs = tf.keras.layers.Dense(
        num_classes,
        activation="softmax",
        name="emotion_probabilities",
    )(x)

    model = tf.keras.Model(
        inputs=inputs,
        outputs=outputs,
        name="EmoSense_Custom_CNN",
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=learning_rate
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model
