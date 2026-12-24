
import tensorflow as tf


def residual_block(
    x,
    filters,
    stride=1,
    l2_strength=1e-4,
    dropout_rate=0.0,
):
    regularizer = tf.keras.regularizers.l2(l2_strength)
    shortcut = x

    # Main path: learn new features.
    x = tf.keras.layers.Conv2D(
        filters,
        kernel_size=3,
        strides=stride,
        padding="same",
        use_bias=False,
        kernel_regularizer=regularizer,
    )(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation("relu")(x)

    x = tf.keras.layers.Conv2D(
        filters,
        kernel_size=3,
        padding="same",
        use_bias=False,
        kernel_regularizer=regularizer,
    )(x)
    x = tf.keras.layers.BatchNormalization()(x)

    # Projection shortcut when shape or channel count changes.
    if stride != 1 or shortcut.shape[-1] != filters:
        shortcut = tf.keras.layers.Conv2D(
            filters,
            kernel_size=1,
            strides=stride,
            padding="same",
            use_bias=False,
            kernel_regularizer=regularizer,
        )(shortcut)
        shortcut = tf.keras.layers.BatchNormalization()(shortcut)

    # Residual connection.
    x = tf.keras.layers.Add()([x, shortcut])
    x = tf.keras.layers.Activation("relu")(x)

    if dropout_rate > 0:
        x = tf.keras.layers.SpatialDropout2D(dropout_rate)(x)

    return x


def build_residual_cnn(
    input_shape=(224, 224, 3),
    num_classes=7,
    learning_rate=3e-4,
    l2_strength=1e-4,
):
    inputs = tf.keras.Input(shape=input_shape, name="image")

    # Initial feature extraction.
    x = tf.keras.layers.Conv2D(
        32,
        kernel_size=3,
        padding="same",
        use_bias=False,
        kernel_regularizer=tf.keras.regularizers.l2(l2_strength),
    )(inputs)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation("relu")(x)

    # Residual stages.
    x = residual_block(
        x, 32, l2_strength=l2_strength, dropout_rate=0.05
    )
    x = residual_block(
        x, 32, l2_strength=l2_strength, dropout_rate=0.05
    )

    x = residual_block(
        x, 64, stride=2, l2_strength=l2_strength,
        dropout_rate=0.10
    )
    x = residual_block(
        x, 64, l2_strength=l2_strength, dropout_rate=0.10
    )

    x = residual_block(
        x, 128, stride=2, l2_strength=l2_strength,
        dropout_rate=0.15
    )
    x = residual_block(
        x, 128, l2_strength=l2_strength, dropout_rate=0.15
    )

    # Classification head.
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(
        128,
        use_bias=False,
        kernel_regularizer=tf.keras.regularizers.l2(l2_strength),
    )(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation("relu")(x)
    x = tf.keras.layers.Dropout(0.40)(x)

    outputs = tf.keras.layers.Dense(
        num_classes,
        activation="softmax",
        name="emotion_probabilities",
    )(x)

    model = tf.keras.Model(
        inputs=inputs,
        outputs=outputs,
        name="EmoSense_Residual_CNN",
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=learning_rate
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model
