import tensorflow as tf


DEFAULT_FINE_TUNE_FROM = "conv5_block1_preact_bn"


def build_resnet_model(
    input_shape=(224, 224, 3),
    num_classes=7,
    weights="imagenet",
    dropout_rate=0.3,
    augmentation=None,
):
    inputs = tf.keras.Input(shape=input_shape, name="image")
    x = inputs

    if augmentation is not None:
        x = augmentation(x)

    # Pipeline images are [0, 1]; ResNet50V2 expects [-1, 1].
    x = tf.keras.layers.Rescaling(
        scale=2.0,
        offset=-1.0,
        name="resnet_preprocessing",
    )(x)

    base_model = tf.keras.applications.ResNet50V2(
        input_shape=input_shape,
        include_top=False,
        weights=weights,
    )
    base_model.trainable = False

    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D(name="global_pool")(x)
    x = tf.keras.layers.Dropout(dropout_rate, name="head_dropout")(x)

    outputs = tf.keras.layers.Dense(
        num_classes,
        activation="softmax",
        name="emotion_probabilities",
    )(x)

    model = tf.keras.Model(
        inputs=inputs,
        outputs=outputs,
        name="EmoSense_ResNet50V2",
    )

    return model, base_model


def unfreeze_for_fine_tuning(base_model, fine_tune_from=DEFAULT_FINE_TUNE_FROM):
    layer_names = [layer.name for layer in base_model.layers]

    if fine_tune_from not in layer_names:
        raise ValueError(
            f"Layer '{fine_tune_from}' not found in the ResNet base model."
        )

    start_index = layer_names.index(fine_tune_from)
    base_model.trainable = True

    for index, layer in enumerate(base_model.layers):
        if index < start_index or isinstance(
            layer, tf.keras.layers.BatchNormalization
        ):
            layer.trainable = False

    return sum(layer.trainable for layer in base_model.layers)
