from tensorflow import keras
from tensorflow.keras import layers
import tensorflow as tf


def _build_conv_branch(input_tensor):
    x = layers.Conv2D(32, 3, padding='same', kernel_initializer='he_normal')(input_tensor)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D(pool_size=2)(x)

    x = layers.Conv2D(64, 3, padding='same', kernel_initializer='he_normal')(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D(pool_size=2)(x)

    x = layers.Conv2D(128, 3, padding='same', kernel_initializer='he_normal')(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D(pool_size=2)(x)

    return layers.Flatten()(x)


def build_cnn_model(image_shape_v=(224, 224, 1), image_shape_i=(224, 224, 1), use_temperature_scalar=False):
    """Build a dual-input CNN for voltage and current scalogram images.

    Each branch processes one single-channel scalogram and their features are
    concatenated before the final regression head.
    """
    vol_input = keras.Input(shape=image_shape_v, name='voltage_input')
    cur_input = keras.Input(shape=image_shape_i, name='current_input')

    vol_branch = _build_conv_branch(vol_input)
    cur_branch = _build_conv_branch(cur_input)

    x = layers.Concatenate()([vol_branch, cur_branch])
    x = layers.Dropout(0.5)(x)

    if use_temperature_scalar:
        temp_input = keras.Input(shape=(1,), name='temp_input')
        x = layers.Concatenate()([x, temp_input])

    x = layers.Dense(64, activation='relu', kernel_initializer='he_normal')(x)
    out = layers.Dense(1, activation='linear', name='soc')(x)

    if use_temperature_scalar:
        model = keras.Model([vol_input, cur_input, temp_input], out)
    else:
        model = keras.Model([vol_input, cur_input], out)

    optimizer = tf.keras.optimizers.Adam(learning_rate=0.0001, clipnorm=1.0)
    model.compile(
        optimizer=optimizer,
        loss='mse',
        metrics=['mae', tf.keras.metrics.RootMeanSquaredError(name='rmse')]
    )
    return model
