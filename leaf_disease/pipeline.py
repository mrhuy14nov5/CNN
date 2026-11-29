import tensorflow as tf
from tensorflow import keras

from leaf_disease.models import IMAGE_SIZE, preprocess_image_tensor


def _load_image(path, label, model_name, augment):
    image = tf.io.read_file(path)
    image = tf.io.decode_image(image, channels=3, expand_animations=False)
    image.set_shape((None, None, 3))
    image = tf.image.resize(image, IMAGE_SIZE)
    if augment:
        image = tf.image.random_flip_left_right(image)
        image = tf.image.random_brightness(image, max_delta=15.0)
        image = tf.image.random_contrast(image, lower=0.85, upper=1.15)
        image = tf.clip_by_value(image, 0.0, 255.0)
    return preprocess_image_tensor(image, model_name), tf.cast(label, tf.int32)


def make_dataset(records, model_name, batch_size=32, training=False, seed=42):
    if not records:
        raise ValueError("Cannot create a dataset from an empty split.")
    paths = [record["path"] for record in records]
    labels = [int(record["class_index"]) for record in records]
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        dataset = dataset.shuffle(len(records), seed=seed, reshuffle_each_iteration=True)
    dataset = dataset.map(
        lambda path, label: _load_image(path, label, model_name, training),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    dataset = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return dataset


def compile_model(model, learning_rate):
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
