import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow import keras

from leaf_disease.models import IMAGE_SIZE, preprocess_image_tensor


def load_metadata(metadata_path):
    with Path(metadata_path).open(encoding="utf-8") as file:
        return json.load(file)


def prepare_image(image_source, model_name):
    if isinstance(image_source, Image.Image):
        image = image_source.convert("RGB")
    else:
        image = Image.open(image_source).convert("RGB")
    image = image.resize(IMAGE_SIZE)
    array = np.asarray(image, dtype=np.float32)
    return np.expand_dims(preprocess_image_tensor(array, model_name), axis=0), image


def predict_image(model_path, metadata_path, image_path, top_k=3):
    if top_k < 1:
        raise ValueError("--top-k must be at least 1.")
    metadata = load_metadata(metadata_path)
    class_names = metadata["class_names"]
    model = keras.models.load_model(model_path)
    image_batch, _ = prepare_image(image_path, metadata["model_name"])
    probabilities = model.predict(image_batch, verbose=0)[0]
    indices = np.argsort(probabilities)[::-1][: min(top_k, len(class_names))]
    results = [
        {"class_name": class_names[index], "confidence": float(probabilities[index])}
        for index in indices
    ]
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return results


def generate_gradcam(model_path, metadata_path, image_path, output_path):
    metadata = load_metadata(metadata_path)
    model = keras.models.load_model(model_path)
    image_batch, original = prepare_image(image_path, metadata["model_name"])

    if metadata["model_name"] == "custom_cnn":
        backbone = model.get_layer("custom_backbone")
    else:
        backbone = next(
            (layer for layer in model.layers if isinstance(layer, keras.Model)),
            None,
        )
        if backbone is None:
            raise ValueError("Could not locate the model backbone for Grad-CAM.")
    output_shape = tuple(backbone.output.shape[1:])
    target_layer = None
    for layer in reversed(backbone.layers):
        try:
            layer_shape = tuple(layer.output.shape)
        except (AttributeError, TypeError):
            continue
        if len(layer_shape) == 4 and layer_shape[1:] == output_shape:
            target_layer = layer
            break
    if target_layer is None:
        raise ValueError("Could not locate the final spatial feature layer for Grad-CAM.")
    feature_model = keras.Model(backbone.input, target_layer.output)
    with tf.GradientTape() as tape:
        feature_maps = feature_model(image_batch, training=False)
        pooled = model.get_layer("global_pool")(feature_maps)
        pooled = model.get_layer("dropout")(pooled, training=False)
        predictions = model.get_layer("predictions")(pooled)
        class_index = int(tf.argmax(predictions[0]).numpy())
        class_score = predictions[:, class_index]
    gradients = tape.gradient(class_score, feature_maps)
    weights = tf.reduce_mean(gradients, axis=(1, 2), keepdims=True)
    heatmap = tf.reduce_sum(feature_maps * weights, axis=-1)[0]
    heatmap = tf.maximum(heatmap, 0)
    heatmap = heatmap / (tf.reduce_max(heatmap) + keras.backend.epsilon())
    heatmap = np.asarray(heatmap)

    heatmap_image = Image.fromarray(np.uint8(255 * heatmap)).resize(original.size)
    heatmap_array = np.asarray(heatmap_image, dtype=np.float32) / 255.0
    base = np.asarray(original, dtype=np.float32)
    color = np.stack((heatmap_array, np.zeros_like(heatmap_array), 1 - heatmap_array), axis=-1) * 255
    overlay = np.uint8(np.clip(base * 0.55 + color * 0.45, 0, 255))
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(overlay).save(output_path)
    print(f"Saved Grad-CAM to {output_path}")
    return output_path
