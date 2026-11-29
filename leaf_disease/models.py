from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import (
    MobileNetV2,
    ResNet50,
    VGG16,
    mobilenet_v2,
    resnet,
    vgg16,
)


MODEL_NAMES = ("custom_cnn", "vgg16", "resnet50", "mobilenetv2")
IMAGE_SIZE = (224, 224)


def build_model(model_name, num_classes, pretrained=True):
    if model_name not in MODEL_NAMES:
        raise ValueError(f"Unknown model '{model_name}'. Choose from {', '.join(MODEL_NAMES)}.")
    inputs = keras.Input(shape=(*IMAGE_SIZE, 3), name="image")

    if model_name == "custom_cnn":
        x = layers.Rescaling(1.0 / 255.0, name="scale")(inputs)
        for index, filters in enumerate((32, 64, 128, 256), start=1):
            x = layers.Conv2D(filters, 3, padding="same", use_bias=False, name=f"conv_{index}")(x)
            x = layers.BatchNormalization(name=f"bn_{index}")(x)
            x = layers.Activation("relu", name=f"relu_{index}")(x)
            x = layers.MaxPooling2D(name=f"pool_{index}")(x)
        backbone = keras.Model(inputs, x, name="custom_backbone")
        x = layers.GlobalAveragePooling2D(name="global_pool")(backbone(inputs))
    else:
        constructors = {
            "vgg16": (VGG16, vgg16.preprocess_input),
            "resnet50": (ResNet50, resnet.preprocess_input),
            "mobilenetv2": (MobileNetV2, mobilenet_v2.preprocess_input),
        }
        constructor, _ = constructors[model_name]
        backbone = constructor(
            include_top=False,
            weights="imagenet" if pretrained else None,
            input_shape=(*IMAGE_SIZE, 3),
        )
        backbone.trainable = False
        x = layers.GlobalAveragePooling2D(name="global_pool")(backbone(inputs))

    x = layers.Dropout(0.35, name="dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    model = keras.Model(inputs, outputs, name=f"leaf_{model_name}")
    model.backbone = backbone
    return model


def preprocess_image_tensor(image, model_name):
    if model_name == "custom_cnn":
        return image
    if model_name == "vgg16":
        return vgg16.preprocess_input(image)
    if model_name == "resnet50":
        return resnet.preprocess_input(image)
    if model_name == "mobilenetv2":
        return mobilenet_v2.preprocess_input(image)
    raise ValueError(f"Unknown model: {model_name}")


def configure_fine_tuning(model, trainable_fraction=0.30):
    backbone = model.backbone
    backbone.trainable = True
    cutoff = int(len(backbone.layers) * (1 - trainable_fraction))
    for index, layer in enumerate(backbone.layers):
        layer.trainable = index >= cutoff and not isinstance(layer, layers.BatchNormalization)
    return sum(layer.trainable for layer in backbone.layers)
