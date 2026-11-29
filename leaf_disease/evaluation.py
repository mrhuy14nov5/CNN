import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from leaf_disease.data import read_split
from leaf_disease.pipeline import make_dataset


def evaluate_model(model, records, class_names, model_name, output_dir, batch_size=32):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    dataset = make_dataset(records, model_name, batch_size=batch_size)
    labels = np.asarray([int(record["class_index"]) for record in records])

    start = time.perf_counter()
    probabilities = model.predict(dataset, verbose=0)
    elapsed = time.perf_counter() - start
    predictions = probabilities.argmax(axis=1)
    report = classification_report(
        labels,
        predictions,
        labels=range(len(class_names)),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    metrics = {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision_macro": float(precision_score(labels, predictions, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(labels, predictions, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "precision_weighted": float(precision_score(labels, predictions, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(labels, predictions, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(labels, predictions, average="weighted", zero_division=0)),
        "inference_seconds_per_image": float(elapsed / len(records)),
        "num_images": len(records),
    }

    matrix = confusion_matrix(labels, predictions, labels=range(len(class_names)))
    figure_width = max(10, len(class_names) * 0.8)
    figure, axis = plt.subplots(figsize=(figure_width, figure_width * 0.8))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="Nhãn thực tế",
        xlabel="Nhãn dự đoán",
        title="Ma trận nhầm lẫn",
    )
    plt.setp(axis.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    figure.tight_layout()
    figure.savefig(output / "confusion_matrix.png", dpi=160)
    plt.close(figure)

    with (output / "evaluation.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, ensure_ascii=False, indent=2)
    with (output / "classification_report.json").open("w", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return metrics


def plot_history(history, output_path):
    figure, axis = plt.subplots(figsize=(8, 5))
    for key, label in (("accuracy", "accuracy"), ("val_accuracy", "val_accuracy")):
        if key in history:
            axis.plot(history[key], label=label)
    axis.set(xlabel="Epoch", ylabel="Accuracy", title="Training history")
    axis.legend()
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def evaluate_from_files(model, metadata_path, output_dir, batch_size=32):
    from tensorflow import keras

    metadata_path = Path(metadata_path)
    with metadata_path.open(encoding="utf-8") as file:
        metadata = json.load(file)
    test_csv = Path(metadata["split_dir"]) / "test.csv"
    records = read_split(test_csv)
    model = keras.models.load_model(model)
    return evaluate_model(
        model,
        records,
        metadata["class_names"],
        metadata["model_name"],
        output_dir,
        batch_size,
    )
