import csv
import json
import math
import random
from collections import Counter
from pathlib import Path


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}
SPLIT_NAMES = ("train", "val", "test")


def scan_dataset(data_dir, expected_classes=10):
    root = Path(data_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")

    class_dirs = sorted(path for path in root.iterdir() if path.is_dir())
    if not class_dirs:
        raise ValueError(f"No class subdirectories found in {root}")
    if expected_classes and len(class_dirs) != expected_classes:
        raise ValueError(
            f"Expected {expected_classes} class folders, found {len(class_dirs)}: "
            f"{[path.name for path in class_dirs]}"
        )

    records = []
    for class_index, class_dir in enumerate(class_dirs):
        images = sorted(
            path.resolve()
            for path in class_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if len(images) < 3:
            raise ValueError(
                f"Class '{class_dir.name}' has {len(images)} images; at least 3 are required."
            )
        records.extend(
            {"path": str(path), "class_name": class_dir.name, "class_index": class_index}
            for path in images
        )
    return [path.name for path in class_dirs], records


def stratified_split(records, seed=42, train_ratio=0.70, val_ratio=0.15):
    if not 0 < train_ratio < 1 or not 0 < val_ratio < 1 or train_ratio + val_ratio >= 1:
        raise ValueError("Split ratios must be positive and sum to less than 1.")

    grouped = {}
    for record in records:
        grouped.setdefault(record["class_index"], []).append(record)
    if not grouped:
        raise ValueError("Cannot split an empty dataset.")

    rng = random.Random(seed)
    splits = {name: [] for name in SPLIT_NAMES}
    for class_records in grouped.values():
        if len(class_records) < 3:
            raise ValueError("Each class needs at least 3 records to appear in every split.")
        rng.shuffle(class_records)
        count = len(class_records)
        train_count = max(1, math.floor(count * train_ratio))
        val_count = max(1, math.floor(count * val_ratio))
        if train_count + val_count >= count:
            train_count = count - 2
            val_count = 1
        test_count = count - train_count - val_count
        if test_count < 1:
            raise ValueError("Each class needs at least one test image.")
        splits["train"].extend(class_records[:train_count])
        splits["val"].extend(class_records[train_count : train_count + val_count])
        splits["test"].extend(class_records[train_count + val_count :])

    for split_records in splits.values():
        rng.shuffle(split_records)
    return splits


def write_splits(data_dir, output_dir, seed=42, expected_classes=10):
    class_names, records = scan_dataset(data_dir, expected_classes)
    splits = stratified_split(records, seed=seed)
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)

    for split_name, split_records in splits.items():
        with (output / f"{split_name}.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=("path", "class_name", "class_index"))
            writer.writeheader()
            writer.writerows(split_records)

    metadata = {"class_names": class_names, "seed": seed}
    with (output / "labels.json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)
    counts = {name: len(split_records) for name, split_records in splits.items()}
    print(f"Saved splits to {output} ({counts}; {len(records)} images, {len(class_names)} classes)")
    return output


def read_split(csv_path):
    with Path(csv_path).open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def class_counts(records):
    return Counter(int(record["class_index"]) for record in records)

