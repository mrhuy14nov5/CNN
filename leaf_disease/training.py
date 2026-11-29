import json
from collections import Counter
from pathlib import Path

from tensorflow import keras

from leaf_disease.data import read_split, write_splits
from leaf_disease.evaluation import evaluate_model, plot_history
from leaf_disease.models import build_model, configure_fine_tuning
from leaf_disease.pipeline import compile_model, make_dataset


def train(args):
    output = Path(args.output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    split_dir = Path(args.split_dir).expanduser().resolve() if args.split_dir else output / "split"
    if not all((split_dir / f"{name}.csv").is_file() for name in ("train", "val", "test")):
        write_splits(args.data, split_dir, args.seed, args.expected_classes)

    train_records = read_split(split_dir / "train.csv")
    val_records = read_split(split_dir / "val.csv")
    test_records = read_split(split_dir / "test.csv")
    with (split_dir / "labels.json").open(encoding="utf-8") as file:
        class_names = json.load(file)["class_names"]

    metadata = {
        "model_name": args.model,
        "class_names": class_names,
        "image_size": [224, 224],
        "seed": args.seed,
        "split_dir": str(split_dir),
    }
    with (output / "metadata.json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)
    with (output / "labels.json").open("w", encoding="utf-8") as file:
        json.dump({"class_names": class_names}, file, ensure_ascii=False, indent=2)

    keras.utils.set_random_seed(args.seed)
    model = build_model(args.model, len(class_names), pretrained=not args.no_pretrained)
    train_data = make_dataset(train_records, args.model, args.batch_size, training=True, seed=args.seed)
    val_data = make_dataset(val_records, args.model, args.batch_size)
    counts = Counter(int(record["class_index"]) for record in train_records)
    total = len(train_records)
    class_weight = {
        index: total / (len(class_names) * counts[index])
        for index in range(len(class_names))
    }

    checkpoint = output / "best.keras"
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            checkpoint, monitor="val_accuracy", mode="max", save_best_only=True, verbose=1
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy", mode="max", patience=args.patience, restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.2, patience=max(2, args.patience // 2), min_lr=1e-7
        ),
    ]
    all_history = {}
    compile_model(model, args.learning_rate)
    history = model.fit(
        train_data,
        validation_data=val_data,
        epochs=args.epochs,
        class_weight=class_weight,
        callbacks=callbacks,
    )
    all_history.update(history.history)

    if args.fine_tune_epochs:
        unfrozen = configure_fine_tuning(model)
        print(f"Fine-tuning {unfrozen} backbone layers at learning rate {args.fine_tune_learning_rate}.")
        compile_model(model, args.fine_tune_learning_rate)
        fine_history = model.fit(
            train_data,
            validation_data=val_data,
            initial_epoch=len(all_history.get("loss", [])),
            epochs=len(all_history.get("loss", [])) + args.fine_tune_epochs,
            class_weight=class_weight,
            callbacks=callbacks,
        )
        for key, values in fine_history.history.items():
            all_history.setdefault(key, []).extend(values)

    if not checkpoint.is_file():
        model.save(checkpoint)
    with (output / "history.json").open("w", encoding="utf-8") as file:
        json.dump(all_history, file, indent=2)
    plot_history(all_history, output / "training_history.png")

    best_model = keras.models.load_model(checkpoint)
    evaluate_model(
        best_model,
        test_records,
        class_names,
        args.model,
        output,
        batch_size=args.batch_size,
    )
    print(f"Training complete. Model and reports saved to {output}")

