import argparse

from leaf_disease.data import write_splits
from leaf_disease.evaluation import evaluate_from_files
from leaf_disease.inference import generate_gradcam, predict_image
from leaf_disease.models import MODEL_NAMES
from leaf_disease.training import train


def build_parser():
    parser = argparse.ArgumentParser(
        prog="leaf-disease",
        description="Train and evaluate plant-leaf disease classifiers.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    split_parser = commands.add_parser("split", help="Create stratified train/validation/test CSVs.")
    split_parser.add_argument("--data", required=True, help="Root with one directory per class.")
    split_parser.add_argument("--output", default="artifacts/split")
    split_parser.add_argument("--seed", type=int, default=42)
    split_parser.add_argument("--expected-classes", type=int, default=10)

    train_parser = commands.add_parser("train", help="Train a model and evaluate the test split.")
    train_parser.add_argument("--data", required=True)
    train_parser.add_argument("--model", choices=MODEL_NAMES, default="resnet50")
    train_parser.add_argument("--output", default="artifacts/run")
    train_parser.add_argument("--split-dir", help="Reuse existing split CSVs from this directory.")
    train_parser.add_argument("--expected-classes", type=int, default=10)
    train_parser.add_argument("--epochs", type=int, default=15)
    train_parser.add_argument("--fine-tune-epochs", type=int, default=15)
    train_parser.add_argument("--batch-size", type=int, default=32)
    train_parser.add_argument("--learning-rate", type=float, default=1e-3)
    train_parser.add_argument("--fine-tune-learning-rate", type=float, default=1e-4)
    train_parser.add_argument("--patience", type=int, default=5)
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument("--no-pretrained", action="store_true")

    eval_parser = commands.add_parser("evaluate", help="Evaluate a saved model on the test split.")
    eval_parser.add_argument("--model", required=True)
    eval_parser.add_argument("--metadata", required=True)
    eval_parser.add_argument("--output", default="artifacts/evaluation")
    eval_parser.add_argument("--batch-size", type=int, default=32)

    predict_parser = commands.add_parser("predict", help="Predict the class of one image.")
    predict_parser.add_argument("--model", required=True)
    predict_parser.add_argument("--metadata", required=True)
    predict_parser.add_argument("--image", required=True)
    predict_parser.add_argument("--top-k", type=int, default=3)

    gradcam_parser = commands.add_parser("gradcam", help="Create a Grad-CAM image overlay.")
    gradcam_parser.add_argument("--model", required=True)
    gradcam_parser.add_argument("--metadata", required=True)
    gradcam_parser.add_argument("--image", required=True)
    gradcam_parser.add_argument("--output", default="artifacts/gradcam.jpg")
    return parser


def main():
    args = build_parser().parse_args()
    if args.command == "split":
        write_splits(args.data, args.output, args.seed, args.expected_classes)
    elif args.command == "train":
        train(args)
    elif args.command == "evaluate":
        evaluate_from_files(args.model, args.metadata, args.output, args.batch_size)
    elif args.command == "predict":
        predict_image(args.model, args.metadata, args.image, args.top_k)
    elif args.command == "gradcam":
        generate_gradcam(args.model, args.metadata, args.image, args.output)


if __name__ == "__main__":
    main()
