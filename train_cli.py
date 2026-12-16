"""Program 3: Image Classification using CNN (Standalone CLI Pipeline)."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.cnn_model import predict_image, train_and_evaluate
from src.dataset_utils import extract_zip_dataset, load_and_preprocess_dataset

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_ZIP = PROJECT_ROOT / "dataset" / "cats_dogs_flowers.zip"
EXTRACT_DIR = PROJECT_ROOT / "dataset" / "extracted"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def main() -> None:
    parser = argparse.ArgumentParser(description="Program 3: CNN Image Classification")
    parser.add_argument("--zip-path", type=Path, default=DEFAULT_ZIP, help="Path to dataset zip file")
    parser.add_argument("--img-size", type=int, default=128, help="Target square image size")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test split fraction")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Training batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Adam learning rate")
    parser.add_argument("--predict", type=Path, default=None, help="Optional path to a new image to classify")
    args = parser.parse_args()

    print("=" * 68)
    print(" PROGRAM 3: IMAGE CLASSIFICATION USING CNN")
    print("=" * 68)

    # 1. Load dataset from zip
    print(f"\n[1/7] Loading dataset from ZIP: {args.zip_path}")
    data_root = extract_zip_dataset(args.zip_path, EXTRACT_DIR)
    print(f"      Extracted class root: {data_root}")

    # 2 & 3. Preprocess (resize + normalize) and split into train/test sets
    img_dims = (args.img_size, args.img_size)
    print(f"\n[2/7] Preprocessing images (RGB, resize={img_dims}, normalize=[0.0, 1.0])...")
    print(f"[3/7] Splitting data into train ({100 - args.test_size * 100:.0f}%) and test ({args.test_size * 100:.0f}%) sets...")
    bundle = load_and_preprocess_dataset(data_root, img_size=img_dims, test_size=args.test_size)
    print(f"      Classes: {bundle.class_names}")
    print(f"      Total: {bundle.stats['total_images']} | Train: {bundle.stats['train_count']} | Test: {bundle.stats['test_count']}")
    print(f"      Tensor shape: {bundle.stats['tensor_shape']} | Pixel range: [{bundle.stats['pixel_min']:.1f}, {bundle.stats['pixel_max']:.1f}]")

    # 4 & 5 & 7. Build, train, evaluate, and save plots
    print(f"\n[4/7] Building and training CNN for {args.epochs} epochs...")

    def log_epoch(epoch: int, total: int, logs: dict[str, float]) -> None:
        print(
            f"      Epoch {epoch:02d}/{total:02d} - "
            f"loss: {logs.get('loss', 0):.4f}, acc: {logs.get('accuracy', 0):.4f}, "
            f"val_loss: {logs.get('val_loss', 0):.4f}, val_acc: {logs.get('val_accuracy', 0):.4f}"
        )

    metadata = train_and_evaluate(
        bundle=bundle,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        models_dir=MODELS_DIR,
        outputs_dir=OUTPUTS_DIR,
        on_epoch=log_epoch,
    )

    print("\n[5/7] Model Evaluation Results:")
    print(f"      Train Accuracy : {metadata['metrics']['train_accuracy']:.2f}% (Loss: {metadata['metrics']['train_loss']:.4f})")
    print(f"      Test Accuracy  : {metadata['metrics']['test_accuracy']:.2f}% (Loss: {metadata['metrics']['test_loss']:.4f})")
    print(f"      Confusion Matrix: {metadata['confusion_matrix']}")

    print("\n[6/7] Visualizations saved to outputs/:")
    for key, filename in metadata["plots"].items():
        print(f"      - {key}: {OUTPUTS_DIR / filename}")

    # 7. Predict a new image
    from src.cnn_model import load_trained_model

    sample_image = args.predict if args.predict else (data_root / bundle.test_paths[0])
    model, _ = load_trained_model(MODELS_DIR)
    prediction = predict_image(model, bundle.class_names, sample_image, img_size=img_dims)
    print(f"\n[7/7] Sample Prediction on '{sample_image.name}':")
    print(f"      Predicted Category : {prediction['predicted_class']} ({prediction['confidence']:.2f}%)")
    print(f"      Class Probabilities: {prediction['probabilities']}")
    print("\nDone!")


if __name__ == "__main__":
    main()
