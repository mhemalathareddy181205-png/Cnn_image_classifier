"""CNN model construction, training, evaluation, visualization, and inference."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow import keras
from tensorflow.keras import layers

from src.dataset_utils import DatasetBundle, preprocess_single_image

MODEL_FILENAME = "cnn_image_classifier.keras"
METADATA_FILENAME = "model_metadata.json"


class EpochProgressCallback(keras.callbacks.Callback):
    """Forward per-epoch training metrics to an external listener (UI/CLI)."""

    def __init__(
        self,
        total_epochs: int,
        on_epoch: Callable[[int, int, dict[str, float]], None] | None = None,
    ) -> None:
        super().__init__()
        self.total_epochs = total_epochs
        self.on_epoch = on_epoch

    def on_epoch_end(self, epoch: int, logs: dict[str, Any] | None = None) -> None:
        if self.on_epoch is None:
            return
        safe_logs = {k: float(v) for k, v in (logs or {}).items()}
        self.on_epoch(epoch + 1, self.total_epochs, safe_logs)


def build_cnn_model(
    input_shape: tuple[int, int, int] = (128, 128, 3),
    num_classes: int = 3,
    learning_rate: float = 1e-3,
) -> keras.Model:
    """Build and compile a Convolutional Neural Network for image classification."""
    model = keras.Sequential(
        [
            layers.Input(shape=input_shape, name="input_image"),
            layers.RandomFlip("horizontal", name="augment_flip"),
            layers.RandomRotation(0.06, name="augment_rotate"),
            layers.RandomZoom(0.06, name="augment_zoom"),
            layers.Conv2D(32, (3, 3), padding="same", activation="relu", name="conv2d_1"),
            layers.MaxPooling2D((2, 2), name="max_pool_1"),
            layers.Conv2D(64, (3, 3), padding="same", activation="relu", name="conv2d_2"),
            layers.MaxPooling2D((2, 2), name="max_pool_2"),
            layers.Conv2D(64, (3, 3), padding="same", activation="relu", name="conv2d_3"),
            layers.MaxPooling2D((2, 2), name="max_pool_3"),
            layers.Conv2D(96, (3, 3), padding="same", activation="relu", name="conv2d_4"),
            layers.MaxPooling2D((2, 2), name="max_pool_4"),
            layers.Dropout(0.3, name="dropout_conv"),
            layers.Flatten(name="flatten"),
            layers.Dense(96, activation="relu", name="dense_hidden"),
            layers.Dropout(0.35, name="dropout_dense"),
            layers.Dense(num_classes, activation="softmax", name="output_probabilities"),
        ],
        name="CNN_Image_Classifier",
    )

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def get_architecture_summary(model: keras.Model) -> dict[str, Any]:
    """Extract structured layer metadata and parameter counts for display."""
    layers_info = []
    for layer in model.layers:
        try:
            out_shape = tuple(layer.output.shape)
        except Exception:
            out_shape = ()
        layers_info.append(
            {
                "name": layer.name,
                "type": layer.__class__.__name__,
                "output_shape": str(out_shape),
                "params": int(layer.count_params()),
            }
        )

    trainable_params = int(sum(np.prod(w.shape) for w in model.trainable_weights))
    non_trainable_params = int(sum(np.prod(w.shape) for w in model.non_trainable_weights))
    return {
        "model_name": model.name,
        "total_params": trainable_params + non_trainable_params,
        "trainable_params": trainable_params,
        "non_trainable_params": non_trainable_params,
        "layers": layers_info,
    }


def _plot_accuracy_and_loss(history: dict[str, list[float]], output_path: Path) -> None:
    """Generate side-by-side Accuracy and Loss plots using Matplotlib."""
    epochs_range = range(1, len(history["accuracy"]) + 1)

    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=140)
    fig.patch.set_facecolor("#0f172a")

    for ax in axes:
        ax.set_facecolor("#1e293b")
        ax.grid(True, linestyle="--", alpha=0.25, color="#94a3b8")
        for spine in ax.spines.values():
            spine.set_color("#334155")

    axes[0].plot(epochs_range, history["accuracy"], label="Train Accuracy", color="#38bdf8", linewidth=2.4, marker="o", markersize=4)
    axes[0].plot(epochs_range, history["val_accuracy"], label="Test / Val Accuracy", color="#34d399", linewidth=2.4, marker="s", markersize=4)
    axes[0].set_title("Model Accuracy Over Epochs", fontsize=13, fontweight="bold", color="#f8fafc", pad=12)
    axes[0].set_xlabel("Epoch", color="#cbd5e1")
    axes[0].set_ylabel("Accuracy", color="#cbd5e1")
    axes[0].set_ylim(0.0, 1.05)
    axes[0].legend(frameon=True, facecolor="#0f172a", edgecolor="#334155")

    axes[1].plot(epochs_range, history["loss"], label="Train Loss", color="#f472b6", linewidth=2.4, marker="o", markersize=4)
    axes[1].plot(epochs_range, history["val_loss"], label="Test / Val Loss", color="#fbbf24", linewidth=2.4, marker="s", markersize=4)
    axes[1].set_title("Model Loss Over Epochs", fontsize=13, fontweight="bold", color="#f8fafc", pad=12)
    axes[1].set_xlabel("Epoch", color="#cbd5e1")
    axes[1].set_ylabel("Sparse Categorical Crossentropy", color="#cbd5e1")
    axes[1].legend(frameon=True, facecolor="#0f172a", edgecolor="#334155")

    fig.tight_layout(pad=2.0)
    fig.savefig(output_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def _plot_confusion_matrix(
    cm: np.ndarray,
    class_names: list[str],
    output_path: Path,
) -> None:
    """Generate an annotated confusion matrix heatmap using Matplotlib."""
    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(6.8, 5.8), dpi=140)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#1e293b")

    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.yaxis.set_tick_params(color="#cbd5e1")

    tick_marks = np.arange(len(class_names))
    ax.set_xticks(tick_marks)
    ax.set_yticks(tick_marks)
    ax.set_xticklabels([c.title() for c in class_names], fontsize=11, color="#f8fafc")
    ax.set_yticklabels([c.title() for c in class_names], fontsize=11, color="#f8fafc")
    ax.set_xlabel("Predicted Category", fontsize=12, fontweight="bold", color="#e2e8f0", labelpad=10)
    ax.set_ylabel("True Category", fontsize=12, fontweight="bold", color="#e2e8f0", labelpad=10)
    ax.set_title("Confusion Matrix (Test Set)", fontsize=14, fontweight="bold", color="#f8fafc", pad=14)

    thresh = cm.max() / 2.0 if cm.size and cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            text_color = "#f8fafc" if cm[i, j] > thresh else "#0f172a"
            ax.text(
                j,
                i,
                f"{int(cm[i, j])}",
                ha="center",
                va="center",
                color=text_color,
                fontsize=14,
                fontweight="bold",
            )

    for spine in ax.spines.values():
        spine.set_color("#334155")

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def _plot_sample_predictions(
    X_test: np.ndarray,
    y_test: np.ndarray,
    y_pred: np.ndarray,
    y_probs: np.ndarray,
    class_names: list[str],
    output_path: Path,
) -> None:
    """Save a grid of sample test images with true vs predicted labels."""
    count = min(9, len(X_test))
    cols = 3
    rows = max(1, (count + cols - 1) // cols)

    plt.style.use("dark_background")
    fig, axes = plt.subplots(rows, cols, figsize=(10.5, 3.6 * rows), dpi=130)
    fig.patch.set_facecolor("#0f172a")
    axes_flat = np.atleast_1d(axes).ravel()

    for idx in range(len(axes_flat)):
        ax = axes_flat[idx]
        ax.axis("off")
        if idx >= count:
            continue
        ax.imshow(np.clip(X_test[idx], 0.0, 1.0))
        true_lbl = class_names[int(y_test[idx])].title()
        pred_lbl = class_names[int(y_pred[idx])].title()
        conf = float(np.max(y_probs[idx]) * 100.0)
        correct = int(y_test[idx]) == int(y_pred[idx])
        color = "#34d399" if correct else "#fb7185"
        status = "Correct" if correct else "Mismatch"
        ax.set_title(
            f"Pred: {pred_lbl} ({conf:.1f}%)\nTrue: {true_lbl} [{status}]",
            fontsize=10.5,
            fontweight="bold",
            color=color,
            pad=8,
        )

    fig.suptitle("Test Set Predictions", fontsize=15, fontweight="bold", color="#f8fafc", y=1.01)
    fig.tight_layout(pad=1.6)
    fig.savefig(output_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def train_and_evaluate(
    bundle: DatasetBundle,
    epochs: int = 25,
    batch_size: int = 16,
    learning_rate: float = 1e-3,
    models_dir: str | Path = "models",
    outputs_dir: str | Path = "outputs",
    on_epoch: Callable[[int, int, dict[str, float]], None] | None = None,
) -> dict[str, Any]:
    """Train the CNN, evaluate on test data, save plots, and persist artifacts."""
    models_path = Path(models_dir)
    outputs_path = Path(outputs_dir)
    models_path.mkdir(parents=True, exist_ok=True)
    outputs_path.mkdir(parents=True, exist_ok=True)

    tf.keras.utils.set_random_seed(42)

    input_shape = tuple(int(dim) for dim in bundle.X_train.shape[1:])
    model = build_cnn_model(
        input_shape=input_shape,
        num_classes=len(bundle.class_names),
        learning_rate=learning_rate,
    )

    lr_scheduler = keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=4,
        min_lr=1e-5,
    )

    history_obj = model.fit(
        bundle.X_train,
        bundle.y_train,
        validation_data=(bundle.X_test, bundle.y_test),
        epochs=epochs,
        batch_size=min(batch_size, len(bundle.X_train)),
        verbose=0,
        callbacks=[
            EpochProgressCallback(total_epochs=epochs, on_epoch=on_epoch),
            lr_scheduler,
        ],
    )

    history = {
        key: [float(val) for val in values]
        for key, values in history_obj.history.items()
    }

    test_loss, test_accuracy = model.evaluate(bundle.X_test, bundle.y_test, verbose=0)
    y_probs = model.predict(bundle.X_test, verbose=0)
    y_pred = np.argmax(y_probs, axis=1)

    labels_indices = list(range(len(bundle.class_names)))
    cm = confusion_matrix(bundle.y_test, y_pred, labels=labels_indices)
    report = classification_report(
        bundle.y_test,
        y_pred,
        labels=labels_indices,
        target_names=bundle.class_names,
        output_dict=True,
        zero_division=0,
    )

    # Save Matplotlib visualizations
    acc_loss_plot = outputs_path / "accuracy_loss_curves.png"
    cm_plot = outputs_path / "confusion_matrix.png"
    samples_plot = outputs_path / "sample_predictions.png"

    _plot_accuracy_and_loss(history, acc_loss_plot)
    _plot_confusion_matrix(cm, bundle.class_names, cm_plot)
    _plot_sample_predictions(
        bundle.X_test,
        bundle.y_test,
        y_pred,
        y_probs,
        bundle.class_names,
        samples_plot,
    )

    # Save Keras model and structured metadata
    model_file = models_path / MODEL_FILENAME
    model.save(model_file)

    test_predictions = []
    for idx in range(len(bundle.X_test)):
        probs_map = {
            bundle.class_names[c]: round(float(y_probs[idx][c]) * 100.0, 2)
            for c in range(len(bundle.class_names))
        }
        test_predictions.append(
            {
                "path": bundle.test_paths[idx],
                "true_label": bundle.class_names[int(bundle.y_test[idx])],
                "predicted_label": bundle.class_names[int(y_pred[idx])],
                "confidence": round(float(np.max(y_probs[idx])) * 100.0, 2),
                "correct": bool(int(bundle.y_test[idx]) == int(y_pred[idx])),
                "probabilities": probs_map,
            }
        )

    metadata: dict[str, Any] = {
        "class_names": bundle.class_names,
        "img_size": list(input_shape[:2]),
        "hyperparameters": {
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "test_size": bundle.stats["test_size"],
        },
        "dataset_stats": bundle.stats,
        "architecture": get_architecture_summary(model),
        "metrics": {
            "train_accuracy": round(float(history["accuracy"][-1]) * 100.0, 2),
            "train_loss": round(float(history["loss"][-1]), 4),
            "test_accuracy": round(float(test_accuracy) * 100.0, 2),
            "test_loss": round(float(test_loss), 4),
        },
        "history": history,
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "test_predictions": test_predictions,
        "plots": {
            "accuracy_loss": acc_loss_plot.name,
            "confusion_matrix": cm_plot.name,
            "sample_predictions": samples_plot.name,
        },
    }

    metadata_file = models_path / METADATA_FILENAME
    metadata_file.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def load_trained_model(models_dir: str | Path = "models") -> tuple[keras.Model, dict[str, Any]]:
    """Load the saved Keras model and its metadata from disk."""
    models_path = Path(models_dir)
    model_file = models_path / MODEL_FILENAME
    metadata_file = models_path / METADATA_FILENAME

    if not model_file.exists() or not metadata_file.exists():
        raise FileNotFoundError("Trained CNN model not found. Please train the model first.")

    model = keras.models.load_model(model_file)
    metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    return model, metadata


def predict_image(
    model: keras.Model,
    class_names: list[str],
    image_source: Any,
    img_size: tuple[int, int] = (128, 128),
) -> dict[str, Any]:
    """Preprocess an input image and return the predicted category and class probabilities."""
    tensor, pil_img = preprocess_single_image(image_source, img_size=img_size)
    probs = model.predict(tensor, verbose=0)[0]
    pred_idx = int(np.argmax(probs))

    ranked = sorted(
        [
            {
                "category": class_names[i],
                "probability": round(float(probs[i]) * 100.0, 2),
            }
            for i in range(len(class_names))
        ],
        key=lambda item: item["probability"],
        reverse=True,
    )

    return {
        "predicted_class": class_names[pred_idx],
        "confidence": round(float(probs[pred_idx]) * 100.0, 2),
        "probabilities": {
            class_names[i]: round(float(probs[i]) * 100.0, 2)
            for i in range(len(class_names))
        },
        "ranked_predictions": ranked,
        "original_size": list(pil_img.size),
        "preprocessed_shape": list(tensor.shape[1:]),
    }
