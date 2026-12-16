"""Dataset loading, preprocessing, normalization, and train/test splitting utilities."""

from __future__ import annotations

import os
import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class DatasetBundle:
    """Container for preprocessed train/test tensors and dataset metadata."""

    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    class_names: list[str]
    train_paths: list[str]
    test_paths: list[str]
    stats: dict[str, Any]


def _is_image_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS


def extract_zip_dataset(zip_path: str | Path, extract_dir: str | Path) -> Path:
    """Safely extract a dataset ZIP archive into extract_dir and resolve the class root.

    Supports both:
    - zip/cats/*.jpg, zip/dogs/*.jpg, zip/flowers/*.jpg
    - zip/<single_root_folder>/cats/*.jpg, ...
    """
    zip_path = Path(zip_path)
    extract_dir = Path(extract_dir)

    if not zip_path.exists():
        raise FileNotFoundError(f"Dataset zip not found: {zip_path}")

    if extract_dir.exists():
        shutil.rmtree(extract_dir)
    extract_dir.mkdir(parents=True, exist_ok=True)

    extract_root_resolved = extract_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            member_path = Path(member.filename)
            if member_path.is_absolute() or ".." in member_path.parts:
                raise ValueError(f"Unsafe path in zip archive: {member.filename}")
            # Skip macOS metadata folders if any
            if "__MACOSX" in member_path.parts:
                continue
            target_path = (extract_dir / member_path).resolve()
            if not str(target_path).startswith(str(extract_root_resolved)):
                raise ValueError(f"Zip slip detected for entry: {member.filename}")
            zf.extract(member, extract_dir)

    return resolve_dataset_root(extract_dir)


def resolve_dataset_root(base_dir: str | Path) -> Path:
    """Find the directory level whose immediate subdirectories are image classes."""
    base = Path(base_dir)
    subdirs = [d for d in base.iterdir() if d.is_dir() and not d.name.startswith(".")]

    # Check if immediate subdirs contain images directly
    class_dirs = [d for d in subdirs if any(_is_image_file(f) for f in d.iterdir())]
    if len(class_dirs) >= 2:
        return base

    # Check one level deeper (e.g., archive wrapped in a single folder)
    if len(subdirs) == 1:
        nested = subdirs[0]
        nested_subdirs = [d for d in nested.iterdir() if d.is_dir() and not d.name.startswith(".")]
        nested_class_dirs = [d for d in nested_subdirs if any(_is_image_file(f) for f in d.iterdir())]
        if len(nested_class_dirs) >= 2:
            return nested

    raise ValueError(
        f"Expected at least 2 class folders containing images inside {base}, "
        "such as cats/, dogs/, flowers/."
    )


def inspect_dataset(data_dir: str | Path) -> dict[str, Any]:
    """Inspect class folders, counts, sample image files, and original image sizes."""
    root = resolve_dataset_root(data_dir)
    class_dirs = sorted(
        [d for d in root.iterdir() if d.is_dir() and any(_is_image_file(f) for f in d.iterdir())],
        key=lambda p: p.name.lower(),
    )

    classes_info: list[dict[str, Any]] = []
    total_images = 0
    sample_dimensions: list[tuple[int, int]] = []

    for class_dir in class_dirs:
        files = sorted([f for f in class_dir.iterdir() if _is_image_file(f)], key=lambda p: p.name.lower())
        total_images += len(files)
        if files and len(sample_dimensions) < 6:
            with Image.open(files[0]) as img:
                sample_dimensions.append(img.size)
        classes_info.append(
            {
                "name": class_dir.name,
                "count": len(files),
                "samples": [str(f.relative_to(root)).replace("\\", "/") for f in files[:6]],
                "all_files": [str(f.relative_to(root)).replace("\\", "/") for f in files],
            }
        )

    return {
        "root": str(root),
        "num_classes": len(class_dirs),
        "class_names": [c["name"] for c in classes_info],
        "total_images": total_images,
        "classes": classes_info,
        "sample_original_sizes": sample_dimensions,
    }


def preprocess_single_image(
    image_source: str | Path | BinaryIO | Image.Image,
    img_size: tuple[int, int] = (128, 128),
) -> tuple[np.ndarray, Image.Image]:
    """Load an image, convert to RGB, resize, and normalize pixel values to [0, 1]."""
    if isinstance(image_source, Image.Image):
        pil_img = image_source.convert("RGB")
    else:
        with Image.open(image_source) as img:
            pil_img = img.convert("RGB")

    resized = pil_img.resize(img_size, Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    batch_tensor = np.expand_dims(arr, axis=0)
    return batch_tensor, pil_img


def load_and_preprocess_dataset(
    data_dir: str | Path,
    img_size: tuple[int, int] = (128, 128),
    test_size: float = 0.2,
    random_state: int = 42,
) -> DatasetBundle:
    """Load all class images, resize, normalize to [0, 1], and perform train/test split."""
    root = resolve_dataset_root(data_dir)
    info = inspect_dataset(root)
    class_names = info["class_names"]

    images: list[np.ndarray] = []
    labels: list[int] = []
    rel_paths: list[str] = []

    for label_idx, class_name in enumerate(class_names):
        class_dir = root / class_name
        files = sorted([f for f in class_dir.iterdir() if _is_image_file(f)], key=lambda p: p.name.lower())
        for img_path in files:
            with Image.open(img_path) as img:
                rgb_img = img.convert("RGB").resize(img_size, Image.Resampling.BILINEAR)
                arr = np.asarray(rgb_img, dtype=np.float32) / 255.0
            images.append(arr)
            labels.append(label_idx)
            rel_paths.append(str(img_path.relative_to(root)).replace("\\", "/"))

    X = np.array(images, dtype=np.float32)
    y = np.array(labels, dtype=np.int32)

    if len(X) < len(class_names) * 2:
        raise ValueError("Dataset is too small to split into train and test sets.")

    # Use stratified split when every class has enough samples for both splits
    min_class_count = min(int(np.sum(y == idx)) for idx in range(len(class_names)))
    use_stratify = y if min_class_count >= 2 and int(len(X) * test_size) >= len(class_names) else None

    X_train, X_test, y_train, y_test, train_paths, test_paths = train_test_split(
        X,
        y,
        rel_paths,
        test_size=test_size,
        random_state=random_state,
        stratify=use_stratify,
    )

    train_distribution = {
        class_names[i]: int(np.sum(y_train == i)) for i in range(len(class_names))
    }
    test_distribution = {
        class_names[i]: int(np.sum(y_test == i)) for i in range(len(class_names))
    }

    stats = {
        "total_images": int(len(X)),
        "train_count": int(len(X_train)),
        "test_count": int(len(X_test)),
        "test_size": float(test_size),
        "img_size": list(img_size),
        "tensor_shape": list(X.shape),
        "pixel_min": float(X.min()),
        "pixel_max": float(X.max()),
        "num_classes": len(class_names),
        "class_names": class_names,
        "train_distribution": train_distribution,
        "test_distribution": test_distribution,
    }

    return DatasetBundle(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        class_names=class_names,
        train_paths=list(train_paths),
        test_paths=list(test_paths),
        stats=stats,
    )
