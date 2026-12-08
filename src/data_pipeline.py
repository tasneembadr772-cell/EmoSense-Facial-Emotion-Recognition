
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

# Keep this order fixed across the whole project
CLASS_NAMES = [
    "anger",
    "disgust",
    "fear",
    "happiness",
    "sadness",
    "surprise",
    "neutrality",
]

CLASS_TO_LABEL = {
    class_name: index
    for index, class_name in enumerate(CLASS_NAMES)
}


def collect_image_paths():
    """Collect image paths and integer labels from the seven classes."""
    image_paths = []
    labels = []

    for class_name in CLASS_NAMES:
        class_dir = DATA_DIR / class_name

        if not class_dir.is_dir():
            raise FileNotFoundError(
                f"Missing class directory: {class_dir}"
            )

        files = sorted(
            path
            for path in class_dir.iterdir()
            if path.is_file()
            and path.suffix.lower() in {".png", ".jpg", ".jpeg"}
        )

        if not files:
            raise ValueError(
                f"No images found in: {class_dir}"
            )

        image_paths.extend(files)
        labels.extend([CLASS_TO_LABEL[class_name]] * len(files))

    return image_paths, np.asarray(labels, dtype=np.int64)


def split_dataset(test_size=0.15, val_size=0.15, random_state=42):
    """Create reproducible stratified train/validation/test splits."""
    paths, labels = collect_image_paths()
    indices = np.arange(len(paths))

    train_val_idx, test_idx = train_test_split(
        indices,
        test_size=test_size,
        random_state=random_state,
        stratify=labels,
    )

    train_labels = labels[train_val_idx]

    # val_size is the desired fraction of the complete dataset.
    relative_val_size = val_size / (1.0 - test_size)

    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=relative_val_size,
        random_state=random_state,
        stratify=train_labels,
    )

    def get_samples(selected_indices):
        return (
            [paths[i] for i in selected_indices],
            labels[selected_indices],
        )

    return {
        "train": get_samples(train_idx),
        "validation": get_samples(val_idx),
        "test": get_samples(test_idx),
    }


def load_image(image_path, image_size=(224, 224)):
    """Load an RGB image and scale pixel values to [0, 1]."""
    with Image.open(image_path) as image:
        image = image.convert("RGB")
        image = image.resize(image_size)

        array = np.asarray(image, dtype=np.float32) / 255.0

    return array
