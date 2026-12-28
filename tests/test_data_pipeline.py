import numpy as np

from src.data_pipeline import CLASS_NAMES, load_image, split_dataset


def test_seven_classes():
    assert len(CLASS_NAMES) == 7


def test_split_has_no_shared_files_and_is_reproducible():
    first, second = split_dataset(), split_dataset()
    train, val, test = (set(first[k][0]) for k in ("train", "validation", "test"))
    assert not (train & val or train & test or val & test)
    assert first["test"][0] == second["test"][0]


def test_load_image_shape_and_range():
    path = split_dataset()["train"][0][0]
    image = load_image(path)
    assert image.shape == (224, 224, 3)
    assert image.dtype == np.float32
    assert 0.0 <= image.min() and image.max() <= 1.0
