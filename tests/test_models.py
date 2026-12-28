import numpy as np
import pytest

from src.cnn_model import build_custom_cnn
from src.inference import MODEL_PATHS
from src.resnet_model import build_resnet_model

BATCH = np.zeros((2, 224, 224, 3), dtype=np.float32)


def check_output(model):
    out = model.predict(BATCH, verbose=0)
    assert out.shape == (2, 7)
    assert np.allclose(out.sum(axis=1), 1.0, atol=1e-5)


def test_custom_cnn_output():
    check_output(build_custom_cnn())


def test_resnet_output():
    # weights=None: no download needed, only the structure is tested
    model, _ = build_resnet_model(weights=None)
    check_output(model)


@pytest.mark.parametrize("name", list(MODEL_PATHS))
def test_saved_model_loads(name):
    if not MODEL_PATHS[name].exists():
        pytest.skip(f"{MODEL_PATHS[name].name} is not in the repository")
    import tensorflow as tf

    check_output(tf.keras.models.load_model(MODEL_PATHS[name], compile=False))
