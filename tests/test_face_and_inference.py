import cv2
import numpy as np
import pytest

from src.data_pipeline import CLASS_NAMES, split_dataset
from src.face_detector import FaceDetector
from src.inference import EmotionInference

BLANK = np.zeros((300, 300, 3), dtype=np.uint8)


@pytest.fixture(scope="module")
def face_image():
    """First training image (with a border) in which YuNet finds one face."""
    detector = FaceDetector()
    for path in split_dataset()["train"][0][:100]:
        image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        image = cv2.copyMakeBorder(cv2.resize(image, (224, 224)), 60, 60, 60, 60,
                                   cv2.BORDER_CONSTANT)
        if len(detector.detect_faces(image)) == 1:
            return image
    pytest.fail("no face detected in the first 100 training images")


@pytest.fixture(scope="module")
def engine():
    return EmotionInference("custom_cnn")


def test_no_face_in_blank_image(engine):
    _, results = engine.predict_image(BLANK)
    assert results == []


def test_empty_image_rejected():
    with pytest.raises(ValueError):
        FaceDetector().detect_faces(None)


def test_unknown_model_rejected():
    with pytest.raises(ValueError):
        EmotionInference("nope")


def test_full_prediction(engine, face_image):
    original = face_image.copy()
    annotated, results = engine.predict_image(face_image)
    assert len(results) == 1
    assert results[0]["emotion"] in CLASS_NAMES
    assert sum(results[0]["probabilities"].values()) == pytest.approx(1.0, abs=1e-5)
    assert annotated.shape == original.shape
    assert np.array_equal(face_image, original)


def test_multiple_faces(engine, face_image):
    _, results = engine.predict_image(np.hstack([face_image, face_image]))
    assert len(results) == 2
