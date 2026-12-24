import os

import cv2
import numpy as np
import pytest

from classifier import DiceClassifier
from config import CNN_CONFIDENCE_THRESHOLD, CNN_INPUT_SIZE, DATASET_DIR, DICE_FACES


@pytest.fixture(scope="module")
def classifier():
    instance = DiceClassifier()
    assert instance.session is not None, "the published ONNX model must be versioned"
    return instance


class FixedLogitsSession:
    """Stands in for the ONNX session and returns the given logits."""

    def __init__(self, logits):
        self.logits = np.array([logits], dtype=np.float32)

    def run(self, output_names, feed):
        return [self.logits]


@pytest.mark.parametrize("shape", [(64, 64, 3), (40, 90, 3), (135, 80, 3)])
def test_preprocess_shape_type_and_range(classifier, shape):
    crop = np.random.default_rng(0).integers(0, 256, shape, dtype=np.uint8)
    tensor = classifier.preprocess_crop(crop)
    assert tensor.shape == (1, 3, CNN_INPUT_SIZE[1], CNN_INPUT_SIZE[0])
    assert tensor.dtype == np.float32
    assert 0.0 <= tensor.min() and tensor.max() <= 1.0


def test_preprocess_keeps_bgr_channel_order(classifier):
    crop = np.zeros((80, 80, 3), dtype=np.uint8)
    crop[:] = (255, 51, 0)
    tensor = classifier.preprocess_crop(crop)
    np.testing.assert_allclose(tensor[0].mean(axis=(1, 2)), [1.0, 0.2, 0.0], atol=1e-4)


def test_preprocess_does_not_modify_the_crop(classifier):
    crop = np.full((70, 75, 3), 128, dtype=np.uint8)
    original = crop.copy()
    classifier.preprocess_crop(crop)
    np.testing.assert_array_equal(crop, original)


def test_model_input_and_output_contract(classifier):
    model_input, model_output = classifier.session.get_inputs()[0], classifier.session.get_outputs()[0]
    assert model_input.shape[1:] == [3, 64, 64]
    assert model_output.shape[1:] == [len(DICE_FACES)]


# One capture of 2026-04-09 per face. This checks that the model loads and its classes are in the
# expected order; it is not an accuracy measurement, since the images may be training data.
SAMPLES = {
    "9": "9_1775725487323.png",
    "10": "10_1775724818516.png",
    "J": "J_1775725327452.png",
    "Q": "Q_1775725246721.png",
    "K": "K_1775723713673.png",
    "A": "A_1775725408032.png",
}


@pytest.mark.parametrize("face, filename", SAMPLES.items())
def test_versioned_model_smoke(classifier, face, filename):
    crop = cv2.imread(os.path.join(DATASET_DIR, face, filename))
    label, confidence = classifier.classify(crop)
    assert label == face
    assert confidence >= CNN_CONFIDENCE_THRESHOLD


def test_low_confidence_is_reported_as_unknown():
    instance = DiceClassifier(model_path="missing.onnx")
    instance.session = FixedLogitsSession([0.1, 0.0, 0.0, 0.0, 0.0, 0.0])
    label, confidence = instance.classify(np.zeros((64, 64, 3), dtype=np.uint8))
    assert label == "UNKNOWN"
    assert 0.0 < confidence < CNN_CONFIDENCE_THRESHOLD


@pytest.mark.parametrize("index, face", list(enumerate(DICE_FACES)))
def test_output_index_follows_dice_faces(index, face):
    instance = DiceClassifier(model_path="missing.onnx")
    instance.session = FixedLogitsSession([10.0 if i == index else 0.0 for i in range(6)])
    assert instance.classify(np.zeros((64, 64, 3), dtype=np.uint8))[0] == face


def test_missing_model_returns_unknown():
    instance = DiceClassifier(model_path="missing.onnx")
    assert instance.classify(np.zeros((64, 64, 3), dtype=np.uint8)) == ("UNKNOWN", 0.0)
