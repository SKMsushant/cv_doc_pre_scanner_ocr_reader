import numpy as np
import pytest

from scanner.classifier import Classificationresult, Doc_classifier


# Shared fixture: loads doc_classifier.tflite ONCE for all tests in this file
@pytest.fixture(scope="module")
def classifier() -> Doc_classifier:
    return Doc_classifier()


class FakeInterpreter:
    """Minimal drop-in stub mimicking LiteRT Interpreter's 3 called methods."""

    def __init__(self, probs: list[float]):
        self.probs = probs
        self.captured_shape = None

    def set_tensor(self, index, data):
        self.captured_shape = data.shape

    def invoke(self):
        pass

    def get_tensor(self, index):
        # predict() indexes [0], so model output has batch dim: (1, num_classes)
        return np.array([self.probs], dtype=np.float32)


@pytest.mark.unit
def test_classifier_missing_labels_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="Class labels"):
        Doc_classifier(labels_path=tmp_path / "missing_labels.json")


@pytest.mark.unit
def test_classifier_missing_model_raises(tmp_path):
    fake_labels = tmp_path / "labels.json"
    fake_labels.write_text('{"0": "aadhaar"}')

    with pytest.raises(FileNotFoundError, match="TFLite model"):
        Doc_classifier(labels_path=fake_labels, model_path=tmp_path / "missing.tflite")


@pytest.mark.unit
def test_classifier_loads_labels_and_input_shape(classifier):
    assert classifier.class_labels == {0: "aadhaar", 1: "pancard", 2: "voter_id"}
    assert (classifier.input_height, classifier.input_width) == (224, 224)


@pytest.mark.unit
@pytest.mark.parametrize(
    "shape",
    [
        (300, 400),     # 2D grayscale branch
        (300, 400, 3),  # Standard BGR branch
        (300, 400, 4),  # 4-channel PNG BGRA branch
    ],
)
def test_preprocess_image_handles_all_channel_layouts(classifier, shape):
    img = np.full(shape, 128, dtype=np.uint8)
    tensor = classifier.preprocess_image(img)

    assert tensor.shape == (1, 224, 224, 3)
    assert tensor.dtype == np.float32


@pytest.mark.unit
def test_preprocess_image_converts_bgr_to_rgb(classifier):
    # Pure Blue in BGR? No, [B=0, G=0, R=255] is pure Red in OpenCV BGR
    bgr_red = np.zeros((224, 224, 3), dtype=np.uint8)
    bgr_red[:, :] = (0, 0, 255)

    rgb_tensor = classifier.preprocess_image(bgr_red)
    assert rgb_tensor[0, 0, 0, 0] == pytest.approx(255.0)  # RGB channel 0 = Red
    assert rgb_tensor[0, 0, 0, 2] == pytest.approx(0.0)    # RGB channel 2 = Blue


@pytest.mark.unit
@pytest.mark.parametrize(
    "probs, expected_doc, expected_conf, expected_is_confident",
    [
        ([0.92, 0.05, 0.03], "aadhaar", 0.92, True),
        ([0.05, 0.90, 0.05], "pancard", 0.90, True),
        ([0.05, 0.15, 0.80], "voter_id", 0.80, True),   # Exact 0.80 boundary
        ([0.50, 0.30, 0.20], "aadhaar", 0.50, False),   # Below 0.80 threshold
    ],
)
def test_predict_thresholds_and_labels(
    classifier, monkeypatch, probs, expected_doc, expected_conf, expected_is_confident
):
    fake = FakeInterpreter(probs)
    monkeypatch.setattr(classifier, "interpreter", fake)

    dummy = np.zeros((300, 400, 3), dtype=np.uint8)
    result = classifier.predict(dummy)

    assert fake.captured_shape == (1, 224, 224, 3)
    assert result.predicted_doc == expected_doc
    assert result.confidence_score == pytest.approx(expected_conf)
    assert result.is_confident is expected_is_confident


@pytest.mark.slow
def test_predict_real_tflite_smoke(classifier):
    # Note: monkeypatch from previous test auto-reverted, so this uses the REAL .tflite model
    dummy = np.full((300, 400, 3), 120, dtype=np.uint8)
    result = classifier.predict(dummy)

    assert isinstance(result, Classificationresult)
    assert result.predicted_doc in {"aadhaar", "pancard", "voter_id"}
    assert 0.0 <= result.confidence_score <= 1.0