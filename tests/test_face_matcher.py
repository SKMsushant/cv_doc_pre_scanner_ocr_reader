import numpy as np
import pytest

from scanner.face_matcher import FaceMatcher


@pytest.fixture(scope="module")
def face_matcher() -> FaceMatcher:
    return FaceMatcher()


def make_yunet_face(nose_x: float = 170.0, conf: float = 0.95) -> np.ndarray:
    """Valid 15-value YuNet output vector: [x,y,w,h, re_x,re_y, le_x,le_y, nt_x,nt_y, ..., conf]."""
    return np.array(
        [120.0, 120.0, 100.0, 100.0, 150.0, 160.0, 190.0, 160.0, nose_x, 180.0, 155.0, 200.0, 185.0, 200.0, conf],
        dtype=np.float32,
    )


class FakeLivenessSession:
    def __init__(self, logits: list[float]):
        self.logits = logits

    def run(self, outputs, inputs):
        return [np.array([self.logits], dtype=np.float32)]


# 1. Model-path guards in __init__
@pytest.mark.unit
@pytest.mark.parametrize(
    "kwarg, msg_part",
    [
        ("yunet_path", "YuNet"),
        ("liveness_path", "MiniFASNet"),
        ("sface_path", "SFace"),
    ],
)
def test_face_matcher_missing_model_raises(tmp_path, kwarg, msg_part):
    # Create valid dummy files for the other two paths so only the target fails
    dummy_a = tmp_path / "a.onnx"
    dummy_b = tmp_path / "b.onnx"
    dummy_a.write_bytes(b"0")
    dummy_b.write_bytes(b"0")

    kwargs = {"yunet_path": dummy_a, "liveness_path": dummy_b, "sface_path": dummy_a}
    kwargs[kwarg] = tmp_path / "missing.onnx"

    with pytest.raises(FileNotFoundError, match=msg_part):
        FaceMatcher(**kwargs)


# 2. _compute_yaw_ratio (3 cases)
@pytest.mark.unit
def test_compute_yaw_ratio_straight_turned_and_degenerate(face_matcher):
    straight = make_yunet_face(nose_x=170.0)   # midpoint between eyes 150 & 190 -> 0.0
    turned = make_yunet_face(nose_x=180.0)     # (180 - 170) / 40 = +0.25

    degenerate = straight.copy()
    degenerate[4:8] = [150.0, 160.0, 150.0, 160.0]  # eye_dist == 0

    assert face_matcher._compute_yaw_ratio(straight) == pytest.approx(0.0)
    assert face_matcher._compute_yaw_ratio(turned) == pytest.approx(0.25)
    assert face_matcher._compute_yaw_ratio(degenerate) is None


# 3. detect_face (2 cases)
@pytest.mark.unit
def test_detect_face_blank_image_returns_zero(face_matcher):
    blank = np.zeros((240, 240, 3), dtype=np.uint8)
    count, best, conf = face_matcher.detect_face(blank)
    assert (count, best, conf) == (0, None, 0.0)


@pytest.mark.unit
def test_detect_face_picks_highest_conf_and_rescales(face_matcher, monkeypatch):
    class FakeDetector:
        def setInputSize(self, size):
            self.size = size

        def detect(self, img):
            low = make_yunet_face(conf=0.88)
            high = make_yunet_face(conf=0.97)
            return 2, np.array([low, high], dtype=np.float32)

    monkeypatch.setattr(face_matcher, "face_detector", FakeDetector())
    # 1280x960 -> scaled down by 0.5 (640/1280), so output coords must be scaled back x2.0
    big_img = np.zeros((960, 1280, 3), dtype=np.uint8)
    count, best, conf = face_matcher.detect_face(big_img)

    assert count == 2
    assert conf == pytest.approx(0.97, abs=1e-4)
    assert best[0] == pytest.approx(240.0)  # 120.0 / 0.5 = 240.0


# 4. verify_face gates
@pytest.mark.unit
def test_verify_face_rejects_empty_or_missing_inputs(face_matcher):
    valid = np.zeros((400, 400, 3), dtype=np.uint8)
    empty = np.array([], dtype=np.uint8)

    res_no_selfie = face_matcher.verify_face(empty, valid, valid)
    res_no_govt = face_matcher.verify_face(valid, empty, valid)
    res_no_challenge = face_matcher.verify_face(valid, valid, None)

    assert "selfie" in res_no_selfie.failure_reasons[0].lower()
    assert "government" in res_no_govt.failure_reasons[0].lower()
    assert "challenge" in res_no_challenge.failure_reasons[0].lower()


@pytest.mark.unit
def test_verify_face_rejects_zero_and_multiple_faces(face_matcher, monkeypatch):
    img = np.zeros((400, 400, 3), dtype=np.uint8)
    results = iter([(0, None, 0.0), (2, make_yunet_face(), 0.9), (1, make_yunet_face(), 0.9)])
    monkeypatch.setattr(face_matcher, "detect_face", lambda _: next(results))

    res = face_matcher.verify_face(img, img, img)
    assert res.passed_detection_gate is False
    assert any("[NO FACE]" in r for r in res.failure_reasons)
    assert any("[MULTIPLE FACES]" in r for r in res.failure_reasons)


@pytest.mark.unit
def test_verify_face_rejects_passive_spoof(face_matcher, monkeypatch):
    img = np.zeros((400, 400, 3), dtype=np.uint8)
    monkeypatch.setattr(face_matcher, "detect_face", lambda _: (1, make_yunet_face(), 0.95))
    monkeypatch.setattr(face_matcher, "liveness_session", FakeLivenessSession(logits=[3.0, -3.0]))

    res = face_matcher.verify_face(img, img, img)
    assert res.passed_detection_gate is True
    assert res.liveness_passed is False
    assert res.liveness_score < face_matcher.liveness_threshold
    assert any("spoof" in r.lower() for r in res.failure_reasons)


@pytest.mark.unit
def test_verify_face_rejects_static_head_and_face_swap(face_matcher, monkeypatch):
    img = np.zeros((400, 400, 3), dtype=np.uint8)
    # Same nose_x on Frame 1 & Frame 2 -> head_yaw_delta == 0.0 (<= 0.06)
    monkeypatch.setattr(face_matcher, "detect_face", lambda _: (1, make_yunet_face(nose_x=170.0), 0.95))
    monkeypatch.setattr(face_matcher, "liveness_session", FakeLivenessSession(logits=[-3.0, 3.0]))
    monkeypatch.setattr(face_matcher, "_compute_cosine_similarity", lambda *args: 0.30)

    res = face_matcher.verify_face(img, img, img)
    assert res.liveness_passed is True
    assert res.active_liveness_passed is False
    assert any("insufficient head turn" in r.lower() for r in res.failure_reasons)
    assert any("face changed" in r.lower() for r in res.failure_reasons)


@pytest.mark.unit
@pytest.mark.parametrize(
    "govt_sim, expected_match",
    [
        (0.30, False),  # Below FACE_MATCH_THRESHOLD (0.45)
        (0.85, True),   # Passes all gates cleanly
    ],
)
def test_verify_face_biometric_match_and_mismatch(face_matcher, monkeypatch, govt_sim, expected_match):
    img = np.zeros((400, 400, 3), dtype=np.uint8)
    faces = iter([
        (1, make_yunet_face(nose_x=170.0), 0.95),  # Frame 1 (straight)
        (1, make_yunet_face(nose_x=170.0), 0.94),  # Govt DB photo
        (1, make_yunet_face(nose_x=180.0), 0.93),  # Frame 2 (turned: yaw delta = 0.25)
    ])
    sims = iter([0.88, govt_sim])  # [1st call: frame_continuity, 2nd call: govt match]

    monkeypatch.setattr(face_matcher, "detect_face", lambda _: next(faces))
    monkeypatch.setattr(face_matcher, "liveness_session", FakeLivenessSession(logits=[-3.0, 3.0]))
    monkeypatch.setattr(face_matcher, "_compute_cosine_similarity", lambda *args: next(sims))

    res = face_matcher.verify_face(img, img, img)
    assert res.liveness_passed is True
    assert res.active_liveness_passed is True
    assert res.head_yaw_delta == pytest.approx(0.25)
    assert res.frame_continuity_score == pytest.approx(0.88)
    assert res.is_matched is expected_match
    if expected_match:
        assert res.failure_reasons == []
    else:
        assert any("mismatch" in r.lower() for r in res.failure_reasons)