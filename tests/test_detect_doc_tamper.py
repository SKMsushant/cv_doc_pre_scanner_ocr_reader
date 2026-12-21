import pytest
import numpy as np
import cv2

from config.settings import settings
from scanner import detect_doc_tamper


@pytest.mark.unit
@pytest.mark.parametrize("ela_value,ela_clean,ela_tampered,expected_subscore",{
    (2.0, 4.5, 7.5, 0.0),   # Below clean -> clipped to 0.0
    (4.5, 4.5, 7.5, 0.0),   # Exact clean boundary
    (6.0, 4.5, 7.5, 0.5),   # Midpoint
    (7.5, 4.5, 7.5, 1.0),   # Exact tampered boundary
    (12.0, 4.5, 7.5, 1.0),  # Above tampered -> clipped to 1.0
})

def test_calculate_sub_score(ela_value,ela_clean,ela_tampered,expected_subscore):
    assert detect_doc_tamper.calculate_subscore(metric_value=ela_value,value_clean=ela_clean,value_tampered=ela_tampered)==pytest.approx(expected_subscore)



@pytest.mark.unit
def test_compute_ela_image_flat_vs_textured():
    flat=np.full((400,500,3),150,dtype=np.uint8)
    textured=np.random.default_rng(42).integers(50,180,(400,500,3),dtype=np.uint8)

    ela_flat_image=detect_doc_tamper.compute_ela_image(flat)
    ela_textured_image=detect_doc_tamper.compute_ela_image(textured)

    assert ela_flat_image.shape==flat.shape
    assert ela_textured_image.shape==textured.shape
    assert ela_flat_image.dtype==np.uint8
    assert np.mean(ela_flat_image)<1.0
    assert np.mean(ela_textured_image)>np.mean(ela_flat_image)

@pytest.mark.unit
def test_calculate_ela_discrepency_uniform_fallback():
    uniform_image=np.zeros((500,400,3),dtype=np.uint8)
    mean_val,std_val,ratio_val=detect_doc_tamper.calculate_ela_discrepency(uniform_image)

    assert mean_val==pytest.approx(0.0)
    assert std_val==pytest.approx(0.0)
    assert ratio_val==pytest.approx(0.0)

@pytest.mark.unit
def test_calculate_ela_discrepency_localized_spike():
    # 320x320 split 8x8 -> each block is 40x40 (1/64th of image)
    ela = np.zeros((320, 320, 3), dtype=np.uint8)
    rng = np.random.default_rng(42)
    ela[:40, :40] = rng.integers(100, 240, size=(40, 40, 3), dtype=np.uint8)

    mean_val, std_val, ratio = detect_doc_tamper.calculate_ela_discrepency(ela)
    assert mean_val > 0.0
    assert std_val > 0.0
    assert ratio > 10.0 


@pytest.mark.unit
def test_evaluate_tampering_clean_vs_localized_patch():
    clean = np.full((320, 320, 3), 128, dtype=np.uint8)
    clean_res = detect_doc_tamper.evaluate_tampering(clean, doc_type="pancard")
    assert clean_res.is_tampered is False
    assert clean_res.anomalies == []
    assert clean_res.tampering_score == pytest.approx(0.0)

    # Paste high-frequency patch into 1 of 64 blocks to simulate cut-and-paste forgery
    tampered = clean.copy()
    rng = np.random.default_rng(42)
    tampered[:40, :40] = rng.integers(0, 255, size=(40, 40, 3), dtype=np.uint8)

    tampered_res = detect_doc_tamper.evaluate_tampering(tampered, doc_type="pancard")
    assert tampered_res.is_tampered is True
    assert len(tampered_res.anomalies) == 1
    assert tampered_res.tampering_score > 0.0


@pytest.mark.unit
def test_evaluate_tampering_doc_type_thresholds_and_fallback(monkeypatch):
    # Ratio 7.0 sits BETWEEN aadhaar threshold (6.2) and pancard threshold (8.0)
    monkeypatch.setattr(
        "scanner.detect_doc_tamper.calculate_ela_discrepency",
        lambda ela_img: (2.0, 5.0, 7.0),
    )
    dummy = np.zeros((160, 160, 3), dtype=np.uint8)

    aadhaar_res = detect_doc_tamper.evaluate_tampering(dummy, doc_type="aadhaar")
    pan_res = detect_doc_tamper.evaluate_tampering(dummy, doc_type="PANCARD")     # tests .lower()
    unknown_res = detect_doc_tamper.evaluate_tampering(dummy, doc_type="passport") # falls back to aadhaar

    assert aadhaar_res.is_tampered is True
    assert len(aadhaar_res.anomalies) == 1
    assert pan_res.is_tampered is False
    assert pan_res.anomalies == []
    assert unknown_res.is_tampered is True