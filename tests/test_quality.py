import pytest
import numpy as np
import cv2

from config.settings import settings
from scanner.quality import *

@pytest.mark.unit
@pytest.mark.parametrize('height,width,short_dim,long_dim,expected_valid',[
    (400, 600, 250, 400, True),
    (600, 400, 250, 400, True),
    (200, 500, 250, 400, False),
    (300, 350, 250, 400, False),
])
def test_quality_validate_resolution(height,width,short_dim,long_dim,expected_valid):
    dummy=np.zeros((height,width,3),dtype=np.uint8)
    is_valid,h,w=validate_resolution(dummy,short_dim=short_dim,long_dim=long_dim)
    assert is_valid is expected_valid
    assert (h,w)==(height,width)

@pytest.mark.unit
def test_quality_calculate_blur_score_flat_vs_sharp():
    flat=np.full((600,500,3),200,dtype=np.uint8)
    rng=np.random.default_rng(42)
    sharp=rng.integers(50,180,(600,500,3),dtype=np.uint8)
    assert calculate_blur_score(flat)==pytest.approx(0.0,abs=1e-5)
    assert calculate_blur_score(sharp)>100.0

@pytest.mark.unit
def test_quality_calculate_glare_ratio_none_partial_full():
    glare_none=np.full((600,500,3),0,dtype=np.uint8)
    glare_full=np.full((600,500,3),255,dtype=np.uint8)
    glare_partial=glare_none.copy()
    glare_partial[:300,:250,:3]=255
    glare_partial[300:,250:,:3]=255

    assert calculate_glare_ratio(glare_none)==pytest.approx(0.0)
    assert calculate_glare_ratio(glare_partial)==pytest.approx(0.50,abs=0.01)
    assert calculate_glare_ratio(glare_full)==pytest.approx(1.0)

@pytest.mark.unit
@pytest.mark.parametrize('px_value',[0,128,255])
def test_claculate_brightness_score_uniform(px_value):
    uniform_pixel_valued_img=np.full((600,500,3),px_value,dtype=np.uint8)
    assert calculate_brightness_score(uniform_pixel_valued_img)==pytest.approx(float(px_value),abs=0.5)


