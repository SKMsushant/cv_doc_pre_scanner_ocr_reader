import pytest
import cv2
import numpy as np

from config.settings import settings
from scanner.pre_gate import screen_document
from scanner.quality import validate_resolution,calculate_blur_score,calculate_brightness_score,calculate_glare_ratio

#helper to convert raw image to bytes
def make_image_bytes(image:np.ndarray)->bytes:
    ok,buf=cv2.imencode('.jpg',image)
    assert ok
    return buf.tobytes()

def make_sharp_test_image(width:int=600,height:int=400)->np.ndarray:
    rng=np.random.default_rng(42)
    return rng.integers(80,180,size=(height,width,3),dtype=np.uint8)

#filesize test
@pytest.mark.unit
def test_screen_document_reject_oversized_file():
    oversized=b"a"*(settings.MAX_FILE_SIZE_BYTES+1)
    result,img=screen_document(oversized,'pan.jpg')
    assert result.passed is False
    assert result.stage=='file_size'
    assert img is None

#file extension test
@pytest.mark.unit
@pytest.mark.parametrize('bad_name',['pan.pdf','pan.txt','pan.bmp'])
def test_screen_document_disallowed_extensions(bad_name):
    result,img=screen_document(b"dummy bytes",bad_name)
    assert result.passed is False
    assert result.stage=='format'
    assert img is None


#file corruption test
@pytest.mark.unit
def test_screen_document_file_corruption():
    result,img=screen_document(b"not-a-real-jpeg",'pan.jpg')
    assert result.passed is False
    assert result.stage=='format'
    assert img is None

#image resolution test
@pytest.mark.unit
def test_screen_document_reject_low_resolution():
    tiny=make_sharp_test_image(width=100,height=50)
    result,img=screen_document(make_image_bytes(tiny),'tiny.jpg')
    assert result.passed is False
    assert result.stage=='resolution'
    assert img is None

@pytest.mark.unit
def test_screen_document_pass_high_resolution():
    enlarged=make_sharp_test_image(width=600,height=500)
    result,img=screen_document(make_image_bytes(enlarged),'enlarged.jpg')
    assert result.passed is True
    assert result.stage=='Passed'
    assert result.failure_reasons==[]
    assert img is not None

@pytest.mark.unit
def test_screen_document_pass_sharp_reject_flat():
    rng=np.random.default_rng(42)
    sharp=rng.integers(50,225,(600,500,3),dtype=np.uint8)
    flat=np.full((600,500,3),180,dtype=np.uint8)
    result_sharp,img_sharp=screen_document(make_image_bytes(sharp),'blurry.jpg')
    assert result_sharp.passed is True
    assert result_sharp.stage=='Passed'
    assert img_sharp is not None
    result_flat,img_flat=screen_document(make_image_bytes(flat),'blurry.jpg')
    assert result_flat.passed is False
    assert result_flat.stage=='Quality'
    assert img_flat is None
