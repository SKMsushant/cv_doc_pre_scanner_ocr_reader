import numpy as np
import cv2


def validate_resolution(image:np.ndarray,short_dim: int = 250, long_dim: int = 400) -> tuple[bool, int, int]:
    h,w=image.shape[:2]
    long_side = max(h, w)
    short_side = min(h, w)
    is_valid = (short_side >= short_dim) and (long_side >= long_dim)
    return is_valid, h, w


def calculate_blur_score(image:np.ndarray):
    gray=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY)
    laplacian=cv2.Laplacian(gray,cv2.CV_64F)
    blur_score=float(laplacian.var())
    return blur_score

def calculate_glare_ratio(image:np.ndarray,brightness_threshold:float=255.0,saturation_threshold:float=10.0):
    hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
    _,s,v=cv2.split(hsv)
    glare_pixels=((v>=brightness_threshold)&(s<=saturation_threshold))
    glare_ratio=float(np.sum(glare_pixels)/glare_pixels.size)
    return glare_ratio

def calculate_brightness_score(image:np.ndarray):
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    brightness=float(np.mean(gray))
    return brightness