from pathlib import Path
from pydantic import BaseModel,Field
from typing import Optional,Tuple
import cv2
import numpy as np

from config.settings import settings
from .quality import validate_resolution,calculate_blur_score,calculate_glare_ratio,calculate_brightness_score


class QualityMetrics(BaseModel):
    width:int
    height:int
    file_size_kb:float
    blur_score:float
    glare_ratio:float
    brightness:float

class GateResult(BaseModel):
    passed:bool
    stage:str=Field(description="Stage where the evaluation finished : 'format','resolution','quality' or 'passed'")
    failure_reasons:list[str]=Field(default_factory=list)
    metrics:Optional[QualityMetrics]=None


def screen_document(file_bytes:bytes,file_name:str)->tuple[GateResult,Optional[np.ndarray]]:
    #file_size gate
    file_size=len(file_bytes)
    uploaded_file_size=file_size/(1024*1024)
    file_size_kb=round(uploaded_file_size*1024,2)
    if file_size>settings.MAX_FILE_SIZE_BYTES:
        allowed_file_size=settings.MAX_FILE_SIZE_BYTES/(1024*1024)
        return GateResult(
            passed=False,
            stage='file_size',
            failure_reasons=[f"File size ({uploaded_file_size:.2f} MB) exceeds maximum allowed limit ({allowed_file_size:.1f} MB)"]
        ),None

    #file_format gate

    file_ext=Path(file_name).suffix.lower()
    if file_ext not in settings.ALLOWED_EXTENSIONS:
        return GateResult(
            passed=False,
            stage='format',
            failure_reasons=[f"File with {file_ext} extension not allowed,Allowed formats :{list(settings.ALLOWED_EXTENSIONS)}"]
        ),None

    np_buffer=np.frombuffer(file_bytes,dtype=np.uint8)
    image=cv2.imdecode(np_buffer,cv2.IMREAD_COLOR)
    if image is None:
        return GateResult(
            passed=False,
            stage='format',
            failure_reasons=[f"Failed to decode the image,file may be corrupted or not a vald image"]
        ),None

    #Resolution Gate

    is_valid_res,h,w=validate_resolution(
        image=image,
        short_dim=settings.SHORT_PX_DIM,
        long_dim=settings.LONG_PX_DIM
    )
    if not is_valid_res:
        return GateResult(
                    passed=False,
                    stage='resolution',
                    failure_reasons=[
                        f" Document Resolution ({w}x{h}) is too low.Minimum required: {settings.LONG_PX_DIM}px on long side and {settings.SHORT_PX_DIM}px on short side."
                    ],
                    metrics=QualityMetrics(
                        width=w,
                        height=h,
                        file_size_kb=file_size_kb,
                        blur_score=0.0,
                        glare_ratio=0.0,
                        brightness=0.0
                    )
                ),None

    #Quality metrics gate
    blur=calculate_blur_score(image)
    glare=calculate_glare_ratio(image)
    brightness=calculate_brightness_score(image)

    metrics=QualityMetrics(
        width=w,
        height=h,
        file_size_kb=file_size_kb,
        blur_score=round(blur,2),
        glare_ratio=round(glare,2),
        brightness=round(brightness,2)
    )

    failure_reasons:list[str]=[]

    if blur<settings.BLUR_THRESHOLD:
        failure_reasons.append(
            f"Image is too blurry (score: {blur:.1f}, minimum required: {settings.BLUR_THRESHOLD}). Please retake with steady focus."
        )

    if glare>settings.GLARE_THRESHOLD:
        failure_reasons.append(
            f"Excessive glare/flash detected ({glare * 100:.1f}%, max allowed: {settings.GLARE_THRESHOLD * 100:.1f}%). Please avoid direct camera flash."
        )

    if brightness<settings.BRIGHTNESS_MIN:
        failure_reasons.append(
            f"Image is too dark (brightness: {brightness:.1f}, minimum required: {settings.BRIGHTNESS_MIN}). Please capture in better lighting."
        )
    if brightness>settings.BRIGHTNESS_MAX:
        failure_reasons.append(
            f"Image is overexposed/washed out (brightness: {brightness:.1f}, maximum allowed: {settings.BRIGHTNESS_MAX})."
        )


    passed=len(failure_reasons)==0

    return GateResult(
        passed=passed,
        stage='Passed' if passed else 'Quality',
        failure_reasons=failure_reasons,
        metrics=metrics
    ),(image if passed else None)