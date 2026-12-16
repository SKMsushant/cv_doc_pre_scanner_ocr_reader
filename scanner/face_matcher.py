from pydantic import BaseModel,Field
from typing import Optional,Tuple,Literal
import numpy as np
import cv2
from pathlib import Path
from urllib import request


from config.settings import settings



class FaceMatchResult(BaseModel):
    is_matched:Optional[bool]=None
    similarity_score:Optional[float]=None
    passed_detection_gate:bool
    selfie_face_detected_count:Optional[int]=None
    govt_db_face_detected_count:Optional[int]=None
    confidence_selfie:Optional[float]=None
    confidence_govt_db_image:Optional[float]=None
    failure_reasons:list[str]=Field(default_factory=list)




class FaceMatcher:

    def __init__(self,yunet_path:Optional[Path]=None,sface_path:Optional[Path]=None,detection_threshold:Optional[float]=None,match_threshold:Optional[float]=None):
        
        face_models_dir=settings.BASEDIR/'models'/'face_detect_models'
        self.yunet_path=yunet_path or (face_models_dir/"face_detection_yunet_2023mar.onnx")
        self.sface_path=sface_path or (face_models_dir/"face_recognition_sface_2021dec.onnx")

        if not self.yunet_path.exists():
            raise FileNotFoundError(f"YuNet Face detection Model not found at {self.yunet_path}")
        if not self.sface_path.exists():
            raise FileNotFoundError(f"SFace face recognition Model not found at {self.sface_path}")

        self.detection_threshold=(detection_threshold or getattr(settings,'FACE_DETECTION_THRESHOLD',0.85))
        self.face_match_threshold=(match_threshold or getattr(settings,'FACE_MATCH_THRESHOLD',0.70))

        self.face_detector=cv2.FaceDetectorYN.create(
            model=str(self.yunet_path),
            config="",
            input_size=(320,320),
            score_threshold=self.detection_threshold,
            nms_threshold=0.3,
            top_k=5000,
            backend_id=cv2.dnn.DNN_BACKEND_OPENCV,
            target_id=cv2.dnn.DNN_TARGET_CPU
        )

        self.face_recognizer=cv2.FaceRecognizerSF.create(
            model=str(self.sface_path),
            config="",
            backend_id=cv2.dnn.DNN_BACKEND_OPENCV,
            target_id=cv2.dnn.DNN_TARGET_CPU
        )

    def detect_face(self,image:np.ndarray)->Tuple[int,Optional[np.ndarray],float]:

        h,w=image.shape[:2]
        self.face_detector.setInputSize((w,h))

        _,faces=self.face_detector.detect(image)
        
        if faces is None or len(faces)==0:
            return 0,None,0.0

        faces=sorted(faces,key=lambda x:x[14],reverse=True)
        best_face=faces[0]
        best_face_confidence=float(best_face[14])

        return len(faces),best_face,best_face_confidence

        
    
    
    def verify_face(self,selfie_image:np.ndarray,govt_image:np.ndarray,threshold_override:Optional[float]=None)->FaceMatchResult:

        failure_reasons=[]
        active_threshold=threshold_override or self.face_match_threshold

        if selfie_image is None or selfie_image.size==0:
            failure_reasons.append(f"Invalid or empty selfie image provided.")
            return FaceMatchResult(
                is_matched=False,
                similarity_score=0.0,
                passed_detection_gate=False,
                selfie_face_detected_count=0,
                govt_db_face_detected_count=0,
                failure_reasons=failure_reasons
            )
        if govt_image is None or govt_image.size==0:
            failure_reasons.append(f"Invalid or empty government reference image provided.")
            return FaceMatchResult(
                is_matched=False,
                similarity_score=0.0,
                passed_detection_gate=False,
                selfie_face_detected_count=0,
                govt_db_face_detected_count=0,
                failure_reasons=failure_reasons
            )

        selfie_face_count,selfie_face,selfie_confidence=self.detect_face(selfie_image)
        govt_face_count,govt_face,govt_confidence=self.detect_face(govt_image)

        passed_gate=True

        if selfie_face_count==0:
            failure_reasons.append('[NO FACE] detected in live Selfie')
            passed_gate=False
        elif selfie_face_count>1:
            failure_reasons.append(f"[MULTIPLE FACES] {selfie_face_count} detected in live selfie")
            passed_gate=False

        if govt_face_count==0:
            failure_reasons.append('[NO FACE] detected in government reference record photo.')
            passed_gate=False
        elif govt_face_count>1:
            failure_reasons.append(f"[MULTIPLE FACES] {govt_face_count} detected in live selfie")
            passed_gate=False

        if not passed_gate:
            return FaceMatchResult(
                is_matched=False,
                similarity_score=0.0,
                passed_detection_gate=False,
                selfie_face_detected_count=selfie_face_count,
                govt_db_face_detected_count=govt_face_count,
                confidence_selfie=selfie_confidence,
                confidence_govt_db_image=govt_confidence,
                failure_reasons=failure_reasons
            )

        aligned_selfie=self.face_recognizer.alignCrop(selfie_image,selfie_face)
        selfie_embed=self.face_recognizer.feature(aligned_selfie)

        aligned_govt=self.face_recognizer.alignCrop(govt_image,govt_face)
        govt_embed=self.face_recognizer.feature(aligned_govt)

        norm_selfie=selfie_embed/(np.linalg.norm(selfie_embed)+1e-10)
        norm_govt=govt_embed/(np.linalg.norm(govt_embed)+1e-10)
        cosine_score=float(np.dot(norm_selfie.flatten(),norm_govt.flatten()))
        cosine_score=round(max(-1.0,min(1.0,cosine_score)),4)

        is_matched=cosine_score>=active_threshold
        if not is_matched:
            failure_reasons.append(
                f"Biometric mismatch: similarity score ({cosine_score:.2f}) "
                f"is below threshold ({active_threshold:.2f})."
            )
        return FaceMatchResult(
            is_matched=is_matched,
            similarity_score=cosine_score,
            passed_detection_gate=passed_gate,
            selfie_face_detected_count=selfie_face_count,
            govt_db_face_detected_count=govt_face_count,
            confidence_selfie=selfie_confidence,
            confidence_govt_db_image=govt_confidence,
            failure_reasons=failure_reasons
        )