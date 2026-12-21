from pydantic import BaseModel,Field
from typing import Optional,Tuple,Literal
import numpy as np
import cv2
from pathlib import Path
import onnxruntime as ort



from config.settings import settings



class FaceMatchResult(BaseModel):
    active_liveness_passed:Optional[bool]=None
    head_yaw_delta:Optional[float]=None
    frame_continuity_score:Optional[float]=None
    liveness_passed:Optional[bool]=None
    liveness_score:Optional[float]=None
    is_matched:Optional[bool]=None
    similarity_score:Optional[float]=None
    passed_detection_gate:Optional[bool]=None
    selfie_face_detected_count:Optional[int]=None
    govt_db_face_detected_count:Optional[int]=None
    confidence_selfie:Optional[float]=None
    confidence_govt_db_image:Optional[float]=None
    failure_reasons:Optional[list[str]]=Field(default_factory=list)




class FaceMatcher:

    def __init__(self,
                 yunet_path:Optional[Path]=None,
                 sface_path:Optional[Path]=None,
                 liveness_path:Optional[Path]=None,
                 detection_threshold:Optional[float]=None,
                 match_threshold:Optional[float]=None,
                 liveness_threshold:Optional[float]=None):
        
        face_models_dir=settings.BASEDIR/'models'/'face_detect_models'
        liveness_models_dir=settings.BASEDIR/'models'/'liveness_models'
        self.yunet_path=yunet_path or (face_models_dir/"face_detection_yunet_2023mar.onnx")
        self.sface_path=sface_path or (face_models_dir/"face_recognition_sface_2021dec.onnx")
        self.liveness_path=liveness_path or (liveness_models_dir/'2.7_80x80_MiniFASNetV2.onnx')

        if not self.yunet_path.exists():
            raise FileNotFoundError(f"YuNet Face detection Model not found at {self.yunet_path}")
        if not self.liveness_path.exists():
            raise FileNotFoundError(f"MiniFASNet liveness model not found as {self.liveness_path}")
        if not self.sface_path.exists():
            raise FileNotFoundError(f"SFace face recognition Model not found at {self.sface_path}")
        

        self.detection_threshold=(detection_threshold or getattr(settings,'FACE_DETECTION_THRESHOLD',0.85))
        self.face_match_threshold=(match_threshold or getattr(settings,'FACE_MATCH_THRESHOLD',0.45))
        self.liveness_threshold=(liveness_threshold or getattr(settings,'LIVENESS_THRESHOLD',0.60))

        self.liveness_session=ort.InferenceSession(
            path_or_bytes=str(self.liveness_path),
            providers=['CPUExecutionProvider'],

        )

        self.liveness_input_name=self.liveness_session.get_inputs()[0].name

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
        scale=1.0
        if max(h,w)>640:
            scale=640.0/max(h,w)
            h=int(h*scale)
            w=int(w*scale)
            image=cv2.resize(image,(w,h))
        self.face_detector.setInputSize((w,h))

        _,faces=self.face_detector.detect(image)
        
        if faces is None or len(faces)==0:
            return 0,None,0.0

        faces=sorted(faces,key=lambda x:x[14],reverse=True)
        best_face=faces[0].copy()
        if scale!=1.0:
            best_face[:14]=best_face[:14]/scale
        best_face_confidence=float(best_face[14])

        return len(faces),best_face,best_face_confidence


    def _compute_yaw_ratio(self,face:np.ndarray)->Optional[float]:
        x_re,y_re,x_le,y_le,x_nt=[float(face[i]) for i in (4,5,6,7,8)]
        eye_dist=float(np.hypot(x_le-x_re,y_le-y_re))
        if eye_dist<1e-5:
            return None
        return (x_nt-((x_re+x_le)/2.0))/eye_dist

    def _compute_cosine_similarity(self,image1:np.ndarray,face1:np.ndarray,image2:np.ndarray,face2:np.ndarray)->Optional[float]:
        aligned_image1=self.face_recognizer.alignCrop(image1,face1)
        image1_embed=self.face_recognizer.feature(aligned_image1)

        aligned_image2=self.face_recognizer.alignCrop(image2,face2)
        image2_embed=self.face_recognizer.feature(aligned_image2)

        norm_image1=image1_embed/(np.linalg.norm(image1_embed)+1e-10)
        norm_image2=image2_embed/(np.linalg.norm(image2_embed)+1e-10)
        cosine_score=float(np.dot(norm_image1.flatten(),norm_image2.flatten()))
        cosine_score=round(max(-1.0,min(1.0,cosine_score)),4)
        return cosine_score

    
    def verify_face(self,
                    selfie_image:np.ndarray,
                    govt_image:np.ndarray,
                    selfie_challenge_image:Optional[np.ndarray]=None,
                    threshold_override:Optional[float]=None
                    )->FaceMatchResult:

        failure_reasons=[]
        active_threshold=threshold_override or self.face_match_threshold
        
        is_matched=False
        passed_detection_gate=False
        liveness_passed=False
        active_liveness_passed = False
        head_yaw_delta=0.0
        frame_continuity_score=0.0
        selfie_face_detected_count=0
        govt_db_face_detected_count=0

        if selfie_image is None or selfie_image.size==0:
            failure_reasons.append(f"Invalid or empty selfie image provided.")
            return FaceMatchResult(
                liveness_passed=liveness_passed,
                active_liveness_passed=active_liveness_passed,
                is_matched=is_matched,
                passed_detection_gate=passed_detection_gate,
                selfie_face_detected_count=selfie_face_detected_count,
                govt_db_face_detected_count=govt_db_face_detected_count,
                failure_reasons=failure_reasons
            )
        if govt_image is None or govt_image.size==0:
            failure_reasons.append(f"Invalid or empty government reference image provided.")
            return FaceMatchResult(
                liveness_passed=liveness_passed,
                active_liveness_passed=active_liveness_passed,
                is_matched=is_matched,
                passed_detection_gate=passed_detection_gate,
                selfie_face_detected_count=selfie_face_detected_count,
                govt_db_face_detected_count=govt_db_face_detected_count,
                failure_reasons=failure_reasons
            )
        if selfie_challenge_image is None or selfie_challenge_image.size==0:
            failure_reasons.append(f"Invalid or Empty selfie challenge Image Provided")
            return FaceMatchResult(
                liveness_passed=liveness_passed,
                active_liveness_passed=active_liveness_passed,
                is_matched=is_matched,
                passed_detection_gate=passed_detection_gate,
                selfie_face_detected_count=selfie_face_detected_count,
                govt_db_face_detected_count=govt_db_face_detected_count,
                failure_reasons=failure_reasons
            )

        selfie_face_detected_count,selfie_face,selfie_confidence=self.detect_face(selfie_image)
        govt_db_face_detected_count,govt_face,govt_confidence=self.detect_face(govt_image)
        ch_face_detected_count,ch_face,ch_confidence=self.detect_face(selfie_challenge_image)

        if selfie_face_detected_count==0:
            failure_reasons.append('[NO FACE] detected in live Selfie')

        elif selfie_face_detected_count>1:
            failure_reasons.append(f"[MULTIPLE FACES] {selfie_face_detected_count} detected in live selfie")

        if govt_db_face_detected_count==0:
            failure_reasons.append('[NO FACE] detected in government reference record Image.')

        elif govt_db_face_detected_count>1:
            failure_reasons.append(f"[MULTIPLE FACES] {govt_db_face_detected_count} detected in Govt registered Image")

        if ch_face_detected_count==0:
            failure_reasons.append('[NO FACE] detected in Selfie Challenge Image.')
        elif ch_face_detected_count>1:
            failure_reasons.append(f"[MULTIPLE FACES] {ch_face_detected_count} detected in selfie challenge Image")

        passed_detection_gate=(selfie_face_detected_count==1) and (govt_db_face_detected_count==1) and (ch_face_detected_count==1)

        if not passed_detection_gate:
            return FaceMatchResult(
                liveness_passed=liveness_passed,
                active_liveness_passed=active_liveness_passed,
                is_matched=is_matched,
                passed_detection_gate=passed_detection_gate,
                selfie_face_detected_count=selfie_face_detected_count,
                govt_db_face_detected_count=govt_db_face_detected_count,
                failure_reasons=failure_reasons
            )
        src_h,src_w=selfie_image.shape[:2]
        x,y,box_w,box_h=[float(v) for v in selfie_face[:4]]
        
        if box_w<=0 or box_h<=0:
            failure_reasons.append(f"detected face is corrupted")
        
            return FaceMatchResult(
                liveness_passed=liveness_passed,
                active_liveness_passed=active_liveness_passed,
                is_matched=is_matched,
                passed_detection_gate=passed_detection_gate,
                selfie_face_detected_count=selfie_face_detected_count,
                govt_db_face_detected_count=govt_db_face_detected_count,
                failure_reasons=failure_reasons
            )
        # since the Bbox around the bestface is just that much that it only 
        # holds the face,we expanding the dims of that bbox by making sure 
        # that it does not get out of the dimensions of the selfie image 
        # by clamping to crop larger area from the selfie image to get better context
        
        
        scale=min((src_h-1)/box_h,(src_w-1)/box_w,2.7)

        new_h=box_h*scale
        new_w=box_w*scale

        x_center=x+box_w/2.0
        y_center=y+box_h/2.0
        x1=max(0,int(x_center-new_w/2.0))
        x2=min(src_w,int(x_center+new_w/2.0))
        y1=max(0,int(y_center-new_h/2.0))
        y2=min(src_h,int(y_center+new_h/2.0))

        crop=selfie_image[y1:y2,x1:x2]
        
        if crop.size==0:
            failure_reasons.append(f"Unable to crop selfie face region for liveness verification")
            return FaceMatchResult(
                liveness_passed=liveness_passed,
                active_liveness_passed=active_liveness_passed,
                is_matched=is_matched,
                passed_detection_gate=passed_detection_gate,
                selfie_face_detected_count=selfie_face_detected_count,
                govt_db_face_detected_count=govt_db_face_detected_count,
                failure_reasons=failure_reasons
            )
        
        resized_crop=cv2.resize(crop,(80,80))
        transposed=resized_crop.transpose(2,0,1) #to move the color channels at front as onnx models are pytorch models
        float_32_converted=transposed.astype(np.float32) # since onnx requires 32-bit floats
        expanded=np.expand_dims(float_32_converted,axis=0)  # to add batch dims of 1

        mini_fasnet_logits_res=self.liveness_session.run(None,{self.liveness_input_name:expanded})[0][0]
        exp_logits=np.exp(mini_fasnet_logits_res-np.max(mini_fasnet_logits_res))
        probs=exp_logits/np.sum(exp_logits)
        liveness_score=round(float(probs[1]),4)
        
        liveness_passed=liveness_score>=self.liveness_threshold
        
        if not liveness_passed:
            failure_reasons.append(f"selfie image is not Live and seems to be a Spoof")
            return FaceMatchResult(
                liveness_passed=liveness_passed,
                liveness_score=liveness_score,
                active_liveness_passed=active_liveness_passed,
                is_matched=is_matched,
                passed_detection_gate=passed_detection_gate,
                selfie_face_detected_count=selfie_face_detected_count,
                govt_db_face_detected_count=govt_db_face_detected_count,
                failure_reasons=failure_reasons
            )

        frame_continuity_score=self._compute_cosine_similarity(selfie_image,selfie_face,selfie_challenge_image,ch_face)
        yaw1=self._compute_yaw_ratio(selfie_face)
        yaw2=self._compute_yaw_ratio(ch_face)
        if yaw1 is None or yaw2 is None:
            failure_reasons.append(f"Unable to extract facial landmarks for active liveness check.")
            return FaceMatchResult(
                liveness_passed=liveness_passed,
                liveness_score=liveness_score,
                active_liveness_passed=active_liveness_passed,
                is_matched=is_matched,
                passed_detection_gate=passed_detection_gate,
                selfie_face_detected_count=selfie_face_detected_count,
                govt_db_face_detected_count=govt_db_face_detected_count,
                failure_reasons=failure_reasons
            )
        head_yaw_delta=round(abs(yaw2-yaw1),4)

        active_liveness_passed=(frame_continuity_score>0.50) and (head_yaw_delta>0.06)
        if not active_liveness_passed:
            if head_yaw_delta<=0.06:
                failure_reasons.append(f"Active liveness failed: insufficient head turn detected")
            if frame_continuity_score<=0.50:
                failure_reasons.append(f"Active liveness failed: face changed between capture frames")
            return FaceMatchResult(
                liveness_passed=liveness_passed,
                liveness_score=liveness_score,
                active_liveness_passed=active_liveness_passed,
                frame_continuity_score=frame_continuity_score,
                head_yaw_delta=head_yaw_delta,
                is_matched=is_matched,
                passed_detection_gate=passed_detection_gate,
                selfie_face_detected_count=selfie_face_detected_count,
                govt_db_face_detected_count=govt_db_face_detected_count,
                failure_reasons=failure_reasons
            )
        
        selfie_govt_cosine_score=self._compute_cosine_similarity(selfie_image,selfie_face,govt_image,govt_face)

        is_matched=selfie_govt_cosine_score>=active_threshold
        
        if not is_matched:
            failure_reasons.append(
                f"Biometric mismatch: similarity score ({selfie_govt_cosine_score:.2f}) "
                f"is below threshold ({active_threshold:.2f})."
            )
        
        return FaceMatchResult(
            liveness_passed=liveness_passed,
            liveness_score=liveness_score,
            active_liveness_passed=active_liveness_passed,
            frame_continuity_score=frame_continuity_score,
            head_yaw_delta=head_yaw_delta,
            is_matched=is_matched,
            similarity_score=selfie_govt_cosine_score,
            passed_detection_gate=passed_detection_gate,
            selfie_face_detected_count=selfie_face_detected_count,
            govt_db_face_detected_count=govt_db_face_detected_count,
            confidence_selfie=selfie_confidence,
            confidence_govt_db_image=govt_confidence,
            failure_reasons=failure_reasons
        )