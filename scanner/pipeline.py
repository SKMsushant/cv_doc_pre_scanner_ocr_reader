from pydantic import BaseModel,Field
from typing import Optional

from config.settings import settings

from scanner.classifier import Doc_classifier
from scanner.pre_gate import screen_document
from scanner.detect_doc_tamper import evaluate_tampering
from scanner.ocr import DocumentOCREngine
from scanner.face_matcher import FaceMatcher

from gateway import get_kyc_provider

from db.db_models import KYCVerificationLogs
from db.database import get_db
from gateway.schemas import ParseDOB

import cv2
import numpy as np
from sqlalchemy.orm import Session
import uuid
from datetime import datetime,timezone,date
from rapidfuzz import fuzz
import re





class KYCVerificationResponse(BaseModel):
    verification_id:str
    final_status:str
    is_genuine:bool
    user_local_consent:str
    quality_passed:bool
    ela_tampered:bool
    liveness_passed:Optional[bool]=None
    liveness_score:Optional[float]=None
    active_liveness_passed:Optional[bool]=None
    frame_continuity_score:Optional[float]=None
    head_yaw_delta:Optional[float]=None
    face_match_passed:Optional[bool]=None
    face_similarity_score:Optional[float]=None
    masked_aadhaar_number:Optional[str]
    claimed_doc_type:str
    scanned_doc_type:Optional[str]=None
    claimed_id_number:str
    scanned_id_number:Optional[str]=None
    claimed_name:str
    fetched_name:Optional[str]=None
    claimed_address:str
    fetched_address:Optional[str]=None
    claimed_dob:date
    fetched_dob:Optional[date]=None
    claimed_gender:str
    fetched_gender:Optional[str]=None
    cci_identity_confirmed:Optional[bool]=None
    cci_registered_name_match:Optional[bool]=None
    cci_registered_dob_match:Optional[bool]=None
    cci_registry_id_status:Optional[str]=None
    failure_reasons:list[str]=Field(default_factory=list)
    processed_at:str



class KYCPipeLine:
    def __init__(self,):
        self.classifier=Doc_classifier()
        self.ocr_engine=DocumentOCREngine()
        self.face_matcher=FaceMatcher()
        self.kyc_provider=get_kyc_provider()

    def _parse_dob(self,dob_str:Optional[str])->ParseDOB:
        if not dob_str:
            return ParseDOB(failure_reason=f"{dob_str} is Empty or None")
        formats=['%d/%m/%Y','%d-%m-%Y','%Y/%m/%d','%Y-%m-%d','%m/%d/%Y','%m-%d-%Y']
        for fmt in formats:
            try:
                parsed_dob=datetime.strptime(dob_str.strip(),fmt).date()
                return ParseDOB(
                    dob=parsed_dob
                )
            except Exception as exc:
                continue
        return ParseDOB(
            failure_reason=f"Invalid DOB format : {dob_str}"
        )

    def _normalize_gender(self,gender:Optional[str])->Optional[str]:
        recognized_gender_values={'male':['male','m'],'female':['female','f'],"other":['transgender','other','t','o']}
        if not gender:
            return None
        
        if gender.strip().lower() in recognized_gender_values.get('male'):
            return str('M')
        if gender.strip().lower() in recognized_gender_values.get('female'):
            return str('F')
        if gender.strip().lower() in recognized_gender_values.get('other'):
            return str('O')
        else:
            return f"{gender}"

    #only to be runned during mock_live_kyc_provider
    def _mask_aadhaar(self,fetched_aadhaar_number:Optional[str])->Optional[str]:
        clean_fetched_aadhaar=fetched_aadhaar_number.replace(" ",'').strip()
        return f"xxxxxxxx{clean_fetched_aadhaar[-4:]}"

    def match_demographics(self,
                           claimed_name:str,
                           fetched_name:str,
                           claimed_dob:str,
                           fetched_dob:str,
                           claimed_gender:str,
                           fetched_gender:str,
                           claimed_address:str,
                           fetched_address:str)->Optional[list[str]]:
        claimed_pin=re.findall(r'\b\d{6}\b',claimed_address)
        fetched_pin=re.findall(r'\b\d{6}\b',(fetched_address or ''))
        clean_claimed_address=re.sub(r"[^\w\s]",' ',claimed_address.lower())
        clean_fetched_address=re.sub(r"[^\w\s]",' ',(fetched_address or '').lower())
        failure_reasons=[]
        if not fuzz.token_sort_ratio(claimed_name.lower(),(fetched_name or "").lower())>=settings.FUZZY_MATCH_THRESHOLD:
            failure_reasons.append(f"Claimed Name not match with name on Registry")
        if not claimed_dob==fetched_dob:
            failure_reasons.append(f"Claimed Date Of Birth Does not match with Date Of Birth on Registry")
        if not self._normalize_gender(claimed_gender)==self._normalize_gender(fetched_gender):
            failure_reasons.append(f"Claimed Gender Does not match with Gender on Registry")
        
        if not fuzz.token_set_ratio(clean_claimed_address.lower(),(clean_fetched_address).lower())>=settings.ADDRESS_MATCH_THRESHOLD:
            failure_reasons.append(f"Claimed Address Does not match with Address on Registry")
        if not claimed_pin or not fetched_pin or claimed_pin[-1]!=fetched_pin[-1]:
            failure_reasons.append(f'Claimed Address PIN Does not match with Registry')
        return failure_reasons



    def _decode_image(self,img_bytes:bytes)->Optional[np.ndarray]:
        if not img_bytes:
            return None
        img_arr=np.frombuffer(img_bytes,np.uint8)
        return cv2.imdecode(img_arr,cv2.IMREAD_COLOR)


    def _save_audit_log(self,
                        db:Optional[Session],
                        verification_id:str,
                        final_status:str,
                        user_local_consent:str,
                        claimed_doc_type:str,
                        claimed_id_number:str,
                        claimed_name:str,
                        claimed_address:str,
                        claimed_dob:date,
                        claimed_gender:str,
                        scanned_doc_type:Optional[str]=None,
                        scanned_id_number:Optional[str]=None,
                        fetched_name:Optional[str]=None,
                        fetched_dob:Optional[date]=None,
                        fetched_gender:Optional[str]=None,
                        fetched_address:Optional[str]=None,
                        cci_identity_confirmed:Optional[bool]=None,
                        cci_registered_name_match:Optional[bool]=None,
                        cci_registered_dob_match:Optional[bool]=None,
                        cci_registry_id_status:Optional[str]=None,
                        aadhaar_consent_id:Optional[str]=None,
                        quality_passed:Optional[bool]=None,
                        ela_tampered:Optional[bool]=None,
                        liveness_passed:Optional[bool]=None,
                        liveness_score:Optional[float]=None,
                        active_liveness_passed:Optional[bool]=None,
                        frame_continuity_score:Optional[float]=None,
                        head_yaw_delta:Optional[float]=None,
                        face_match_passed:Optional[bool]=None,
                        face_similarity_score:Optional[float]=None,
                        masked_aadhaar_number:Optional[str]=None,
                        failure_reasons:Optional[list[str]]=None
                        )->None:
        if db is None:
            return
        try:
            log_entry=KYCVerificationLogs(
                        verification_id=verification_id,
                        user_local_consent=user_local_consent,
                        aadhaar_consent_id=aadhaar_consent_id,
                        quality_passed=quality_passed,
                        ela_tampered=ela_tampered,
                        liveness_passed=liveness_passed,
                        liveness_score=liveness_score,
                        active_liveness_passed=active_liveness_passed,
                        frame_continuity_score=frame_continuity_score,
                        head_yaw_delta=head_yaw_delta,
                        face_match_passed=face_match_passed,
                        face_similarity_score=face_similarity_score,
                        masked_aadhaar_number=masked_aadhaar_number,
                        claimed_doc_type=claimed_doc_type,
                        scanned_doc_type=scanned_doc_type,
                        claimed_id_number=claimed_id_number,
                        scanned_id_number=scanned_id_number,
                        claimed_name=claimed_name,
                        fetched_name=fetched_name,
                        claimed_address=claimed_address,
                        fetched_address=fetched_address,
                        claimed_dob=claimed_dob,
                        fetched_dob=fetched_dob,
                        claimed_gender=claimed_gender,
                        fetched_gender=fetched_gender,
                        cci_identity_confirmed=cci_identity_confirmed,
                        cci_registered_name_match=cci_registered_name_match,
                        cci_registered_dob_match=cci_registered_dob_match,
                        cci_registry_id_status=cci_registry_id_status,
                        final_status=final_status,
                        failure_reasons=" | ".join(failure_reasons) if failure_reasons else None
                    )
            
            db.add(log_entry)
            db.commit()
            db.refresh(log_entry)
        except Exception as e:
            db.rollback()
            print(f"[KYCPipeline] Warning: Failed to persist audit log to DB: {e}")

    def _build_response(self,
                        db:Optional[Session],
                        verification_id:str,
                        final_status:str,
                        user_local_consent:str,
                        claimed_doc_type:str,
                        claimed_id_number:str,
                        claimed_name:str,
                        claimed_address:str,
                        claimed_dob:date,
                        claimed_gender:str,
                        scanned_doc_type:Optional[str]=None,
                        scanned_id_number:Optional[str]=None,
                        fetched_name:Optional[str]=None,
                        fetched_dob:Optional[date]=None,
                        fetched_gender:Optional[str]=None,
                        fetched_address:Optional[str]=None,
                        cci_identity_confirmed:Optional[bool]=None,
                        cci_registered_name_match:Optional[bool]=None,
                        cci_registered_dob_match:Optional[bool]=None,
                        cci_registry_id_status:Optional[str]=None,
                        aadhaar_consent_id:Optional[str]=None,
                        quality_passed:Optional[bool]=None,
                        ela_tampered:Optional[bool]=None,
                        liveness_passed:Optional[bool]=None,
                        liveness_score:Optional[float]=None,
                        active_liveness_passed:Optional[bool]=None,
                        frame_continuity_score:Optional[float]=None,
                        head_yaw_delta:Optional[float]=None,
                        face_match_passed:Optional[bool]=None,
                        face_similarity_score:Optional[float]=None,
                        masked_aadhaar_number:Optional[str]=None,
                        failure_reasons:Optional[list[str]]=None)->KYCVerificationResponse:
        
        is_genuine=bool(len(failure_reasons or [])==0 and quality_passed 
                    and not ela_tampered and liveness_passed and active_liveness_passed and face_match_passed)
        final_status="APPROVED" if is_genuine else 'REJECTED'

        self._save_audit_log(
                        failure_reasons=failure_reasons or [],
                        verification_id=verification_id,
                        user_local_consent=user_local_consent,
                        aadhaar_consent_id=aadhaar_consent_id,
                        quality_passed=quality_passed,
                        ela_tampered=ela_tampered,
                        liveness_passed=liveness_passed,
                        liveness_score=liveness_score,
                        active_liveness_passed=active_liveness_passed,
                        frame_continuity_score=frame_continuity_score,
                        head_yaw_delta=head_yaw_delta,
                        face_match_passed=face_match_passed,
                        face_similarity_score=face_similarity_score,
                        masked_aadhaar_number=masked_aadhaar_number,
                        claimed_doc_type=claimed_doc_type,
                        scanned_doc_type=scanned_doc_type,
                        claimed_id_number=claimed_id_number,
                        scanned_id_number=scanned_id_number,
                        claimed_name=claimed_name,
                        fetched_name=fetched_name,
                        claimed_address=claimed_address,
                        fetched_address=fetched_address,
                        claimed_dob=claimed_dob,
                        fetched_dob=fetched_dob,
                        claimed_gender=claimed_gender,
                        fetched_gender=fetched_gender,
                        cci_identity_confirmed=cci_identity_confirmed,
                        cci_registered_name_match=cci_registered_name_match,
                        cci_registered_dob_match=cci_registered_dob_match,
                        cci_registry_id_status=cci_registry_id_status,
                        final_status=final_status,
                        db=db)
        return KYCVerificationResponse(
            failure_reasons=failure_reasons,
            is_genuine=is_genuine,
            verification_id=verification_id,
            user_local_consent=user_local_consent,
            quality_passed=quality_passed,
            ela_tampered=ela_tampered,
            liveness_passed=liveness_passed,
            liveness_score=liveness_score,
            active_liveness_passed=active_liveness_passed,
            frame_continuity_score=frame_continuity_score,
            head_yaw_delta=head_yaw_delta,
            face_match_passed=face_match_passed,
            face_similarity_score=face_similarity_score,
            masked_aadhaar_number=masked_aadhaar_number,
            claimed_doc_type=claimed_doc_type,
            scanned_doc_type=scanned_doc_type,
            claimed_id_number=claimed_id_number,
            scanned_id_number=scanned_id_number,
            claimed_name=claimed_name,
            fetched_name=fetched_name,
            claimed_address=claimed_address,
            fetched_address=fetched_address,
            claimed_dob=claimed_dob,
            fetched_dob=fetched_dob,
            claimed_gender=claimed_gender,
            fetched_gender=fetched_gender,
            cci_identity_confirmed=cci_identity_confirmed,
            cci_registered_name_match=cci_registered_name_match,
            cci_registered_dob_match=cci_registered_dob_match,
            cci_registry_id_status=cci_registry_id_status,
            final_status=final_status,
            processed_at=datetime.now(timezone.utc).isoformat(),
        )
    async def verify(self,
               user_local_consent:str,
               aadhaar_consent_id:str,
               doc_bytes:bytes,
               selfie_bytes:bytes,
               claimed_doc_type:str,
               claimed_id_number:str,
               claimed_name:str,
               claimed_dob:str,
               claimed_address:str,
               claimed_gender:str,
               aadhaar_number:Optional[str]=None,
               selfie_challenge_bytes:Optional[bytes]=None,
               doc_filename='document.jpg',
               db:Optional[Session]=None):
        
        verification_id=str(uuid.uuid4())
        masked_aadhaar_number=None
        scanned_doc_type=None
        scanned_id_number=None
        fetched_name=None
        fetched_dob=None
        fetched_gender=None
        fetched_address=None
        quality_passed=False
        ela_tampered=False
        liveness_passed=False
        liveness_score=0.0
        active_liveness_passed=False
        frame_continuity_score=0.0
        head_yaw_delta=0.0
        face_match_passed=False
        face_similarity_score=0.0
        cci_identity_confirmed=None
        cci_registered_name_match=None
        cci_registered_dob_match=None
        cci_registry_id_status=None
        final_status='REJECTED'
        
        failure_reasons=[]

        claimed_dob=self._parse_dob(claimed_dob).dob
        claimed_gender=self._normalize_gender(claimed_gender)
        #GATE 0
        if not aadhaar_consent_id or not aadhaar_consent_id.strip():
            raise ValueError
        if not claimed_name or not claimed_address:
            raise ValueError
        if type(claimed_dob)!=date:
            raise ValueError
        if claimed_gender not in ['M','F',"O"]:
            raise ValueError
        if (claimed_doc_type or "").strip().lower() not in ["aadhaar", "pancard"]:
            raise ValueError
        if user_local_consent is None:
            raise TypeError
        if (user_local_consent or "").strip().lower() not in ["allow", "reject"]:
            raise ValueError
        if user_local_consent.strip().lower()=='reject':
            failure_reasons.append(f"User REJECTED local consent ")
        if len(failure_reasons)>0:
            return self._build_response(
            failure_reasons=failure_reasons or [],
            verification_id=verification_id,
            user_local_consent=user_local_consent,
            aadhaar_consent_id=aadhaar_consent_id,
            quality_passed=quality_passed,
            ela_tampered=ela_tampered,
            liveness_passed=liveness_passed,
            liveness_score=liveness_score,
            active_liveness_passed=active_liveness_passed,
            frame_continuity_score=frame_continuity_score,
            head_yaw_delta=head_yaw_delta,
            face_match_passed=face_match_passed,
            face_similarity_score=face_similarity_score,
            masked_aadhaar_number=masked_aadhaar_number,
            claimed_doc_type=claimed_doc_type,
            scanned_doc_type=scanned_doc_type,
            claimed_id_number=claimed_id_number,
            scanned_id_number=scanned_id_number,
            claimed_name=claimed_name,
            fetched_name=fetched_name,
            claimed_address=claimed_address,
            fetched_address=fetched_address,
            claimed_dob=claimed_dob,
            fetched_dob=fetched_dob,
            claimed_gender=claimed_gender,
            fetched_gender=fetched_gender,
            cci_identity_confirmed=cci_identity_confirmed,
            cci_registered_name_match=cci_registered_name_match,
            cci_registered_dob_match=cci_registered_dob_match,
            cci_registry_id_status=cci_registry_id_status,
            final_status=final_status,
            db=db
            )
        






        #step 1 Document Quality-Test
        pre_gate_result,doc_image=screen_document(doc_bytes,doc_filename)
        if  not pre_gate_result.passed:
            for reason in pre_gate_result.failure_reasons:
                failure_reasons.append(reason)
        else:
            quality_passed=True
        
        
        if len(failure_reasons)>0:
            return self._build_response(
                failure_reasons=failure_reasons,
                verification_id=verification_id,
                user_local_consent=user_local_consent,
                aadhaar_consent_id=aadhaar_consent_id,
                quality_passed=quality_passed,
                ela_tampered=ela_tampered,
                liveness_passed=liveness_passed,
                liveness_score=liveness_score,
                active_liveness_passed=active_liveness_passed,
                frame_continuity_score=frame_continuity_score,
                head_yaw_delta=head_yaw_delta,
                face_match_passed=face_match_passed,
                face_similarity_score=face_similarity_score,
                masked_aadhaar_number=masked_aadhaar_number,
                claimed_doc_type=claimed_doc_type,
                scanned_doc_type=scanned_doc_type,
                claimed_id_number=claimed_id_number,
                scanned_id_number=scanned_id_number,
                claimed_name=claimed_name,
                fetched_name=fetched_name,
                claimed_address=claimed_address,
                fetched_address=fetched_address,
                claimed_dob=claimed_dob,
                fetched_dob=fetched_dob,
                claimed_gender=claimed_gender,
                fetched_gender=fetched_gender,
                cci_identity_confirmed=cci_identity_confirmed,
                cci_registered_name_match=cci_registered_name_match,
                cci_registered_dob_match=cci_registered_dob_match,
                cci_registry_id_status=cci_registry_id_status,
                final_status=final_status,
                db=db
            )

        #Step 2 Document Tampering Test
        ela_result=evaluate_tampering(doc_image,doc_type=claimed_doc_type)
        if ela_result.is_tampered:
            ela_tampered=True
            failure_reasons.append(f"Document shows signs of digital image tampering/splicing")

        if len(failure_reasons)>0:
            return self._build_response(
                failure_reasons=failure_reasons or [],
                verification_id=verification_id,
                user_local_consent=user_local_consent,
                aadhaar_consent_id=aadhaar_consent_id,
                quality_passed=quality_passed,
                ela_tampered=ela_tampered,
                liveness_passed=liveness_passed,
                liveness_score=liveness_score,
                active_liveness_passed=active_liveness_passed,
                frame_continuity_score=frame_continuity_score,
                head_yaw_delta=head_yaw_delta,
                face_match_passed=face_match_passed,
                face_similarity_score=face_similarity_score,
                masked_aadhaar_number=masked_aadhaar_number,
                claimed_doc_type=claimed_doc_type,
                scanned_doc_type=scanned_doc_type,
                claimed_id_number=claimed_id_number,
                scanned_id_number=scanned_id_number,
                claimed_name=claimed_name,
                fetched_name=fetched_name,
                claimed_address=claimed_address,
                fetched_address=fetched_address,
                claimed_dob=claimed_dob,
                fetched_dob=fetched_dob,
                claimed_gender=claimed_gender,
                fetched_gender=fetched_gender,
                cci_identity_confirmed=cci_identity_confirmed,
                cci_registered_name_match=cci_registered_name_match,
                cci_registered_dob_match=cci_registered_dob_match,
                cci_registry_id_status=cci_registry_id_status,
                final_status=final_status,
                db=db
            )

        #Step 3 Uploaded Document Classification Test
        classifier_result=self.classifier.predict(doc_image)
        scanned_doc_type = classifier_result.predicted_doc
        if not classifier_result.is_confident:
            failure_reasons.append(f"Document could not be confidently identified"
                                   "Please upload a clear, uncropped photo of a supported government ID (Aadhaar, PAN, or Voter ID).")
        elif classifier_result.predicted_doc.lower()!=claimed_doc_type.lower():
            failure_reasons.append(f"claimed Document type Does not match with scanned document")
            

        if len(failure_reasons)>0:
            return self._build_response(
                failure_reasons=failure_reasons or [],
                verification_id=verification_id,
                user_local_consent=user_local_consent,
                aadhaar_consent_id=aadhaar_consent_id,
                quality_passed=quality_passed,
                ela_tampered=ela_tampered,
                liveness_passed=liveness_passed,
                liveness_score=liveness_score,
                active_liveness_passed=active_liveness_passed,
                frame_continuity_score=frame_continuity_score,
                head_yaw_delta=head_yaw_delta,
                face_match_passed=face_match_passed,
                face_similarity_score=face_similarity_score,
                masked_aadhaar_number=masked_aadhaar_number,
                claimed_doc_type=claimed_doc_type,
                scanned_doc_type=scanned_doc_type,
                claimed_id_number=claimed_id_number,
                scanned_id_number=scanned_id_number,
                claimed_name=claimed_name,
                fetched_name=fetched_name,
                claimed_address=claimed_address,
                fetched_address=fetched_address,
                claimed_dob=claimed_dob,
                fetched_dob=fetched_dob,
                claimed_gender=claimed_gender,
                fetched_gender=fetched_gender,
                cci_identity_confirmed=cci_identity_confirmed,
                cci_registered_name_match=cci_registered_name_match,
                cci_registered_dob_match=cci_registered_dob_match,
                cci_registry_id_status=cci_registry_id_status,
                final_status=final_status,
                db=db
            )


        # Step 3 Scanned Document-id VS Claimed ID test
        ocr_result=self.ocr_engine.verify_document_id(doc_image,claimed_doc_type,claimed_id_number)
        scanned_id_number = ocr_result.extracted_id
        if not ocr_result.is_id_matched:
            for reasons in ocr_result.failure_reasons:
                failure_reasons.append(reasons)
            

        if len(failure_reasons)>0:
            return self._build_response(
                failure_reasons=failure_reasons or [],
                verification_id=verification_id,
                user_local_consent=user_local_consent,
                aadhaar_consent_id=aadhaar_consent_id,
                quality_passed=quality_passed,
                ela_tampered=ela_tampered,
                liveness_passed=liveness_passed,
                liveness_score=liveness_score,
                active_liveness_passed=active_liveness_passed,
                frame_continuity_score=frame_continuity_score,
                head_yaw_delta=head_yaw_delta,
                face_match_passed=face_match_passed,
                face_similarity_score=face_similarity_score,
                masked_aadhaar_number=masked_aadhaar_number,
                claimed_doc_type=claimed_doc_type,
                scanned_doc_type=scanned_doc_type,
                claimed_id_number=claimed_id_number,
                scanned_id_number=scanned_id_number,
                claimed_name=claimed_name,
                fetched_name=fetched_name,
                claimed_address=claimed_address,
                fetched_address=fetched_address,
                claimed_dob=claimed_dob,
                fetched_dob=fetched_dob,
                claimed_gender=claimed_gender,
                fetched_gender=fetched_gender,
                cci_identity_confirmed=cci_identity_confirmed,
                cci_registered_name_match=cci_registered_name_match,
                cci_registered_dob_match=cci_registered_dob_match,
                cci_registry_id_status=cci_registry_id_status,
                final_status=final_status,
                db=db
            )
        citizen_confirmation_res=await self.kyc_provider.confirm_citizen_identity(claimed_doc_type,claimed_id_number,claimed_name,claimed_dob)
        if not citizen_confirmation_res.is_valid:
            for f in citizen_confirmation_res.failure_reason:
                failure_reasons.append(f)

        cci_identity_confirmed=citizen_confirmation_res.is_valid
        cci_registered_name_match=citizen_confirmation_res.registered_name_match
        cci_registered_dob_match=citizen_confirmation_res.registered_dob_match
        cci_registry_id_status=citizen_confirmation_res.status
        
        if len(failure_reasons)>0:
            return self._build_response(
                failure_reasons=failure_reasons or [],
                verification_id=verification_id,
                user_local_consent=user_local_consent,
                aadhaar_consent_id=aadhaar_consent_id,
                quality_passed=quality_passed,
                ela_tampered=ela_tampered,
                liveness_passed=liveness_passed,
                liveness_score=liveness_score,
                active_liveness_passed=active_liveness_passed,
                frame_continuity_score=frame_continuity_score,
                head_yaw_delta=head_yaw_delta,
                face_match_passed=face_match_passed,
                face_similarity_score=face_similarity_score,
                masked_aadhaar_number=masked_aadhaar_number,
                claimed_doc_type=claimed_doc_type,
                scanned_doc_type=scanned_doc_type,
                claimed_id_number=claimed_id_number,
                scanned_id_number=scanned_id_number,
                claimed_name=claimed_name,
                fetched_name=fetched_name,
                claimed_address=claimed_address,
                fetched_address=fetched_address,
                claimed_dob=claimed_dob,
                fetched_dob=fetched_dob,
                claimed_gender=claimed_gender,
                fetched_gender=fetched_gender,
                cci_identity_confirmed=cci_identity_confirmed,
                cci_registered_name_match=cci_registered_name_match,
                cci_registered_dob_match=cci_registered_dob_match,
                cci_registry_id_status=cci_registry_id_status,
                final_status=final_status,
                db=db
            )
        
        
        aadhaar_consent_id=aadhaar_consent_id
        if settings.KYC_MODE.lower()=='mock':
            target_aadhaar=aadhaar_number or (claimed_id_number if claimed_doc_type.lower()=='aadhaar' else "")
            aadhaar_number_clean=target_aadhaar.replace(" ","").strip()
            citizen_record=await self.kyc_provider.fetch_citizen_record(consent_id=aadhaar_consent_id,aadhaar_number=aadhaar_number_clean)
        elif settings.KYC_MODE.lower()=='live':
            citizen_record=await self.kyc_provider.fetch_citizen_record(consent_id=aadhaar_consent_id)
        else:
            raise ValueError
        
        if not citizen_record.is_found:
            failure_reasons.append(citizen_record.failure_reason or f"Records not Found!")
            return self._build_response(
                failure_reasons=failure_reasons or [],
                verification_id=verification_id,
                user_local_consent=user_local_consent,
                aadhaar_consent_id=aadhaar_consent_id,
                quality_passed=quality_passed,
                ela_tampered=ela_tampered,
                liveness_passed=liveness_passed,
                liveness_score=liveness_score,
                active_liveness_passed=active_liveness_passed,
                frame_continuity_score=frame_continuity_score,
                head_yaw_delta=head_yaw_delta,
                face_match_passed=face_match_passed,
                face_similarity_score=face_similarity_score,
                masked_aadhaar_number=masked_aadhaar_number,
                claimed_doc_type=claimed_doc_type,
                scanned_doc_type=scanned_doc_type,
                claimed_id_number=claimed_id_number,
                scanned_id_number=scanned_id_number,
                claimed_name=claimed_name,
                fetched_name=fetched_name,
                claimed_address=claimed_address,
                fetched_address=fetched_address,
                claimed_dob=claimed_dob,
                fetched_dob=fetched_dob,
                claimed_gender=claimed_gender,
                fetched_gender=fetched_gender,
                cci_identity_confirmed=cci_identity_confirmed,
                cci_registered_name_match=cci_registered_name_match,
                cci_registered_dob_match=cci_registered_dob_match,
                cci_registry_id_status=cci_registry_id_status,
                final_status=final_status,
                db=db
            )
        
        fetched_name=citizen_record.full_name
        fetched_dob=self._parse_dob(citizen_record.dob).dob
        fetched_gender=citizen_record.gender
        fetched_address=citizen_record.address
        masked_aadhaar_number=citizen_record.masked_aadhaar_number
        demographics_failure_reasons=self.match_demographics(claimed_name,fetched_name,
                                                             claimed_dob,fetched_dob,
                                                             claimed_gender,fetched_gender,
                                                             claimed_address,fetched_address)
        if len(demographics_failure_reasons)>0:
            for f in demographics_failure_reasons:
                failure_reasons.append(f)
            if len(failure_reasons)>0:
                return self._build_response(
                failure_reasons=failure_reasons or [],
                verification_id=verification_id,
                user_local_consent=user_local_consent,
                aadhaar_consent_id=aadhaar_consent_id,
                quality_passed=quality_passed,
                ela_tampered=ela_tampered,
                liveness_passed=liveness_passed,
                liveness_score=liveness_score,
                active_liveness_passed=active_liveness_passed,
                frame_continuity_score=frame_continuity_score,
                head_yaw_delta=head_yaw_delta,
                face_match_passed=face_match_passed,
                face_similarity_score=face_similarity_score,
                masked_aadhaar_number=masked_aadhaar_number,
                claimed_doc_type=claimed_doc_type,
                scanned_doc_type=scanned_doc_type,
                claimed_id_number=claimed_id_number,
                scanned_id_number=scanned_id_number,
                claimed_name=claimed_name,
                fetched_name=fetched_name,
                claimed_address=claimed_address,
                fetched_address=fetched_address,
                claimed_dob=claimed_dob,
                fetched_dob=fetched_dob,
                claimed_gender=claimed_gender,
                fetched_gender=fetched_gender,
                cci_identity_confirmed=cci_identity_confirmed,
                cci_registered_name_match=cci_registered_name_match,
                cci_registered_dob_match=cci_registered_dob_match,
                cci_registry_id_status=cci_registry_id_status,
                final_status=final_status,
                db=db
            )
        if claimed_doc_type.lower()=='aadhaar':
           if not masked_aadhaar_number or  not claimed_id_number.replace(" ","")[-4:]== masked_aadhaar_number[-4:]:
               failure_reasons.append(f"Claimed Aadhaar number does not match with Aadhaar number in registry")
        if len(failure_reasons)>0:
            return self._build_response(
            failure_reasons=failure_reasons or [],
            verification_id=verification_id,
            user_local_consent=user_local_consent,
            aadhaar_consent_id=aadhaar_consent_id,
            quality_passed=quality_passed,
            ela_tampered=ela_tampered,
            liveness_passed=liveness_passed,
            liveness_score=liveness_score,
            active_liveness_passed=active_liveness_passed,
            frame_continuity_score=frame_continuity_score,
            head_yaw_delta=head_yaw_delta,
            face_match_passed=face_match_passed,
            face_similarity_score=face_similarity_score,
            masked_aadhaar_number=masked_aadhaar_number,
            claimed_doc_type=claimed_doc_type,
            scanned_doc_type=scanned_doc_type,
            claimed_id_number=claimed_id_number,
            scanned_id_number=scanned_id_number,
            claimed_name=claimed_name,
            fetched_name=fetched_name,
            claimed_address=claimed_address,
            fetched_address=fetched_address,
            claimed_dob=claimed_dob,
            fetched_dob=fetched_dob,
            claimed_gender=claimed_gender,
            fetched_gender=fetched_gender,
            cci_identity_confirmed=cci_identity_confirmed,
            cci_registered_name_match=cci_registered_name_match,
            cci_registered_dob_match=cci_registered_dob_match,
            cci_registry_id_status=cci_registry_id_status,
            final_status=final_status,
            db=db
            )
                
        selfie_image=self._decode_image(selfie_bytes)
        challenge_image=self._decode_image(selfie_challenge_bytes) if selfie_challenge_bytes else None
        if selfie_image is None or challenge_image is None:
            failure_reasons.append(f"Invalid [Selfie Image]! or [Challenge Image]!")
        if len(failure_reasons)>0:
            return self._build_response(
            failure_reasons=failure_reasons or [],
            verification_id=verification_id,
            user_local_consent=user_local_consent,
            aadhaar_consent_id=aadhaar_consent_id,
            quality_passed=quality_passed,
            ela_tampered=ela_tampered,
            liveness_passed=liveness_passed,
            liveness_score=liveness_score,
            active_liveness_passed=active_liveness_passed,
            frame_continuity_score=frame_continuity_score,
            head_yaw_delta=head_yaw_delta,
            face_match_passed=face_match_passed,
            face_similarity_score=face_similarity_score,
            masked_aadhaar_number=masked_aadhaar_number,
            claimed_doc_type=claimed_doc_type,
            scanned_doc_type=scanned_doc_type,
            claimed_id_number=claimed_id_number,
            scanned_id_number=scanned_id_number,
            claimed_name=claimed_name,
            fetched_name=fetched_name,
            claimed_address=claimed_address,
            fetched_address=fetched_address,
            claimed_dob=claimed_dob,
            fetched_dob=fetched_dob,
            claimed_gender=claimed_gender,
            fetched_gender=fetched_gender,
            cci_identity_confirmed=cci_identity_confirmed,
            cci_registered_name_match=cci_registered_name_match,
            cci_registered_dob_match=cci_registered_dob_match,
            cci_registry_id_status=cci_registry_id_status,
            final_status=final_status,
            db=db
            )
        
        face_match_result=self.face_matcher.verify_face(selfie_image,citizen_record.face_image,challenge_image)
        liveness_passed=face_match_result.liveness_passed
        liveness_score=face_match_result.liveness_score
        if not liveness_passed:
            for reason in face_match_result.failure_reasons:
                failure_reasons.append(reason)
        if len(failure_reasons)>0:
            return self._build_response(
                failure_reasons=failure_reasons or [],
                verification_id=verification_id,
                user_local_consent=user_local_consent,
                aadhaar_consent_id=aadhaar_consent_id,
                quality_passed=quality_passed,
                ela_tampered=ela_tampered,
                liveness_passed=liveness_passed,
                liveness_score=liveness_score,
                active_liveness_passed=active_liveness_passed,
                frame_continuity_score=frame_continuity_score,
                head_yaw_delta=head_yaw_delta,
                face_match_passed=face_match_passed,
                face_similarity_score=face_similarity_score,
                masked_aadhaar_number=masked_aadhaar_number,
                claimed_doc_type=claimed_doc_type,
                scanned_doc_type=scanned_doc_type,
                claimed_id_number=claimed_id_number,
                scanned_id_number=scanned_id_number,
                claimed_name=claimed_name,
                fetched_name=fetched_name,
                claimed_address=claimed_address,
                fetched_address=fetched_address,
                claimed_dob=claimed_dob,
                fetched_dob=fetched_dob,
                claimed_gender=claimed_gender,
                fetched_gender=fetched_gender,
                cci_identity_confirmed=cci_identity_confirmed,
                cci_registered_name_match=cci_registered_name_match,
                cci_registered_dob_match=cci_registered_dob_match,
                cci_registry_id_status=cci_registry_id_status,
                final_status=final_status,
                db=db
            )

        active_liveness_passed=face_match_result.active_liveness_passed
        frame_continuity_score=face_match_result.frame_continuity_score
        head_yaw_delta=face_match_result.head_yaw_delta
        if not active_liveness_passed:
            for reason in face_match_result.failure_reasons:
                failure_reasons.append(reason)
        if len(failure_reasons)>0:
            return self._build_response(
                failure_reasons=failure_reasons or [],
                verification_id=verification_id,
                user_local_consent=user_local_consent,
                aadhaar_consent_id=aadhaar_consent_id,
                quality_passed=quality_passed,
                ela_tampered=ela_tampered,
                liveness_passed=liveness_passed,
                liveness_score=liveness_score,
                active_liveness_passed=active_liveness_passed,
                frame_continuity_score=frame_continuity_score,
                head_yaw_delta=head_yaw_delta,
                face_match_passed=face_match_passed,
                face_similarity_score=face_similarity_score,
                masked_aadhaar_number=masked_aadhaar_number,
                claimed_doc_type=claimed_doc_type,
                scanned_doc_type=scanned_doc_type,
                claimed_id_number=claimed_id_number,
                scanned_id_number=scanned_id_number,
                claimed_name=claimed_name,
                fetched_name=fetched_name,
                claimed_address=claimed_address,
                fetched_address=fetched_address,
                claimed_dob=claimed_dob,
                fetched_dob=fetched_dob,
                claimed_gender=claimed_gender,
                fetched_gender=fetched_gender,
                cci_identity_confirmed=cci_identity_confirmed,
                cci_registered_name_match=cci_registered_name_match,
                cci_registered_dob_match=cci_registered_dob_match,
                cci_registry_id_status=cci_registry_id_status,
                final_status=final_status,
                db=db
            )
        
        face_match_passed=face_match_result.is_matched
        face_similarity_score=face_match_result.similarity_score
        if not face_match_passed:
            for reason in face_match_result.failure_reasons:
                failure_reasons.append(reason)
            
        if len(failure_reasons)>0:
            return self._build_response(
                failure_reasons=failure_reasons or [],
                verification_id=verification_id,
                user_local_consent=user_local_consent,
                aadhaar_consent_id=aadhaar_consent_id,
                quality_passed=quality_passed,
                ela_tampered=ela_tampered,
                liveness_passed=liveness_passed,
                liveness_score=liveness_score,
                active_liveness_passed=active_liveness_passed,
                frame_continuity_score=frame_continuity_score,
                head_yaw_delta=head_yaw_delta,
                face_match_passed=face_match_passed,
                face_similarity_score=face_similarity_score,
                masked_aadhaar_number=masked_aadhaar_number,
                claimed_doc_type=claimed_doc_type,
                scanned_doc_type=scanned_doc_type,
                claimed_id_number=claimed_id_number,
                scanned_id_number=scanned_id_number,
                claimed_name=claimed_name,
                fetched_name=fetched_name,
                claimed_address=claimed_address,
                fetched_address=fetched_address,
                claimed_dob=claimed_dob,
                fetched_dob=fetched_dob,
                claimed_gender=claimed_gender,
                fetched_gender=fetched_gender,
                cci_identity_confirmed=cci_identity_confirmed,
                cci_registered_name_match=cci_registered_name_match,
                cci_registered_dob_match=cci_registered_dob_match,
                cci_registry_id_status=cci_registry_id_status,
                final_status=final_status,
                db=db
            )
        return self._build_response(
            failure_reasons=failure_reasons or [],
            verification_id=verification_id,
            user_local_consent=user_local_consent,
            aadhaar_consent_id=aadhaar_consent_id,
            quality_passed=quality_passed,
            ela_tampered=ela_tampered,
            liveness_passed=liveness_passed,
            liveness_score=liveness_score,
            active_liveness_passed=active_liveness_passed,
            frame_continuity_score=frame_continuity_score,
            head_yaw_delta=head_yaw_delta,
            face_match_passed=face_match_passed,
            face_similarity_score=face_similarity_score,
            masked_aadhaar_number=masked_aadhaar_number,
            claimed_doc_type=claimed_doc_type,
            scanned_doc_type=scanned_doc_type,
            claimed_id_number=claimed_id_number,
            scanned_id_number=scanned_id_number,
            claimed_name=claimed_name,
            fetched_name=fetched_name,
            claimed_address=claimed_address,
            fetched_address=fetched_address,
            claimed_dob=claimed_dob,
            fetched_dob=fetched_dob,
            claimed_gender=claimed_gender,
            fetched_gender=fetched_gender,
            cci_identity_confirmed=cci_identity_confirmed,
            cci_registered_name_match=cci_registered_name_match,
            cci_registered_dob_match=cci_registered_dob_match,
            cci_registry_id_status=cci_registry_id_status,
            final_status=final_status,
            db=db
        )
