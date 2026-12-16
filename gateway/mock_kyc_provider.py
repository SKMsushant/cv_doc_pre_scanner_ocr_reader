import json
from pathlib import Path
from typing import Optional,Dict,Any
import cv2
import numpy as np
from redis import asyncio as aioredis
from datetime import datetime,timezone,date
import time
import uuid
from rapidfuzz import fuzz



from config.settings import settings
from gateway.base import KYCProviderInterface
from gateway.schemas import KYCRecord,IdentiyConfirmationResult,GetAccessToken,GetConsentResult


mock_client_redis=aioredis.from_url(
    getattr(settings,'REDIS_URL',"redis://localhost:6379/0"),
    decode_responses=True,
    socket_connect_timeout=0.5,
)


#mock accesstoken for all pipeline testing

class MockKYCProvider(KYCProviderInterface):
    
    def __init__(self,records_path:Optional[Path]=None,photo_dir:Optional[Path]=None):

        base_data_dir=settings.BASEDIR/'data'/'mock_kyc'
        self.records_path=records_path or (base_data_dir/'records.json')
        self.photos_dir=photo_dir or (base_data_dir/'official_photos')
        self._database:Dict[str,Dict[str,Any]]=self._load_records()
        self._consents:Dict[str,bool]={}


    def _load_records(self)->Dict[str,Dict[str,Any]]:
        if not self.records_path.exists():
            return {}
        try:
            with open(self.records_path,'r',encoding='utf-8') as f:
                return json.load(f)

        except Exception:
            return {}

    _TOKEN_CACHE:Dict[str,Any]={'token':None,'expires_at':0.0}
    async def get_cached_access_token(self)->GetAccessToken:
        
        now=time.time()
        cache_key=f"mock:access_token:_mock_token_"

        try:
            cached_token=await mock_client_redis.get(cache_key)
            print(f"cached Token : {cached_token}")
            if cached_token:
                return GetAccessToken(
                    access_token=cached_token
                )
        except Exception:
            if self._TOKEN_CACHE['token'] and now< self._TOKEN_CACHE['expires_at']:
                return GetAccessToken(
                                    access_token=self._TOKEN_CACHE['token']
                                )
        try:
            mock_token=f"mock_token_{uuid.uuid4()}"
      
        except Exception as exc:
            return GetAccessToken(
                failure_reason=str(exc)
            )
        
        token=mock_token
        print(f"generated_token : {token}")
        try:
            await mock_client_redis.set(cache_key,token,ex=82800)     
        except Exception:    
            self._TOKEN_CACHE['token']=token
            self._TOKEN_CACHE['expires_at']= now+82800
        return GetAccessToken(
                            access_token=token
                        )

    async def confirm_citizen_identity(self,doc_type:str,id_number:str,claimed_name:str,claimed_dob:date)->IdentiyConfirmationResult:
        clean_id=id_number.replace(" ","").strip().upper()
        doc_type = (doc_type or "").strip().lower()

        is_valid=True
        failure_reasons=[]
        status='INACTIVE'
        record_data=self._database.get(clean_id)
        if not record_data:
            is_valid=False
            failure_reasons.append(f"{clean_id} not found on mock data")
            return IdentiyConfirmationResult(
                is_valid=is_valid,
                doc_type=doc_type,
                id_number=clean_id,
                status=status,
                failure_reason=failure_reasons
        )
        if not record_data.get('doc_type').lower()==doc_type.lower():
            is_valid=False
            failure_reasons.append(f'Document type does not match')
            return IdentiyConfirmationResult(
                is_valid=is_valid,
                doc_type=doc_type,
                id_number=clean_id,
                status=status,
                failure_reason=failure_reasons
        )
        record_dob=datetime.strptime(record_data.get('dob'),'%d/%m/%Y').date()
        name_match=fuzz.token_sort_ratio((claimed_name or '').lower(),(record_data.get('full_name') or "").lower())>=settings.FUZZY_MATCH_THRESHOLD
        dob_match=claimed_dob==record_dob
        is_valid=name_match and dob_match
        if not is_valid:
            failure_reasons.append(f"Claimed Name/DOB Does not match with Registry")
            return IdentiyConfirmationResult(
                is_valid=is_valid,
                doc_type=doc_type,
                id_number=clean_id,
                registered_name_match=name_match,
                registered_dob_match=dob_match,
                status=status,
                failure_reason=failure_reasons
                )
        status=record_data.get('status')
        return IdentiyConfirmationResult(
                is_valid=is_valid,
                doc_type=record_data.get('doc_type'),
                id_number=record_data.get('id_number'),
                registered_name_match=name_match,
                registered_dob_match=dob_match,
                status=status
                )
        

    _CONSENT_CACHE:Dict[str,Any]={'consent_id':None,'exp':0.0}
    async def initiate_digilocker_consent(self,
                                        consent,
                                        api_key:Optional[str]=None,
                                        api_secret: Optional[str]=None,
                                        redirect_url: Optional[str]=None,
                                        doc_types: Optional[list[str]] =None,
                                        is_prod:bool = False)->GetConsentResult:
            now=time.time()
            user_local_consent=True if consent=='allow' else False
            user_local_consent_created_at=datetime.now(timezone.utc)
            if user_local_consent==False:
                return GetConsentResult(
                    user_local_consent_given=user_local_consent,
                    user_local_consent_created_at=user_local_consent_created_at,
                    failure_reason=f"User does not consented locally"
                )
            
            token_result=await self.get_cached_access_token()
            if not token_result.access_token:
                return GetConsentResult(
                        user_local_consent_given=user_local_consent,
                        user_local_consent_created_at=user_local_consent_created_at,
                        failure_reason=f"access token not available in cache {token_result.failure_reason}"
                    )
            
            consent_cache_key=f"mock:consent_id:_mock_consent_id_"
                
            try:
                cached_consent_id=await mock_client_redis.get(consent_cache_key)
                if cached_consent_id:
                    return GetConsentResult(
                            user_local_consent_given=user_local_consent,
                            user_local_consent_created_at=user_local_consent_created_at,
                            consent_id=cached_consent_id
                        )
            except Exception:
                if self._CONSENT_CACHE['consent_id'] and now<self._CONSENT_CACHE['exp']:
                    return GetConsentResult(
                        user_local_consent_given=user_local_consent,
                        user_local_consent_created_at=user_local_consent_created_at,
                        consent_id=self._CONSENT_CACHE['consent_id']
                    )
            try:
                mock_consent_id=f"mock_consent_{uuid.uuid4()}"
            except Exception as exc:
                return GetConsentResult(
                    user_local_consent_given=user_local_consent,
                    user_local_consent_created_at=user_local_consent_created_at,
                    failure_reason=f"{str(exc)}"
                )
            mock_consent_id=mock_consent_id
            print(f"generated mock consent_id {mock_consent_id}")
            try:
                await mock_client_redis.set(consent_cache_key,mock_consent_id,ex=3600)
            except Exception as exc:
                self._CONSENT_CACHE['consent_id']=mock_consent_id
                self._CONSENT_CACHE['exp']=now+3600
            return GetConsentResult(
                user_local_consent_given=user_local_consent,
                user_local_consent_created_at=user_local_consent_created_at,
                consent_id=mock_consent_id
            )

    async def fetch_citizen_record(self,
                                consent_id:str,
                                api_key:Optional[str]=None,
                                api_secret:Optional[str]=None,
                                aadhaar_number:Optional[str]=None,
                                is_prod:Optional[str]=None)->KYCRecord:
            
            if not aadhaar_number:
                return KYCRecord(
                    is_found=False,
                    doc_type='aadhaar',
                    failure_reason=f"corrupted aadhaar number"
                )
            aadhaar_number=aadhaar_number.replace(" ",'').strip()
            if not aadhaar_number.isnumeric() or len(aadhaar_number)!=12:
                return KYCRecord(
                    is_found=False,
                    doc_type='aadhaar',
                    failure_reason=f"invalid aadhaar number"
                )
            consent_id=consent_id
            
            token_result=await self.get_cached_access_token()
            if not token_result.access_token:
                return KYCRecord(
                    is_found=False,
                    doc_type='aadhaar',
                    failure_reason=f"access token not available {token_result.failure_reason}"
                )
            stored_consent=None
            try:
                stored_consent=await mock_client_redis.get("mock:consent_id:_mock_consent_id_")
            except Exception as exc:
                try:
                    if self._CONSENT_CACHE['consent_id'] and time.time() < self._CONSENT_CACHE['exp']:
                        stored_consent=self._CONSENT_CACHE['consent_id']
                except Exception as exc:
                    return KYCRecord(
                    is_found=False,
                    doc_type='aadhaar',
                    failure_reason=f"{str(exc)}"
                )
            if consent_id!=stored_consent:
                return KYCRecord(
                    is_found=False,
                    doc_type='aadhaar',
                    failure_reason='Incorrect consent id provided'
                )
            record_data=self._database.get(aadhaar_number)
            if not record_data:
                return KYCRecord(
                    is_found=False,
                    doc_type='aadhaar',
                    failure_reason=f"Record Data is corrupted"
                )

            doc_type='aadhaar'
            full_name=record_data.get('full_name')
            dob=record_data.get('dob')
            gender=record_data.get('gender')
            address=record_data.get('address')
            status=record_data.get('status','ACTIVE')
            photo_file_name=record_data.get('photo_filename')

            face_image=None
            if photo_file_name:
                photo_path=self.photos_dir/photo_file_name
                if not photo_path.exists():
                    if photo_path.with_suffix('.jpeg').exists():
                        photo_path=photo_path.with_suffix('.jpeg')
                    elif photo_path.with_suffix('.jpg').exists():
                        photo_path=photo_path.with_suffix('.jpg')
                    elif photo_path.with_suffix('.png').exists():
                        photo_path=photo_path.with_suffix('.png')
                face_image=cv2.imread(str(photo_path)) if photo_path.exists() else None

            return KYCRecord(
            is_found=True,
            doc_type=doc_type,
            masked_aadhaar_number=f"xxxxxxxx{aadhaar_number[-4:]}",
            full_name=full_name,
            dob=dob,
            gender=gender,
            address=address,
            status=status,
            face_image=face_image
        )