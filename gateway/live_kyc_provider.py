import base64
import json
import numpy as np
import httpx
from typing import Optional,Dict,Any
import cv2
from datetime import datetime,timezone,date
import time
import redis.asyncio as aioredis
import xml.etree.ElementTree as ET

from config.settings import settings
from gateway.base import KYCProviderInterface
from gateway.schemas import KYCRecord,IdentiyConfirmationResult,GetConsentResult,GetAccessToken


client_redis=aioredis.from_url(
    getattr(settings,'REDIS_URL',"redis://localhost:6379/0"),
    decode_responses=True,
    socket_connect_timeout=0.5,
)


class LiveKYCProvider(KYCProviderInterface):

    def __init__(self,
                 pan_api_key:str="",
                 pan_base_url:str="",
                 aadhaar_api_key:str="",
                 aadhaar_base_url:str="",
                 digilocker_base_url:str='',
                 api_key:str="",
                 api_secret:str="",
                 redirect_url:str="",
                 is_prod:str=''):
        self.pan_api_key=pan_api_key or getattr(settings,'PAN_KYC_API_KEY',"")
        self.pan_base_url=pan_base_url or getattr(settings,"PAN_KYC_BASE_URL","")
        self.aadhaar_api_key=aadhaar_api_key or getattr(settings,'AADHAAR_KYC_API_KEY',"")
        self.aadhaar_base_url=aadhaar_base_url or getattr(settings,"AADHAAR_KYC_BASE_URL","")
        self.digilocker_base_url=digilocker_base_url or getattr(settings,'DIGILOCKER_BASE_URL',"")
        self.api_key=api_key or getattr(settings,'API_KEY','')
        self.api_secret=api_secret or getattr(settings,"API_SECRET_KEY","")
        self.redirect_url=redirect_url or getattr(settings,'REDIRECT_URL',"")

    _TOKEN_CACHE:Dict[str,Any]={'token':None,'expires_at':0.0}
    async def get_cached_access_token(self,
                                      client:Optional[httpx.AsyncClient]=None,
                                      api_key:Optional[str]=None,
                                      api_secret:Optional[str]=None,
                                      base_url:Optional[str]=None)->GetAccessToken:
        now=time.time()
        api_key = api_key or self.api_key
        api_secret = api_secret or self.api_secret
        base_url=base_url or self.digilocker_base_url
        if not api_key or not api_secret:
            return GetAccessToken(
                failure_reason="API Not Configured"
            )
        
        cache_key=f"sandbox:access_token:_{api_key[-6:]}"

        try:
            cached_token=await client_redis.get(cache_key)
            if cached_token:
                return GetAccessToken(
                    access_token=cached_token
                )
        except Exception:
            if self._TOKEN_CACHE['token'] and now< self._TOKEN_CACHE['expires_at']:
                return GetAccessToken(
                                    access_token=self._TOKEN_CACHE['token']
                                )
        auth_headers={
            'accept':'application/json',
            'x-api-key':api_key,
            'x-api-secret':api_secret,
            'x-api-version':'1.0.0',
        }
        try:
            response=await client.post(
                f"{base_url}/authenticate",
                headers=auth_headers,
            )
            response.raise_for_status()
        except (httpx.HTTPStatusError) as exc:
            return GetAccessToken(
                failure_reason=f"failed to reach {exc.request.url} for access token {exc.response.status_code}: {exc.response.text}"
            )
        except (httpx.RequestError) as exc:
            return GetAccessToken(
                failure_reason=f"failed to reach {exc.request.url}"
            )
        token=response.json()['data']['access_token']
        try:
            await client_redis.set(cache_key,token,ex=82800)
        except Exception:    
            self._TOKEN_CACHE['token']=token
            self._TOKEN_CACHE['expires_at']= now+82800
        return GetAccessToken(
                            access_token=token
                        )

    async def confirm_citizen_identity(self,doc_type:str,id_number:str,claimed_name:str,claimed_dob:date)->IdentiyConfirmationResult:
        clean_id=id_number.replace(" ","").strip().upper()
        doc_type = (doc_type or "").strip().lower()

        is_valid=False
        failure_reasons=[]
        status="INACTIVE"
        if doc_type=='pancard':
            if not self.api_key:
                failure_reasons.append(f"Live KYC API key not configured")
                return IdentiyConfirmationResult(
                    is_valid=is_valid,
                    doc_type=doc_type,
                    id_number=clean_id,
                    failure_reason=failure_reasons
                )
            async with httpx.AsyncClient(timeout=20.0) as client:
                token_result=await self.get_cached_access_token(client=client,
                                                    api_key=self.api_key,
                                                    api_secret=self.api_secret,
                                                    base_url=self.digilocker_base_url)
                if not token_result.access_token:
                    failure_reasons.append(f"Unable to get the access token")
                    return IdentiyConfirmationResult(
                        is_valid=is_valid,
                        doc_type=doc_type,
                        id_number=clean_id,
                        status=status,
                        failure_reason=failure_reasons
                    )
                session_headers={
                    'accept':'application/json',
                    'x-api-key':self.api_key,
                    "x-api-version":'1.0.0',
                    'Authorization':token_result.access_token,
                    'Content-Type':'application/json'
                }
                '''headers={
                    "Authorization":f"Bearer {self.pan_api_key}",
                    "content-Type":"application/json"
                }'''
                request_payload={
                    '@entity':settings.PAN_REQUEST_ENTITY,
                    'pan':clean_id,
                    "name_as_per_pan":claimed_name,
                    "date_of_birth":claimed_dob.strftime("%d/%m/%Y"),
                    "consent":'y',
                    'reason':"KYC verification"

                }
                try:
                    
                    response=await client.post(f"{self.digilocker_base_url}/kyc/pan/verify",json=request_payload,headers=session_headers)
                    if response.status_code!=200:
                        failure_reasons.append(f"Gateway returned status {response.status_code}:{response.text}")
                        return IdentiyConfirmationResult(
                            is_valid=is_valid,
                            doc_type=doc_type,
                            id_number=clean_id,
                            status=status,
                            failure_reason=failure_reasons
                        )
                    data=response.json().get('data',{})
                    valid_status=data.get('status')=='valid'
                    name_match=data.get('name_as_per_pan_match')
                    dob_match=data.get('date_of_birth_match')
                    is_valid=valid_status and bool(name_match) and bool(dob_match)
                    if not is_valid:
                        failure_reasons.append(f"Name/DOB does not match with Registry")
                        return IdentiyConfirmationResult(
                            is_valid=is_valid,
                            doc_type=doc_type,
                            id_number=clean_id,
                            status=status,
                            registered_name_match=bool(name_match) if name_match is not None else None,
                            registered_dob_match=bool(dob_match) if dob_match is not None else None,
                            failure_reason=failure_reasons
                        )
                    status='ACTIVE'
                    return IdentiyConfirmationResult(
                            is_valid=is_valid,
                            doc_type=doc_type,
                            id_number=clean_id,
                            status=status,
                            registered_name_match=name_match,
                            registered_dob_match=dob_match,
                            failure_reason=failure_reasons
                        )
                except Exception as exc:
                    return IdentiyConfirmationResult(
                        is_valid=is_valid,
                        doc_type=doc_type,
                        id_number=clean_id,
                        status=status,
                        failure_reason=[f"Network error contacting KYC gateway: {str(exc)}"]
                    )
        if doc_type=='aadhaar':
            if len(clean_id)!=12 or not clean_id.isnumeric():
                failure_reasons.append(f'Invalid Aadhaar Number')
                return IdentiyConfirmationResult(
                    is_valid=False,
                    doc_type=doc_type,
                    id_number=clean_id,
                    status=status,
                    failure_reason=failure_reasons
                )
            status='ACTIVE'
            return IdentiyConfirmationResult(
                    is_valid=True,
                    doc_type=doc_type,
                    id_number=clean_id,
                    status=status
                )

    async def initiate_digilocker_consent(self,
                                          consent,
                                          api_key:Optional[str]=None,
                                          api_secret: Optional[str]=None,
                                          redirect_url: Optional[str]=None,
                                          doc_types: Optional[list[str]] =None,
                                          is_prod:bool = False
                                          )->GetConsentResult:
        api_key = api_key or self.api_key
        api_secret = api_secret or self.api_secret
        doc_types=doc_types or ['aadhaar']
        redirect_url=redirect_url or self.redirect_url
        
        #user local consent 
        user_local_consent=True if consent=='allow' else False
        user_local_consent_created_at=datetime.now(timezone.utc)
        if user_local_consent==False:
            return GetConsentResult(
                user_local_consent_given=user_local_consent,
                user_local_consent_created_at=user_local_consent_created_at,
                failure_reason="User Consent Rejected"
            )
        base_url=self.digilocker_base_url or getattr(settings,'DIGILOCKER_BASE_URL',"")
        session_endpoint=f"{base_url}/kyc/digilocker/sessions/init"
        try:
            async with httpx.AsyncClient(timeout=20.0) as client:
                token_result=await self.get_cached_access_token(client=client,
                                                    api_key=api_key,
                                                    api_secret=api_secret,
                                                    base_url=base_url)
                if not token_result.access_token:
                    return GetConsentResult(
                        user_local_consent_given=user_local_consent,
                        user_local_consent_created_at=user_local_consent_created_at,
                        failure_reason=token_result.failure_reason
                    )
                session_headers={
                    'accept':'application/json',
                    'x-api-key':api_key,
                    "x-api-version":'1.0.0',
                    'Authorization':token_result.access_token,
                    'Content-Type':'application/json'
                }
                session_json={
                    "@entity":getattr(settings,'DIGILOCKER_SESSION_PAYLOAD_ENTITY',""),
                    'flow':'signin',
                    "redirect_url":redirect_url,
                    'doc_types':doc_types,
                    'consent_expiry': int((time.time() + 7200) * 1000),
                    'options':{
                        'verification_method':["aadhaar"],
                        'pinless':True,
                        'usernameless':True
                    }
                }
                session_response=await client.post(url=session_endpoint,headers=session_headers,json=session_json)
                session_response.raise_for_status()
                data=session_response.json().get('data',{})

                consent_id=data.get('session_id')
                authorization_url=data.get('authorization_url')
        except httpx.HTTPStatusError as exc:
            return GetConsentResult(
                user_local_consent_given=user_local_consent,
                user_local_consent_created_at=user_local_consent_created_at,
                failure_reason=f"Failed to connect to Registry server {exc.response.status_code}:{exc.response.text}"
            )
        except httpx.RequestError as exc:
            return GetConsentResult(
                user_local_consent_given=user_local_consent,
                user_local_consent_created_at=user_local_consent_created_at,
                failure_reason=f"Failed to connect to Registry server {exc.request.url}"
            )
        return GetConsentResult(
            user_local_consent_given=user_local_consent,
            user_local_consent_created_at=user_local_consent_created_at,
            consent_id=consent_id,
            authorization_url=authorization_url
        )
    async def get_consent_status(self,consent_id:str)->str:
        async with httpx.AsyncClient(timeout=20.0) as client:
            token_res=await self.get_cached_access_token(client=client)
            if not token_res.access_token:
                return "error"
            headers={
                'accept':"application/json",
                "x-api-key":self.api_key,
                "Authorization":token_res.access_token,
                "x-api-version":"1.0.0"
            }
            try:
                res=await client.get(f"{self.digilocker_base_url}/kyc/digilocker/sessions/{consent_id}/status",headers=headers)
                res.raise_for_status()
            except (httpx.HTTPStatusError) as exc:
                return f"Error: \n {exc.response.status_code}|{exc.response.text}"
            except (httpx.RequestError) as exc:
                return f"Error \n {exc}"
            if res.status_code!=200:
                return "Unknown"
            return res.json().get("data",{}).get("status","Unknown")
    
    async def fetch_citizen_record(self,
                                   consent_id:str,
                                   api_key:Optional[str]=None,
                                   api_secret:Optional[str]=None,
                                   is_prod:Optional[str]=None)->KYCRecord:
        api_key = api_key or self.api_key
        api_secret = api_secret or self.api_secret
        base_url=self.digilocker_base_url or getattr(settings,"DIGILOCKER_BASE_URL","")
        async with httpx.AsyncClient(timeout=20.0) as client:
            try:
                token_result = await self.get_cached_access_token(
                    client=client,
                    api_key=api_key,
                    api_secret=api_secret,
                    base_url=base_url
                )
            except Exception:
                return KYCRecord(
                    is_found=False,
                    doc_type='aadhaar',
                    failure_reason=f"Registry Not Reachable"
                )
            if not token_result.access_token:
                return KYCRecord(
                    is_found=False,
                    doc_type='aadhaar',
                    failure_reason=token_result.failure_reason
                )   
            sandbox_headers={
                'accept':'application/json',
                "x-api-key":api_key,
                'Authorization':token_result.access_token,
                'x-api-version':'1.0.0',
                'Content-Type':'application/json'
            }
            
            
            status=await self.get_consent_status(consent_id=consent_id)
            if status=='created':
                return KYCRecord(
                    is_found=False,
                    doc_type='aadhaar',
                    failure_reason=f"Digilocker Consent Not completed {status}"
                )
            if status!='succeeded':
                return KYCRecord(
                    is_found=False,
                    doc_type='aadhaar',
                    failure_reason=f"Digilocker Consent status :{status}"
                )
            if status=='succeeded':
                try:
                    data_response=await client.get(url=f"{base_url}/kyc/digilocker/sessions/{consent_id}/documents/aadhaar",headers=sandbox_headers)
                    data_response.raise_for_status()
                except (httpx.HTTPStatusError) as exc:
                    return KYCRecord(
                        is_found=False,
                        doc_type='aadhaar',
                        failure_reason=f"could not find the aadhaar data | status {exc.response.status_code}:{exc.response.text}"
                    )
                except (httpx.RequestError) as exc:
                    return KYCRecord(
                        is_found=False,
                        doc_type='aadhaar',
                        failure_reason=f"could not find the aadhaar data  on {exc.request.url}"
                    )

                aadhaar_data=data_response.json()
                print(aadhaar_data)
                files=aadhaar_data.get('data',{}).get('files',[])

                if not files or not files[0].get('url'):
                    return KYCRecord(
                        is_found=False,
                        doc_type='aadhaar',
                        failure_reason="No Aadhaar XML returned by DigiLocker."
                    )
                
                xml_url=files[0]['url']
            
                if not xml_url:
                    return KYCRecord(
                        is_found=False,
                        doc_type='aadhaar',
                        failure_reason=f"url {xml_url} is corrupted"
                    )
                
                try:
                    xml_response=await client.get(xml_url)
                    xml_response.raise_for_status()
                except httpx.HTTPStatusError as exc:
                    return KYCRecord(
                        is_found=False,
                        doc_type='aadhaar',
                        failure_reason=f"could not reach to xml file {exc.response.status_code}:{exc.response.text}"
                    )
                except httpx.RequestError as exc:
                    return KYCRecord(
                        is_found=False,
                        doc_type='aadhaar',
                        failure_reason=f"could not reach to xml file at {exc.request.url}"
                    )
                try:                
                    root=ET.fromstring(xml_response.text)
                except ET.ParseError as exc:
                    return KYCRecord(
                        is_found=False,
                        doc_type='aadhaar',
                        failure_reason=f"Corrupted data responsed XML {exc}"
                    )
                uid_data = root.find('.//UidData')
                if uid_data is None:
                    return KYCRecord(
                        is_found=False,
                        doc_type='aadhaar',
                        failure_reason=f"Aadhaar data is not avaliable/Corrupted/malformed on Registry"
                    ) 
                
                uid=uid_data.attrib.get('uid')
                poi=uid_data.find('Poi')
                poa=uid_data.find('Poa')
                pht = uid_data.find('Pht')
                if uid is None or poi is None or poa is None or pht is None:
                    return KYCRecord(
                        is_found=False,
                        doc_type='aadhaar',
                        failure_reason=f"XML data is corrupted "
                    )
                name=poi.attrib.get('name')
                dob=poi.attrib.get('dob')
                gender=poi.attrib.get('gender')
                if name is None or dob is None or gender is None:
                    return KYCRecord(
                        is_found=False,
                        doc_type="aadhaar",
                        failure_reason=f"Name/DOB/gender data is Not Avaliable/malformed on Registry"
                    )

                
                address = None
                
                addr_keys = ['house', 'street', 'lm', 'loc', 'vtc', 'subdist', 'dist', 'state', 'country', 'pc']
                parts = [poa.attrib.get(k, '').strip() for k in addr_keys if poa.attrib.get(k)]
                address = ", ".join(parts) if parts else None

                if address is None:
                    return KYCRecord(
                        is_found=False,
                        doc_type='aadhaar',
                        failure_reason=f"Address is not available/Malformed on Registry"
                    )
                
                
            

                face_image=None
                
                if pht is not None and pht.text:
                    try:
                        img_bytes=base64.b64decode(pht.text.strip())
                        image_arr=np.frombuffer(img_bytes,np.uint8)
                        face_image=cv2.imdecode(image_arr,cv2.IMREAD_COLOR)
                    except Exception as exc:
                        return KYCRecord(
                            is_found=False,
                            doc_type='aadhaar',
                            failure_reason=f'Profile image is Corrupted on Registry {exc}'
                        )

            return KYCRecord(
                is_found=True,
                doc_type='aadhaar',
                masked_aadhaar_number=uid,
                full_name=name,
                dob=dob,
                gender=gender,
                address=address,
                status='ACTIVE',
                face_image=face_image
            )
                