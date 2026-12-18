from typing import Optional
import numpy as np
from pydantic import BaseModel,ConfigDict,Field
from datetime import datetime,date


class KYCRecord(BaseModel):
    model_config=ConfigDict(arbitrary_types_allowed=True)

    is_found:bool
    doc_type:str
    masked_aadhaar_number:Optional[str]=None
    full_name:Optional[str]=None
    dob:Optional[str]=None
    gender:Optional[str]=None
    address:Optional[str]=None
    status:str='ACTIVE'
    face_image:Optional[np.ndarray]=None
    failure_reason:Optional[str]=None

class IdentiyConfirmationResult(BaseModel):
    model_config=ConfigDict(arbitrary_types_allowed=True)
    
    is_valid:bool
    doc_type:str
    id_number:str
    registered_name_match:Optional[bool]=None
    registered_dob_match:Optional[bool]=None
    status:Optional[str]='ACTIVE'
    failure_reason:Optional[list[str]]=Field(default_factory=list)

class GetConsentResult(BaseModel):
    user_local_consent_given:bool
    consent_id:Optional[str]=None
    authorization_url:Optional[str]=None
    user_local_consent_created_at:datetime
    failure_reason:Optional[str]=None

class GetAccessToken(BaseModel):
    access_token:Optional[str]=None
    failure_reason:Optional[str]=None

class ParseDOB(BaseModel):
    dob:Optional[date]=None
    failure_reason:Optional[str]=None

