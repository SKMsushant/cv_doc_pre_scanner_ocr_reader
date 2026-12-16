from abc import ABC,abstractmethod
from gateway.schemas import KYCRecord,IdentiyConfirmationResult,GetConsentResult
from typing import Optional
from datetime import datetime,date,timezone

class KYCProviderInterface(ABC):

    @abstractmethod
    async def fetch_citizen_record(self,
                            consent_id:str,
                            api_key:Optional[str]=None,
                            api_secret:Optional[str]=None,
                            aadhaar_number:Optional[str]=None,
                            is_prod:Optional[str]=None)->KYCRecord:
        pass

    @abstractmethod
    async def confirm_citizen_identity(self,doc_type:str,id_number:str,claimed_name:str,claimed_dob:date)->IdentiyConfirmationResult:
        pass

    @abstractmethod
    async def initiate_digilocker_consent(self,
                                    consent,
                                    api_key:Optional[str]=None,
                                    api_secret: Optional[str]=None,
                                    redirect_url: Optional[str]=None,
                                    doc_types: Optional[list[str]] =None,
                                    is_prod:bool = False)->GetConsentResult:
        pass