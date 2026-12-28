from contextlib import asynccontextmanager
from fastapi import FastAPI,Depends,HTTPException,status,Form,UploadFile,File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sqlalchemy.orm import Session
from sqlalchemy import text
import time
from datetime import datetime,date,timezone
from typing import Literal,Optional
import asyncio
from fastapi.responses import FileResponse,HTMLResponse


from scanner.pipeline import KYCPipeLine
from db.database import get_db
from config.settings import settings
from gateway.schemas import GetConsentResult,KYCRecord
from scanner.pipeline import KYCVerificationResponse,KYCVerificationLogs


class HealthResponse(BaseModel):
    model_load_status:bool
    database_status:bool
    status:str
    kyc_mode:str


pipeline_lock=asyncio.Lock()


@asynccontextmanager
async def lifecycle(app:FastAPI):
    print(f"[STARTUP] Loading KYC pipeline Models (TFLite, RapidOCR, YuNet, SFace)... ")
    app.state.pipeline=KYCPipeLine()
    print(f"KYC Pipeline is Ready.....")
    yield
    print(f"[SHUTDOWN] Releasing Pipeline Resources")
    app.state.pipeline=None

app=FastAPI(
    title=f"KYC and Biometric Verification API",
    description=(
        "CPU-optimized 7-stage KYC pre-screening, ELA tampering forensics, "
        "document classification, OCR extraction, registry lookup, and 1:1 face verification."
    ),
    version="1.0.0",
    lifespan=lifecycle
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


@app.get("/api/v1/kyc/health",response_model=HealthResponse,tags=['system'])
def check_health(db:Session=Depends(get_db)):
    model_load_status=getattr(app.state,"pipeline",None) is not None

    db_ok=False
    try:
        db.execute(text("select 1"))
        db_ok=True
    except Exception:
        db_ok=False

    overall='healthy' if (model_load_status and db_ok) else "degraded"
    return HealthResponse(
        model_load_status=model_load_status,
        database_status=db_ok,
        status=overall,
        kyc_mode=getattr(settings,'KYC_MODE','mock')
    )

@app.get("/",include_in_schema=False)
async def serve_ui():
    return FileResponse(settings.BASEDIR/'static'/'index.html')


@app.post("/api/v1/kyc/consent/initiate",response_model=GetConsentResult,tags=['user'])
async def get_user_digilocker_consent(user_local_consent:Literal['allow','reject']=Form(...,description="Allow/Reject"))->GetConsentResult:

    api_key=settings.API_KEY
    api_secret_key=settings.API_SECRET_KEY
    normalized_consent=user_local_consent.strip().lower()
    if getattr(app.state,'pipeline',None) is None:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE,detail='Pipeline is Currently Not Ready')
    if normalized_consent not in ['allow','reject']:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,detail=f"user consent: {normalized_consent} is not Allowed")
    if normalized_consent=='reject':
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST,detail=f"User Rejected the Consent : user consent :{normalized_consent}")
    if normalized_consent=='allow':
            consent_result=await app.state.pipeline.kyc_provider.initiate_digilocker_consent(
                consent=normalized_consent,
                api_key=api_key,
                api_secret=api_secret_key
            )
            if not consent_result.consent_id:
                raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY,detail=consent_result.failure_reason or "Consent Initiation Failed")
            return consent_result

@app.get("/api/v1/kyc/consent/status/{consent_id}",tags=['user'])
async def check_consent_status(consent_id:str):
    provider=app.state.pipeline.kyc_provider
    if hasattr(provider,'get_consent_status'):
        consent_status=await provider.get_consent_status(consent_id)
    else:
        consent_status='succeeded'
    return {'consent_id':consent_id,"status":consent_status}

@app.get("/callback", include_in_schema=False)
async def digilocker_callback():
    return HTMLResponse(
        "<script>if(window.opener){window.opener.postMessage({type:'digilocker_done'}, window.location.origin);}window.close();</script>"
        "<p>DigiLocker consent completed. You can close this tab and return to KYC verification.</p>"
    )

@app.post('/api/v1/kyc/verify',response_model=KYCVerificationResponse,tags=['user'])
async def verify_user(
    user_local_consent:Literal['allow', 'reject'] = Form(...),
    aadhaar_consent_id:str=Form(...,description='Your Consent_id/Session_id after giving Consent on Digilocker'),
    user_doc_file:UploadFile=File(...,description="Scanned/photographed ID document (.jpg, .jpeg, .png)"),
    user_selfie:UploadFile=File(...,description="Live Selfie Photo (.jpg, .jpeg, .png)"),
    user_selfie_challenge:UploadFile = File(...,description='Turn Head Right/Left and Take Live Selfie'),
    claimed_doc_type:Literal['pancard','aadhaar']=Form(...,description="Your primary Claimed doc_type"),
    claimed_id_number:str=Form(...,min_length=5,max_length=14,description='ID number of Claimed Document'),
    claimed_name:str=Form(...,min_length=3,max_length=100,description="Your Name"),
    claimed_dob:str=Form(...,description="Your Date of Birth"),
    claimed_gender:str=Form(...,min_length=1,max_length=15,description='Your Gender (M,F)'),
    aadhaar_number: Optional[str] = Form(None,min_length=12,max_length=14,description="Your Aadhaar Number"),
    claimed_address:str=Form(...,min_length=10,max_length=300,description='Your address'),
    db:Session=Depends(get_db)
):

    
    pipeline:KYCPipeLine=getattr(app.state,'pipeline',None)
    if pipeline is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="KYC verification pipeline is not initialized"
        )
    doc_bytes=await user_doc_file.read()
    selfie_bytes=await user_selfie.read()
    challenge_bytes=await user_selfie_challenge.read()

    if not doc_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail='Uploaded Document is Empty'
        )

    if not selfie_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail='Uploaded Selfie Image is Empty'
        )
    if not challenge_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail='Uploaded Left/Right Selfie Image is Empty'
        ) 

    doc_filename=user_doc_file.filename or 'primary_document.jpg'

    async with pipeline_lock:
        try:
            return await pipeline.verify(
                    user_local_consent=user_local_consent,
                    aadhaar_consent_id=aadhaar_consent_id,
                    doc_bytes=doc_bytes,
                    selfie_bytes=selfie_bytes,
                    selfie_challenge_bytes=challenge_bytes,
                    claimed_doc_type=claimed_doc_type,
                    claimed_id_number=claimed_id_number,
                    claimed_name=claimed_name,
                    claimed_dob=claimed_dob,
                    claimed_address=claimed_address,
                    claimed_gender=claimed_gender,
                    aadhaar_number=aadhaar_number,
                    doc_filename=doc_filename,
                    db=db
                )
        except (ValueError,TypeError) as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc) or "Invalid KYC input (check DOB format, gender, consent, or ID fields)"
            )

@app.get("/api/v1/kyc/status/{verification_id}",response_model=KYCVerificationResponse,tags=['user'])
def get_verification_status(verification_id:str,db:Session=Depends(get_db)):
    record=db.query(KYCVerificationLogs).filter(KYCVerificationLogs.verification_id==verification_id).first()

    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"verification ID {verification_id} not found"
        )
    
    failure_reasons=record.failure_reasons.split('|') if record.failure_reasons else []
    return KYCVerificationResponse(
        verification_id=record.verification_id,
        processed_at=record.created_at.isoformat(),
        is_genuine=record.final_status=='APPROVED',
        final_status=record.final_status,
        user_local_consent=record.user_local_consent,
        quality_passed=record.quality_passed,
        ela_tampered=record.ela_tampered,
        liveness_passed=record.liveness_passed,
        liveness_score=record.liveness_score,
        active_liveness_passed=record.active_liveness_passed,
        frame_continuity_score=record.frame_continuity_score,
        head_yaw_delta=record.head_yaw_delta,
        face_match_passed=record.face_match_passed,
        face_similarity_score=record.face_similarity_score,
        masked_aadhaar_number=record.masked_aadhaar_number,
        claimed_doc_type=record.claimed_doc_type,
        scanned_doc_type=record.scanned_doc_type,
        claimed_id_number=record.claimed_id_number,
        scanned_id_number=record.scanned_id_number,
        claimed_name=record.claimed_name,
        fetched_name=record.fetched_name,
        claimed_dob=record.claimed_dob,
        fetched_dob=record.fetched_dob,
        claimed_gender=record.claimed_gender,
        fetched_gender=record.fetched_gender,
        claimed_address=record.claimed_address,
        fetched_address=record.fetched_address,
        cci_identity_confirmed=record.cci_identity_confirmed,
        cci_registered_name_match=record.cci_registered_name_match,
        cci_registered_dob_match=record.cci_registered_dob_match,
        cci_registry_id_status=record.cci_registry_id_status,
        failure_reasons=failure_reasons,
    )