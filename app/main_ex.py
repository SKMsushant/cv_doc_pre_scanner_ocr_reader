"""
app/main.py
FastAPI serving layer for the KYC Document & Biometric Verification API.
"""

from contextlib import asynccontextmanager
from datetime import datetime
from threading import Lock
from typing import Literal, Optional

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sqlalchemy import text
from sqlalchemy.orm import Session

from config.settings import settings
from db.database import get_db
from db.db_models import KYCVerificationLogs
from scanner.pipeline import KYCPipeLine, KYCVerificationResponse

# Singletons initialized once at server startup
pipeline_lock = Lock()


# ---------------------------------------------------------------------------
# Response Schemas for Health & Audit Lookup
# ---------------------------------------------------------------------------
class HealthResponse(BaseModel):
    status: str
    models_loaded: bool
    database_connected: bool
    kyc_mode: str


class KYCAuditRecordResponse(BaseModel):
    verification_id: str
    created_at: datetime
    doc_type: str
    id_number: str
    claimed_name: str
    govt_registered_name: Optional[str] = None
    quality_passed: Optional[bool] = None
    ela_tampered: Optional[bool] = None
    face_match_passed: Optional[bool] = None
    face_similarity_score: Optional[float] = None
    final_status: Optional[str] = None
    failure_reasons: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Application Lifespan (Load Heavy CV/ML Models Once at Boot)
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    print("[Startup] Loading KYC pipeline models (TFLite, RapidOCR, YuNet, SFace)...")
    app.state.pipeline = KYCPipeLine()
    print("[Startup] KYC pipeline ready.")
    yield
    print("[Shutdown] Releasing KYC pipeline resources.")
    app.state.pipeline = None


app = FastAPI(
    title="KYC Document & Biometric Verification API",
    description=(
        "CPU-optimized 7-stage KYC pre-screening, ELA tampering forensics, "
        "document classification, OCR extraction, registry lookup, and 1:1 face verification."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# Adjust allow_origins to your frontend domain before deploying to production
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _run_pipeline_safely(
    pipeline: KYCPipeLine,
    doc_bytes: bytes,
    selfie_bytes: bytes,
    claimed_doc_type: str,
    claimed_id_number: str,
    claimed_name: str,
    doc_filename: str,
    db: Session,
) -> KYCVerificationResponse:
    """
    Serialize stateful TFLite Interpreter and YuNet setInputSize() calls
    across threads while keeping FastAPI's async event loop non-blocking.
    """
    with pipeline_lock:
        return pipeline.verify(
            doc_bytes=doc_bytes,
            selfie_bytes=selfie_bytes,
            claimed_doc_type=claimed_doc_type,
            claimed_id_number=claimed_id_number,
            claimed_name=claimed_name,
            doc_filename=doc_filename,
            db=db,
        )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check(db: Session = Depends(get_db)):
    models_loaded = getattr(app.state, "pipeline", None) is not None

    db_ok = False
    try:
        db.execute(text("SELECT 1"))
        db_ok = True
    except Exception:
        db_ok = False

    overall_status = "healthy" if (models_loaded and db_ok) else "degraded"
    return HealthResponse(
        status=overall_status,
        models_loaded=models_loaded,
        database_connected=db_ok,
        kyc_mode=getattr(settings, "KYC_MODE", "mock"),
    )


@app.post(
    "/api/v1/kyc/verify",
    response_model=KYCVerificationResponse,
    status_code=status.HTTP_200_OK,
    tags=["KYC Verification"],
)
async def verify_kyc(
    doc_file: UploadFile = File(..., description="Scanned/photographed ID document (.jpg, .jpeg, .png)"),
    selfie_file: UploadFile = File(..., description="Live selfie photo (.jpg, .jpeg, .png)"),
    claimed_doc_type: Literal["aadhaar", "pancard", "voter_id"] = Form(...),
    claimed_id_number: str = Form(..., min_length=5, max_length=25),
    claimed_name: str = Form(..., min_length=2, max_length=100),
    db: Session = Depends(get_db),
):
    pipeline: Optional[KYCPipeLine] = getattr(app.state, "pipeline", None)
    if pipeline is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="KYC verification pipeline is not initialized.",
        )

    doc_bytes = await doc_file.read()
    selfie_bytes = await selfie_file.read()

    if not doc_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded document file is empty.",
        )
    if not selfie_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded selfie file is empty.",
        )

    doc_filename = doc_file.filename or "document.jpg"

    return await run_in_threadpool(
        _run_pipeline_safely,
        pipeline,
        doc_bytes,
        selfie_bytes,
        claimed_doc_type.strip().lower(),
        claimed_id_number.strip(),
        claimed_name.strip(),
        doc_filename,
        db,
    )


@app.get(
    "/api/v1/kyc/status/{verification_id}",
    response_model=KYCAuditRecordResponse,
    tags=["KYC Audit"],
)
def get_verification_status(verification_id: str, db: Session = Depends(get_db)):
    record = (
        db.query(KYCVerificationLogs)
        .filter(KYCVerificationLogs.verification_id == verification_id)
        .first()
    )

    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Verification ID '{verification_id}' not found.",
        )

    reasons = (
        [r.strip() for r in record.failure_reasons.split("|") if r.strip()]
        if record.failure_reasons
        else []
    )

    return KYCAuditRecordResponse(
        verification_id=record.verification_id,
        created_at=record.created_at,
        doc_type=record.doc_type,
        id_number=record.id_number,
        claimed_name=record.claimed_name,
        govt_registered_name=record.govt_registered_name,
        quality_passed=record.quality_passed,
        ela_tampered=record.ela_tampered,
        face_match_passed=record.face_match_passed,
        face_similarity_score=record.face_similarity_score,
        final_status=record.final_status,
        failure_reasons=reasons,
    )