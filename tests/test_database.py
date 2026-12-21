import os
import urllib.parse
from unittest.mock import AsyncMock, MagicMock

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from app.main import app
from config.settings import settings
from db.database import Base, get_db
from db.db_models import KYCVerificationLogs
from gateway.schemas import IdentiyConfirmationResult, KYCRecord
from scanner.classifier import Classificationresult
from scanner.detect_doc_tamper import TamperingMetrics, Tamperingresult
from scanner.face_matcher import FaceMatchResult
from scanner.ocr import IDVerificationResult
from scanner.pre_gate import GateResult


TEST_DB_NAME = f"{settings.DB_NAME}_test"

# Safety guard: NEVER allow tests to truncate your dev/prod database
if TEST_DB_NAME == settings.DB_NAME or "test" not in TEST_DB_NAME.lower():
    raise RuntimeError(f"Unsafe TEST_DB_NAME='{TEST_DB_NAME}'. Must be a dedicated test DB.")

_encoded_pw = urllib.parse.quote_plus(settings.DB_PASSWORD)
TEST_DB_URL = (
    f"postgresql+psycopg2://{settings.DB_USERNAME}:{_encoded_pw}"
    f"@{settings.DB_HOSTNAME}:{settings.DB_PORT}/{TEST_DB_NAME}"
)

test_engine = create_engine(TEST_DB_URL)
TestingSessionLocal = sessionmaker(expire_on_commit=False, autoflush=False, bind=test_engine)


@pytest.fixture(scope="module")
def setup_test_tables():
    Base.metadata.create_all(bind=test_engine)
    yield
    with test_engine.begin() as conn:
        conn.execute(text("TRUNCATE TABLE kyc_verification_logs RESTART IDENTITY CASCADE"))


@pytest.fixture
def real_db(setup_test_tables):
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()
        # Clean test rows after every test while keeping tables intact
        with test_engine.begin() as conn:
            conn.execute(text("TRUNCATE TABLE kyc_verification_logs RESTART IDENTITY CASCADE"))


@pytest.fixture
def db_client(real_db):
    def _override_get_db():
        try:
            yield real_db
        finally:
            pass

    app.dependency_overrides[get_db] = _override_get_db
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()


def make_jpeg_bytes() -> bytes:
    img = np.full((100, 100, 3), 128, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


@pytest.mark.db
def test_real_db_health_check(db_client):
    res = db_client.get("/api/v1/kyc/health")
    assert res.status_code == 200
    assert res.json()["database_status"] is True
    assert res.json()["status"] == "healthy"


@pytest.mark.db
def test_verify_persists_to_postgres_and_reads_status_back(db_client, real_db, monkeypatch):
    pipeline = app.state.pipeline
    dummy_img = np.full((100, 100, 3), 128, dtype=np.uint8)
    valid_bytes = make_jpeg_bytes()

    monkeypatch.setattr("scanner.pipeline.settings.KYC_MODE", "mock")
    monkeypatch.setattr(
        "scanner.pipeline.screen_document",
        lambda b, f: (GateResult(passed=True, stage="Passed"), dummy_img),
    )
    monkeypatch.setattr(
        "scanner.pipeline.evaluate_tampering",
        lambda img, doc_type: Tamperingresult(
            is_tampered=False,
            tampering_score=0.0,
            anomalies=[],
            metrics=TamperingMetrics(ela_mean=1.0, ela_std=0.5, ela_discrepency_ratio=1.2),
        ),
    )

    fake_classifier = MagicMock()
    fake_classifier.predict.return_value = Classificationresult(
        predicted_doc="pancard", confidence_score=0.96, is_confident=True
    )
    monkeypatch.setattr(pipeline, "classifier", fake_classifier)

    fake_ocr = MagicMock()
    fake_ocr.verify_document_id.return_value = IDVerificationResult(
        extracted_lines=["GHTPD6897N"],
        is_id_matched=True,
        extracted_id="GHTPD6897N",
        claimed_id="GHTPD6897N",
        doc_type="pancard",
    )
    monkeypatch.setattr(pipeline, "ocr_engine", fake_ocr)

    fake_provider = MagicMock()
    fake_provider.confirm_citizen_identity = AsyncMock(
        return_value=IdentiyConfirmationResult(
            is_valid=True,
            doc_type="pancard",
            id_number="GHTPD6897N",
            registered_name_match=True,
            registered_dob_match=True,
            status="ACTIVE",
        )
    )
    fake_provider.fetch_citizen_record = AsyncMock(
        return_value=KYCRecord(
            is_found=True,
            doc_type="aadhaar",
            masked_aadhaar_number="xxxxxxxx7852",
            full_name="Sushant Kumar",
            dob="20/08/1996",
            gender="M",
            address="Baruguttu Ramgarh Jharkhand 825314",
            status="ACTIVE",
            face_image=dummy_img,
        )
    )
    monkeypatch.setattr(pipeline, "kyc_provider", fake_provider)

    fake_face = MagicMock()
    fake_face.verify_face.return_value = FaceMatchResult(
        active_liveness_passed=True,
        head_yaw_delta=0.21,
        frame_continuity_score=0.90,
        liveness_passed=True,
        liveness_score=0.87,
        is_matched=True,
        similarity_score=0.82,
        passed_detection_gate=True,
        selfie_face_detected_count=1,
        govt_db_face_detected_count=1,
        failure_reasons=[],
    )
    monkeypatch.setattr(pipeline, "face_matcher", fake_face)

    # 1. Hit POST /verify -> runs real pipeline._save_audit_log() into kyc_test_db
    post_res = db_client.post(
        "/api/v1/kyc/verify",
        data={
            "user_local_consent": "allow",
            "aadhaar_consent_id": "mock_consent_internal_999",
            "claimed_doc_type": "pancard",
            "claimed_id_number": "GHTPD6897N",
            "claimed_name": "Sushant Kumar",
            "claimed_dob": "1996-08-20",
            "claimed_gender": "M",
            "aadhaar_number": "218574987852",
            "claimed_address": "Baruguttu Ramgarh Jharkhand 825314",
        },
        files={
            "user_doc_file": ("doc.jpg", valid_bytes, "image/jpeg"),
            "user_selfie": ("selfie.jpg", valid_bytes, "image/jpeg"),
            "user_selfie_challenge": ("challenge.jpg", valid_bytes, "image/jpeg"),
        },
    )
    assert post_res.status_code == 200
    post_body = post_res.json()
    vid = post_body["verification_id"]
    assert post_body["final_status"] == "APPROVED"
    assert "aadhaar_consent_id" not in post_body

    # 2. Prove internal consent_id & liveness fields were actually saved in Postgres
    db_row = real_db.query(KYCVerificationLogs).filter(KYCVerificationLogs.verification_id == vid).first()
    assert db_row is not None
    assert db_row.aadhaar_consent_id == "mock_consent_internal_999"
    assert db_row.active_liveness_passed is True
    assert db_row.head_yaw_delta == pytest.approx(0.21)

    # 3. Round-trip read via GET /status/{verification_id}
    status_res = db_client.get(f"/api/v1/kyc/status/{vid}")
    assert status_res.status_code == 200
    status_body = status_res.json()
    assert status_body["verification_id"] == vid
    assert status_body["final_status"] == "APPROVED"
    assert status_body["masked_aadhaar_number"] == "xxxxxxxx7852"
    assert "aadhaar_consent_id" not in status_body