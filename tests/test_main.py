from datetime import date, datetime, timezone
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from app.main import app
from db.database import get_db
from db.db_models import KYCVerificationLogs
from gateway.schemas import GetConsentResult
from scanner.pipeline import KYCVerificationResponse


class FakeQuery:
    def __init__(self, record):
        self.record = record

    def filter(self, *args, **kwargs):
        return self

    def first(self):
        return self.record


class FakeDB:
    def __init__(self, execute_error: Exception | None = None, record=None):
        self.execute_error = execute_error
        self.record = record

    def execute(self, stmt):
        if self.execute_error:
            raise self.execute_error
        return 1

    def query(self, model):
        return FakeQuery(self.record)


@pytest.fixture(scope="module")
def client():
    # Entering `with` runs @asynccontextmanager lifecycle (loads app.state.pipeline once)
    with TestClient(app) as c:
        yield c


@pytest.fixture(autouse=True)
def reset_db_override():
    # Default safe fake DB so no API test touches live Postgres unless intended
    app.dependency_overrides[get_db] = lambda: FakeDB()
    yield
    app.dependency_overrides.clear()


def sample_verify_form_data() -> dict[str, str]:
    return {
        "user_local_consent": "allow",
        "aadhaar_consent_id": "mock_consent_123",
        "claimed_doc_type": "pancard",
        "claimed_id_number": "GHTPD6897N",
        "claimed_name": "Sushant Kumar",
        "claimed_dob": "1996-08-20",
        "claimed_gender": "M",
        "aadhaar_number": "218574987852",
        "claimed_address": "Baruguttu Ramgarh Jharkhand 825314",
    }


# 1. GET / (UI)
@pytest.mark.api
def test_serve_ui_returns_html(client):
    res = client.get("/")
    assert res.status_code == 200
    assert "text/html" in res.headers["content-type"]


# 2. GET /api/v1/kyc/health
@pytest.mark.api
def test_health_healthy_and_degraded(client):
    healthy = client.get("/api/v1/kyc/health")
    assert healthy.status_code == 200
    assert healthy.json()["status"] == "healthy"
    assert healthy.json()["model_load_status"] is True
    assert healthy.json()["database_status"] is True

    app.dependency_overrides[get_db] = lambda: FakeDB(execute_error=RuntimeError("DB down"))
    degraded = client.get("/api/v1/kyc/health")
    assert degraded.status_code == 200
    assert degraded.json()["status"] == "degraded"
    assert degraded.json()["database_status"] is False


# 3. POST /api/v1/kyc/consent/initiate
@pytest.mark.api
def test_initiate_consent_allow_reject_and_invalid(client, monkeypatch):
    fake_consent = AsyncMock(
        return_value=GetConsentResult(
            user_local_consent_given=True,
            consent_id="mock_consent_abc",
            user_local_consent_created_at=datetime.now(timezone.utc),
        )
    )
    monkeypatch.setattr(app.state.pipeline.kyc_provider, "initiate_digilocker_consent", fake_consent)

    ok_res = client.post("/api/v1/kyc/consent/initiate", data={"user_local_consent": "allow"})
    assert ok_res.status_code == 200
    assert ok_res.json()["consent_id"] == "mock_consent_abc"

    reject_res = client.post("/api/v1/kyc/consent/initiate", data={"user_local_consent": "reject"})
    assert reject_res.status_code == 400

    bad_res = client.post("/api/v1/kyc/consent/initiate", data={"user_local_consent": "maybe"})
    assert bad_res.status_code == 422


# 4. POST /api/v1/kyc/verify
@pytest.mark.api
def test_verify_rejects_empty_upload_and_missing_challenge(client):
    empty_doc = client.post(
        "/api/v1/kyc/verify",
        data=sample_verify_form_data(),
        files={
            "user_doc_file": ("doc.jpg", b"", "image/jpeg"),
            "user_selfie": ("selfie.jpg", b"123", "image/jpeg"),
            "user_selfie_challenge": ("challenge.jpg", b"123", "image/jpeg"),
        },
    )
    assert empty_doc.status_code == 400
    assert "document is empty" in empty_doc.json()["detail"].lower()

    missing_challenge = client.post(
        "/api/v1/kyc/verify",
        data=sample_verify_form_data(),
        files={
            "user_doc_file": ("doc.jpg", b"123", "image/jpeg"),
            "user_selfie": ("selfie.jpg", b"123", "image/jpeg"),
        },
    )
    assert missing_challenge.status_code == 422


@pytest.mark.api
def test_verify_approved_and_value_error_maps_to_422(client, monkeypatch):
    mock_response = KYCVerificationResponse(
        verification_id="vid-999",
        final_status="APPROVED",
        is_genuine=True,
        user_local_consent="allow",
        quality_passed=True,
        ela_tampered=False,
        liveness_passed=True,
        liveness_score=0.88,
        active_liveness_passed=True,
        frame_continuity_score=0.91,
        head_yaw_delta=0.21,
        face_match_passed=True,
        face_similarity_score=0.82,
        masked_aadhaar_number="xxxxxxxx7852",
        claimed_doc_type="pancard",
        scanned_doc_type="pancard",
        claimed_id_number="GHTPD6897N",
        scanned_id_number="GHTPD6897N",
        claimed_name="Sushant Kumar",
        fetched_name="Sushant Kumar",
        claimed_address="Baruguttu Ramgarh Jharkhand 825314",
        fetched_address="Baruguttu Ramgarh Jharkhand 825314",
        claimed_dob=date(1996, 8, 20),
        fetched_dob=date(1996, 8, 20),
        claimed_gender="M",
        fetched_gender="M",
        cci_identity_confirmed=True,
        cci_registered_name_match=True,
        cci_registered_dob_match=True,
        cci_registry_id_status="ACTIVE",
        failure_reasons=[],
        processed_at=datetime.now(timezone.utc).isoformat(),
    )
    monkeypatch.setattr(app.state.pipeline, "verify", AsyncMock(return_value=mock_response))

    ok_res = client.post(
        "/api/v1/kyc/verify",
        data=sample_verify_form_data(),
        files={
            "user_doc_file": ("doc.jpg", b"fakejpeg", "image/jpeg"),
            "user_selfie": ("selfie.jpg", b"fakejpeg", "image/jpeg"),
            "user_selfie_challenge": ("challenge.jpg", b"fakejpeg", "image/jpeg"),
        },
    )
    assert ok_res.status_code == 200
    body = ok_res.json()
    assert body["final_status"] == "APPROVED"
    assert body["masked_aadhaar_number"] == "xxxxxxxx7852"
    assert "aadhaar_consent_id" not in body

    monkeypatch.setattr(app.state.pipeline, "verify", AsyncMock(side_effect=ValueError("Invalid DOB")))
    err_res = client.post(
        "/api/v1/kyc/verify",
        data=sample_verify_form_data(),
        files={
            "user_doc_file": ("doc.jpg", b"fakejpeg", "image/jpeg"),
            "user_selfie": ("selfie.jpg", b"fakejpeg", "image/jpeg"),
            "user_selfie_challenge": ("challenge.jpg", b"fakejpeg", "image/jpeg"),
        },
    )
    assert err_res.status_code == 422


# 5. GET /api/v1/kyc/status/{verification_id}
@pytest.mark.api
def test_get_verification_status_found_and_not_found(client):
    not_found = client.get("/api/v1/kyc/status/non-existent-id")
    assert not_found.status_code == 404

    fake_log = KYCVerificationLogs(
        verification_id="vid-555",
        created_at=datetime.now(timezone.utc),
        user_local_consent="allow",
        aadhaar_consent_id="secret-internal-id",
        quality_passed=True,
        ela_tampered=False,
        liveness_passed=True,
        liveness_score=0.84,
        active_liveness_passed=True,
        frame_continuity_score=0.90,
        head_yaw_delta=0.18,
        face_match_passed=True,
        face_similarity_score=0.79,
        masked_aadhaar_number="xxxxxxxx7852",
        claimed_doc_type="pancard",
        scanned_doc_type="pancard",
        claimed_id_number="GHTPD6897N",
        scanned_id_number="GHTPD6897N",
        claimed_name="Sushant Kumar",
        fetched_name="Sushant Kumar",
        claimed_dob=date(1996, 8, 20),
        fetched_dob=date(1996, 8, 20),
        claimed_gender="M",
        fetched_gender="M",
        claimed_address="Baruguttu Ramgarh Jharkhand 825314",
        fetched_address="Baruguttu Ramgarh Jharkhand 825314",
        cci_identity_confirmed=True,
        cci_registered_name_match=True,
        cci_registered_dob_match=True,
        cci_registry_id_status="ACTIVE",
        final_status="APPROVED",
        failure_reasons=None,
    )
    app.dependency_overrides[get_db] = lambda: FakeDB(record=fake_log)

    found = client.get("/api/v1/kyc/status/vid-555")
    assert found.status_code == 200
    data = found.json()
    assert data["is_genuine"] is True
    assert data["active_liveness_passed"] is True
    assert "aadhaar_consent_id" not in data