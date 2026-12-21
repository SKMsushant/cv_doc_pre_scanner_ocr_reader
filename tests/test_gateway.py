import json
from datetime import date

import cv2
import numpy as np
import pytest

from gateway import get_kyc_provider
from gateway.live_kyc_provider import LiveKYCProvider
from gateway.mock_kyc_provider import MockKYCProvider


class FakeAsyncRedis:
    """In-memory async stand-in for redis.asyncio so unit tests never touch a live socket."""

    def __init__(self):
        self.store: dict[str, str] = {}

    async def get(self, key: str):
        return self.store.get(key)

    async def set(self, key: str, value: str, ex: int | None = None):
        self.store[key] = value


@pytest.fixture
def mock_provider(tmp_path, monkeypatch) -> MockKYCProvider:
    # Fresh fake Redis for every test (no state leaks)
    monkeypatch.setattr("gateway.mock_kyc_provider.mock_client_redis", FakeAsyncRedis())

    photos_dir = tmp_path / "official_photos"
    photos_dir.mkdir()
    dummy_photo = np.full((120, 120, 3), 128, dtype=np.uint8)
    cv2.imwrite(str(photos_dir / "citizen.jpg"), dummy_photo)

    records = {
        "GHTPD6897N": {
            "doc_type": "pancard",
            "full_name": "Sushant Kumar",
            "dob": "20/08/1996",
            "status": "ACTIVE",
        },
        "218574987852": {
            "doc_type": "aadhaar",
            "full_name": "Sushant Kumar",
            "dob": "20/08/1996",
            "gender": "M",
            "address": "Ramgarh Jharkhand 825314",
            "status": "ACTIVE",
            "photo_filename": "citizen.jpg",
        },
    }
    records_path = tmp_path / "records.json"
    records_path.write_text(json.dumps(records), encoding="utf-8")

    return MockKYCProvider(records_path=records_path, photo_dir=photos_dir)


# 1. Provider Factory
@pytest.mark.unit
@pytest.mark.parametrize(
    "mode, expected_cls",
    [
        ("mock", MockKYCProvider),
        ("LIVE", LiveKYCProvider),
        ("unknown", MockKYCProvider),
    ],
)
def test_get_kyc_provider_factory(mode, expected_cls):
    assert isinstance(get_kyc_provider(mode=mode), expected_cls)


# 2. MockKYCProvider.confirm_citizen_identity
@pytest.mark.unit
@pytest.mark.asyncio
async def test_mock_confirm_citizen_identity_success(mock_provider):
    res = await mock_provider.confirm_citizen_identity(
        doc_type="pancard",
        id_number="ghtpd6897n",
        claimed_name="Sushant Kumar",
        claimed_dob=date(1996, 8, 20),
    )
    assert res.is_valid is True
    assert res.registered_name_match is True
    assert res.registered_dob_match is True
    assert res.status == "ACTIVE"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_mock_confirm_citizen_identity_not_found_and_mismatch(mock_provider):
    missing = await mock_provider.confirm_citizen_identity("pancard", "XXXXX0000X", "Sushant", date(1996, 8, 20))
    wrong_dob = await mock_provider.confirm_citizen_identity("pancard", "GHTPD6897N", "Sushant Kumar", date(2000, 1, 1))

    assert missing.is_valid is False
    assert "not found" in missing.failure_reason[0].lower()

    assert wrong_dob.is_valid is False
    assert wrong_dob.registered_name_match is True
    assert wrong_dob.registered_dob_match is False


# 3. MockKYCProvider.initiate_digilocker_consent
@pytest.mark.unit
@pytest.mark.asyncio
async def test_mock_initiate_consent_allow_vs_reject(mock_provider):
    rejected = await mock_provider.initiate_digilocker_consent(consent="reject")
    allowed = await mock_provider.initiate_digilocker_consent(consent="allow")

    assert rejected.user_local_consent_given is False
    assert rejected.consent_id is None

    assert allowed.user_local_consent_given is True
    assert allowed.consent_id.startswith("mock_consent_")


# 4. MockKYCProvider.fetch_citizen_record
@pytest.mark.unit
@pytest.mark.asyncio
async def test_mock_fetch_citizen_record_validation_and_success(mock_provider):
    consent = await mock_provider.initiate_digilocker_consent(consent="allow")

    bad_aadhaar = await mock_provider.fetch_citizen_record(consent.consent_id, aadhaar_number="12345")
    wrong_consent = await mock_provider.fetch_citizen_record("wrong_id", aadhaar_number="218574987852")
    valid = await mock_provider.fetch_citizen_record(consent.consent_id, aadhaar_number="2185 7498 7852")

    assert bad_aadhaar.is_found is False
    assert "invalid aadhaar" in bad_aadhaar.failure_reason.lower()

    assert wrong_consent.is_found is False
    assert "incorrect consent id" in wrong_consent.failure_reason.lower()

    assert valid.is_found is True
    assert valid.masked_aadhaar_number == "xxxxxxxx7852"
    assert isinstance(valid.face_image, np.ndarray)


# 5. LiveKYCProvider missing-credentials guards (no real HTTP call)
@pytest.mark.unit
@pytest.mark.asyncio
async def test_live_provider_guards_missing_credentials(monkeypatch):
    monkeypatch.setattr("gateway.live_kyc_provider.settings.API_KEY", "")
    monkeypatch.setattr("gateway.live_kyc_provider.settings.API_SECRET_KEY", "")

    live = LiveKYCProvider(api_key="", api_secret="")
    token_res = await live.get_cached_access_token()
    pan_res = await live.confirm_citizen_identity("pancard", "GHTPD6897N", "Sushant", date(1996, 8, 20))

    assert token_res.access_token is None
    assert "not configured" in token_res.failure_reason.lower()
    assert pan_res.is_valid is False
    assert "not configured" in pan_res.failure_reason[0].lower()