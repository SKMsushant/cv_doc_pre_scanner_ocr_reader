from datetime import date
from unittest.mock import AsyncMock, MagicMock

import cv2
import numpy as np
import pytest

from gateway.schemas import IdentiyConfirmationResult, KYCRecord
from scanner.classifier import Classificationresult
from scanner.detect_doc_tamper import TamperingMetrics, Tamperingresult
from scanner.face_matcher import FaceMatchResult
from scanner.ocr import IDVerificationResult
from scanner.pipeline import KYCPipeLine
from scanner.pre_gate import GateResult


@pytest.fixture(scope="module")
def pipeline() -> KYCPipeLine:
    return KYCPipeLine()


def make_jpeg_bytes(w: int = 100, h: int = 100) -> bytes:
    img = np.full((h, w, 3), 128, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


# 1. Helper methods (no mocking needed)
@pytest.mark.unit
@pytest.mark.parametrize(
    "raw_dob, expected",
    [
        ("20/08/1996", date(1996, 8, 20)),
        ("1996-08-20", date(1996, 8, 20)),
        ("invalid-dob", None),
        ("", None),
    ],
)
def test_parse_dob(pipeline, raw_dob, expected):
    assert pipeline._parse_dob(raw_dob).dob == expected


@pytest.mark.unit
@pytest.mark.parametrize(
    "raw_gender, expected",
    [
        ("male", "M"),
        (" M ", "M"),
        ("Female", "F"),
        ("transgender", "O"),
        (None, None),
    ],
)
def test_normalize_gender(pipeline, raw_gender, expected):
    assert pipeline._normalize_gender(raw_gender) == expected


@pytest.mark.unit
def test_match_demographics_pass_and_pin_mismatch(pipeline):
    ok_reasons = pipeline.match_demographics(
        claimed_name="Sushant Kumar",
        fetched_name="Sushant Kumar",
        claimed_dob=date(1996, 8, 20),
        fetched_dob=date(1996, 8, 20),
        claimed_gender="M",
        fetched_gender="male",
        claimed_address="Baruguttu Ramgarh Jharkhand 825314",
        fetched_address="Baruguttu Ramgarh Jharkhand 825314",
    )
    bad_reasons = pipeline.match_demographics(
        claimed_name="Sushant Kumar",
        fetched_name="Khyati Singh",
        claimed_dob=date(1996, 8, 20),
        fetched_dob=date(2000, 1, 1),
        claimed_gender="M",
        fetched_gender="F",
        claimed_address="Baruguttu Ramgarh 825314",
        fetched_address="Some Address 110001",
    )

    assert ok_reasons == []
    assert len(bad_reasons) == 5


@pytest.mark.unit
def test_build_response_hides_consent_id_and_computes_genuine_flag(pipeline):
    resp = pipeline._build_response(
        db=None,
        verification_id="vid-123",
        final_status="REJECTED",
        user_local_consent="allow",
        aadhaar_consent_id="secret-consent-999",
        quality_passed=True,
        ela_tampered=False,
        liveness_passed=True,
        active_liveness_passed=True,
        face_match_passed=True,
        claimed_doc_type="pancard",
        claimed_id_number="GHTPD6897N",
        claimed_name="Sushant Kumar",
        claimed_address="Ramgarh 825314",
        claimed_dob=date(1996, 8, 20),
        claimed_gender="M",
        failure_reasons=[],
    )

    assert resp.is_genuine is True
    assert resp.final_status == "APPROVED"
    # Security guarantee: aadhaar_consent_id must NEVER leak in external response
    assert "aadhaar_consent_id" not in resp.model_dump()


# 2. Pipeline verify() Gate 0 & orchestration
@pytest.mark.unit
@pytest.mark.asyncio
async def test_verify_gate0_validation_and_consent_reject(pipeline):
    valid_bytes = make_jpeg_bytes()

    with pytest.raises(ValueError):
        await pipeline.verify(
            user_local_consent="allow",
            aadhaar_consent_id="",  # invalid blank consent id
            doc_bytes=valid_bytes,
            selfie_bytes=valid_bytes,
            claimed_doc_type="pancard",
            claimed_id_number="GHTPD6897N",
            claimed_name="Sushant Kumar",
            claimed_dob="1996-08-20",
            claimed_address="Ramgarh 825314",
            claimed_gender="M",
            db=None,
        )

    rejected = await pipeline.verify(
        user_local_consent="reject",
        aadhaar_consent_id="consent-1",
        doc_bytes=valid_bytes,
        selfie_bytes=valid_bytes,
        claimed_doc_type="pancard",
        claimed_id_number="GHTPD6897N",
        claimed_name="Sushant Kumar",
        claimed_dob="1996-08-20",
        claimed_address="Ramgarh 825314",
        claimed_gender="M",
        db=None,
    )
    assert rejected.final_status == "REJECTED"
    assert rejected.is_genuine is False
    assert any("rejected" in r.lower() for r in rejected.failure_reasons)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_verify_short_circuits_when_quality_gate_fails(pipeline, monkeypatch):
    monkeypatch.setattr(
        "scanner.pipeline.screen_document",
        lambda b, f: (GateResult(passed=False, stage="Quality", failure_reasons=["Image is too blurry"]), None),
    )
    spy_provider = MagicMock()
    monkeypatch.setattr(pipeline, "kyc_provider", spy_provider)

    res = await pipeline.verify(
        user_local_consent="allow",
        aadhaar_consent_id="consent-1",
        doc_bytes=make_jpeg_bytes(),
        selfie_bytes=make_jpeg_bytes(),
        selfie_challenge_bytes=make_jpeg_bytes(),
        claimed_doc_type="pancard",
        claimed_id_number="GHTPD6897N",
        claimed_name="Sushant Kumar",
        claimed_dob="1996-08-20",
        claimed_address="Ramgarh 825314",
        claimed_gender="M",
        db=None,
    )

    assert res.final_status == "REJECTED"
    assert res.quality_passed is False
    assert "Image is too blurry" in res.failure_reasons
    # Downstream external APIs must NOT be called if Gate 1 failed
    spy_provider.confirm_citizen_identity.assert_not_called()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_verify_full_pipeline_approved(pipeline, monkeypatch):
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
        head_yaw_delta=0.22,
        frame_continuity_score=0.89,
        liveness_passed=True,
        liveness_score=0.85,
        is_matched=True,
        similarity_score=0.81,
        passed_detection_gate=True,
        selfie_face_detected_count=1,
        govt_db_face_detected_count=1,
        failure_reasons=[],
    )
    monkeypatch.setattr(pipeline, "face_matcher", fake_face)

    res = await pipeline.verify(
        user_local_consent="allow",
        aadhaar_consent_id="consent-123",
        doc_bytes=valid_bytes,
        selfie_bytes=valid_bytes,
        selfie_challenge_bytes=valid_bytes,
        claimed_doc_type="pancard",
        claimed_id_number="GHTPD6897N",
        claimed_name="Sushant Kumar",
        claimed_dob="1996-08-20",
        claimed_address="Baruguttu Ramgarh Jharkhand 825314",
        claimed_gender="M",
        aadhaar_number="218574987852",
        db=None,
    )

    assert res.final_status == "APPROVED"
    assert res.is_genuine is True
    assert res.active_liveness_passed is True
    assert res.head_yaw_delta == pytest.approx(0.22)
    assert res.face_similarity_score == pytest.approx(0.81)
    assert res.masked_aadhaar_number == "xxxxxxxx7852"
    assert res.failure_reasons == []