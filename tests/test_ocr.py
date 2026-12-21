import numpy as np
import pytest

from scanner.ocr import DocumentOCREngine


@pytest.fixture(scope="module")
def ocr_engine() -> DocumentOCREngine:
    return DocumentOCREngine()


# 1. extract_text (2 cases)
@pytest.mark.unit
def test_extract_text_returns_empty_when_nothing_detected(ocr_engine, monkeypatch):
    monkeypatch.setattr(ocr_engine, "ocr", lambda img: (None, 0.01))
    lines, conf = ocr_engine.extract_text(np.zeros((100, 100, 3), dtype=np.uint8))

    assert lines == []
    assert conf == 0.0


@pytest.mark.unit
def test_extract_text_parses_lines_and_avg_confidence(ocr_engine, monkeypatch):
    fake_raw = [
        ([[0, 0]], "INCOME TAX DEPARTMENT", 0.98),
        ([[0, 20]], "HNOPK9579N", 0.92),
    ]
    monkeypatch.setattr(ocr_engine, "ocr", lambda img: (fake_raw, 0.05))

    lines, conf = ocr_engine.extract_text(np.zeros((100, 100, 3), dtype=np.uint8))
    assert lines == ["INCOME TAX DEPARTMENT", "HNOPK9579N"]
    assert conf == pytest.approx(0.95)


# 2. extract_id_number (3 cases)
@pytest.mark.unit
@pytest.mark.parametrize(
    "lines, doc_type, expected_id",
    [
        (["GOVT OF INDIA", "hnopk9579n"], "pancard", "HNOPK9579N"),
        (["AB0DEI2345"], "pancard", "ABODE1234S"),         # Fixes 0->O, I->1, 5->S
        (["YOUR AADHAAR", "I234 S678 9O12"], "aadhaar", "1234 5678 9012"),
    ],
)
def test_extract_id_number_valid_and_ocr_repairs(ocr_engine, lines, doc_type, expected_id):
    assert ocr_engine.extract_id_number(lines, doc_type) == expected_id


@pytest.mark.unit
@pytest.mark.parametrize(
    "lines, doc_type",
    [
        (["HELLO WORLD", "NO ID HERE"], "pancard"),
        (["1234 5678 9012"], "pancard"),   # Aadhaar digits shouldn't extract as PAN
        (["HNOPK9579N"], "aadhaar"),       # PAN shouldn't extract as Aadhaar
    ],
)
def test_extract_id_number_returns_none_when_missing(ocr_engine, lines, doc_type):
    assert ocr_engine.extract_id_number(lines, doc_type) is None


# 3. verify_id_number (3 cases)
@pytest.mark.unit
@pytest.mark.parametrize(
    "extracted_id, claimed_id, expected_match",
    [
        ("1234 5678 9012", "123456789012", True),
        ("hnopk9579n", "HNOPK9579N", True),
        ("HNOPK9579N", "ABCDE1234F", False),
        (None, "HNOPK9579N", False),
    ],
)
def test_verify_id_number(ocr_engine, extracted_id, claimed_id, expected_match):
    assert ocr_engine.verify_id_number(extracted_id, claimed_id) is expected_match


# 4. verify_document_id (3 cases)
@pytest.mark.unit
def test_verify_document_id_match(ocr_engine, monkeypatch):
    monkeypatch.setattr(ocr_engine, "extract_text", lambda img: (["HNOPK9579N"], 0.96))
    res = ocr_engine.verify_document_id(np.zeros((100, 100, 3), dtype=np.uint8), "pancard", "hnopk9579n")

    assert res.is_id_matched is True
    assert res.extracted_id == "HNOPK9579N"
    assert res.claimed_id == "HNOPK9579N"
    assert res.failure_reasons == []


@pytest.mark.unit
def test_verify_document_id_not_detected(ocr_engine, monkeypatch):
    monkeypatch.setattr(ocr_engine, "extract_text", lambda img: (["BLURRY TEXT"], 0.70))
    res = ocr_engine.verify_document_id(np.zeros((100, 100, 3), dtype=np.uint8), "pancard", "HNOPK9579N")

    assert res.is_id_matched is False
    assert res.extracted_id is None
    assert any("could not detect" in r.lower() for r in res.failure_reasons)


@pytest.mark.unit
def test_verify_document_id_mismatch(ocr_engine, monkeypatch):
    monkeypatch.setattr(ocr_engine, "extract_text", lambda img: (["ABCDE1234F"], 0.95))
    res = ocr_engine.verify_document_id(np.zeros((100, 100, 3), dtype=np.uint8), "pancard", "HNOPK9579N")

    assert res.is_id_matched is False
    assert res.extracted_id == "ABCDE1234F"
    assert any("does not match" in r.lower() for r in res.failure_reasons)