from __future__ import annotations

import math

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pytest

from nour.app import app as demo_app
from nour.drift import categorical_psi, drift_report, psi
from nour.fallback import rule_based_risk
from nour.guards import find_pii, redact
from nour.service import PredictRequest, ShortageService, band_for, create_app

BASE_PAYLOAD = {
    "branch_id": "BR-014",
    "item_code": "NP-10423",
    "weeks_of_cover": 1.5,
    "supplier_lead_time_days": 30,
    "orders_last_4w": 120,
    "supplier_fill_rate": 0.6,
    "pharmacist_note": "",
}
DEFAULT_RANGES = {
    "weeks_of_cover": (0.0, 26.0),
    "supplier_lead_time_days": (0, 90),
}


class ConstantModel:
    def __init__(self, p: float):
        self.p = p

    def predict_proba(self, X):
        return np.array([[1.0 - self.p, self.p]] * len(X))


class SpyModel:
    def __init__(self, p: float = 0.42):
        self.p = p
        self.calls: list[np.ndarray] = []

    def predict_proba(self, X):
        self.calls.append(np.array(X, copy=True))
        return np.array([[1.0 - self.p, self.p]] * len(X))


class BrokenModel:
    def predict_proba(self, X):
        raise RuntimeError("model unavailable")


def _reference_psi(reference, current, n_bins: int = 10, eps: float = 1e-4) -> float:
    ref = np.asarray(reference, dtype=float).ravel()
    cur = np.asarray(current, dtype=float).ravel()
    ref = ref[~np.isnan(ref)]
    cur = cur[~np.isnan(cur)]
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, n_bins + 1))[1:-1])
    k = len(edges) + 1
    r = np.maximum(np.bincount(np.searchsorted(edges, ref, side="right"), minlength=k) / len(ref), eps)
    c = np.maximum(np.bincount(np.searchsorted(edges, cur, side="right"), minlength=k) / len(cur), eps)
    return float(np.sum((c - r) * np.log(c / r)))


def test_psi_matches_reference_property():
    rng = np.random.default_rng(12345)
    for i in range(30):
        n_ref = int(rng.integers(20, 1500))
        n_cur = int(rng.integers(20, 1500))
        n_bins = int(rng.choice([1, 2, 5, 10, 15, 20]))
        kind = i % 5
        if kind == 0:
            ref = rng.normal(0, 1, n_ref)
            cur = rng.normal(0.5, 1.3, n_cur)
        elif kind == 1:
            ref = rng.exponential(2.0, n_ref)
            cur = rng.exponential(3.5, n_cur)
        elif kind == 2:
            ref = rng.integers(0, 4, n_ref).astype(float)
            cur = rng.integers(0, 6, n_cur).astype(float)
        elif kind == 3:
            ref = rng.uniform(-10, 10, (n_ref, 1))
            cur = rng.uniform(-5, 15, (1, n_cur))
        else:
            ref = rng.normal(0, 1, n_ref)
            cur = rng.normal(-0.8, 0.7, n_cur)
            ref[rng.random(n_ref) < 0.1] = np.nan
            cur[rng.random(n_cur) < 0.15] = np.nan

        got = psi(ref, cur, n_bins=n_bins)
        expected = _reference_psi(ref, cur, n_bins=n_bins)
        assert math.isclose(got, expected, abs_tol=1e-9, rel_tol=1e-9)


def test_psi_behaviour_and_edge_cases():
    rng = np.random.default_rng(7)
    ref = rng.normal(0, 1, 4000)
    assert psi(ref, ref) == 0.0
    assert psi(ref, rng.normal(0, 1, 4000)) < 0.02
    assert psi(ref, rng.normal(2.0, 1, 4000)) > 0.25
    assert psi(ref, -ref) >= 0.0

    # Constant reference must not raise
    const = np.full(100, 5.0)
    assert psi(const, const) == 0.0
    assert psi(const, np.full(100, 2.0)) > 1.0

    # NaNs ignored
    assert math.isclose(psi([1.0, np.nan, 2.0, 3.0], [1.0, 2.0, 3.0, np.nan]), 0.0, abs_tol=1e-12)

    # Empty or all-NaN raises ValueError
    with pytest.raises(ValueError):
        psi([], [1.0, 2.0])
    with pytest.raises(ValueError):
        psi([1.0, 2.0], [np.nan, np.nan])
    with pytest.raises(ValueError):
        psi([np.nan], [1.0])


def test_categorical_psi_and_drift_report():
    ref_cat = pd.Series(["analgesic", "antibiotic", None, "analgesic"])
    cur_cat = pd.Series(["analgesic", "antibiotic", "biologic", np.nan, "biologic"])
    score = categorical_psi(ref_cat, cur_cat)
    assert score > 1.0

    with pytest.raises(ValueError):
        categorical_psi([None, np.nan], ["a"])

    ref_df = pd.DataFrame(
        {
            "num_psi_drift": np.linspace(0, 10, 100),
            "num_miss_drift": np.concatenate([np.linspace(0, 10, 80), np.full(20, np.nan)]),
            "num_stable": np.linspace(0, 10, 100),
            "cat_drift": ["a"] * 90 + ["b"] * 10,
            "cat_stable": ["x"] * 50 + ["y"] * 50,
        }
    )
    cur_df = pd.DataFrame(
        {
            "num_psi_drift": np.linspace(5, 15, 100),
            # 0.2 -> 0.3 tests exact 0.1 missing-rate jump despite 0.3 - 0.2 IEEE float quirk
            "num_miss_drift": np.concatenate([np.linspace(0, 10, 70), np.full(30, np.nan)]),
            "num_stable": np.linspace(0, 10, 100),
            "cat_drift": ["a"] * 90 + ["new_cat"] * 10,
            "cat_stable": ["x"] * 50 + ["y"] * 50,
        }
    )
    rep = drift_report(
        ref_df,
        cur_df,
        numeric=["num_psi_drift", "num_miss_drift", "num_stable"],
        categorical=["cat_drift", "cat_stable"],
        threshold=0.2,
    )
    assert rep["drifted_columns"] == ["cat_drift", "num_miss_drift", "num_psi_drift"]
    assert rep["columns"]["num_stable"]["drifted"] is False
    assert rep["columns"]["cat_stable"]["drifted"] is False
    assert rep["columns"]["num_miss_drift"]["drifted"] is True


def test_national_id_validation_cases():
    valid_ids = [
        "29001011234567",  # 1990-01-01, gov 12
        "30002290112345",  # 2000-02-29 leap year, gov 01
        "32402298812345",  # 2024-02-29 leap year, gov 88
        "٢٩٠٠١٠١١٢٣٤٥٦٧",  # Arabic-Indic
        "۳۲۴۰۲۲۹۸۸۱۲۳۴۵",  # Persian
        "2٩0٠1۰1٣5۱۲۳۴۵",  # Mixed ASCII/Arabic-Indic/Persian, gov 35
    ]
    for nid in valid_ids:
        found = find_pii(f"id:{nid}.")
        assert len(found) == 1, f"Expected match for {nid}"
        assert found[0]["type"] == "NATIONAL_ID"

    for gov in (*range(1, 5), *range(11, 20), *range(21, 30), *range(31, 36), 88):
        nid = f"2900101{gov:02d}12345"
        found = find_pii(nid)
        assert len(found) == 1 and found[0]["type"] == "NATIONAL_ID", f"Gov {gov:02d} failed"

    invalid_ids = [
        "19001011234567",   # wrong century digit 1
        "40001011234567",   # wrong century digit 4
        "29013011234567",   # month 13
        "29000011234567",   # month 00
        "29004311234567",   # April 31
        "20002291234567",   # 1900-02-29 not leap year
        "30102291234567",   # 2001-02-29 not leap year
        "29001010034567",   # invalid gov 00
        "29001010534567",   # invalid gov 05
        "29001011034567",   # invalid gov 10
        "29001012034567",   # invalid gov 20
        "29001013034567",   # invalid gov 30
        "29001013634567",   # invalid gov 36
        "29001018734567",   # invalid gov 87
        "29001019934567",   # invalid gov 99
        "2900101123456",    # 13 digits
        "290010112345678",  # 15 digits
        "29001011234567٠",  # 15 mixed digits
        "2900101 1234567",  # spaces not allowed in national ID
    ]
    for bad in invalid_ids:
        assert find_pii(bad) == [], f"Should not match {bad}"

    # National ID containing 11-digit phone pattern inside must resolve to NATIONAL_ID only
    nid_with_phone_suffix = "20101010123456"
    found = find_pii(nid_with_phone_suffix)
    assert found == [{"type": "NATIONAL_ID", "start": 0, "end": 14}]


def test_phone_formats_and_boundaries():
    valid_phones = [
        "01012345678",
        "01112345678",
        "01212345678",
        "01512345678",
        "+201012345678",
        "00201012345678",
        "201012345678",
        "010 1234 5678",
        "010-1234-5678",
        "+2 010 1234 5678",
        "+20-10-1234-5678",
        "00 2 010 1234 5678",
        "002-015-123-45-678",
        "2-012-1234-5678",
        "٠١٠١٢٣٤٥٦٧٨",
        "۰۱۲۱۲۳۴۵۶۷۸",
        "+2٠١5-12۳4 5٦78",
    ]
    for phone in valid_phones:
        found = find_pii(f"call {phone} now")
        assert len(found) == 1, f"Expected phone match for {phone!r}, got {found}"
        assert found[0]["type"] == "PHONE"
        assert f"call {phone} now"[found[0]["start"] : found[0]["end"]] == phone

    invalid_phones = [
        "01312345678",      # invalid operator 013
        "01412345678",      # invalid operator 014
        "0101234567",       # 10 digits
        "010123456789",     # 12 digits
        "101012345678",     # 12 digits starting with 1
        "2010123456789",    # 13 digits
        "9201012345678",    # 13 digits
        "+2010123456789",   # +2 + 12 digits
        "002010123456789",  # 002 + 12 digits
        "+01012345678",     # + without 2
        "++201012345678",   # double +
        "+00201012345678",  # + before 002
        "010  1234 5678",   # double space
    ]
    for bad in invalid_phones:
        assert find_pii(bad) == [], f"Should not match {bad!r}"


def test_redaction_offsets_and_bystanders():
    sample = (
        "Branch BR-014 item NP-10423 price 150.50 EGP on 2026-12-01 ref 0101234567; "
        "patient ١: 29001011234567 & tel +20 10-1234-5678"
    )
    redacted, found = redact(sample)
    assert [f["type"] for f in found] == ["NATIONAL_ID", "PHONE"]
    assert sample[found[0]["start"] : found[0]["end"]] == "29001011234567"
    assert sample[found[1]["start"] : found[1]["end"]] == "+20 10-1234-5678"
    assert "BR-014" in redacted
    assert "NP-10423" in redacted
    assert "150.50 EGP" in redacted
    assert "2026-12-01" in redacted
    assert "0101234567" in redacted
    assert "[NATIONAL_ID]" in redacted
    assert "[PHONE]" in redacted

    clean = "Order NP-10423 for BR-014 costs 99.50 EGP, batch 1234567890 on 2026-11-30."
    assert redact(clean) == (clean, [])


def test_request_validation_and_band_boundaries():
    client = TestClient(create_app(ShortageService(ConstantModel(0.5), "v1", DEFAULT_RANGES)))
    bad_cases = [
        {"branch_id": "14"},
        {"branch_id": "BR-14"},
        {"branch_id": "BR-٠١٤"},
        {"item_code": "NP-1234"},
        {"item_code": "np-10423"},
        {"weeks_of_cover": -0.1},
        {"weeks_of_cover": 52.1},
        {"supplier_lead_time_days": -1},
        {"supplier_lead_time_days": 181},
        {"supplier_lead_time_days": 10.5},
        {"orders_last_4w": -1},
        {"supplier_fill_rate": -0.01},
        {"supplier_fill_rate": 1.01},
        {"pharmacist_note": "x" * 501},
        {"unknown_field": 123},
    ]
    for override in bad_cases:
        resp = client.post("/predict", json={**BASE_PAYLOAD, **override})
        assert resp.status_code == 422, f"Expected 422 for {override}"

    # Valid boundary request without optional pharmacist_note
    payload_no_note = {k: v for k, v in BASE_PAYLOAD.items() if k != "pharmacist_note"}
    ok_resp = client.post("/predict", json={**payload_no_note, "weeks_of_cover": 0.0, "orders_last_4w": 0})
    assert ok_resp.status_code == 200
    assert ok_resp.json()["note_redacted"] == ""

    assert band_for(0.2999) == "low"
    assert band_for(0.3) == "medium"
    assert band_for(0.6999) == "medium"
    assert band_for(0.7) == "high"


def test_fallbacks_and_range_guard():
    expected_fb = rule_based_risk(
        BASE_PAYLOAD["weeks_of_cover"],
        BASE_PAYLOAD["supplier_fill_rate"],
        BASE_PAYLOAD["supplier_lead_time_days"],
    )

    # Broken model -> model_error
    svc_err = ShortageService(BrokenModel(), "v1", DEFAULT_RANGES)
    out_err = svc_err.predict(PredictRequest(**BASE_PAYLOAD))
    assert out_err.source == "fallback"
    assert out_err.risk == expected_fb
    assert svc_err.log[-1]["reason"] == "model_error"

    # Invalid outputs -> invalid_output
    for bad_prob in [float("nan"), float("inf"), float("-inf"), 1.2, -0.1]:
        svc_inv = ShortageService(ConstantModel(bad_prob), "v1", DEFAULT_RANGES)
        out_inv = svc_inv.predict(PredictRequest(**BASE_PAYLOAD))
        assert out_inv.source == "fallback"
        assert out_inv.risk == expected_fb
        assert svc_inv.log[-1]["reason"] == "invalid_output"

    # Out-of-range skips model; inclusive boundary calls model with exact feature order
    spy = SpyModel(0.42)
    svc_range = ShortageService(spy, "v1", DEFAULT_RANGES)
    out_oor = svc_range.predict(PredictRequest(**{**BASE_PAYLOAD, "weeks_of_cover": 26.1}))
    assert out_oor.source == "fallback"
    assert svc_range.log[-1]["reason"] == "out_of_range"
    assert len(spy.calls) == 0

    out_bound = svc_range.predict(
        PredictRequest(**{**BASE_PAYLOAD, "weeks_of_cover": 26.0, "supplier_lead_time_days": 90})
    )
    assert out_bound.source == "model"
    assert svc_range.log[-1]["reason"] is None
    assert len(spy.calls) == 1
    assert spy.calls[0].shape == (1, 4)
    assert np.allclose(spy.calls[0], [[26.0, 90.0, 120.0, 0.6]])


def test_logs_no_pii_and_health_metrics():
    svc = ShortageService(ConstantModel(0.5), "v2.3", DEFAULT_RANGES)
    client = TestClient(create_app(svc))

    assert client.get("/health").json() == {"status": "ok", "model_version": "v2.3"}
    assert client.get("/metrics").json() == {
        "requests": 0,
        "fallbacks": 0,
        "fallback_rate": 0.0,
        "p95_latency_ms": 0.0,
    }

    secrets = [
        "29001011234567",
        "30002290112345",
        "٢٩٠٠١٠١١٢٣٤٥٦٧",
        "01012345678",
        "+201112345678",
        "00201212345678",
        "201512345678",
        "٠١٠ ١٢٣٤ ٥٦٧٨",
        "012-1234-5678",
        "32402298812345",
    ]
    for i, secret in enumerate(secrets):
        woc = 30.0 if i < 3 else 5.0  # 3 out-of-range fallbacks, 7 model hits
        resp = client.post(
            "/predict",
            json={
                **BASE_PAYLOAD,
                "weeks_of_cover": woc,
                "pharmacist_note": f"Call patient {secret} urgently",
            },
        )
        assert resp.status_code == 200
        assert secret not in resp.text

    log_blob = repr(svc.log)
    for secret in secrets:
        assert secret not in log_blob

    m = client.get("/metrics").json()
    assert m["requests"] == 10
    assert m["fallbacks"] == 3
    assert math.isclose(m["fallback_rate"], 0.3)
    assert m["p95_latency_ms"] >= 0.0

    # Verify provided demo app also responds cleanly
    demo_client = TestClient(demo_app)
    assert demo_client.get("/health").json()["status"] == "ok"
    assert demo_client.post("/predict", json=BASE_PAYLOAD).status_code == 200
