"""Tests for exact 32-kecamatan MARCOS/TOPSIS/MABAC parity, alpha tuning, What-If Cibingbin, and scenario CRUD."""

from __future__ import annotations

import csv
import hashlib

from app.config import GMAPS_TOOLKIT_ROOT


def test_mcdm_alpha_05_exact_parity_with_research_csv(client) -> None:
    resp = client.get("/api/v1/mcdm/rankings?alpha=0.5")
    assert resp.status_code == 200
    payload = resp.json()
    api_rows = payload["rankings"]
    assert len(api_rows) == 32

    csv_path = GMAPS_TOOLKIT_ROOT / "outputs" / "analysis" / "mcdm_rankings.csv"
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        expected_rows = list(csv.DictReader(handle))

    assert len(expected_rows) == 32
    for api_r, exp_r in zip(api_rows, expected_rows):
        assert api_r["destination_id"] == exp_r["destination_id"]
        assert int(api_r["marcos_rank"]) == int(exp_r["marcos_rank"])
        assert abs(float(api_r["marcos_score"]) - float(exp_r["marcos_score"])) < 1e-6
        assert int(api_r["topsis_rank"]) == int(exp_r["topsis_rank"])
        assert abs(float(api_r["topsis_score"]) - float(exp_r["topsis_score"])) < 1e-6
        assert int(api_r["mabac_rank"]) == int(exp_r["mabac_rank"])
        assert abs(float(api_r["mabac_score"]) - float(exp_r["mabac_score"])) < 1e-6

    by_id = {r["destination_id"]: r for r in api_rows}
    assert by_id["KEC_KUNINGAN"]["marcos_rank"] == 1
    assert abs(by_id["KEC_KUNINGAN"]["marcos_score"] - 0.787502) < 1e-6
    assert by_id["KEC_CIBINGBIN"]["marcos_rank"] == 21
    assert abs(by_id["KEC_CIBINGBIN"]["marcos_score"] - 0.259939) < 1e-6


def test_alpha_bounds_and_validation(client) -> None:
    assert client.get("/api/v1/mcdm/rankings?alpha=0.0").status_code == 200
    assert client.get("/api/v1/mcdm/rankings?alpha=1.0").status_code == 200
    assert client.get("/api/v1/mcdm/rankings?alpha=1.5").status_code == 400


def test_whatif_cibingbin_improves_rank_without_mutating_baseline(client) -> None:
    features_csv = GMAPS_TOOLKIT_ROOT / "outputs" / "analysis" / "spatial_destination_features.csv"
    before_hash = hashlib.sha256(features_csv.read_bytes()).hexdigest()

    resp = client.post(
        "/api/v1/mcdm/simulate",
        json={
            "alpha": 0.5,
            "overrides": [
                {
                    "destination_id": "KEC_CIBINGBIN",
                    "criteria": {
                        "nearest_health_km": 5.0,
                        "accommodation_3km": 5,
                        "transport_access_3km": 2,
                    },
                }
            ],
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    changed = data["changed_destinations"][0]
    assert changed["destination_id"] == "KEC_CIBINGBIN"
    assert changed["baseline"]["marcos_rank"] == 21
    assert changed["simulated"]["marcos_rank"] < 21
    assert changed["delta"]["marcos_rank_change"] > 0
    assert changed["delta"]["marcos_score_change"] > 0

    after_hash = hashlib.sha256(features_csv.read_bytes()).hexdigest()
    assert before_hash == after_hash


def test_scenario_crud_sqlite(client) -> None:
    create_resp = client.post(
        "/api/v1/mcdm/scenarios",
        json={
            "name": "Intervensi Kesehatan & Homestay Cibingbin",
            "description": "Menurunkan jarak faskes ke 5 km dan menambah 5 akomodasi.",
            "alpha": 0.5,
            "overrides": [
                {
                    "destination_id": "KEC_CIBINGBIN",
                    "criteria": {"nearest_health_km": 5.0, "accommodation_3km": 5},
                }
            ],
        },
    )
    assert create_resp.status_code == 201
    sid = create_resp.json()["scenario_id"]

    list_resp = client.get("/api/v1/mcdm/scenarios")
    assert list_resp.status_code == 200
    ids = [s["scenario_id"] for s in list_resp.json()["scenarios"]]
    assert sid in ids

    del_resp = client.delete(f"/api/v1/mcdm/scenarios/{sid}")
    assert del_resp.status_code == 200
    assert del_resp.json()["deleted"] is True
