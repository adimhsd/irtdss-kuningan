"""Tests for GIS, Analytics, Recommendations, Monitoring Snapshots, KunReview PII redaction, and Benchmark queries."""

from __future__ import annotations


def test_gis_and_analytics_endpoints(client) -> None:
    g_kec = client.get("/api/v1/gis/kecamatan")
    assert g_kec.status_code == 200
    feats = g_kec.json()["features"]
    assert len(feats) == 32

    cib = client.get("/api/v1/gis/kecamatan/KEC_CIBINGBIN")
    assert cib.status_code == 200
    prof = cib.json()["profile"]
    assert prof["kecamatan"] == "Cibingbin"
    assert prof["is_landslide_art32"] is True
    assert abs(prof["nearest_health_km"] - 17.766) < 1e-3

    osm_all = client.get("/api/v1/gis/osm-pois")
    assert osm_all.status_code == 200
    assert osm_all.json()["total_matched"] == 361

    osm_tour = client.get("/api/v1/gis/osm-pois?bucket=tourism_cluster")
    assert osm_tour.status_code == 200
    assert 50 <= osm_tour.json()["total_matched"] <= 200

    ov = client.get("/api/v1/analytics/overview")
    assert ov.status_code == 200
    assert ov.json()["kpis"]["total_kecamatan"] == 32
    assert len(ov.json()["osm_vgi_anomalies"]) == 2

    cmp_resp = client.get("/api/v1/analytics/compare?ids=KEC_KUNINGAN,KEC_JALAKSANA,KEC_CIBINGBIN")
    assert cmp_resp.status_code == 200
    assert len(cmp_resp.json()["destinations"]) == 3
    assert len(cmp_resp.json()["radar_series"]) == 9


def test_recommendations_snapshots_and_kunreview_pii(client) -> None:
    rec = client.get("/api/v1/recommendations")
    assert rec.status_code == 200
    assert rec.json()["total"] == 13

    rec_csv = client.get("/api/v1/recommendations?format=csv")
    assert rec_csv.status_code == 200
    assert "text/csv" in rec_csv.headers["content-type"]

    snaps = client.get("/api/v1/monitoring/snapshots")
    assert snaps.status_code == 200
    assert any(s["snapshot_id"] == "2026-Q4-BASELINE" for s in snaps.json()["snapshots"])

    # Reject KunReview without consent
    bad_kr = client.post(
        "/api/v1/kunreview/submissions",
        json={
            "destination_id": "KEC_CIBINGBIN",
            "rating_1_5": 4,
            "review_text": "Air Panas Ciangir sangat nyaman dikunjungi akhir pekan.",
            "visit_date": "2026-12-10",
            "consent_confirmed": False,
        },
    )
    assert bad_kr.status_code == 422

    # Submit review with email, phone, and 16-digit NIK -> must redact all PII
    good_kr = client.post(
        "/api/v1/kunreview/submissions",
        json={
            "destination_id": "KEC_CIBINGBIN",
            "rating_1_5": 5,
            "review_text": "Tempatnya bersih, hubungi budi@example.com atau 081234567890 NIK 3208012345678901.",
            "visit_date": "2026-12-15",
            "aspect_labels": "kebersihan;fasilitas",
            "consent_confirmed": True,
        },
    )
    assert good_kr.status_code == 201
    kr_data = good_kr.json()
    assert kr_data["pii_redacted_count"] >= 3
    assert "[EMAIL]" in kr_data["review_text_clean"]
    assert "[PHONE]" in kr_data["review_text_clean"]
    assert "[NIK]" in kr_data["review_text_clean"]
    assert "budi@example.com" not in kr_data["review_text_clean"]

    kr_sum = client.get("/api/v1/kunreview/summary")
    assert kr_sum.status_code == 200
    assert kr_sum.json()["total_submissions"] >= 1

    kr_csv = client.get("/api/v1/kunreview/summary?format=csv")
    assert kr_csv.status_code == 200
    assert "primary_survey_cc_by_4" in kr_csv.text

    new_snap = client.post(
        "/api/v1/monitoring/snapshots",
        json={
            "label": "Evaluasi Q4 + KunReview",
            "period_tag": "2026-Q4-REV1",
            "alpha": 0.5,
            "include_kunreview": True,
        },
    )
    assert new_snap.status_code == 201
    assert new_snap.json()["destination_count"] == 32


def test_benchmark_queries_count(client) -> None:
    resp = client.get("/api/v1/benchmark/queries")
    assert resp.status_code == 200
    assert resp.json()["total"] == 28
