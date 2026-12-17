"""Module 2: Tourism Analytics overview, corridor comparison, and multi-kecamatan radar comparator."""

from __future__ import annotations

from collections import Counter

from fastapi import APIRouter, Query, Request

from app.db import get_connection
from app.schemas import ApiError

router = APIRouter(prefix="/analytics", tags=["analytics"])

COMPARE_CRITERIA = (
    ("zone_google_poi_count", "benefit", "Lokasi Komersial Zona"),
    ("zone_google_mean_rating", "benefit", "Rata-rata Rating Zona"),
    ("zone_google_total_reviews", "benefit", "Total Ulasan Zona"),
    ("zone_google_mean_sentiment", "benefit", "Sentimen Ulasan Zona"),
    ("poi_count_3km", "benefit", "Fasilitas OSM (3 km)"),
    ("accommodation_3km", "benefit", "Akomodasi OSM (3 km)"),
    ("transport_access_3km", "benefit", "Akses Transportasi (3 km)"),
    ("poi_shannon_diversity_3km", "benefit", "Keragaman Amenitas (Shannon)"),
    ("nearest_health_km", "cost", "Kedekatan Layanan Kesehatan"),
)


@router.get("/overview")
async def get_analytics_overview(request: Request) -> dict:
    ds = request.app.state.data_store
    profiles = list(ds.kecamatan_by_id.values())

    corridor_counts = Counter(p["corridor_id"] for p in profiles)
    dominant_counts = Counter(p["dominant_category"] for p in profiles if p["dominant_category"])
    anomalies = [p for p in profiles if p["osm_vgi_anomaly_flag"] != "normal"]

    conn = get_connection(request.app.state.settings.db_path)
    try:
        kr_row = conn.execute(
            "SELECT COUNT(*) AS cnt, AVG(rating_1_5) AS avg_rating FROM kunreview_submissions"
        ).fetchone()
    finally:
        conn.close()

    # Compute key north-vs-south ratio from marcos_score C1/C2 vs C3 medians
    c1_c2 = [p["marcos_score"] for p in profiles if p["corridor_id"] in {"C1", "C2"}]
    c3 = [p["marcos_score"] for p in profiles if p["corridor_id"] == "C3"]
    c1_c2_mean = sum(c1_c2) / max(1, len(c1_c2))
    c3_mean = sum(c3) / max(1, len(c3))

    return {
        "kpis": {
            "total_kecamatan": len(profiles),
            "total_osm_pois": len(ds.osm_pois_geojson.get("features", [])),
            "total_google_place_ids": ds.compute_place_id_refresh_tracker()["total_place_ids"],
            "corridor_counts": dict(sorted(corridor_counts.items())),
            "north_urban_vs_c3_marcos_ratio": round(c1_c2_mean / max(1e-6, c3_mean), 2),
            "kunreview_count": int(kr_row["cnt"]) if kr_row else 0,
            "kunreview_mean_rating": round(float(kr_row["avg_rating"]), 2) if kr_row and kr_row["avg_rating"] else None,
        },
        "corridor_stats": ds.e1_corridor_rows,
        "osm_vgi_anomalies": anomalies,
        "dominant_categories": [
            {"category": cat, "count": cnt} for cat, cnt in dominant_counts.most_common()
        ],
        "kecamatan_rows": sorted(profiles, key=lambda x: x["marcos_rank"]),
    }


@router.get("/compare")
async def compare_kecamatan(
    request: Request,
    ids: str = Query(..., description="2 sampai 4 destination_id dipisah koma"),
) -> dict:
    ds = request.app.state.data_store
    raw_ids = [s.strip().upper() for s in ids.split(",") if s.strip()]
    unique_ids = list(dict.fromkeys(raw_ids))
    if len(unique_ids) < 2 or len(unique_ids) > 4:
        raise ApiError(
            status_code=400,
            code="INVALID_COMPARE_COUNT",
            message="Parameter 'ids' wajib berisi 2 sampai 4 destination_id unik.",
        )

    selected = []
    for did in unique_ids:
        p = ds.kecamatan_by_id.get(did)
        if p is None:
            raise ApiError(
                status_code=404,
                code="DESTINATION_NOT_FOUND",
                message=f"Kecamatan {did!r} tidak ditemukan.",
            )
        selected.append(p)

    all_profiles = list(ds.kecamatan_by_id.values())
    bounds: dict[str, tuple[float, float]] = {}
    for key, _dir, _lbl in COMPARE_CRITERIA:
        vals = [float(r[key]) for r in all_profiles]
        bounds[key] = (min(vals), max(vals))

    radar_series = []
    for key, direction, label in COMPARE_CRITERIA:
        lo, hi = bounds[key]
        span = hi - lo if (hi - lo) > 1e-12 else 1.0
        entry = {"criterion": key, "label": label, "direction": direction}
        for p in selected:
            raw_val = float(p[key])
            norm = (raw_val - lo) / span if direction == "benefit" else (hi - raw_val) / span
            entry[p["destination_id"]] = round(max(0.0, min(1.0, norm)), 4)
        radar_series.append(entry)

    return {
        "destinations": selected,
        "radar_series": radar_series,
    }
