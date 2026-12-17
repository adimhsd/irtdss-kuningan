"""Module 1: Tourism GIS Dashboard endpoints (32 kecamatan polygons and 361 OSM ODbL POIs)."""

from __future__ import annotations

from fastapi import APIRouter, Query, Request

from app.schemas import ApiError

router = APIRouter(prefix="/gis", tags=["gis"])


@router.get("/kecamatan")
async def get_kecamatan_geojson(request: Request) -> dict:
    return request.app.state.data_store.kecamatan_geojson


@router.get("/kecamatan/{destination_id}")
async def get_kecamatan_detail(destination_id: str, request: Request) -> dict:
    ds = request.app.state.data_store
    did = destination_id.strip().upper()
    profile = ds.kecamatan_by_id.get(did)
    if profile is None:
        raise ApiError(
            status_code=404,
            code="DESTINATION_NOT_FOUND",
            message=f"Kecamatan {destination_id!r} tidak ditemukan.",
        )

    county_medians = ds.get_medians(corridor_id=None)
    corridor_medians = ds.get_medians(corridor_id=profile["corridor_id"])
    e3_row = ds.e3_by_id.get(did)
    dss_row = ds.dss_by_id.get(did)
    related_docs = [
        d
        for d in ds.policy_docs_enriched
        if d["destination_id"] == did or d["destination_id"] == "POLICY_GLOBAL"
    ]
    # Surface kecamatan-specific docs first
    related_docs.sort(key=lambda d: (0 if d["destination_id"] == did else 1, d["doc_id"]))

    return {
        "profile": profile,
        "county_medians": county_medians,
        "corridor_medians": corridor_medians,
        "e3_policy_action": e3_row,
        "dss_brief": dss_row,
        "related_policy_docs": related_docs[:8],
    }


@router.get("/osm-pois")
async def get_osm_pois(
    request: Request,
    kecamatan: str | None = Query(default=None),
    bucket: str | None = Query(default=None),
    limit: int = Query(default=500, ge=1, le=1000),
) -> dict:
    ds = request.app.state.data_store
    features = ds.osm_pois_geojson.get("features", [])
    kec_filter = kecamatan.strip().lower() if kecamatan and kecamatan.strip() else None
    bucket_filter = bucket.strip().lower() if bucket and bucket.strip() else None

    filtered = []
    for feat in features:
        props = feat.get("properties") or {}
        if kec_filter and str(props.get("kecamatan") or "").strip().lower() != kec_filter:
            continue
        if bucket_filter and str(props.get("support_bucket") or "").strip().lower() != bucket_filter:
            continue
        filtered.append(feat)
        if len(filtered) >= limit:
            break

    return {
        "type": "FeatureCollection",
        "attribution": "(c) OpenStreetMap contributors (ODbL 1.0)",
        "total_matched": len(filtered),
        "features": filtered,
    }
