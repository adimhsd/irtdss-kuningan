"""Read-only data loader combining GeoJSON, OSM POI, spatial features, MCDM outputs, E1/E3, policy corpus, and place_ids tracker."""

from __future__ import annotations

import csv
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from gmaps_research.compliance import (
    assert_no_forbidden_google_fields,
    assert_no_per_place_google_attributes,
    parse_utc_iso,
)
from gmaps_research.spatial_features import classify_osm_support_bucket

from app.config import map_doc_id_to_pdfs


def _to_int(val: Any, default: int = 0) -> int:
    try:
        s = str(val if val is not None else "").strip()
        return int(float(s)) if s else default
    except (TypeError, ValueError):
        return default


def _to_float(val: Any, default: float = 0.0) -> float:
    try:
        s = str(val if val is not None else "").strip()
        return float(s) if s else default
    except (TypeError, ValueError):
        return default


def _to_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    return str(val or "").strip().lower() in {"1", "true", "yes", "ya"}


class DataStore:
    """In-memory read-only store grounded directly in gmaps-research-toolkit outputs."""

    def __init__(self, toolkit_root: Path) -> None:
        self.toolkit_root = Path(toolkit_root).resolve()

        self.boundary_path = self.toolkit_root / "data" / "publishable" / "boundaries" / "kabupaten_kuningan_kecamatan.geojson"
        self.osm_pois_path = self.toolkit_root / "data" / "publishable" / "open_poi_raw" / "pois_raw.geojson"
        self.spatial_features_path = self.toolkit_root / "outputs" / "analysis" / "spatial_destination_features.csv"
        self.mcdm_rankings_path = self.toolkit_root / "outputs" / "analysis" / "mcdm_rankings.csv"
        self.mcdm_weights_path = self.toolkit_root / "outputs" / "analysis" / "mcdm_weights.json"
        self.mcdm_robustness_path = self.toolkit_root / "outputs" / "analysis" / "mcdm_robustness.json"
        self.dss_recommendations_path = self.toolkit_root / "outputs" / "analysis" / "dss_recommendations.json"
        self.e1_typology_path = (
            self.toolkit_root / "experiments" / "thm_reproducibility" / "tables" / "e1_kecamatan_typology_and_features.csv"
        )
        self.e1_corridor_path = (
            self.toolkit_root / "experiments" / "thm_reproducibility" / "tables" / "e1_corridor_descriptive_and_gini.csv"
        )
        self.e3_matrix_path = (
            self.toolkit_root / "experiments" / "thm_reproducibility" / "tables" / "e3_dmo_explainable_policy_matrix.csv"
        )
        self.policy_corpus_path = (
            self.toolkit_root / "data" / "publishable" / "policy_corpus" / "kuningan_public_policy_corpus.csv"
        )
        self.pdf_dir = self.toolkit_root / "data" / "publishable" / "policy_corpus" / "source_pdfs"
        self.place_ids_path = self.toolkit_root / "data" / "publishable" / "google_reproducible" / "place_ids.csv"
        self.benchmark_queries_path = (
            self.toolkit_root / "experiments" / "thm_reproducibility" / "tables" / "rag_dmo_benchmark_queries.json"
        )

        # Load core CSV and JSON files
        self.spatial_raw_rows: list[dict[str, Any]] = self._read_csv(self.spatial_features_path)
        self.rankings_raw_rows: list[dict[str, Any]] = self._read_csv(self.mcdm_rankings_path)
        self.e1_typology_rows: list[dict[str, Any]] = self._read_csv(self.e1_typology_path)
        self.e1_corridor_rows: list[dict[str, Any]] = self._read_csv(self.e1_corridor_path)
        self.e3_matrix_rows: list[dict[str, Any]] = self._read_csv(self.e3_matrix_path)
        self.policy_corpus_rows: list[dict[str, Any]] = self._read_csv(self.policy_corpus_path)

        self.mcdm_weights: dict[str, Any] = json.loads(self.mcdm_weights_path.read_text(encoding="utf-8"))
        self.mcdm_robustness: dict[str, Any] = json.loads(self.mcdm_robustness_path.read_text(encoding="utf-8"))
        self.dss_recommendations: dict[str, Any] = json.loads(self.dss_recommendations_path.read_text(encoding="utf-8"))
        self.benchmark_queries: list[dict[str, Any]] = json.loads(
            self.benchmark_queries_path.read_text(encoding="utf-8")
        )

        # Enforce strict ToS checks on baseline data upon startup
        assert_no_forbidden_google_fields(self.spatial_raw_rows, context="spatial_destination_features")
        assert_no_per_place_google_attributes(self.spatial_raw_rows, context="spatial_destination_features")
        assert_no_forbidden_google_fields(self.rankings_raw_rows, context="mcdm_rankings")
        assert_no_forbidden_google_fields(self.dss_recommendations, context="dss_recommendations")

        # Build lookups
        self.rankings_by_id: dict[str, dict[str, Any]] = {
            row["destination_id"]: row for row in self.rankings_raw_rows
        }
        self.e1_by_id: dict[str, dict[str, Any]] = {
            row["destination_id"]: row for row in self.e1_typology_rows
        }
        self.e3_by_id: dict[str, dict[str, Any]] = {
            row["destination_id"]: row for row in self.e3_matrix_rows
        }
        self.dss_by_id: dict[str, dict[str, Any]] = {
            str(item.get("destination_id") or ""): item
            for item in self.dss_recommendations.get("recommendations", [])
            if item.get("destination_id")
        }

        self.policy_docs_enriched: list[dict[str, Any]] = []
        self.policy_by_doc_id: dict[str, dict[str, Any]] = {}
        for row in self.policy_corpus_rows:
            doc_id = str(row["doc_id"]).strip()
            primary_pdf, secondary_pdfs = map_doc_id_to_pdfs(doc_id)
            enriched = {
                "doc_id": doc_id,
                "destination_id": str(row.get("destination_id") or "POLICY_GLOBAL").strip(),
                "destination_name": str(row.get("destination_name") or "").strip(),
                "kecamatan": str(row.get("kecamatan") or "").strip(),
                "source_type": str(row.get("source_type") or "").strip(),
                "document_ref": str(row.get("document_ref") or "").strip(),
                "article_section": str(row.get("article_section") or "").strip(),
                "year": str(row.get("year") or "").strip(),
                "license": str(row.get("license") or "").strip(),
                "text": str(row.get("text") or "").strip(),
                "pdf_filename": primary_pdf,
                "secondary_pdfs": secondary_pdfs,
                "pdf_url": f"/api/v1/policies/pdfs/{primary_pdf}" if primary_pdf else None,
            }
            self.policy_docs_enriched.append(enriched)
            self.policy_by_doc_id[doc_id] = enriched

        self.kecamatan_by_id: dict[str, dict[str, Any]] = {}
        self.kecamatan_by_code: dict[str, dict[str, Any]] = {}
        self.kecamatan_by_name: dict[str, dict[str, Any]] = {}
        for srow in self.spatial_raw_rows:
            did = str(srow["destination_id"]).strip()
            rrow = self.rankings_by_id.get(did, {})
            erow = self.e1_by_id.get(did, {})
            profile = {
                "destination_id": did,
                "destination_name": str(srow.get("destination_name") or f"Kecamatan {srow.get('kecamatan', '')}"),
                "kecamatan": str(srow.get("kecamatan") or erow.get("kecamatan") or ""),
                "kecamatan_code": str(srow.get("kecamatan_code") or erow.get("kecamatan_code") or ""),
                "corridor_id": str(erow.get("corridor_id") or ""),
                "corridor_name": str(erow.get("corridor_name") or ""),
                "is_tngc_art31": _to_bool(erow.get("is_tngc_art31")),
                "is_landslide_art32": _to_bool(erow.get("is_landslide_art32")),
                "is_geothermal_ksk": _to_bool(erow.get("is_geothermal_ksk")),
                "latitude": _to_float(srow.get("latitude")),
                "longitude": _to_float(srow.get("longitude")),
                "marcos_score": _to_float(rrow.get("marcos_score")),
                "marcos_rank": _to_int(rrow.get("marcos_rank")),
                "topsis_score": _to_float(rrow.get("topsis_score")),
                "topsis_rank": _to_int(rrow.get("topsis_rank")),
                "mabac_score": _to_float(rrow.get("mabac_score")),
                "mabac_rank": _to_int(rrow.get("mabac_rank")),
                "osm_polygon_pois": _to_int(erow.get("osm_polygon_pois")),
                "poi_count_1km": _to_int(srow.get("poi_count_1km")),
                "poi_count_2km": _to_int(srow.get("poi_count_2km")),
                "poi_count_3km": _to_int(srow.get("poi_count_3km")),
                "poi_density_3km": _to_float(srow.get("poi_density_3km")),
                "accommodation_3km": _to_int(srow.get("accommodation_3km")),
                "fnb_3km": _to_int(srow.get("fnb_3km")),
                "transport_access_3km": _to_int(srow.get("transport_access_3km")),
                "health_safety_3km": _to_int(srow.get("health_safety_3km")),
                "tourism_cluster_3km": _to_int(srow.get("tourism_cluster_3km")),
                "poi_shannon_diversity_3km": _to_float(srow.get("poi_shannon_diversity_3km")),
                "nearest_accommodation_km": _to_float(srow.get("nearest_accommodation_km")),
                "nearest_fnb_km": _to_float(srow.get("nearest_fnb_km")),
                "nearest_health_km": _to_float(srow.get("nearest_health_km")),
                "google_tile_count": _to_int(erow.get("google_tile_count")),
                "google_place_ids_csv": _to_int(erow.get("google_place_ids_csv")),
                "zone_google_poi_count": _to_int(srow.get("zone_google_poi_count")),
                "zone_google_mean_rating": _to_float(srow.get("zone_google_mean_rating")),
                "zone_google_total_reviews": _to_int(srow.get("zone_google_total_reviews")),
                "zone_google_mean_sentiment": _to_float(srow.get("zone_google_mean_sentiment")),
                "primary_sentiment_score": _to_float(srow.get("primary_sentiment_score")),
                "primary_review_count": _to_int(srow.get("primary_review_count")),
                "dominant_category": str(erow.get("dominant_category") or ""),
                "osm_vgi_anomaly_flag": str(erow.get("osm_vgi_anomaly_flag") or "normal"),
                "google_aggregation_level": str(srow.get("google_aggregation_level") or "kecamatan"),
                "attribution": "HDX-BPS-2020 (CC-BY-IGO)",
            }
            self.kecamatan_by_id[did] = profile
            if profile["kecamatan_code"]:
                self.kecamatan_by_code[profile["kecamatan_code"].lower()] = profile
            if profile["kecamatan"]:
                self.kecamatan_by_name[profile["kecamatan"].lower()] = profile

        self.kecamatan_geojson = self._build_enriched_kecamatan_geojson()
        self.osm_pois_geojson = self._build_enriched_osm_geojson()

    @staticmethod
    def _read_csv(path: Path) -> list[dict[str, Any]]:
        if not path.is_file():
            raise FileNotFoundError(f"Berkas riset tidak ditemukan: {path}")
        with path.open("r", encoding="utf-8", newline="") as handle:
            return [dict(row) for row in csv.DictReader(handle)]

    def _build_enriched_kecamatan_geojson(self) -> dict[str, Any]:
        raw = json.loads(self.boundary_path.read_text(encoding="utf-8"))
        features: list[dict[str, Any]] = []
        for feat in raw.get("features", []):
            props = dict(feat.get("properties") or {})
            kcode = str(props.get("kecamatan_code") or "").strip().lower()
            kname = str(props.get("kecamatan") or "").strip().lower()
            profile = self.kecamatan_by_code.get(kcode) or self.kecamatan_by_name.get(kname)
            if profile:
                merged_props = {**props, **profile}
            else:
                merged_props = props
            features.append(
                {
                    "type": "Feature",
                    "geometry": feat.get("geometry"),
                    "properties": merged_props,
                }
            )
        return {"type": "FeatureCollection", "features": features}

    def _build_enriched_osm_geojson(self) -> dict[str, Any]:
        raw = json.loads(self.osm_pois_path.read_text(encoding="utf-8"))
        features: list[dict[str, Any]] = []
        for feat in raw.get("features", []):
            props = dict(feat.get("properties") or {})
            cat = str(props.get("category") or "")
            sub = str(props.get("subcategory") or "")
            bucket = classify_osm_support_bucket(cat, sub)
            props["support_bucket"] = bucket
            props["attribution"] = str(props.get("attribution") or "(c) OpenStreetMap contributors (ODbL 1.0)")
            features.append(
                {
                    "type": "Feature",
                    "geometry": feat.get("geometry"),
                    "properties": props,
                }
            )
        return {"type": "FeatureCollection", "features": features}

    def get_medians(self, corridor_id: str | None = None) -> dict[str, float]:
        """Compute exact medians across all 32 kecamatan or within one corridor."""
        rows = [
            p
            for p in self.kecamatan_by_id.values()
            if corridor_id is None or p["corridor_id"] == corridor_id
        ]
        if not rows:
            return {}
        fields = (
            "marcos_score",
            "poi_count_3km",
            "accommodation_3km",
            "transport_access_3km",
            "poi_shannon_diversity_3km",
            "nearest_health_km",
            "nearest_accommodation_km",
            "zone_google_poi_count",
            "zone_google_mean_rating",
            "zone_google_total_reviews",
            "zone_google_mean_sentiment",
        )
        return {f: round(float(statistics.median(float(r[f]) for r in rows)), 4) for f in fields}

    def compute_place_id_refresh_tracker(self, now_utc: datetime | None = None) -> dict[str, Any]:
        """Scan place_ids.csv refresh_due_utc to track Google ToS 12-month expiration compliance."""
        if not self.place_ids_path.is_file():
            return {
                "total_place_ids": 0,
                "valid_count": 0,
                "due_within_30_days": 0,
                "expired_count": 0,
                "earliest_refresh_due_utc": None,
            }
        now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
        total = 0
        valid_count = 0
        due_30 = 0
        expired = 0
        earliest_dt: datetime | None = None
        earliest_str: str | None = None

        with self.place_ids_path.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                total += 1
                due_raw = str(row.get("refresh_due_utc") or "").strip()
                if not due_raw:
                    continue
                due_dt = parse_utc_iso(due_raw)
                if earliest_dt is None or due_dt < earliest_dt:
                    earliest_dt = due_dt
                    earliest_str = due_raw
                delta_days = (due_dt - now).total_seconds() / 86400.0
                if delta_days < 0:
                    expired += 1
                else:
                    valid_count += 1
                    if delta_days <= 30.0:
                        due_30 += 1

        return {
            "total_place_ids": total,
            "valid_count": valid_count,
            "due_within_30_days": due_30,
            "expired_count": expired,
            "earliest_refresh_due_utc": earliest_str,
        }
