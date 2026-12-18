"""Module 5: Recommendations, Monitoring Snapshots, and KunReview Primary Survey endpoints."""

from __future__ import annotations

import copy
import csv
import io
import uuid
from typing import Any

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import StreamingResponse
from gmaps_research.compliance import format_utc_iso
from gmaps_research.primary_corpus import (
    KUNREVIEW_COLUMNS,
    anonymize_pii,
    detect_language_variant,
)

from app.config import map_doc_id_to_pdfs
from app.db import get_connection
from app.schemas import ApiError, KunReviewSubmissionRequest, SnapshotCreateRequest
from app.services.security import require_admin_token

router = APIRouter(tags=["monitoring_kunreview"])


@router.get("/recommendations")
async def get_recommendations(
    request: Request,
    corridor_id: str | None = Query(default=None),
    priority_tier: str | None = Query(default=None),
    format: str | None = Query(default=None),
) -> Any:
    ds = request.app.state.data_store
    rows = ds.e3_matrix_rows
    if corridor_id:
        cid = corridor_id.strip().upper()
        rows = [r for r in rows if str(r.get("corridor_id") or "").upper() == cid]
    if priority_tier:
        pt = priority_tier.strip().lower()
        rows = [r for r in rows if pt in str(r.get("priority_tier") or "").lower()]

    if (format or "").strip().lower() == "csv":
        buf = io.StringIO()
        fieldnames = list(ds.e3_matrix_rows[0].keys()) if ds.e3_matrix_rows else []
        writer = csv.DictWriter(buf, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
        return StreamingResponse(
            iter([buf.getvalue()]),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="irtdss_recommendations_e3.csv"'},
        )

    enriched = []
    for r in rows:
        did = str(r.get("destination_id") or "")
        doc_ids = [s.strip() for s in str(r.get("retrieved_doc_ids") or "").split(";") if s.strip()]
        cited_docs = []
        for doc_id in doc_ids:
            doc_meta = ds.policy_by_doc_id.get(doc_id, {})
            pdf_file, _ = map_doc_id_to_pdfs(doc_id)
            cited_docs.append(
                {
                    "doc_id": doc_id,
                    "document_ref": doc_meta.get("document_ref", ""),
                    "article_section": doc_meta.get("article_section", ""),
                    "pdf_filename": pdf_file,
                    "pdf_url": f"/api/v1/policies/pdfs/{pdf_file}" if pdf_file else None,
                }
            )
        dss_entry = ds.dss_by_id.get(did, {})
        enriched.append(
            {
                **r,
                "cited_documents": cited_docs,
                "evidence_claims": dss_entry.get("evidence_claims", []),
            }
        )
    return {"total": len(enriched), "recommendations": enriched}


@router.get("/monitoring/snapshots")
async def list_monitoring_snapshots(request: Request) -> dict:
    conn = get_connection(request.app.state.settings.db_path)
    try:
        rows = conn.execute(
            """
            SELECT ms.*,
                   COUNT(sdm.destination_id) AS destination_count,
                   AVG(sdm.marcos_score) AS mean_marcos_score,
                   SUM(sdm.primary_review_count) AS total_primary_reviews
            FROM monitoring_snapshots ms
            LEFT JOIN snapshot_destination_metrics sdm ON ms.snapshot_id = sdm.snapshot_id
            GROUP BY ms.snapshot_id
            ORDER BY ms.is_baseline DESC, ms.created_at_utc DESC
            """
        ).fetchall()
        return {"snapshots": [dict(r) for r in rows]}
    finally:
        conn.close()


@router.get("/monitoring/snapshots/{snapshot_id}")
async def get_monitoring_snapshot_detail(snapshot_id: str, request: Request) -> dict:
    conn = get_connection(request.app.state.settings.db_path)
    try:
        snap = conn.execute(
            "SELECT * FROM monitoring_snapshots WHERE snapshot_id = ?",
            (snapshot_id,),
        ).fetchone()
        if snap is None:
            raise ApiError(404, "SNAPSHOT_NOT_FOUND", f"Snapshot {snapshot_id!r} tidak ditemukan.")
        metrics = conn.execute(
            "SELECT * FROM snapshot_destination_metrics WHERE snapshot_id = ? ORDER BY marcos_rank ASC",
            (snapshot_id,),
        ).fetchall()
        return {"snapshot": dict(snap), "metrics": [dict(m) for m in metrics]}
    finally:
        conn.close()


@router.post("/monitoring/snapshots", status_code=201, dependencies=[Depends(require_admin_token)])
async def create_monitoring_snapshot(payload: SnapshotCreateRequest, request: Request) -> dict:
    ds = request.app.state.data_store
    mcdm_svc = request.app.state.mcdm_service
    db_path = request.app.state.settings.db_path

    rows_copy = copy.deepcopy(ds.spatial_raw_rows)
    kun_stats: dict[str, tuple[int, float]] = {}

    if payload.include_kunreview:
        conn = get_connection(db_path)
        try:
            agg_rows = conn.execute(
                """
                SELECT destination_id, COUNT(*) AS cnt, AVG((rating_1_5 - 3.0) / 2.0) AS mean_sent
                FROM kunreview_submissions
                GROUP BY destination_id
                """
            ).fetchall()
            for ar in agg_rows:
                kun_stats[ar["destination_id"]] = (int(ar["cnt"]), round(float(ar["mean_sent"]), 4))
        finally:
            conn.close()

        for row in rows_copy:
            did = str(row["destination_id"])
            if did in kun_stats:
                cnt, sent = kun_stats[did]
                row["primary_review_count"] = cnt
                row["primary_sentiment_score"] = sent

    mcdm_out = mcdm_svc.compute_rankings(alpha=payload.alpha, rows_override=rows_copy, include_robustness=False)
    snapshot_id = f"SNAP_{uuid.uuid4().hex[:8].upper()}"
    now_utc = format_utc_iso()

    conn = get_connection(db_path)
    try:
        conn.execute(
            """
            INSERT INTO monitoring_snapshots (snapshot_id, label, period_tag, created_at_utc, alpha, notes, is_baseline)
            VALUES (?, ?, ?, ?, ?, ?, 0)
            """,
            (snapshot_id, payload.label, payload.period_tag, now_utc, payload.alpha, payload.notes),
        )
        inserts = []
        for r in mcdm_out["rankings"]:
            did = r["destination_id"]
            prof = ds.kecamatan_by_id.get(did, {})
            cnt, sent = kun_stats.get(did, (0, 0.0))
            inserts.append(
                (
                    snapshot_id,
                    did,
                    float(r["marcos_score"]),
                    int(r["marcos_rank"]),
                    float(r["topsis_score"]),
                    int(r["topsis_rank"]),
                    float(r["mabac_score"]),
                    int(r["mabac_rank"]),
                    float(prof.get("nearest_health_km", 0.0)),
                    int(prof.get("poi_count_3km", 0)),
                    int(prof.get("accommodation_3km", 0)),
                    cnt,
                    sent,
                )
            )
        conn.executemany(
            """
            INSERT INTO snapshot_destination_metrics (
                snapshot_id, destination_id, marcos_score, marcos_rank,
                topsis_score, topsis_rank, mabac_score, mabac_rank,
                nearest_health_km, poi_count_3km, accommodation_3km,
                primary_review_count, primary_sentiment_score
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            inserts,
        )
        conn.commit()
    finally:
        conn.close()

    return {
        "snapshot_id": snapshot_id,
        "label": payload.label,
        "period_tag": payload.period_tag,
        "created_at_utc": now_utc,
        "alpha": payload.alpha,
        "destination_count": len(mcdm_out["rankings"]),
    }


@router.post("/kunreview/submissions", status_code=201, dependencies=[Depends(require_admin_token)])
async def submit_kunreview(payload: KunReviewSubmissionRequest, request: Request) -> dict:
    if not payload.consent_confirmed:
        raise ApiError(
            422,
            "CONSENT_REQUIRED",
            "Persetujuan responden (consent_confirmed=true) wajib diberikan sebelum menyimpan survei primer KunReview.",
        )

    ds = request.app.state.data_store
    did = payload.destination_id.strip().upper()
    prof = ds.kecamatan_by_id.get(did)
    if prof is None:
        raise ApiError(404, "DESTINATION_NOT_FOUND", f"Kecamatan {payload.destination_id!r} tidak ditemukan.")

    redacted_text, pii_counts = anonymize_pii(payload.review_text)
    total_redacted = sum(pii_counts.values())
    lang_variant = detect_language_variant(redacted_text)
    if payload.sentiment_label:
        sentiment = payload.sentiment_label
    elif payload.rating_1_5 >= 4:
        sentiment = "positive"
    elif payload.rating_1_5 == 3:
        sentiment = "neutral"
    else:
        sentiment = "negative"

    review_id = f"KR_{uuid.uuid4().hex[:8].upper()}"
    now_utc = format_utc_iso()

    conn = get_connection(request.app.state.settings.db_path)
    try:
        conn.execute(
            """
            INSERT INTO kunreview_submissions (
                review_id, destination_id, destination_name, kecamatan, visit_date,
                review_text_clean, pii_redacted_count, language_variant, rating_1_5,
                sentiment_label, aspect_labels, consent_confirmed, source_type, license, created_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 'primary_survey_cc_by_4', 'CC-BY-4.0', ?)
            """,
            (
                review_id,
                did,
                prof["destination_name"],
                prof["kecamatan"],
                payload.visit_date,
                redacted_text,
                total_redacted,
                lang_variant,
                payload.rating_1_5,
                sentiment,
                payload.aspect_labels.strip(),
                now_utc,
            ),
        )
        conn.commit()
    finally:
        conn.close()

    return {
        "review_id": review_id,
        "destination_id": did,
        "destination_name": prof["destination_name"],
        "kecamatan": prof["kecamatan"],
        "visit_date": payload.visit_date,
        "review_text_clean": redacted_text,
        "pii_redacted_count": total_redacted,
        "pii_breakdown": pii_counts,
        "language_variant": lang_variant,
        "rating_1_5": payload.rating_1_5,
        "sentiment_label": sentiment,
        "aspect_labels": payload.aspect_labels.strip(),
        "consent_confirmed": True,
        "source_type": "primary_survey_cc_by_4",
        "license": "CC-BY-4.0",
        "created_at_utc": now_utc,
    }


@router.get("/kunreview/summary")
async def get_kunreview_summary(
    request: Request,
    format: str | None = Query(default=None),
) -> Any:
    ds = request.app.state.data_store
    conn = get_connection(request.app.state.settings.db_path)
    try:
        rows = conn.execute(
            "SELECT * FROM kunreview_submissions ORDER BY created_at_utc DESC"
        ).fetchall()
    finally:
        conn.close()

    items = [dict(r) for r in rows]

    if (format or "").strip().lower() == "csv":
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(KUNREVIEW_COLUMNS))
        writer.writeheader()
        for it in items:
            prof = ds.kecamatan_by_id.get(it["destination_id"], {})
            writer.writerow(
                {
                    "review_id": it["review_id"],
                    "destination_id": it["destination_id"],
                    "destination_name": it["destination_name"],
                    "kecamatan": it["kecamatan"],
                    "latitude": prof.get("latitude", ""),
                    "longitude": prof.get("longitude", ""),
                    "visit_date": it["visit_date"],
                    "review_text": it["review_text_clean"],
                    "language_variant": it["language_variant"],
                    "rating_1_5": it["rating_1_5"],
                    "sentiment_label": it["sentiment_label"],
                    "aspect_labels": it["aspect_labels"],
                    "consent_confirmed": "true" if it["consent_confirmed"] else "false",
                    "source_type": it["source_type"],
                    "license": it["license"],
                }
            )
        return StreamingResponse(
            iter([buf.getvalue()]),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="kunreview_reviews_clean.csv"'},
        )

    by_dest: dict[str, dict] = {}
    total_pii = 0
    for it in items:
        did = it["destination_id"]
        total_pii += int(it["pii_redacted_count"])
        bucket = by_dest.setdefault(
            did,
            {
                "destination_id": did,
                "kecamatan": it["kecamatan"],
                "count": 0,
                "rating_sum": 0,
                "pii_redacted_count": 0,
            },
        )
        bucket["count"] += 1
        bucket["rating_sum"] += int(it["rating_1_5"])
        bucket["pii_redacted_count"] += int(it["pii_redacted_count"])

    per_kecamatan = []
    for d in by_dest.values():
        per_kecamatan.append(
            {
                "destination_id": d["destination_id"],
                "kecamatan": d["kecamatan"],
                "count": d["count"],
                "mean_rating": round(d["rating_sum"] / max(1, d["count"]), 2),
                "pii_redacted_count": d["pii_redacted_count"],
            }
        )

    mean_rating = round(sum(int(i["rating_1_5"]) for i in items) / len(items), 2) if items else None
    return {
        "total_submissions": len(items),
        "unique_kecamatan": len(per_kecamatan),
        "total_pii_redacted": total_pii,
        "mean_rating": mean_rating,
        "per_kecamatan": sorted(per_kecamatan, key=lambda x: -x["count"]),
        "recent_submissions": items[:50],
    }
