"""Module 3: MCDM Engine, What-If Simulator, and SQLite Scenario CRUD endpoints."""

from __future__ import annotations

import json
import uuid

from fastapi import APIRouter, Depends, Query, Request
from gmaps_research.compliance import format_utc_iso

from app.db import get_connection
from app.schemas import ApiError, McdmSimulateRequest, ScenarioCreateRequest
from app.services.security import rate_limit_heavy, require_admin_token

router = APIRouter(prefix="/mcdm", tags=["mcdm"])


@router.get("/rankings")
async def get_mcdm_rankings(
    request: Request,
    alpha: float = Query(default=0.5),
    snapshot_id: str | None = Query(default=None),
) -> dict:
    if not (0.0 <= alpha <= 1.0):
        raise ApiError(
            status_code=400,
            code="INVALID_ALPHA",
            message="Parameter alpha harus berada di rentang 0.0 sampai 1.0.",
        )

    if snapshot_id:
        conn = get_connection(request.app.state.settings.db_path)
        try:
            snap = conn.execute(
                "SELECT * FROM monitoring_snapshots WHERE snapshot_id = ?",
                (snapshot_id,),
            ).fetchone()
            if snap is None:
                raise ApiError(404, "SNAPSHOT_NOT_FOUND", f"Snapshot {snapshot_id!r} tidak ditemukan.")
            rows = conn.execute(
                "SELECT * FROM snapshot_destination_metrics WHERE snapshot_id = ? ORDER BY marcos_rank ASC",
                (snapshot_id,),
            ).fetchall()
            ds = request.app.state.data_store
            rankings = []
            for r in rows:
                d = dict(r)
                prof = ds.kecamatan_by_id.get(d["destination_id"], {})
                rankings.append(
                    {
                        **d,
                        "destination_name": prof.get("destination_name", d["destination_id"]),
                        "kecamatan": prof.get("kecamatan", ""),
                        "corridor_id": prof.get("corridor_id", ""),
                        "corridor_name": prof.get("corridor_name", ""),
                    }
                )
            return {
                "snapshot": dict(snap),
                "alpha": snap["alpha"],
                "rankings": rankings,
            }
        finally:
            conn.close()

    return request.app.state.mcdm_service.compute_rankings(alpha=alpha, include_robustness=True)


@router.post("/simulate", dependencies=[Depends(rate_limit_heavy)])
async def simulate_mcdm(payload: McdmSimulateRequest, request: Request) -> dict:
    try:
        overrides = [o.model_dump() for o in payload.overrides]
        return request.app.state.mcdm_service.simulate_what_if(
            alpha=payload.alpha,
            overrides=overrides,
        )
    except KeyError as exc:
        raise ApiError(404, "DESTINATION_NOT_FOUND", f"Kecamatan {exc.args[0]!r} tidak ditemukan.") from exc
    except ValueError as exc:
        raise ApiError(400, "INVALID_CRITERION", str(exc)) from exc


@router.get("/scenarios")
async def list_scenarios(request: Request) -> dict:
    conn = get_connection(request.app.state.settings.db_path)
    try:
        rows = conn.execute(
            "SELECT * FROM simulation_scenarios ORDER BY created_at_utc DESC"
        ).fetchall()
        scenarios = []
        for r in rows:
            d = dict(r)
            scenarios.append(
                {
                    "scenario_id": d["scenario_id"],
                    "name": d["name"],
                    "description": d["description"],
                    "alpha": d["alpha"],
                    "overrides": json.loads(d["overrides_json"]),
                    "result_summary": json.loads(d["result_summary_json"]),
                    "created_at_utc": d["created_at_utc"],
                }
            )
        return {"scenarios": scenarios}
    finally:
        conn.close()


@router.post("/scenarios", status_code=201, dependencies=[Depends(require_admin_token)])
async def create_scenario(payload: ScenarioCreateRequest, request: Request) -> dict:
    try:
        overrides = [o.model_dump() for o in payload.overrides]
        sim_res = request.app.state.mcdm_service.simulate_what_if(
            alpha=payload.alpha,
            overrides=overrides,
        )
    except KeyError as exc:
        raise ApiError(404, "DESTINATION_NOT_FOUND", f"Kecamatan {exc.args[0]!r} tidak ditemukan.") from exc
    except ValueError as exc:
        raise ApiError(400, "INVALID_CRITERION", str(exc)) from exc

    scenario_id = f"SCN_{uuid.uuid4().hex[:10].upper()}"
    now_utc = format_utc_iso()
    summary = {
        "changed_destinations": sim_res["changed_destinations"],
        "weights_combined": sim_res["weights"]["combined"],
    }

    conn = get_connection(request.app.state.settings.db_path)
    try:
        conn.execute(
            """
            INSERT INTO simulation_scenarios (
                scenario_id, name, description, alpha, overrides_json, result_summary_json, created_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                scenario_id,
                payload.name,
                payload.description,
                payload.alpha,
                json.dumps(overrides, ensure_ascii=False),
                json.dumps(summary, ensure_ascii=False),
                now_utc,
            ),
        )
        conn.commit()
    finally:
        conn.close()

    return {
        "scenario_id": scenario_id,
        "name": payload.name,
        "description": payload.description,
        "alpha": payload.alpha,
        "overrides": overrides,
        "result_summary": summary,
        "created_at_utc": now_utc,
    }


@router.delete("/scenarios/{scenario_id}", dependencies=[Depends(require_admin_token)])
async def delete_scenario(scenario_id: str, request: Request) -> dict:
    conn = get_connection(request.app.state.settings.db_path)
    try:
        cur = conn.execute("DELETE FROM simulation_scenarios WHERE scenario_id = ?", (scenario_id,))
        conn.commit()
        if cur.rowcount == 0:
            raise ApiError(404, "SCENARIO_NOT_FOUND", f"Skenario {scenario_id!r} tidak ditemukan.")
        return {"deleted": True, "scenario_id": scenario_id}
    finally:
        conn.close()
