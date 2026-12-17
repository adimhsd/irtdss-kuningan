"""In-memory MCDM engine wrapper and What-If simulator reusing gmaps_research.mcdm_engine directly."""

from __future__ import annotations

import copy
from typing import Any

from gmaps_research.mcdm_engine import (
    _resolve_criteria_for_rows,
    combine_weights,
    compute_critic_weights,
    compute_merec_weights,
    kendall_tau_correlation,
    rank_mabac,
    rank_marcos,
    rank_topsis,
    run_rank_reversal_test,
    run_weight_sensitivity,
    spearman_rank_correlation,
)

from app.services.data_loader import DataStore


class McdmService:
    """Stateless wrapper around gmaps_research.mcdm_engine with exact parity at alpha=0.5."""

    def __init__(self, data_store: DataStore) -> None:
        self.data_store = data_store

    def compute_rankings(
        self,
        *,
        alpha: float = 0.5,
        rows_override: list[dict[str, Any]] | None = None,
        include_robustness: bool = True,
    ) -> dict[str, Any]:
        """Compute CRITIC, MEREC, combined weights, MARCOS/TOPSIS/MABAC rankings, and robustness."""
        raw_rows = copy.deepcopy(rows_override if rows_override is not None else self.data_store.spatial_raw_rows)
        chosen_criteria = _resolve_criteria_for_rows(raw_rows, None)

        alt_ids: list[str] = []
        names_by_id: dict[str, str] = {}
        kec_by_id: dict[str, str] = {}
        matrix: list[list[float]] = []

        for row in raw_rows:
            aid = str(row.get("destination_id") or "").strip()
            if not aid:
                continue
            alt_ids.append(aid)
            names_by_id[aid] = str(row.get("destination_name") or aid)
            kec_by_id[aid] = str(row.get("kecamatan") or "")
            matrix.append([float(row.get(c.name) or 0.0) for c in chosen_criteria])

        # Keep full floating precision in weights so alpha=0.5 matches mcdm_rankings.csv identically.
        w_critic = compute_critic_weights(matrix, chosen_criteria)
        w_merec = compute_merec_weights(matrix, chosen_criteria)
        w_combined = combine_weights(w_critic, w_merec, alpha=float(alpha))

        res_topsis = {r["destination_id"]: r for r in rank_topsis(alt_ids, matrix, chosen_criteria, w_combined)}
        res_mabac = {r["destination_id"]: r for r in rank_mabac(alt_ids, matrix, chosen_criteria, w_combined)}
        res_marcos = {r["destination_id"]: r for r in rank_marcos(alt_ids, matrix, chosen_criteria, w_combined)}

        merged_rows: list[dict[str, Any]] = []
        for aid in alt_ids:
            profile = self.data_store.kecamatan_by_id.get(aid, {})
            merged_rows.append(
                {
                    "destination_id": aid,
                    "destination_name": names_by_id[aid],
                    "kecamatan": kec_by_id[aid],
                    "corridor_id": profile.get("corridor_id", ""),
                    "corridor_name": profile.get("corridor_name", ""),
                    "marcos_score": res_marcos[aid]["marcos_score"],
                    "marcos_rank": res_marcos[aid]["rank"],
                    "topsis_score": res_topsis[aid]["topsis_score"],
                    "topsis_rank": res_topsis[aid]["rank"],
                    "mabac_score": res_mabac[aid]["mabac_score"],
                    "mabac_rank": res_mabac[aid]["rank"],
                }
            )
        merged_rows.sort(key=lambda r: (int(r["marcos_rank"]), r["destination_id"]))

        robustness_payload: dict[str, Any] = {}
        if include_robustness:
            ranks_marcos = {r["destination_id"]: int(r["marcos_rank"]) for r in merged_rows}
            ranks_topsis = {r["destination_id"]: int(r["topsis_rank"]) for r in merged_rows}
            ranks_mabac = {r["destination_id"]: int(r["mabac_rank"]) for r in merged_rows}
            robustness_payload = {
                "inter_method_agreement": {
                    "spearman_marcos_topsis": spearman_rank_correlation(ranks_marcos, ranks_topsis),
                    "spearman_marcos_mabac": spearman_rank_correlation(ranks_marcos, ranks_mabac),
                    "spearman_topsis_mabac": spearman_rank_correlation(ranks_topsis, ranks_mabac),
                    "kendall_marcos_topsis": kendall_tau_correlation(ranks_marcos, ranks_topsis),
                    "kendall_marcos_mabac": kendall_tau_correlation(ranks_marcos, ranks_mabac),
                },
                "weight_sensitivity_marcos": run_weight_sensitivity(
                    alt_ids, matrix, chosen_criteria, w_combined, method="marcos"
                ),
                "rank_reversal": {
                    "marcos": run_rank_reversal_test(alt_ids, matrix, chosen_criteria, w_combined, method="marcos"),
                    "topsis": run_rank_reversal_test(alt_ids, matrix, chosen_criteria, w_combined, method="topsis"),
                    "mabac": run_rank_reversal_test(alt_ids, matrix, chosen_criteria, w_combined, method="mabac"),
                },
            }

        return {
            "alpha": round(float(alpha), 4),
            "criteria": [{"name": c.name, "direction": c.direction} for c in chosen_criteria],
            "weights": {
                "critic": {k: round(v, 6) for k, v in w_critic.items()},
                "merec": {k: round(v, 6) for k, v in w_merec.items()},
                "combined": {k: round(v, 6) for k, v in w_combined.items()},
            },
            "rankings": merged_rows,
            "robustness": robustness_payload,
        }

    def simulate_what_if(
        self,
        *,
        alpha: float,
        overrides: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Apply in-memory criteria overrides and compare against baseline at the given alpha."""
        baseline = self.compute_rankings(alpha=alpha, include_robustness=False)
        baseline_map = {r["destination_id"]: r for r in baseline["rankings"]}

        simulated_rows = copy.deepcopy(self.data_store.spatial_raw_rows)
        rows_by_id = {str(r["destination_id"]).strip(): r for r in simulated_rows}

        valid_criteria = {c["name"] for c in baseline["criteria"]}
        overridden_ids: list[str] = []
        for ov in overrides:
            did = str(ov["destination_id"]).strip()
            if did not in rows_by_id:
                raise KeyError(did)
            target_row = rows_by_id[did]
            for crit_name, crit_val in ov["criteria"].items():
                if crit_name not in valid_criteria:
                    raise ValueError(f"Kriteria {crit_name!r} tidak valid. Pilihan: {sorted(valid_criteria)}")
                target_row[crit_name] = float(crit_val)
            overridden_ids.append(did)

        simulated = self.compute_rankings(alpha=alpha, rows_override=simulated_rows, include_robustness=False)
        sim_map = {r["destination_id"]: r for r in simulated["rankings"]}

        changed_destinations: list[dict[str, Any]] = []
        for did in overridden_ids:
            base_r = baseline_map[did]
            sim_r = sim_map[did]
            changed_destinations.append(
                {
                    "destination_id": did,
                    "kecamatan": sim_r["kecamatan"],
                    "baseline": {
                        "marcos_rank": base_r["marcos_rank"],
                        "marcos_score": base_r["marcos_score"],
                        "topsis_rank": base_r["topsis_rank"],
                        "mabac_rank": base_r["mabac_rank"],
                    },
                    "simulated": {
                        "marcos_rank": sim_r["marcos_rank"],
                        "marcos_score": sim_r["marcos_score"],
                        "topsis_rank": sim_r["topsis_rank"],
                        "mabac_rank": sim_r["mabac_rank"],
                    },
                    "delta": {
                        "marcos_rank_change": int(base_r["marcos_rank"]) - int(sim_r["marcos_rank"]),
                        "marcos_score_change": round(float(sim_r["marcos_score"]) - float(base_r["marcos_score"]), 6),
                        "topsis_rank_change": int(base_r["topsis_rank"]) - int(sim_r["topsis_rank"]),
                        "mabac_rank_change": int(base_r["mabac_rank"]) - int(sim_r["mabac_rank"]),
                    },
                }
            )

        return {
            "alpha": simulated["alpha"],
            "weights": simulated["weights"],
            "changed_destinations": changed_destinations,
            "rankings": simulated["rankings"],
        }
