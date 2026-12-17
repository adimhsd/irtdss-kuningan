"""Post-generation Citation and Numeric Grounding Verifier."""

from __future__ import annotations

import re
from typing import Any

_BRACKET_BLOCK_RE = re.compile(r"\[([^\[\]]+)\]")
_STRICT_DOC_TOKEN_RE = re.compile(
    r"\b(?:PDF_[A-Z0-9]+_P\d+_C\d+|RIPPARKAB_\d+|RTRW_\d+|REG_\d+|BPS_\d+|PROFIL_SPASIAL_MCDM|[A-Z]{2,}_\d+)\b"
)
_DECIMAL_OR_RANK_RE = re.compile(r"(?:#(\d+))|(\b\d+(?:[.,]\d{1,6})\b)")


def extract_bracket_citations(text: str) -> list[str]:
    """Extract cited document IDs appearing inside square brackets like [RTRW_011] or [RTRW_011, RTRW_002]."""
    cited: list[str] = []
    seen: set[str] = set()
    for block in _BRACKET_BLOCK_RE.findall(str(text or "")):
        for match in _STRICT_DOC_TOKEN_RE.findall(block.upper()):
            if match not in seen:
                seen.add(match)
                cited.append(match)
    return cited


def _normalize_numeric_token(raw: str) -> float | None:
    s = raw.strip()
    if "." in s and "," in s:
        s = s.replace(".", "").replace(",", ".")
    elif "," in s and "." not in s:
        s = s.replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return None


def _build_allowed_numbers(
    destination_profile: dict[str, Any] | None,
    retrieved_hits: list[dict[str, Any]],
) -> set[float]:
    allowed: set[float] = set()
    if destination_profile:
        num_fields = (
            "marcos_score",
            "marcos_rank",
            "topsis_score",
            "topsis_rank",
            "mabac_score",
            "mabac_rank",
            "zone_google_poi_count",
            "zone_google_mean_rating",
            "zone_google_total_reviews",
            "zone_google_mean_sentiment",
            "poi_count_3km",
            "accommodation_3km",
            "transport_access_3km",
            "poi_shannon_diversity_3km",
            "nearest_health_km",
            "nearest_accommodation_km",
            "is_landslide_art32",
            "is_tngc_art31",
            "is_geothermal_ksk",
        )
        for field in num_fields:
            raw_val = destination_profile.get(field)
            if raw_val is None or isinstance(raw_val, bool):
                continue
            try:
                fval = float(raw_val)
            except (TypeError, ValueError):
                continue
            allowed.add(fval)
            for ndigits in (0, 1, 2, 3, 4, 6):
                allowed.add(round(fval, ndigits))

    for hit in retrieved_hits:
        text_blob = " ".join(
            [
                str(hit.get("text") or ""),
                str(hit.get("document_ref") or ""),
                str(hit.get("article_section") or ""),
                str(hit.get("year") or ""),
            ]
        )
        for m in re.finditer(r"\b\d+(?:[.,]\d+)?\b", text_blob):
            tok = m.group(0)
            if "." in tok and len(tok.split(".")[-1]) == 3 and tok.count(".") >= 1:
                try:
                    allowed.add(float(tok.replace(".", "")))
                except ValueError:
                    pass
            val = _normalize_numeric_token(tok)
            if val is not None:
                allowed.add(val)
        for pkey in ("page_start", "page_end"):
            pval = hit.get(pkey)
            if pval is not None:
                try:
                    allowed.add(float(pval))
                except (TypeError, ValueError):
                    pass

    if retrieved_hits:
        for yr in (2011, 2013, 2020, 2021, 2024, 2025, 2028, 2031, 26, 90, 2, 31, 9, 32, 33, 48, 52):
            allowed.add(float(yr))
    return allowed


def _is_number_supported(val: float, allowed: set[float]) -> bool:
    for ref in allowed:
        tol = max(0.02, abs(ref) * 0.005)
        if abs(val - ref) <= tol:
            return True
    return False


def verify_response(
    answer_text: str,
    retrieved_hits: list[dict[str, Any]],
    *,
    destination_profile: dict[str, Any] | None = None,
    fallback_summary: str | None = None,
) -> dict[str, Any]:
    """Verify bracket citations and key numbers against retrieved documents and MCDM profile."""
    text = str(answer_text or "").strip()
    retrieved_ids = {str(h["doc_id"]).strip().upper() for h in retrieved_hits}
    valid_pool = set(retrieved_ids)
    if destination_profile is not None:
        valid_pool.add("PROFIL_SPASIAL_MCDM")

    cited = extract_bracket_citations(text)
    valid_citations = [cid for cid in cited if cid in valid_pool]
    hallucinated_citations = [cid for cid in cited if cid not in valid_pool]

    for bare in _STRICT_DOC_TOKEN_RE.findall(text.upper()):
        if bare not in valid_pool and bare not in hallucinated_citations:
            hallucinated_citations.append(bare)

    allowed_nums = _build_allowed_numbers(destination_profile, retrieved_hits)
    checked_count = 0
    matched_count = 0
    mismatches: list[str] = []

    for m in _DECIMAL_OR_RANK_RE.finditer(text):
        rank_group, dec_group = m.group(1), m.group(2)
        raw_num = rank_group if rank_group is not None else dec_group
        if not raw_num:
            continue
        val = _normalize_numeric_token(raw_num)
        if val is None:
            continue
        checked_count += 1
        if _is_number_supported(val, allowed_nums):
            matched_count += 1
        else:
            if "." in raw_num and len(raw_num.split(".")[-1]) == 3:
                try:
                    alt = float(raw_num.replace(".", ""))
                    if _is_number_supported(alt, allowed_nums):
                        matched_count += 1
                        continue
                except ValueError:
                    pass
            mismatches.append(raw_num)

    if hallucinated_citations:
        status = "UNVERIFIED_FALLBACK"
        fb = fallback_summary
    elif not valid_citations or mismatches:
        status = "PARTIAL_WARNING"
        fb = None
    else:
        status = "VERIFIED"
        fb = None

    return {
        "verification_status": status,
        "cited_doc_ids": cited,
        "valid_citations": valid_citations,
        "hallucinated_citations": hallucinated_citations,
        "numeric_checks": {
            "checked_count": checked_count,
            "matched_count": matched_count,
            "mismatches": mismatches,
        },
        "fallback_summary": fb,
    }
