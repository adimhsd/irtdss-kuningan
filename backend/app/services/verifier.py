"""Post-generation Citation and Numeric Grounding Verifier."""

from __future__ import annotations

import re
from typing import Any

_BRACKET_BLOCK_RE = re.compile(r"\[([^\[\]]+)\]")
_STRICT_DOC_TOKEN_RE = re.compile(
    r"\b(?:PDF_[A-Z0-9]+_P\d+_C\d+|RIPPARKAB_\d+|RTRW_\d+|REG_\d+|BPS_\d+|PROFIL_SPASIAL_MCDM|MCDM_MARCOS_32KEC|KORIDOR_KPI_E1|[A-Z]{2,}_\d+)\b"
)
_DECIMAL_OR_RANK_RE = re.compile(r"(?:#(\d+))|(\b\d+(?:[.,]\d{1,6})\b)")
_ABSTENTION_PHRASES = (
    "informasi tidak ditemukan",
    "tidak ditemukan dalam korpus",
    "tidak tersedia dalam konteks",
    "tidak ada informasi yang relevan",
    "bukti rujukan tidak mencukupi",
)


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


def build_valid_doc_pool(
    retrieved_hits: list[dict[str, Any]],
    *,
    destination_profile: dict[str, Any] | None = None,
    extra_valid_doc_ids: list[str] | set[str] | None = None,
) -> set[str]:
    pool = {str(h["doc_id"]).strip().upper() for h in retrieved_hits if h.get("doc_id")}
    if destination_profile is not None:
        pool.add("PROFIL_SPASIAL_MCDM")
    if extra_valid_doc_ids:
        for item in extra_valid_doc_ids:
            cleaned = str(item or "").strip().upper()
            if cleaned:
                pool.add(cleaned)
    return pool


def normalize_bracket_citations(
    answer_text: str,
    retrieved_hits: list[dict[str, Any]],
    *,
    destination_profile: dict[str, Any] | None = None,
    extra_valid_doc_ids: list[str] | set[str] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Deterministically wrap ONLY explicitly mentioned valid retrieved doc IDs into [...] without adding new IDs."""
    raw_text = str(answer_text or "")
    raw_cited = extract_bracket_citations(raw_text)
    valid_pool = build_valid_doc_pool(
        retrieved_hits,
        destination_profile=destination_profile,
        extra_valid_doc_ids=extra_valid_doc_ids,
    )

    if not raw_text.strip() or not valid_pool:
        return raw_text, {
            "raw_cited_doc_ids": raw_cited,
            "post_cited_doc_ids": raw_cited,
            "citations_normalized_count": 0,
            "raw_bracket_adherence": int(len(raw_cited) > 0),
            "post_bracket_adherence": int(len(raw_cited) > 0),
        }

    # Build a case-insensitive pattern matching ONLY valid retrieved doc IDs (longest first)
    id_alts = "|".join(re.escape(vid) for vid in sorted(valid_pool, key=len, reverse=True))
    wrapped_pat = re.compile(
        rf"(?:"
        rf"\(\s*({id_alts})\s*\)"
        rf"|`\s*({id_alts})\s*`"
        rf"|\*\*\s*({id_alts})\s*\*\*"
        rf"|\b({id_alts})\b"
        rf")",
        flags=re.IGNORECASE,
    )

    segments = re.split(r"(\[[^\[\]]*\])", raw_text)
    replacements_made = 0
    rebuilt: list[str] = []

    def _replace_match(m: re.Match[str]) -> str:
        nonlocal replacements_made
        matched_id = next((g for g in m.groups() if g), "")
        if not matched_id:
            return m.group(0)
        replacements_made += 1
        return f"[{matched_id.upper()}]"

    for seg in segments:
        if seg.startswith("[") and seg.endswith("]"):
            rebuilt.append(seg)
        else:
            rebuilt.append(wrapped_pat.sub(_replace_match, seg))

    normalized_text = "".join(rebuilt)
    post_cited = extract_bracket_citations(normalized_text)
    return normalized_text, {
        "raw_cited_doc_ids": raw_cited,
        "post_cited_doc_ids": post_cited,
        "citations_normalized_count": replacements_made,
        "raw_bracket_adherence": int(len(raw_cited) > 0),
        "post_bracket_adherence": int(len(post_cited) > 0),
    }


def _looks_like_abstention(text: str) -> bool:
    low = str(text or "").strip().lower()
    return any(p in low for p in _ABSTENTION_PHRASES)


def verify_response(
    answer_text: str,
    retrieved_hits: list[dict[str, Any]],
    *,
    destination_profile: dict[str, Any] | None = None,
    fallback_summary: str | None = None,
    question: str | None = None,
    route: str = "policy_rag",
    route_reason: str = "",
    abstained: bool = False,
    retrieval_relevance: dict[str, Any] | None = None,
    extra_valid_doc_ids: list[str] | set[str] | None = None,
    raw_cited_doc_ids: list[str] | None = None,
    citations_normalized_count: int = 0,
) -> dict[str, Any]:
    """Verify citations and two-axis status (citation_status x relevance_status) with strict non-verified guard on abstention/low relevance."""
    text = str(answer_text or "").strip()
    valid_pool = build_valid_doc_pool(
        retrieved_hits,
        destination_profile=destination_profile,
        extra_valid_doc_ids=extra_valid_doc_ids,
    )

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

    abstained_flag = bool(abstained) or _looks_like_abstention(text) or route == "out_of_scope"

    # Axis 1: Citation validity
    if hallucinated_citations:
        citation_status = "CITATIONS_HALLUCINATED"
    elif abstained_flag:
        citation_status = "NOT_APPLICABLE"
    elif not valid_citations:
        citation_status = "CITATIONS_MISSING"
    elif mismatches:
        citation_status = "CITATIONS_PARTIAL"
    else:
        citation_status = "CITATIONS_VALID"

    # Axis 2: Answer & retrieval relevance
    if abstained_flag:
        relevance_status = "INSUFFICIENT_EVIDENCE"
    elif retrieval_relevance and retrieval_relevance.get("relevance_status"):
        relevance_status = str(retrieval_relevance["relevance_status"])
    elif not retrieved_hits and route != "analytic_mcdm":
        relevance_status = "INSUFFICIENT_EVIDENCE"
    else:
        relevance_status = "RELEVANT"

    # Combined backward-compatible verification_status obeying hard non-VERIFIED invariant
    if abstained_flag or relevance_status == "INSUFFICIENT_EVIDENCE":
        status = "UNVERIFIED_FALLBACK"
        fb = fallback_summary if not abstained_flag else None
    elif hallucinated_citations:
        status = "UNVERIFIED_FALLBACK"
        fb = fallback_summary
    elif relevance_status == "LOW_RELEVANCE" or citation_status in {"CITATIONS_MISSING", "CITATIONS_PARTIAL"}:
        status = "PARTIAL_WARNING"
        fb = None
    else:
        status = "VERIFIED"
        fb = None

    return {
        "verification_status": status,
        "citation_status": citation_status,
        "relevance_status": relevance_status,
        "route": route,
        "route_reason": route_reason,
        "abstained": abstained_flag,
        "cited_doc_ids": cited,
        "raw_cited_doc_ids": raw_cited_doc_ids if raw_cited_doc_ids is not None else cited,
        "citations_normalized_count": int(citations_normalized_count),
        "valid_citations": valid_citations,
        "hallucinated_citations": hallucinated_citations,
        "numeric_checks": {
            "checked_count": checked_count,
            "matched_count": matched_count,
            "mismatches": mismatches,
        },
        "fallback_summary": fb,
    }
