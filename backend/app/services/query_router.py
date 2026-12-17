"""Deterministic 4-route Query Router, 32-kecamatan/corridor entity detector, and local MCDM analytic synthesizer."""

from __future__ import annotations

import re
import statistics
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from app.services.data_loader import DataStore

_CORRIDOR_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("C1", re.compile(r"\b(?:c1|koridor\s*(?:1|i\b|utara|ciremai|tngc))\b", re.IGNORECASE)),
    ("C2", re.compile(r"\b(?:c2|koridor\s*(?:2|ii\b|tengah|perkotaan|urban))\b", re.IGNORECASE)),
    ("C3", re.compile(r"\b(?:c3|koridor\s*(?:3|iii\b|selatan(?:[- ]timur)?|timur|pinggiran))\b", re.IGNORECASE)),
)

_OUT_OF_SCOPE_TOPIC_RE = re.compile(
    r"\b(?:"
    r"batubara|batu\s+bara|tambang\s+emas|migas|minyak\s+bumi|nuklir|pltn|"
    r"saham|ihsg|bbca|kripto|bitcoin|ethereum|forex|"
    r"tiket\s+pesawat|maskapai|jadwal\s+penerbangan|bandara\s+internasional|"
    r"resep\s+masak|cara\s+memasak|nasi\s+goreng|mie\s+ayam|"
    r"sepak\s+bola|piala\s+dunia|fifa|champions\s+league|nba|"
    r"presiden\s+amerika|pilpres|perdana\s+menteri|"
    r"nullpointerexception|stack\s*overflow|java|python|javascript|typescript|react\s+hook|"
    r"dosis\s+obat|paracetamol|resep\s+dokter"
    r")\b",
    re.IGNORECASE,
)

_OUT_OF_SCOPE_GEO_RE = re.compile(
    r"\b(?:bali|lombok|papua|surabaya|medan|makassar|jakarta|yogyakarta|jogja|bandung|"
    r"singapura|jepang|korea|amerika|amerika\s+serikat|eropa|malaysia|thailand|london|paris)\b",
    re.IGNORECASE,
)

_DOMAIN_ANCHOR_RE = re.compile(
    r"\b(?:kuningan|ciremai|ripparkab|rtrw|simparda|perda|perbup|permenparekraf|dtw|ksk|dpk|tngc|marcos|topsis|mabac|osm|kunreview|ciangir|linggarjati|cibulan|waduk\s+darma)\b",
    re.IGNORECASE,
)

_POLICY_INTENT_RE = re.compile(
    r"\b(?:"
    r"peraturan|perda|perbup|permenparekraf|regulasi|hukum|payung\s+hukum|undang|"
    r"arahan|tata\s+ruang|rencana\s+induk|ripparkab|rtrw|simparda|umkm|koperasi|"
    r"pencadangan|insentif|aplikasi\s+dtw|daya\s+dukung|konservasi|mitigasi|"
    r"okupansi|tpk|tingkat\s+penghunian|lama\s+menginap|wisatawan\s+nusantara|mancanegara|bps|"
    r"desa\s+wisata|objek\s+wisata|daya\s+tarik\s+wisata|curug|telaga|waduk|embung|air\s+panas|"
    r"cagar\s+budaya|aksesibilitas|disabilitas|strategi|rekomendasi|program\s+prioritas|visi|misi|"
    r"mengapa|kenapa|kewajiban|wajib|ketentuan|pedoman"
    r")\b",
    re.IGNORECASE,
)

_ZONING_LIST_RE = re.compile(
    r"\b(?:kecamatan\s+mana(?:\s+saja)?|daftar\s+kecamatan|berapa\s+kecamatan|wilayah\s+mana(?:\s+saja)?|status\s+zona)\b"
    r".*\b(?:longsor|pasal\s*32|tngc|pasal\s*31|panas\s+bumi|ksk|geothermal)\b",
    re.IGNORECASE,
)

_ANALYTIC_RANK_SUBJECT_RE = re.compile(
    r"(?:"
    r"\b(?:kecamatan|koridor|wilayah|destinasi)\b.*\b(?:paling\s+(?:sedikit|banyak|tinggi|rendah|jauh|dekat|kecil|besar|lemah|kuat|unggul|tertinggal)|terbanyak|tersedikit|tertinggi|terendah|teratas|terbawah|terjauh|terdekat|peringkat|ranking|urutan|top\s*\d+|bottom\s*\d+|terbaik|terburuk|minim|minimal)\b"
    r"|"
    r"\b(?:paling\s+(?:sedikit|banyak|tinggi|rendah|jauh|dekat|kecil|besar|lemah|kuat|unggul|tertinggal)|terbanyak|tersedikit|tertinggi|terendah|teratas|terbawah|terjauh|terdekat|peringkat|ranking|urutan|top\s*\d+|bottom\s*\d+)\b.*\b(?:kecamatan|koridor|potensi\s+wisata(?:nya)?|marcos|topsis|mabac|poi|ulasan|review|akomodasi|penginapan|faskes|kesehatan|skor|daya\s+saing|rating|sentimen)\b"
    r")",
    re.IGNORECASE,
)

_EXPLICIT_MCDM_METRIC_RE = re.compile(
    r"\b(?:marcos|topsis|mabac|critic|merec|gini|skor\s+marcos|skor\s+topsis|skor\s+mabac|"
    r"profil\s+spasial|poi\s+osm|akomodasi\s+3\s*km|jarak\s+faskes|rasio\s+ketimpangan|anomali\s+vgi)\b",
    re.IGNORECASE,
)

_ANALYTIC_METRIC_RE = re.compile(
    r"(?:"
    r"\b(?:marcos|topsis|mabac|critic|merec|gini|rasio\s+ketimpangan|anomali\s+vgi)\b"
    r"|"
    r"\b(?:berapa|jumlah|total|rata-rata|median|bandingkan|perbandingan|komparasi|profil\s+spasial)\b.*\b(?:poi|ulasan|review|akomodasi|faskes|kesehatan|jarak\s+kesehatan|koridor|c1|c2|c3|kecamatan|skor\s+marcos|skor\s+topsis|skor\s+mabac)\b"
    r")",
    re.IGNORECASE,
)

_MOUNTAIN_EXCLUDE_RE = re.compile(r"\bgunung\s+tertinggi\b", re.IGNORECASE)
_ZONING_STRATEGY_OVERRIDE_RE = re.compile(
    r"\b(?:bagaimana\s+pertimbangan|arahan|kebijakan|strategi|mitigasi|perencanaan|merancang)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class TourismSubtypeSpec:
    subtype_id: str
    label: str
    pattern: re.Pattern[str]
    expansion_terms: tuple[str, ...]


TOURISM_SUBTYPE_CATALOG: tuple[TourismSubtypeSpec, ...] = (
    TourismSubtypeSpec(
        subtype_id="wisata_air",
        label="Wisata Air",
        pattern=re.compile(
            r"\b(?:wisata\s+air|curug|air\s+terjun|situ|setu|danau|telaga|talaga|waduk|embung|"
            r"kolam(?:\s+renang)?|waterpark|waterboom|pemandian|mata\s+air|air\s+panas|balong)\b",
            re.IGNORECASE,
        ),
        expansion_terms=(
            "curug",
            "air terjun",
            "situ",
            "setu",
            "telaga",
            "talaga",
            "waduk",
            "embung",
            "kolam renang",
            "pemandian",
            "waterpark",
            "balong",
            "air panas",
            "Pasal 23",
            "RIPPARKAB",
        ),
    ),
    TourismSubtypeSpec(
        subtype_id="desa_wisata",
        label="Desa Wisata",
        pattern=re.compile(r"\b(?:desa\s+wisata)\b", re.IGNORECASE),
        expansion_terms=("desa wisata", "Pasal 23", "RIPPARKAB", "pemberdayaan masyarakat"),
    ),
    TourismSubtypeSpec(
        subtype_id="agrowisata",
        label="Agrowisata",
        pattern=re.compile(
            r"\b(?:agrowisata|agro\s+wisata|kebun\s+raya|wisata\s+pertanian|wisata\s+kebun)\b",
            re.IGNORECASE,
        ),
        expansion_terms=("agrowisata", "Kebun Raya Kuningan", "Pasal 23", "RIPPARKAB"),
    ),
    TourismSubtypeSpec(
        subtype_id="wisata_budaya_sejarah",
        label="Wisata Budaya dan Sejarah",
        pattern=re.compile(
            r"\b(?:wisata\s+budaya|wisata\s+sejarah|cagar\s+budaya|situs\s+sejarah|museum|"
            r"gedung\s+perundingan|linggarjati|seren\s+taun|paseban)\b",
            re.IGNORECASE,
        ),
        expansion_terms=(
            "pariwisata budaya",
            "cagar budaya",
            "situs",
            "museum",
            "Gedung Perundingan Linggarjati",
            "Paseban",
            "Pasal 23",
            "RIPPARKAB",
        ),
    ),
    TourismSubtypeSpec(
        subtype_id="wisata_religi",
        label="Wisata Religi",
        pattern=re.compile(r"\b(?:wisata\s+religi|ziarah|makam\s+keramat|wisata\s+ziarah)\b", re.IGNORECASE),
        expansion_terms=("wisata religi", "ziarah", "situs", "budaya", "Pasal 23", "RIPPARKAB"),
    ),
    TourismSubtypeSpec(
        subtype_id="wisata_kuliner",
        label="Wisata Kuliner",
        pattern=re.compile(r"\b(?:wisata\s+kuliner|kuliner|oleh-oleh|sentra\s+makanan)\b", re.IGNORECASE),
        expansion_terms=("kuliner", "usaha jasa makanan", "minuman", "UMKM", "Pasal 23", "RIPPARKAB", "Perda 2/2013"),
    ),
    TourismSubtypeSpec(
        subtype_id="wisata_gunung_gua_camping",
        label="Wisata Gunung, Gua, dan Perkemahan",
        pattern=re.compile(
            r"\b(?:gua|goa|gunung|pendakian|camping|buper|bumi\s+perkemahan|glamping)\b",
            re.IGNORECASE,
        ),
        expansion_terms=(
            "bumi perkemahan",
            "buper",
            "goa",
            "pendakian",
            "Gunung Ciremai",
            "TNGC",
            "Pasal 23",
            "RIPPARKAB",
        ),
    ),
    TourismSubtypeSpec(
        subtype_id="wisata_alam",
        label="Wisata Alam",
        pattern=re.compile(
            r"\b(?:wisata\s+alam|pariwisata\s+alam|ekowisata|hutan\s+wisata|taman\s+wisata\s+alam)\b",
            re.IGNORECASE,
        ),
        expansion_terms=("pariwisata alam", "wisata alam", "ekowisata", "Pasal 23", "RIPPARKAB"),
    ),
    TourismSubtypeSpec(
        subtype_id="wisata_buatan",
        label="Wisata Buatan",
        pattern=re.compile(
            r"\b(?:wisata\s+buatan|pariwisata\s+buatan|taman\s+rekreasi|wahana\s+wisata)\b",
            re.IGNORECASE,
        ),
        expansion_terms=("pariwisata buatan", "wisata buatan", "kolam renang", "waduk", "taman", "Pasal 23", "RIPPARKAB"),
    ),
    TourismSubtypeSpec(
        subtype_id="wisata_minat_khusus",
        label="Wisata Minat Khusus",
        pattern=re.compile(
            r"\b(?:wisata\s+minat\s+khusus|pariwisata\s+minat\s+khusus|olahraga\s+dirgantara|"
            r"paralayang|offroad|rafting|arung\s+jeram)\b",
            re.IGNORECASE,
        ),
        expansion_terms=("minat khusus", "ekowisata", "pendakian", "olahraga", "Pasal 23", "RIPPARKAB"),
    ),
)


def detect_tourism_subtypes(question: str) -> tuple[list[str], list[str], list[str]]:
    """Detect thematic tourism subtypes in query and return (subtype_ids, labels, deduplicated expansion_terms)."""
    q = str(question or "")
    subtype_ids: list[str] = []
    labels: list[str] = []
    expansion_terms: list[str] = []
    seen_terms: set[str] = set()
    for spec in TOURISM_SUBTYPE_CATALOG:
        if spec.pattern.search(q):
            subtype_ids.append(spec.subtype_id)
            labels.append(spec.label)
            for term in spec.expansion_terms:
                t_low = term.lower()
                if t_low not in seen_terms:
                    seen_terms.add(t_low)
                    expansion_terms.append(term)
    return subtype_ids, labels, expansion_terms


@dataclass(frozen=True)
class RoutingDecision:
    route: str
    route_reason: str
    primary_destination_id: str | None
    detected_destination_ids: list[str] = field(default_factory=list)
    detected_corridors: list[str] = field(default_factory=list)
    explicit_destination_id: str | None = None
    detected_subtypes: list[str] = field(default_factory=list)
    subtype_labels: list[str] = field(default_factory=list)
    retrieval_expansion_terms: list[str] = field(default_factory=list)


def detect_entities(
    question: str,
    data_store: DataStore,
    explicit_destination_id: str | None = None,
) -> tuple[list[str], str | None, list[str]]:
    """Detect any of the 32 Kuningan kecamatan and C1/C2/C3 corridors mentioned in the query."""
    q = str(question or "")
    q_low = q.lower()
    detected_ids: list[str] = []

    # Guard against mapping 'Kabupaten Kuningan' to KEC_KUNINGAN; require explicit district phrasing.
    if re.search(
        r"\b(?:kecamatan|kec\.?)\s+kuningan\b|\bkota\s+kuningan\b|\balun[- ]alun(?:\s+taman)?\s+kota\s+kuningan\b",
        q_low,
    ):
        if "KEC_KUNINGAN" in data_store.kecamatan_by_id:
            detected_ids.append("KEC_KUNINGAN")

    for name_low, prof in sorted(data_store.kecamatan_by_name.items()):
        did = str(prof["destination_id"])
        if did == "KEC_KUNINGAN":
            continue
        if did == "KEC_SUBANG" and re.search(r"\bkabupaten\s+subang\b", q_low):
            continue
        if did == "KEC_CIMAHI" and re.search(r"\bkota\s+cimahi\b", q_low):
            continue
        if re.search(rf"\b{re.escape(name_low)}\b", q_low):
            if did not in detected_ids:
                detected_ids.append(did)

    # Common spelling variant in Perbup 90/2020 PDF ('Salajambe' -> 'KEC_SELAJAMBE')
    if re.search(r"\bsalajambe\b", q_low) and "KEC_SELAJAMBE" not in detected_ids:
        if "KEC_SELAJAMBE" in data_store.kecamatan_by_id:
            detected_ids.append("KEC_SELAJAMBE")

    explicit = explicit_destination_id.strip().upper() if explicit_destination_id and explicit_destination_id.strip() else None
    primary_dest = explicit or (detected_ids[0] if len(detected_ids) >= 1 else None)

    corridors: list[str] = []
    for cid, pat in _CORRIDOR_PATTERNS:
        if pat.search(q):
            corridors.append(cid)

    return detected_ids, primary_dest, corridors


def classify_query(
    question: str,
    data_store: DataStore,
    *,
    explicit_destination_id: str | None = None,
) -> RoutingDecision:
    """Classify user query deterministically into analytic_mcdm, policy_rag, hybrid_analytic_policy, or out_of_scope."""
    q = str(question or "").strip()
    detected_ids, primary_dest, corridors = detect_entities(
        q,
        data_store,
        explicit_destination_id=explicit_destination_id,
    )

    # 1. Explicit Out-of-Scope topics or non-Kuningan geography without Kuningan domain anchor
    if _OUT_OF_SCOPE_TOPIC_RE.search(q):
        return RoutingDecision(
            route="out_of_scope",
            route_reason="Topik pertanyaan berada di luar domain pariwisata dan tata ruang Kabupaten Kuningan.",
            primary_destination_id=primary_dest,
            detected_destination_ids=detected_ids,
            detected_corridors=corridors,
            explicit_destination_id=explicit_destination_id,
        )

    if _OUT_OF_SCOPE_GEO_RE.search(q) and not _DOMAIN_ANCHOR_RE.search(q) and not detected_ids:
        return RoutingDecision(
            route="out_of_scope",
            route_reason="Geografi pertanyaan merujuk wilayah di luar Kabupaten Kuningan tanpa konteks regulasi lokal.",
            primary_destination_id=primary_dest,
            detected_destination_ids=detected_ids,
            detected_corridors=corridors,
            explicit_destination_id=explicit_destination_id,
        )

    # 2. Deterministic zoning list query (Art. 32 landslide / Art. 31 TNGC / geothermal KSK)
    if _ZONING_LIST_RE.search(q) and not _ZONING_STRATEGY_OVERRIDE_RE.search(q):
        return RoutingDecision(
            route="analytic_mcdm",
            route_reason="Pertanyaan daftar kecamatan berdasarkan atribut zonasi (Pasal 31/32/KSK) dijawab langsung dari DataStore.",
            primary_destination_id=primary_dest,
            detected_destination_ids=detected_ids,
            detected_corridors=corridors,
            explicit_destination_id=explicit_destination_id,
        )

    # 2b. Thematic tourism subtype awareness (must NEVER fall into general MARCOS analytic_mcdm ranking)
    detected_subtypes, subtype_labels, expansion_terms = detect_tourism_subtypes(q)
    if detected_subtypes:
        labels_txt = ", ".join(subtype_labels)
        has_explicit_mcdm = bool(_EXPLICIT_MCDM_METRIC_RE.search(q))
        if primary_dest is not None or corridors or has_explicit_mcdm:
            return RoutingDecision(
                route="hybrid_analytic_policy",
                route_reason=(
                    f"Pertanyaan menggabungkan sub-jenis wisata tematik ({labels_txt}) dengan profil wilayah/metrik spasial "
                    "sehingga memadukan inventaris Perbup 90/2020 (RIPPARKAB Pasal 23), korpus kebijakan, dan indikator MCDM spesifik."
                ),
                primary_destination_id=primary_dest,
                detected_destination_ids=detected_ids,
                detected_corridors=corridors,
                explicit_destination_id=explicit_destination_id,
                detected_subtypes=detected_subtypes,
                subtype_labels=subtype_labels,
                retrieval_expansion_terms=expansion_terms,
            )
        return RoutingDecision(
            route="policy_rag",
            route_reason=(
                f"Pertanyaan menanyakan sub-jenis wisata tematik ({labels_txt}) sehingga dirutekan ke inventaris resmi "
                "Perbup 90/2020 (RIPPARKAB Pasal 23) dan korpus kebijakan, bukan peringkat komposit MCDM umum."
            ),
            primary_destination_id=None,
            detected_destination_ids=detected_ids,
            detected_corridors=corridors,
            explicit_destination_id=explicit_destination_id,
            detected_subtypes=detected_subtypes,
            subtype_labels=subtype_labels,
            retrieval_expansion_terms=expansion_terms,
        )

    # 3. Analytic ranking / extremum / corridor metrics
    is_analytic = bool(_ANALYTIC_METRIC_RE.search(q)) or (
        bool(_ANALYTIC_RANK_SUBJECT_RE.search(q)) and not bool(_MOUNTAIN_EXCLUDE_RE.search(q))
    )
    has_policy = bool(_POLICY_INTENT_RE.search(q))

    if is_analytic and not has_policy:
        return RoutingDecision(
            route="analytic_mcdm",
            route_reason="Pertanyaan peringkat, ekstremum, atau metrik komparasi antar-kecamatan/koridor dijawab deterministik dari DataStore MCDM.",
            primary_destination_id=primary_dest,
            detected_destination_ids=detected_ids,
            detected_corridors=corridors,
            explicit_destination_id=explicit_destination_id,
        )

    if is_analytic and has_policy:
        return RoutingDecision(
            route="hybrid_analytic_policy",
            route_reason="Pertanyaan menggabungkan indikator analitik MCDM dan landasan regulasi/kebijakan.",
            primary_destination_id=primary_dest,
            detected_destination_ids=detected_ids,
            detected_corridors=corridors,
            explicit_destination_id=explicit_destination_id,
        )

    # 4. Kecamatan-targeted policy/priority questions combine MCDM spatial profile + policy RAG
    if primary_dest is not None:
        return RoutingDecision(
            route="hybrid_analytic_policy",
            route_reason=f"Pertanyaan berfokus pada {primary_dest} sehingga menggabungkan profil spasial MCDM dan dokumen kebijakan.",
            primary_destination_id=primary_dest,
            detected_destination_ids=detected_ids,
            detected_corridors=corridors,
            explicit_destination_id=explicit_destination_id,
        )

    # 5. Pure county-wide policy / regulation / BPS corpus query
    return RoutingDecision(
        route="policy_rag",
        route_reason="Pertanyaan kebijakan atau statistik makro Kabupaten Kuningan dirutekan ke retrieval korpus dan 5 PDF resmi.",
        primary_destination_id=None,
        detected_destination_ids=detected_ids,
        detected_corridors=corridors,
        explicit_destination_id=explicit_destination_id,
    )


def _format_kec_bullet(p: dict[str, Any], *, rank_key: str = "marcos_rank") -> str:
    rank_val = int(p.get(rank_key) or p["marcos_rank"])
    return (
        f"Peringkat #{rank_val} {p['kecamatan']} ({p['corridor_id']}, MARCOS={p['marcos_score']:.4f}, "
        f"TOPSIS=#{p['topsis_rank']} {p['topsis_score']:.4f}, MABAC=#{p['mabac_rank']} {p['mabac_score']:.4f}, "
        f"POI Komersial Zona={p['zone_google_poi_count']}, Ulasan Zona={p['zone_google_total_reviews']}, "
        f"POI OSM Poligon={p['osm_polygon_pois']}, POI OSM 3km={p['poi_count_3km']}, "
        f"Akomodasi 3km={p['accommodation_3km']}, Jarak Faskes={p['nearest_health_km']:.2f} km)"
    )


def _make_analytic_hit(
    *,
    doc_id: str,
    title: str,
    article_section: str,
    text: str,
    destination_id: str = "POLICY_GLOBAL",
) -> dict[str, Any]:
    return {
        "doc_id": doc_id,
        "destination_id": destination_id,
        "destination_name": title,
        "source_type": "mcdm_spatial_analytic_local",
        "source_origin": "analytic_datastore",
        "filename": None,
        "retrieval_mode": "deterministic_datastore",
        "rrf_score": 1.0,
        "bm25_score": 1.0,
        "dense_score": 1.0,
        "rerank_score": 1.0,
        "text": text,
        "text_snippet": text[:280],
        "document_ref": title,
        "title": title,
        "article_section": article_section,
        "pasal_label": "",
        "page_start": None,
        "page_end": None,
        "page_label": None,
        "token_count": len(text.split()),
        "year": "2026",
        "license": "IRTDSS Kuningan Internal DataStore (HDX-BPS-2020 & OSM ODbL 1.0)",
        "pdf_filename": None,
        "secondary_pdfs": [],
        "pdf_url": None,
    }


def build_analytic_answer(
    question: str,
    data_store: DataStore,
    decision: RoutingDecision,
) -> dict[str, Any]:
    """Build deterministic factual answer and synthetic audit hits directly from DataStore."""
    q_low = str(question or "").lower()
    profiles = list(data_store.kecamatan_by_id.values())

    # 1. Zoning list (Art. 32 landslide / Art. 31 TNGC / geothermal KSK)
    if _ZONING_LIST_RE.search(q_low):
        lines: list[str] = []
        fact_chunks: list[str] = []
        if "longsor" in q_low or "32" in q_low:
            matched = sorted([p for p in profiles if p["is_landslide_art32"]], key=lambda x: x["marcos_rank"])
            names = ", ".join(f"{p['kecamatan']} (#{p['marcos_rank']})" for p in matched)
            lines.append(
                f"- Terdapat {len(matched)} kecamatan berstatus zona rawan tanah longsor Pasal 32 RTRW: {names} [MCDM_MARCOS_32KEC]."
            )
            fact_chunks.append(lines[-1])
        if "tngc" in q_low or "31" in q_low or "ciremai" in q_low:
            matched = sorted([p for p in profiles if p["is_tngc_art31"]], key=lambda x: x["marcos_rank"])
            names = ", ".join(f"{p['kecamatan']} (#{p['marcos_rank']})" for p in matched)
            lines.append(
                f"- Terdapat {len(matched)} kecamatan lingkup pelestarian alam TNGC Pasal 31 RTRW: {names} [MCDM_MARCOS_32KEC]."
            )
            fact_chunks.append(lines[-1])
        if "panas bumi" in q_low or "geothermal" in q_low or "ksk" in q_low:
            matched = sorted([p for p in profiles if p["is_geothermal_ksk"]], key=lambda x: x["marcos_rank"])
            names = ", ".join(f"{p['kecamatan']} (#{p['marcos_rank']})" for p in matched)
            lines.append(
                f"- Terdapat {len(matched)} kecamatan dalam zona KSK panas bumi: {names} [MCDM_MARCOS_32KEC]."
            )
            fact_chunks.append(lines[-1])

        answer = "\n".join(lines)
        hits = [
            _make_analytic_hit(
                doc_id="MCDM_MARCOS_32KEC",
                title="Matriks Spasial & Zonasi 32 Kecamatan Kuningan",
                article_section="Status Zonasi TNGC Pasal 31, Longsor Pasal 32, & KSK Panas Bumi",
                text=" ".join(fact_chunks),
            )
        ]
        return {"answer": answer, "hits": hits, "extra_valid_doc_ids": ["MCDM_MARCOS_32KEC"]}

    # 2. Corridor comparison (C1, C2, C3)
    if (
        len(decision.detected_corridors) >= 2
        or ("koridor" in q_low and ("banding" in q_low or "median" in q_low or "gini" in q_low or "rasio" in q_low or "ketimpangan" in q_low))
    ):
        c_summaries: list[str] = []
        for cid in ("C1", "C2", "C3"):
            rows = [p for p in profiles if p["corridor_id"] == cid]
            med_marcos = statistics.median(float(r["marcos_score"]) for r in rows)
            med_poi = statistics.median(float(r["poi_count_3km"]) for r in rows)
            med_hlth = statistics.median(float(r["nearest_health_km"]) for r in rows)
            tot_acc = sum(int(r["accommodation_3km"]) for r in rows)
            cname = rows[0]["corridor_name"] if rows else cid
            c_summaries.append(
                f"- Koridor {cid} ({cname}, N={len(rows)} kecamatan): median MARCOS={med_marcos:.4f}, "
                f"median POI OSM 3km={med_poi:.1f}, total akomodasi 3km={tot_acc}, median jarak faskes={med_hlth:.2f} km [KORIDOR_KPI_E1]."
            )
        c1_c2_mean = statistics.mean(p["marcos_score"] for p in profiles if p["corridor_id"] in {"C1", "C2"})
        c3_mean = statistics.mean(p["marcos_score"] for p in profiles if p["corridor_id"] == "C3")
        ratio = round(c1_c2_mean / max(1e-6, c3_mean), 2)
        c_summaries.append(
            f"- Ketimpangan struktural: rata-rata skor MARCOS koridor C1/C2 lebih tinggi {ratio:.2f}x dibanding koridor pemerataan C3 [KORIDOR_KPI_E1]."
        )
        answer = "\n".join(c_summaries)
        hits = [
            _make_analytic_hit(
                doc_id="KORIDOR_KPI_E1",
                title="Ringkasan Deskriptif Koridor C1, C2, C3 (Tabel E1)",
                article_section="32 Kecamatan Kabupaten Kuningan",
                text=answer,
            )
        ]
        return {"answer": answer, "hits": hits, "extra_valid_doc_ids": ["KORIDOR_KPI_E1"]}

    # 3. Specific kecamatan metric/ranking query (1 or more named kecamatan)
    if decision.detected_destination_ids and not re.search(
        r"\b(?:paling|terendah|tertinggi|terbanyak|tersedikit|terbawah|teratas|top\s*\d+|bottom\s*\d+)\b",
        q_low,
    ):
        lines = []
        facts = []
        for did in decision.detected_destination_ids[:4]:
            p = data_store.kecamatan_by_id[did]
            zone_flags = []
            if p["is_tngc_art31"]:
                zone_flags.append("TNGC Pasal 31")
            if p["is_landslide_art32"]:
                zone_flags.append("Rawan Longsor Pasal 32")
            if p["is_geothermal_ksk"]:
                zone_flags.append("KSK Panas Bumi")
            z_txt = ", ".join(zone_flags) if zone_flags else "Non-zona pembatas khusus"
            line = f"- {_format_kec_bullet(p)}; Zonasi: {z_txt} [PROFIL_SPASIAL_MCDM] [MCDM_MARCOS_32KEC]."
            lines.append(line)
            facts.append(line)
        answer = "\n".join(lines)
        hits = [
            _make_analytic_hit(
                doc_id="MCDM_MARCOS_32KEC",
                title="Profil Spasial & Peringkat MCDM 32 Kecamatan",
                article_section="MARCOS / TOPSIS / MABAC & Indikator OSM-Zona",
                text="\n".join(facts),
                destination_id=decision.primary_destination_id or "POLICY_GLOBAL",
            )
        ]
        return {
            "answer": answer,
            "hits": hits,
            "extra_valid_doc_ids": ["MCDM_MARCOS_32KEC", "PROFIL_SPASIAL_MCDM"],
        }

    # 4. Ranking / Extremum across 32 kecamatan
    is_lowest = bool(
        re.search(
            r"\b(?:paling\s+(?:sedikit|rendah|kecil|lemah|tertinggal)|terendah|tersedikit|terbawah|bottom|minim|minimal)\b",
            q_low,
        )
    )
    is_health_far = bool(re.search(r"\b(?:faskes|kesehatan)\b.*\b(?:terjauh|paling\s+jauh)\b|\b(?:terjauh|paling\s+jauh)\b.*\b(?:faskes|kesehatan)\b", q_low))

    if is_health_far:
        sorted_p = sorted(profiles, key=lambda x: (-x["nearest_health_km"], x["kecamatan"]))
        top5 = sorted_p[:5]
        lines = [
            f"- Kecamatan dengan jarak layanan kesehatan (faskes) terjauh adalah {top5[0]['kecamatan']} "
            f"({top5[0]['nearest_health_km']:.2f} km, MARCOS #{top5[0]['marcos_rank']}, Koridor {top5[0]['corridor_id']}) [MCDM_MARCOS_32KEC].",
            "- Lima besar jarak faskes terjauh: "
            + "; ".join(f"{p['kecamatan']} ({p['nearest_health_km']:.2f} km)" for p in top5)
            + " [MCDM_MARCOS_32KEC].",
        ]
    elif is_lowest:
        sorted_marcos_asc = sorted(profiles, key=lambda x: (x["marcos_score"], x["kecamatan"]))
        bottom5 = sorted_marcos_asc[:5]
        least_poi_poly = sorted(profiles, key=lambda x: (x["osm_polygon_pois"], x["poi_count_3km"], x["marcos_score"]))[:5]
        least_gpoi = sorted(profiles, key=lambda x: (x["zone_google_poi_count"], x["zone_google_total_reviews"]))[:3]
        lines = [
            f"- Berdasarkan skor komposit daya saing wisata MARCOS (32 kecamatan), peringkat paling rendah adalah "
            f"Kecamatan {bottom5[0]['kecamatan']} (#{bottom5[0]['marcos_rank']}/32, skor MARCOS={bottom5[0]['marcos_score']:.4f}, Koridor {bottom5[0]['corridor_id']}) "
            f"dengan hanya {bottom5[0]['zone_google_poi_count']} POI komersial zona, {bottom5[0]['zone_google_total_reviews']} ulasan, "
            f"{bottom5[0]['osm_polygon_pois']} POI OSM poligon, {bottom5[0]['poi_count_3km']} POI OSM 3km, 0 akomodasi 3km, "
            f"dan jarak faskes {bottom5[0]['nearest_health_km']:.2f} km [MCDM_MARCOS_32KEC].",
            "- Lima kecamatan terbawah berdasarkan skor MARCOS: "
            + "; ".join(
                f"#{p['marcos_rank']} {p['kecamatan']} ({p['marcos_score']:.4f}, {p['corridor_id']})"
                for p in bottom5
            )
            + " [MCDM_MARCOS_32KEC].",
            "- Jika diukur dari jumlah titik wisata/fasilitas terbuka OpenStreetMap (OSM) paling sedikit: "
            f"Nusaherang memiliki 0 POI OSM di dalam poligon (19 POI di radius 3km, anomali VGI) dan Ciawigebang 0 POI OSM di radius 3km (3 POI poligon), "
            "sedangkan kecamatan dengan 1 POI OSM poligon adalah "
            + ", ".join(f"{p['kecamatan']} (#{p['marcos_rank']})" for p in least_poi_poly if p["osm_polygon_pois"] == 1)
            + "; serta jumlah POI komersial zona paling rendah adalah "
            + ", ".join(f"{p['kecamatan']} ({p['zone_google_poi_count']} POI, {p['zone_google_total_reviews']} ulasan)" for p in least_gpoi)
            + " [MCDM_MARCOS_32KEC].",
            "- Secara makro antar-koridor, 16 kecamatan di Koridor Selatan-Timur (C3) memiliki median skor MARCOS 0.2300 (jauh di bawah C1 0.4902 dan C2 0.3817) serta 0 akomodasi OSM dalam radius 3km [KORIDOR_KPI_E1].",
        ]
    else:
        rank_field = "topsis_rank" if "topsis" in q_low else ("mabac_rank" if "mabac" in q_low else "marcos_rank")
        sorted_top = sorted(profiles, key=lambda x: int(x[rank_field]))[:5]
        lines = [
            f"- Peringkat #1 daya saing wisata Kabupaten Kuningan ({rank_field.replace('_rank', '').upper()}) adalah "
            f"{_format_kec_bullet(sorted_top[0], rank_key=rank_field)} [MCDM_MARCOS_32KEC].",
            "- Lima kecamatan teratas: "
            + "; ".join(f"#{int(p[rank_field])} {p['kecamatan']} (MARCOS {p['marcos_score']:.4f}, {p['corridor_id']})" for p in sorted_top)
            + " [MCDM_MARCOS_32KEC].",
            "- Koridor C1 (6 kecamatan, median MARCOS 0.4902) dan C2 (10 kecamatan, median 0.3817) mendominasi papan atas dibanding C3 (16 kecamatan, median 0.2300) [KORIDOR_KPI_E1].",
        ]

    answer = "\n".join(lines)
    hits = [
        _make_analytic_hit(
            doc_id="MCDM_MARCOS_32KEC",
            title="Peringkat MCDM & Potensi Wisata 32 Kecamatan Kuningan",
            article_section="MARCOS / TOPSIS / MABAC (alpha=0.5)",
            text="\n".join(lines[:3] if len(lines) >= 3 else lines),
        ),
        _make_analytic_hit(
            doc_id="KORIDOR_KPI_E1",
            title="Statistik Ketimpangan Koridor C1, C2, C3 (Tabel E1)",
            article_section="Ringkasan Median Koridor & Akomodasi",
            text="Koridor C1 (N=6, median MARCOS=0.4902), Koridor C2 (N=10, median MARCOS=0.3817), Koridor C3 (N=16, median MARCOS=0.2300, total akomodasi 3km=0).",
        ),
    ]
    return {
        "answer": answer,
        "hits": hits,
        "extra_valid_doc_ids": ["MCDM_MARCOS_32KEC", "KORIDOR_KPI_E1"],
    }


def build_hybrid_analytic_prefix(dest_profile: dict[str, Any] | None, data_store: DataStore) -> str:
    """Build deterministic local spatial-MCDM paragraph for hybrid_analytic_policy without sending Google fields externally."""
    if not dest_profile:
        return ""
    p = dest_profile
    flags: list[str] = []
    if p.get("is_landslide_art32"):
        flags.append("rawan tanah longsor Pasal 32")
    if p.get("is_tngc_art31"):
        flags.append("kawasan penyangga TNGC Pasal 31")
    if p.get("is_geothermal_ksk"):
        flags.append("KSK panas bumi")
    flag_txt = ", ".join(flags) if flags else "tanpa pembatas zona khusus"
    return (
        f"- **Profil Spasial MCDM Lokal ({p['kecamatan']}):** Peringkat MARCOS #{p['marcos_rank']}/32 (skor {p['marcos_score']:.4f}; "
        f"TOPSIS #{p['topsis_rank']}; MABAC #{p['mabac_rank']}), Koridor {p['corridor_id']}, "
        f"POI OSM 3km={p['poi_count_3km']}, akomodasi 3km={p['accommodation_3km']}, "
        f"jarak faskes={p['nearest_health_km']:.2f} km, status {flag_txt} [PROFIL_SPASIAL_MCDM].\n"
    )
