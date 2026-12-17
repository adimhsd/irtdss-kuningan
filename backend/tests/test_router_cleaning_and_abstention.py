"""Comprehensive tests for 4-route Query Router, PDF cleaner, Cross-Encoder gate, two-axis verifier, and aligned Citation F1."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from app.config import AppSettings, GMAPS_TOOLKIT_ROOT, PROJECT_ROOT
from app.main import create_app
from app.schemas import RagQueryRequest
from app.services.benchmark_runner import compute_aligned_citation_f1
from app.services.openai_client import OpenAIClient
from app.services.query_router import classify_query
from app.services.vector_index_service import clean_extracted_page_text
from app.services.verifier import normalize_bracket_citations, verify_response

DUMMY_KEY = "sk-test-router-mock-key-never-real"


def _make_sse(chunks: list[str], usage: dict[str, int] | None = None) -> bytes:
    lines: list[str] = []
    for txt in chunks:
        lines.append(f"data: {json.dumps({'id': 'cmpl-test', 'choices': [{'index': 0, 'delta': {'content': txt}}]})}\n\n")
    if usage is not None:
        lines.append(f"data: {json.dumps({'id': 'cmpl-test', 'choices': [], 'usage': usage})}\n\n")
    lines.append("data: [DONE]\n\n")
    return "".join(lines).encode("utf-8")


def test_query_router_4_routes_and_entity_detection(client) -> None:
    ds = client.app.state.data_store

    # 1. Analytic MCDM queries
    d_min = classify_query("kecamatan mana yang paling sedikit memiliki potensi wisata?", ds)
    assert d_min.route == "analytic_mcdm"
    assert "KEC_KUNINGAN" not in d_min.detected_destination_ids

    d_zone = classify_query("Kecamatan mana saja yang masuk zona rawan longsor Pasal 32?", ds)
    assert d_zone.route == "analytic_mcdm"

    d_corr = classify_query("Bandingkan koridor C1, C2, dan C3 berdasarkan skor MARCOS dan POI", ds)
    assert d_corr.route == "analytic_mcdm"
    assert d_corr.detected_corridors == ["C1", "C2", "C3"]

    # 2. Hybrid analytic + policy with auto-detection (without dropdown filter)
    d_cib = classify_query("Mengapa Cibingbin perlu menjadi prioritas pemerataan pengembangan wisata?", ds)
    assert d_cib.route == "hybrid_analytic_policy"
    assert d_cib.primary_destination_id == "KEC_CIBINGBIN"

    d_sal = classify_query("Potensi wisata Desa Bagawat di Kecamatan Salajambe menurut RIPPARKAB?", ds)
    assert d_sal.route == "hybrid_analytic_policy"
    assert d_sal.primary_destination_id == "KEC_SELAJAMBE"

    # 3. Guard against false-positive KEC_KUNINGAN on 'Kabupaten Kuningan' vs explicit 'Kecamatan Kuningan'
    d_kab = classify_query("Bagaimana ketentuan pengembangan pariwisata melalui aplikasi DTW di Kabupaten Kuningan?", ds)
    assert d_kab.route == "policy_rag"
    assert d_kab.primary_destination_id is None

    d_kec_kun = classify_query("Bagaimana profil wisata Kecamatan Kuningan dibanding Cilimus?", ds)
    assert "KEC_KUNINGAN" in d_kec_kun.detected_destination_ids
    assert "KEC_CILIMUS" in d_kec_kun.detected_destination_ids

    # 4. Out-of-scope queries
    for oos_q in (
        "Berapa harga tiket pesawat ke Bali?",
        "Berapa target produksi batubara Kabupaten Kuningan?",
        "Siapa presiden Amerika Serikat saat ini?",
        "Berapa harga saham BBCA hari ini?",
    ):
        d_oos = classify_query(oos_q, ds)
        assert d_oos.route == "out_of_scope", f"Expected out_of_scope for {oos_q!r}, got {d_oos.route}"


def test_analytic_mcdm_cidahu_and_openai_privacy_guard(tmp_path: Path) -> None:
    captured_bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_bodies.append(body)
        sse = _make_sse(
            ["Cibingbin ditetapkan sebagai KSK pusat pertumbuhan wilayah timur [RTRW_011]."],
            usage={"prompt_tokens": 120, "completion_tokens": 18, "total_tokens": 138},
        )
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse)

    settings = AppSettings(
        project_root=PROJECT_ROOT,
        toolkit_root=GMAPS_TOOLKIT_ROOT,
        db_path=tmp_path / "router_privacy.db",
        vector_index_dir=tmp_path / "vidx",
        llm_provider="openai",
        openai_api_key=DUMMY_KEY,
    )
    app = create_app(settings=settings)
    with TestClient(app) as tc:
        mock_oai = OpenAIClient(
            api_key=DUMMY_KEY,
            base_url="https://api.openai.com/v1",
            default_model="gpt-4o-mini",
            transport=httpx.MockTransport(handler),
        )
        app.state.openai_client = mock_oai

        # Analytic MCDM with provider=openai MUST execute locally with 0 OpenAI calls
        r_ana = tc.post(
            "/api/v1/rag/query",
            json={
                "question": "kecamatan mana yang paling sedikit memiliki potensi wisata?",
                "destination_id": None,
                "mode": "slm_synthesis",
                "provider": "openai",
                "model": "gpt-4o-mini",
            },
        )
        assert r_ana.status_code == 200
        d_ana = r_ana.json()
        assert len(captured_bodies) == 0
        assert d_ana["route"] == "analytic_mcdm"
        assert "Cidahu" in d_ana["answer"]
        assert "0.1880" in d_ana["answer"]
        assert d_ana["verification"]["citation_status"] == "CITATIONS_VALID"
        assert d_ana["verification"]["relevance_status"] == "RELEVANT"
        assert d_ana["verification"]["verification_status"] == "VERIFIED"
        assert "MCDM_MARCOS_32KEC" in d_ana["verification"]["valid_citations"]
        assert all(h["source_origin"] == "analytic_datastore" for h in d_ana["retrieval"]["retrieved_hits"])

        # Hybrid analytic + policy with provider=openai builds spatial prefix locally and sends ONLY public policy docs
        r_hyb = tc.post(
            "/api/v1/rag/query",
            json={
                "question": "Mengapa Cibingbin perlu menjadi prioritas pemerataan pengembangan wisata?",
                "destination_id": None,
                "mode": "slm_synthesis",
                "provider": "openai",
                "model": "gpt-4o-mini",
            },
        )
        assert r_hyb.status_code == 200
        d_hyb = r_hyb.json()
        assert len(captured_bodies) == 1
        sent = json.dumps(captured_bodies[0], ensure_ascii=False)
        assert "zone_google" not in sent
        assert "PROFIL_SPASIAL_MCDM" not in sent
        assert "RTRW_011" in sent
        assert d_hyb["route"] == "hybrid_analytic_policy"
        assert d_hyb["retrieval"]["detected_destination_id"] == "KEC_CIBINGBIN"
        assert "[PROFIL_SPASIAL_MCDM]" in d_hyb["answer"]
        assert "[RTRW_011]" in d_hyb["answer"]
        assert d_hyb["verification"]["verification_status"] == "VERIFIED"


def test_pdf_cleaner_and_strict_retrieval_summarization(client) -> None:
    raw_page = (
        "14\n"
        "55) Buper Hulu Cikole berada di Desa Padamatang Kecamatan\n"
        "Pasawahan;\n"
        "prinsip-\n"
        "prinsip pariwisata berkelanjutan di Kabupaten\n"
        "Kuningan.\n"
        "14\n"
        "(8) PPK sebagaimana dimaksud pada ayat (3).\n"
        "Bagian Kesatu\n"
        "CIGUGUR\n"
        "4\n"
        "2 Desa Cileuleuy 4\n"
        "- 14 -\n"
        "www.jdih.kemenparekraf.go.id\n"
    )
    cleaned = clean_extracted_page_text(
        raw_page,
        page_num=14,
        repeating_edges={"www.jdih.kemenparekraf.go.id"},
    )
    assert "www.jdih.kemenparekraf.go.id" not in cleaned
    assert "- 14 -" not in cleaned
    assert "\n14\n" not in f"\n{cleaned}\n"
    assert not cleaned.startswith("14")
    assert "Kecamatan Pasawahan;" in cleaned
    assert "prinsip-prinsip pariwisata berkelanjutan di Kabupaten Kuningan." in cleaned
    assert "Bagian Kesatu" in cleaned
    assert "\n4\n" in cleaned

    # Strict retrieval summarization condenses huge numbered lists cleanly
    rag_svc = client.app.state.rag_service
    long_list_text = " ".join(f"{i}) Desa Wisata Contoh {i} berada di Kecamatan Kuningan;" for i in range(1, 70))
    long_hit = {
        "doc_id": "PDF_RIPPARKAB_P014_C09",
        "source_origin": "pdf_chunk",
        "document_ref": "Perbup 90/2020 RIPPARKAB",
        "article_section": "Pasal 23 (Hal. 14)",
        "page_label": "Hal. 14",
        "text": long_list_text,
    }
    strict = rag_svc.build_strict_answer("Apa desa wisata di Kecamatan Kuningan?", [long_hit], None)
    assert len(strict["answer"]) < 650
    assert "[PDF_RIPPARKAB_P014_C09, Hal. 14]" in strict["answer"]
    assert "Dokumen Rujukan" in strict["answer"]


def test_default_rerank_no_forced_fallback_and_calibration_28_queries(client) -> None:
    req = RagQueryRequest(question="Ketentuan SIMPARDA")
    assert req.retrieval_mode == "hybrid_rerank"

    rag_svc = client.app.state.rag_service
    # Zero-match BM25 on PDF chunks must return empty instead of random fallback chunks
    no_hits, _ = rag_svc.search_pdf_chunks("xyznonexistenttoken999888", retrieval_mode="bm25")
    assert no_hits == []

    # Real OOS & unseen OOS queries must abstain cleanly
    for oos_q in (
        "Berapa harga tiket pesawat ke Bali?",
        "Berapa target produksi batubara Kabupaten Kuningan?",
        "Siapa presiden Amerika Serikat saat ini?",
        "Berapa harga saham BBCA hari ini?",
        "Apakah ada reaktor fusi nuklir komersial di planet Mars?",
    ):
        resp = client.post(
            "/api/v1/rag/query",
            json={"question": oos_q, "mode": "strict_retrieval", "retrieval_mode": "hybrid_rerank"},
        )
        assert resp.status_code == 200
        d = resp.json()
        assert d["abstained"] is True, f"Query {oos_q!r} did not abstain"
        assert d["retrieval"]["retrieved_hits"] == []
        assert d["verification"]["abstained"] is True
        assert d["verification"]["relevance_status"] == "INSUFFICIENT_EVIDENCE"
        assert d["verification"]["citation_status"] == "NOT_APPLICABLE"
        assert d["verification"]["verification_status"] != "VERIFIED"

    # Zero false abstentions across all 28 benchmark queries in both hybrid_rerank and hybrid
    ds = client.app.state.data_store
    for rmode in ("hybrid_rerank", "hybrid"):
        false_abst = []
        for q in ds.benchmark_queries:
            hits, _ = rag_svc.retrieve(
                q["query"],
                top_k=5,
                destination_id=q.get("spatial_destination_id"),
                retrieval_mode=rmode,
                include_pdf_chunks=True,
            )
            rel = rag_svc.assess_retrieval_relevance(
                q["query"],
                hits,
                retrieval_mode=rmode,
                route="policy_rag",
            )
            if rel["abstained"]:
                false_abst.append((q["query_id"], rel))
        assert false_abst == [], f"False abstentions in {rmode}: {false_abst}"


def test_two_axis_verifier_honest_normalization_and_aligned_f1() -> None:
    hits = [
        {
            "doc_id": "RTRW_011",
            "document_ref": "Perda 26/2011",
            "article_section": "Pasal 48 & 52",
            "year": "2011",
            "text": "KSK Cibingbin ditetapkan sebagai pusat pertumbuhan wilayah timur.",
        },
        {
            "doc_id": "PDF_RTRW_P049_C38",
            "document_ref": "Perda 26/2011 RTRW",
            "article_section": "Pasal 48 (Hal. 49)",
            "year": "2011",
            "page_start": 49,
            "page_end": 50,
            "text": "Kawasan Strategis Kabupaten Cilimus dan Cibingbin.",
        },
        {
            "doc_id": "BPS_001",
            "document_ref": "BPS Jawa Barat",
            "article_section": "Tabel 2023",
            "year": "2023",
            "text": "Kunjungan wisatawan 2023.",
        },
    ]

    # Hard rule: abstention or LOW_RELEVANCE / INSUFFICIENT_EVIDENCE can NEVER be VERIFIED
    v_abst = verify_response("Teks [RTRW_011].", hits, abstained=True)
    assert v_abst["verification_status"] != "VERIFIED"
    assert v_abst["relevance_status"] == "INSUFFICIENT_EVIDENCE"

    v_low = verify_response(
        "Teks [RTRW_011].",
        hits,
        retrieval_relevance={"relevance_status": "LOW_RELEVANCE"},
    )
    assert v_low["verification_status"] != "VERIFIED"
    assert v_low["relevance_status"] == "LOW_RELEVANCE"

    # Honest bracket normalization: wraps ONLY explicitly mentioned valid IDs, never injects unmentioned IDs or hides FAKE_999
    raw_model_out = "Cibingbin adalah KSK timur (RTRW_011) dan diatur rinci di PDF_RTRW_P049_C38."
    norm_txt, meta = normalize_bracket_citations(raw_model_out, hits)
    assert "[RTRW_011]" in norm_txt
    assert "[PDF_RTRW_P049_C38]" in norm_txt
    assert "BPS_001" not in norm_txt
    assert meta["raw_bracket_adherence"] == 0
    assert meta["post_bracket_adherence"] == 1
    assert meta["citations_normalized_count"] == 2

    raw_with_fake = "Cibingbin diatur di RTRW_011 dan FAKE_999."
    norm_fake, _ = normalize_bracket_citations(raw_with_fake, hits)
    assert "[RTRW_011]" in norm_fake
    assert "[FAKE_999]" not in norm_fake
    v_fake = verify_response(norm_fake, hits)
    assert v_fake["citation_status"] == "CITATIONS_HALLUCINATED"
    assert "FAKE_999" in v_fake["hallucinated_citations"]

    # Aligned Citation F1 credits valid retrieved PDF chunk from matching regulation family
    aligned_f1, exact_f1 = compute_aligned_citation_f1(
        ["PDF_RTRW_P049_C38"],
        ["RTRW_003", "RTRW_001"],
        {"PDF_RTRW_P049_C38", "RTRW_011"},
    )
    assert exact_f1 == 0.0
    assert aligned_f1 > 0.6

    # Hallucinated doc ID receives 0.0 credit
    halluc_f1, halluc_exact = compute_aligned_citation_f1(
        ["RTRW_003"],
        ["RTRW_003"],
        {"BPS_001"},
    )
    assert halluc_f1 == 0.0
    assert halluc_exact == 0.0


def test_subtype_tourism_routing_and_uat_end_to_end(tmp_path: Path, monkeypatch) -> None:
    captured_openai: list[dict] = []

    def oai_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_openai.append(body)
        sse = _make_sse(
            [
                "- Berdasarkan inventarisasi resmi RIPPARKAB (Perbup 90/2020 Pasal 23), objek wisata air seperti Cibulan dan Balong Dalem berada di Jalaksana, Waduk Darma di Darma, serta curug tersebar di beberapa kecamatan [RTRW_007].\n",
                "- Sebaran ini bersumber dari inventarisasi Perbup 90/2020 Pasal 23 dan RTRW, bukan skor komposit MCDM [RTRW_007]."
            ],
            usage={"prompt_tokens": 180, "completion_tokens": 42, "total_tokens": 222},
        )
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse)

    settings = AppSettings(
        project_root=PROJECT_ROOT,
        toolkit_root=GMAPS_TOOLKIT_ROOT,
        db_path=tmp_path / "subtype_uat.db",
        vector_index_dir=tmp_path / "vidx",
        llm_provider="ollama",
        openai_api_key=DUMMY_KEY,
    )
    app = create_app(settings=settings)
    with TestClient(app) as tc:
        ds = app.state.data_store
        rag_svc = app.state.rag_service

        # 1. Subtype routing rules (never fall into general MARCOS analytic_mcdm)
        d_water = classify_query("kecamatan mana yang memiliki potensi wisata air paling banyak?", ds)
        assert d_water.route == "policy_rag"
        assert "wisata_air" in d_water.detected_subtypes
        for term in ("curug", "situ", "waduk", "kolam renang", "pemandian", "waterpark"):
            assert term in d_water.retrieval_expansion_terms

        for sub_q in (
            "Kecamatan mana yang memiliki desa wisata terbanyak?",
            "Kecamatan mana saja yang punya curug dan air terjun terbanyak?",
            "Apa potensi agrowisata di Kuningan?",
            "Daftar lokasi wisata budaya dan wisata sejarah di Kuningan?",
            "Di mana sentra wisata kuliner Kuningan?",
            "Bumi perkemahan dan lokasi camping di Kabupaten Kuningan?",
            "Apa saja potensi wisata alam, wisata buatan, dan wisata minat khusus?",
        ):
            d_sub = classify_query(sub_q, ds)
            assert d_sub.route != "analytic_mcdm", f"Subtype query {sub_q!r} misrouted to analytic_mcdm"
            assert d_sub.detected_subtypes != []

        # Subtype + specific kecamatan / corridor / explicit MCDM metric -> hybrid_analytic_policy
        d_sub_kec = classify_query("Bagaimana potensi wisata air di Kecamatan Jalaksana?", ds)
        assert d_sub_kec.route == "hybrid_analytic_policy"
        assert d_sub_kec.primary_destination_id == "KEC_JALAKSANA"

        d_sub_mcdm = classify_query("Bandingkan skor MARCOS kecamatan yang memiliki wisata air", ds)
        assert d_sub_mcdm.route == "hybrid_analytic_policy"

        # UAT #2 general ranking query MUST remain analytic_mcdm -> #32 Cidahu
        d_min = classify_query("Kecamatan mana yang paling sedikit potensi wisatanya?", ds)
        assert d_min.route == "analytic_mcdm"

        # 2. UAT #1 strict_retrieval -> policy_rag + RIPPARKAB/policy evidence + Zero-LLM VRAM telemetry
        r_strict = tc.post(
            "/api/v1/rag/query",
            json={
                "question": "kecamatan mana yang memiliki potensi wisata air paling banyak?",
                "destination_id": None,
                "mode": "strict_retrieval",
                "retrieval_mode": "hybrid_rerank",
                "top_k": 5,
            },
        )
        assert r_strict.status_code == 200
        d_strict = r_strict.json()
        assert d_strict["route"] == "policy_rag"
        assert d_strict["abstained"] is False
        assert d_strict["retrieval"]["detected_subtypes"] == ["wisata_air"]
        assert len(d_strict["retrieval"]["retrieved_hits"]) >= 1
        assert any(
            "RIPPARKAB" in h["doc_id"] or "RTRW" in h["doc_id"]
            for h in d_strict["retrieval"]["retrieved_hits"]
        )
        assert "RIPPARKAB" in d_strict["answer"]
        assert d_strict["verification"]["verification_status"] == "VERIFIED"
        assert d_strict["telemetry"]["vram_mode"] == "zero_llm_deterministic"
        assert d_strict["telemetry"]["vram_label"] == "0 MiB (Zero-LLM / Deterministik)"
        assert d_strict["telemetry"]["vram_skipped"] is False
        assert d_strict["telemetry"]["peak_vram_mib"] == 0.0

        # 3. UAT #1 slm_synthesis (mocked Ollama) -> MUST invoke synthesis (not skipped!)
        ollama_calls: list[list[dict[str, str]]] = []

        async def fake_status():
            return {
                "reachable": True,
                "base_url": "http://127.0.0.1:11434",
                "available_models": ["llama3.2:3b"],
                "model_details": {},
                "loaded_models": [],
            }

        async def fake_stream_unlocked(*, model: str, messages, num_predict: int = 350):
            ollama_calls.append(messages)
            # Intentionally omit MCDM methodology disclaimer to verify _ensure_subtype_disclosure appends it cleanly
            yield (
                "token",
                "- Sebaran wisata air meliputi Cibulan dan Balong Dalem di Kecamatan Jalaksana [RTRW_007].",
            )
            yield (
                "telemetry",
                {
                    "provider": "ollama",
                    "model": model,
                    "ttft_ms": 95.0,
                    "gen_wall_ms": 380.0,
                    "tokens_per_sec": 40.0,
                    "prompt_eval_count": 250,
                    "eval_count": 25,
                    "prompt_tokens": 250,
                    "completion_tokens": 25,
                    "total_tokens": 275,
                    "peak_vram_mib": 3950.0,
                    "vram_skipped": False,
                    "vram_mode": "local_gpu",
                    "vram_label": "3950.0 MiB",
                },
            )

        monkeypatch.setattr(app.state.ollama_manager, "get_status", fake_status)
        monkeypatch.setattr(app.state.ollama_manager, "stream_chat_unlocked", fake_stream_unlocked)

        r_ollama = tc.post(
            "/api/v1/rag/query",
            json={
                "question": "kecamatan mana yang memiliki potensi wisata air paling banyak?",
                "destination_id": None,
                "mode": "slm_synthesis",
                "provider": "ollama",
                "model": "llama3.2:3b",
                "retrieval_mode": "hybrid_rerank",
                "top_k": 5,
            },
        )
        assert r_ollama.status_code == 200
        d_ol = r_ollama.json()
        assert len(ollama_calls) == 1
        assert d_ol["route"] == "policy_rag"
        assert d_ol["provider"] == "ollama"
        sent_ollama = json.dumps(ollama_calls[0], ensure_ascii=False)
        assert "PDF_CONTOH_P012_C04" not in sent_ollama
        assert "RIPPARKAB" in ollama_calls[0][-1]["content"]
        assert "bukan peringkat skor komposit MCDM umum" in d_ol["answer"]
        assert d_ol["telemetry"]["vram_mode"] == "local_gpu"
        assert d_ol["telemetry"]["vram_label"] == "3950.0 MiB"
        assert d_ol["verification"]["verification_status"] == "VERIFIED"

        # 4. UAT #1 OpenAI synthesis + privacy guard + Cloud API VRAM telemetry label
        app.state.openai_client = OpenAIClient(
            api_key=DUMMY_KEY,
            base_url="https://api.openai.com/v1",
            default_model="gpt-4o-mini",
            transport=httpx.MockTransport(oai_handler),
        )
        r_oai = tc.post(
            "/api/v1/rag/query",
            json={
                "question": "kecamatan mana yang memiliki potensi wisata air paling banyak?",
                "destination_id": None,
                "mode": "slm_synthesis",
                "provider": "openai",
                "model": "gpt-4o-mini",
                "retrieval_mode": "hybrid_rerank",
                "top_k": 5,
            },
        )
        assert r_oai.status_code == 200
        d_oai = r_oai.json()
        assert len(captured_openai) == 1
        sent_blob = json.dumps(captured_openai[0], ensure_ascii=False)
        assert "zone_google" not in sent_blob
        assert "PROFIL_SPASIAL_MCDM" not in sent_blob
        assert d_oai["provider"] == "openai"
        assert d_oai["telemetry"]["vram_skipped"] is True
        assert d_oai["telemetry"]["vram_mode"] == "cloud_api_skipped"
        assert d_oai["telemetry"]["vram_label"] == "Dilewati (Cloud API)"
        assert d_oai["telemetry"]["peak_vram_mib"] is None

        # 5. UAT #2 ("Kecamatan mana yang paling sedikit potensi wisatanya?") -> analytic_mcdm (#32 Cidahu) + 0 OpenAI calls + Deterministik VRAM label
        r_uat2 = tc.post(
            "/api/v1/rag/query",
            json={
                "question": "Kecamatan mana yang paling sedikit potensi wisatanya?",
                "destination_id": None,
                "mode": "slm_synthesis",
                "provider": "openai",
                "model": "gpt-4o-mini",
                "retrieval_mode": "hybrid_rerank",
            },
        )
        assert r_uat2.status_code == 200
        d_uat2 = r_uat2.json()
        assert len(captured_openai) == 1  # No extra OpenAI call
        assert d_uat2["route"] == "analytic_mcdm"
        assert d_uat2["provider"] == "local_analytic_engine"
        assert "Cidahu" in d_uat2["answer"]
        assert "0.1880" in d_uat2["answer"]
        assert d_uat2["telemetry"]["execution_label"] == "Deterministik MCDM (Zero-LLM)"
        assert d_uat2["telemetry"]["vram_mode"] == "zero_llm_deterministic"
        assert d_uat2["telemetry"]["vram_label"] == "0 MiB (Zero-LLM / Deterministik)"
        assert d_uat2["telemetry"]["vram_skipped"] is False
        assert d_uat2["telemetry"]["peak_vram_mib"] == 0.0
        assert d_uat2["verification"]["verification_status"] == "VERIFIED"

        # 6. Verify 0 false abstentions on 28 benchmark queries using router expansion when triggered
        for q in ds.benchmark_queries:
            dec_q = classify_query(q["query"], ds, explicit_destination_id=q.get("spatial_destination_id"))
            if dec_q.route in {"analytic_mcdm", "out_of_scope"}:
                continue
            hits_q, _ = rag_svc.retrieve(
                q["query"],
                top_k=5,
                destination_id=dec_q.primary_destination_id,
                retrieval_mode="hybrid_rerank",
                include_pdf_chunks=True,
                expansion_terms=dec_q.retrieval_expansion_terms,
            )
            rel_q = rag_svc.assess_retrieval_relevance(
                q["query"],
                hits_q,
                retrieval_mode="hybrid_rerank",
                route=dec_q.route,
                expansion_terms=dec_q.retrieval_expansion_terms,
            )
            assert rel_q["abstained"] is False, f"False abstention on {q['query_id']}: {rel_q}"
