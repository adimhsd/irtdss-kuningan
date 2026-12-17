# Intelligent Regional Tourism Decision Support System (IRTDSS) Kuningan

Prototipe MVP **Intelligent Regional Tourism Decision Support System (IRTDSS) Kuningan** adalah aplikasi web sistem pendukung keputusan spasial dan kebijakan kepariwisataan daerah (cetak biru operasional **SIMPARDA** berdasarkan Perbup Kabupaten Kuningan No. 90 Tahun 2020 Pasal 41 dan Pasal 47). Aplikasi ini dibangun langsung di atas pustaka tervalidasi `gmaps-research-toolkit` (Mode Editable) dan runtime Small Language Model (SLM) lokal melalui `Ollama`.

## Arsitektur & Teknologi

- **Backend (`127.0.0.1:8020`):** Python 3.12 (`D:\OpenBot-Venvs\irtdss-kuningan`), FastAPI, Uvicorn, SQLite WAL (`data\irtdss.db`), CPU-only PyTorch + FAISS + `intfloat/multilingual-e5-base` + `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`.
- **Frontend (`127.0.0.1:5175`):** React 19, TypeScript, Vite, Tailwind CSS v4, Leaflet, Recharts, TanStack React Query.
- **Runtime SLM Lokal (`127.0.0.1:11434`):** Ollama (`qwen2.5:1.5b`, `qwen2.5:3b`, `llama3.2:3b`, `qwen2.5:7b`) dengan `asyncio.Lock` GPU tunggal, pelepasan VRAM otomatis (`keep_alive: 0`), dan pemantauan VRAM NVML pada GPU `NVIDIA T1000 8 GB`.

## Enam Modul Utama MVP

1. **Tourism GIS Dashboard:** Peta interaktif Leaflet 32 poligon kecamatan (`kabupaten_kuningan_kecamatan.geojson`), layer opsional 361 titik fasilitas terbuka OpenStreetMap (`ODbL-1.0`), overlay penanda TNGC / rawan longsor / KSK panas bumi, panel inspeksi kecamatan dengan kartu agregat zona patuh ToS Google, serta tautan cepat ke simulasi What-If dan Policy RAG.
2. **Tourism Analytics:** KPI ketimpangan utara-selatan Kabupaten Kuningan, grafik serta tabel median/IQR/Gini koridor `C1/C2/C3`, komparator radar 2 sampai 4 kecamatan, dan audit anomali VGI OpenStreetMap (`Nusaherang`, `Ciawigebang`).
3. **MCDM Engine & What-If Simulator:** Pembungkus langsung `gmaps_research.mcdm_engine` dengan slider `alpha` CRITIC-MEREC, paritas penuh peringkat MARCOS, TOPSIS, MABAC, analisis sensitivitas bobot dan *rank reversal*, simulator *what-if* *in-memory*, serta penyimpanan skenario ke SQLite.
4. **Policy RAG Assistant & PDF Viewer:** Pencarian hibrida CPU (BM25 + FAISS `multilingual-e5-base` + Cross-Encoder opsional), Mode Strict Citation (Zero-LLM), Mode SLM Synthesis (SSE token streaming Ollama), verifikator sitasi & angka pasca-generasi, serta penampil PDF internal untuk daftar putih 5 dokumen peraturan resmi JDIH BPK.
5. **Recommendations, Monitoring & KunReview:** Matriks rekomendasi aksi dua jalur (13 klaster E3) dengan ekspor CSV dan tampilan cetak rapat, pencatatan *snapshot* monitoring berkala, pelacak masa berlaku 12 bulan `place_ids.csv`, formulir survei primer KunReview (`CC-BY-4.0`) dengan persetujuan wajib (`consent_confirmed=true`) dan anonimisasi PII otomatis (`anonymize_pii()`), serta panel audit kepatuhan ToS langsung.
6. **SLM Model Evaluation Lab:** Runner benchmark otomatis dan UI pada 28 pertanyaan DMO Kabupaten Kuningan (`rag_dmo_benchmark_queries.json`) untuk membandingkan Recall@3, MRR, Citation F1, Bracket Adherence, Hallucinated DocID Rate, False Abstention Rate, Semantic Similarity, TTFT, throughput (`tok/s`), E2E Latency, Peak VRAM, dan Composite Suitability Score.

## Kepatuhan Hukum & Tata Kelola Data

- **Google Maps Platform ToS Section 3.2.3:** Nol atribut per-tempat Google (`FORBIDDEN_GOOGLE_KEYS` / `FORBIDDEN_PER_PLACE_GOOGLE_CSV_KEYS`) pada API, antarmuka web, maupun 7 tabel SQLite. Indeks RAG dikunci pada `contains_google_text = false`.
- **OpenStreetMap & BPS:** Peta dan ekspor menyertakan atribusi resmi `(c) OpenStreetMap contributors (ODbL 1.0)` serta `HDX-BPS-2020 (CC-BY-IGO)`.
- **Daftar Putih PDF Peraturan:** Penampil PDF hanya melayani tepat 5 berkas PDF peraturan resmi di `source_pdfs/` dan menolak akses jalur bebas (*path traversal*).

## Hasil Verifikasi Terukur (Fase 1 MVP)

- **Backend `pytest`:** `14 passed in 39.02s` (paritas persis 32 kecamatan pada `alpha=0.5`, misalnya `KEC_KUNINGAN` #1 skor `0.787502` dan `KEC_CIBINGBIN` #21 skor `0.259939`; simulasi What-If Cibingbin; audit kepatuhan `PASS` untuk `2.945` `place_id`; blokir *path traversal* PDF; alur RAG SSE + `409 VRAM_BUSY`; redaksi PII KunReview).
- **Frontend Build (`npm run build`):** `tsc -b && vite build` lulus dengan `0` galat TypeScript maupun bundler (`dist/` terbangun dalam `7.44s`).
- **Uji Live FastAPI + Ollama Streaming (Cibingbin):**
  - `GET /api/v1/health`: `status=ok`, `embedding_device=cpu`, `contains_google_text=false`.
  - `GET /api/v1/compliance/audit`: `status=PASS`, `violations=[]`.
  - `qwen2.5:1.5b`: streaming selesai (`PARTIAL_WARNING`, `0` halusinasi DocID, `72.34 tok/s`, `peak_vram=2286.2 MiB`).
  - `llama3.2:3b`: streaming selesai (`PARTIAL_WARNING`, `0` halusinasi DocID, `43.63 tok/s`, `peak_vram=3610.3 MiB`).
- **Uji Asap Lab Evaluasi SLM (`--smoke 3`, mode `hybrid`, `2` model):** `RUN_B2327CC871` selesai `6/6` item di `data\irtdss.db` (`qwen2.5:1.5b` skor komposit `46.70`, Recall@3 `1.000`, `0%` halusinasi, `69.7 tok/s`, `2313.6 MiB`; `llama3.2:3b` skor komposit `39.84`, Recall@3 `1.000`, `0%` halusinasi, `36.5 tok/s`, `3636.7 MiB`).

## Cara Menjalankan di Lingkungan Lokal (Drive D:)

1. **Penyiapan awal environment (sekali saja):**
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\scripts\setup_env.ps1
   ```
2. **Menjalankan Backend (`:8020`) & Frontend Dev (`:5175`) bersamaan:**
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\scripts\run_dev.ps1
   ```
   Setelah berjalan, buka `http://127.0.0.1:5175` (dev server) atau `http://127.0.0.1:8020` (SPA terkompilasi) serta `http://127.0.0.1:8020/docs` untuk dokumentasi OpenAPI.
3. **Menjalankan Benchmark SLM via CLI:**
   ```powershell
   D:\OpenBot-Venvs\irtdss-kuningan\Scripts\python.exe .\scripts\run_slm_benchmark.py --smoke 3 --models qwen2.5:1.5b,llama3.2:3b --modes hybrid
   ```

## Panduan Sinkronisasi Git Manual (Git Bash / CMD)

Setelah Anda membuat repositori kosong di GitHub, jalankan perintah manual berikut secara berurutan:

```bash
git status
git remote add origin https://github.com/<username>/<repo-name>.git
git add -A
git commit -m "chore: update dokumentasi atau fitur lokal"
git push -u origin main
```
