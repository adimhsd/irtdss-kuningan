# Intelligent Regional Tourism Decision Support System (IRTDSS) Kuningan

Prototipe MVP **Intelligent Regional Tourism Decision Support System (IRTDSS) Kuningan** adalah aplikasi web sistem pendukung keputusan spasial dan kebijakan kepariwisataan daerah (cetak biru operasional **SIMPARDA** berdasarkan Perbup Kabupaten Kuningan No. 90 Tahun 2020 Pasal 41 dan Pasal 47). Aplikasi ini dibangun langsung di atas pustaka tervalidasi [`gmaps-research-toolkit`](https://github.com/adimhsd/gmaps-research-toolkit) (Mode Editable) serta runtime Small Language Model (SLM) lokal melalui `Ollama`.

---

## Ringkasan Temuan Utama & Hasil Verifikasi

- **Cakupan Data Spasial & Kepatuhan Penuh:** Mengintegrasikan `32` poligon kecamatan Kabupaten Kuningan (`HDX-BPS-2020`), `361` titik fasilitas terbuka OpenStreetMap (`ODbL 1.0`), `2.945` allowlist Place ID yang hanya diagregasi di level zona kecamatan (`0` atribut per-tempat Google yang ditampilkan maupun disimpan), `32` entri korpus kebijakan, serta `5` PDF peraturan resmi JDIH BPK.
- **Ketimpangan Spasial Utara-Selatan (`1,93x`):** Koridor `C1` (Konservasi Ciremai, median MARCOS `0,4902`) dan `C2` (Kota & Penyangga, median `0,3817`) unggul jauh di atas koridor pemerataan selatan-timur `C3` (median `0,2300`), dengan peringkat `#1` Kecamatan Kuningan (`0,787502`) dan Kecamatan Cibingbin di peringkat `#21` (`0,259939`) akibat jarak fasilitas kesehatan terdekat `17,77 km`, nol akomodasi OSM dalam radius `3 km`, serta status rawan longsor Pasal 32.
- **Dampak Simulasi *What-If*:** Simulasi *in-memory* pada Kecamatan Cibingbin dengan target jarak layanan kesehatan `5,0 km`, `5` akomodasi OSM, dan `2` titik akses transportasi menaikkan peringkat Cibingbin sebesar **+7 peringkat** (`MARCOS #21 -> #14`, skor `+0,059258`, `TOPSIS #26 -> #14`, `MABAC #27 -> #14`) tanpa mengubah data riset dasar.
- **Verifikasi Backend & Frontend:** `14 passed in 39.02s` pada `pytest` (paritas persis 32 kecamatan pada `alpha=0.5`, simulasi What-If, audit kepatuhan `PASS`, blokir *path traversal* PDF, alur SSE RAG + lock `409 VRAM_BUSY`, dan anonimisasi PII KunReview), serta `tsc -b && vite build` lulus dengan `0` galat dalam `7,44 detik`.
- **Uji Live Ollama & Uji Asap Lab SLM (`RUN_B2327CC871`):** Pada GPU `NVIDIA T1000 8 GB` dengan embedding CPU (`intfloat/multilingual-e5-base`), uji asap `3` kueri mode `hybrid` menghasilkan `Recall@3 = 1,000` dan `0,0%` halusinasi DocID untuk `qwen2.5:1.5b` (skor komposit `46,70`, `69,7 tok/s`, puncak VRAM `2.313,6 MiB`) dan `llama3.2:3b` (skor komposit `39,84`, `36,5 tok/s`, puncak VRAM `3.636,7 MiB`). Catatan objektif evaluasi awal: nilai `Citation F1` keduanya masih `0,000` karena model kecil kerap menghilangkan tanda kurung siku `[DOC_ID]`, sehingga evaluasi penuh `28` kueri bersama `qwen2.5:7b` dan `qwen2.5:3b` tersedia di Menu 6 untuk memilih model default terbaik.

---

## Arsitektur Sistem & Tech Stack

```mermaid
flowchart LR
    T["gmaps-research-toolkit<br/>32 Kec, 361 OSM POI, 5 PDF"] --> BE["Backend FastAPI (:8020)<br/>MCDM + CPU RAG + Audit ToS"]
    SQL[("SQLite WAL<br/>data/irtdss.db")] <--> BE
    OLL["Ollama Lokal (:11434)<br/>1.5B-7B GPU Lock + NVML"] <--> BE
    BE --> FE["Frontend React + Vite (:5175)<br/>Leaflet, Recharts, PDF Viewer"]
```

- **Backend (`127.0.0.1:8020`):** Python `3.12` (`D:\OpenBot-Venvs\irtdss-kuningan`), FastAPI, Uvicorn, SQLite WAL (`data\irtdss.db`), CPU-only PyTorch + `faiss-cpu` + `intfloat/multilingual-e5-base` + `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`. Seluruh indeks teks vektor berjalan di CPU agar VRAM GPU penuh tersedia untuk inferensi SLM.
- **Frontend (`127.0.0.1:5175` dev / `:8020` SPA produksi):** React `19`, TypeScript, Vite, Tailwind CSS v4, Leaflet, Recharts, TanStack React Query.
- **Runtime SLM Lokal (`127.0.0.1:11434`):** Ollama (`qwen2.5:1.5b`, `qwen2.5:3b`, `llama3.2:3b`, `qwen2.5:7b`) dengan pengunci `asyncio.Lock` GPU tunggal, pelepasan VRAM otomatis (`keep_alive: 0`) saat pergantian model, pemantauan VRAM NVML, serta verifikator sitasi dan angka pasca-generasi.

---

## Pratinjau Antarmuka & Panduan Penggunaan Setiap Menu

Aplikasi terbagi menjadi enam tab navigasi utama dan satu jendela penampil PDF peraturan resmi. Di bagian kanan tajuk atas selalu tampil lencana status `Audit Kepatuhan Google ToS & OSM: PASS` dan status ketersediaan model `Ollama Siap (4 SLM)`.

### 1. Menu 1: Peta GIS (`1. Peta GIS`)

![Tampilan Peta GIS Kabupaten Kuningan dan Panel Inspeksi Kecamatan Cibingbin](docs/screenshots/01_gis_dashboard_cibingbin.png)

**Fungsi:** Menyajikan peta tematik interaktif 32 kecamatan Kabupaten Kuningan, sebaran titik fasilitas terbuka OpenStreetMap, penanda zonasi konservasi dan kerawanan bencana, serta kartu bedah profil per kecamatan yang menghubungkan data spasial dengan simulasi *what-if* dan asisten kebijakan RAG.

**Cara Menggunakan:**
1. Pilih metrik pewarnaan peta pada menu dropdown **Pewarnaan Peta:** (`Skor MARCOS`, `Koridor (C1 / C2 / C3)`, `Jarak Kesehatan Terdekat (km)`, `Kepadatan POI OSM (3 km)`, atau `Total Ulasan Zona (Agregat)`).
2. Aktifkan atau sembunyikan lapisan titik fasilitas terbuka dengan tombol **Titik OSM (361)** lalu saring jenis fasilitas lewat dropdown klaster (`Daya Tarik Wisata`, `Akomodasi`, `Kuliner (F&B)`, `Akses Transportasi`, `Kesehatan & Keamanan`, atau `Fasilitas Lainnya`).
3. Gunakan tombol **Zonasi & Bencana** untuk menampilkan atau menyembunyikan penanda kawasan konservasi `TNGC`, `Longsor`, dan `PanasBumi`.
4. Klik salah satu poligon kecamatan di peta (misalnya **Cibingbin** di sisi timur) untuk membaca kartu panel kanan: peringkat `MARCOS`, `TOPSIS`, dan `MABAC`, statistik agregat zona patuh ToS Google, jarak layanan kesehatan vs median kabupaten, rujukan peraturan terkait dengan tombol **Buka PDF**, serta tombol pintasan **Tanya AI Kecamatan Ini** dan **Simulasikan What-If**.

---

### 2. Menu 2: Analitik Koridor (`2. Analitik Koridor`)

#### 2A. Ringkasan KPI & Perbandingan Koridor C1, C2, dan C3

![Grafik Perbandingan Koridor C1, C2, C3 dan Kartu KPI Spasial](docs/screenshots/02_analytics_koridor.png)

**Fungsi:** Memperlihatkan lima KPI utama tingkat kabupaten (`32` kecamatan, `361` titik terbuka OSM, `2.945` allowlist Place ID, rasio ketimpangan skor `1,93x` antara koridor utara-kota `C1/C2` vs koridor `C3`, serta jumlah survei primer KunReview) dan distribusi ketimpangan antar koridor.

**Cara Menggunakan:**
1. Amati kartu KPI di baris atas untuk membaca kesenjangan struktural makro Kabupaten Kuningan.
2. Pada panel **Perbandingan Koridor C1, C2, dan C3**, ubah pilihan dropdown indikator (`Skor MARCOS`, `POI OSM 3 km`, `Jarak Faskes Terdekat (km)`, `Total Ulasan Zona`, atau `Akomodasi 3 km`) untuk melihat perubahan grafik batang `Median` vs `Rata-rata` dan tabel angka `N`, `Median`, `IQR`, serta koefisien ketimpangan `Gini`.

#### 2B. Komparator Profil Radar, Audit VGI OSM & Kategori Usaha Dominan

![Komparator Profil Radar Kecamatan, Audit Anomali VGI OSM, dan Kategori Usaha Dominan](docs/screenshots/03_analytics_radar_vgi.png)

**Fungsi:** Membandingkan profil sembilan indikator ternormalisasi (`0-1`) antar `2` sampai `4` kecamatan sekaligus, mendeteksi wilayah dengan aktivitas usaha tinggi tetapi masih minim pemetaan terbuka OpenStreetMap (anomali VGI), serta merangkum kategori usaha dominan.

**Cara Menggunakan:**
1. Pada panel **Komparator Profil 2 sampai 4 Kecamatan (Skala Normalisasi 0-1)**, klik tombol tag kecamatan (contoh aktif: `#1 Kuningan`, `#2 Jalaksana`, `#21 Cibingbin`) untuk menambah atau mengganti kecamatan pembanding pada grafik radar. Catatan: jarak fasilitas kesehatan sudah dibalik skalanya sehingga nilai mendekati `1,0` berarti layanan paling dekat.
2. Periksa tabel **Audit Kesenjangan Pemetaan Terbuka (Anomali VGI OSM)** di kiri bawah untuk melihat kecamatan prioritas pemetaan partisipatif (seperti `Ciawigebang` dan `Nusaherang`).

---

### 3. Menu 3: MCDM & What-If (`3. MCDM & What-If`)

#### 3A. Pembobotan CRITIC-MEREC & Simulator Intervensi Kebijakan

![Bobot Objektif CRITIC-MEREC dan Hasil Simulasi What-If Kecamatan Cibingbin](docs/screenshots/04_mcdm_whatif_simulation.png)

**Fungsi:** Menghitung bobot objektif indikator secara dinamis menggunakan kombinasi metode CRITIC dan MEREC melalui pustaka `gmaps_research.mcdm_engine`, memeriksa kestabilan peringkat (korelasi Spearman dan *rank reversal*), serta menguji skenario perbaikan infrastruktur (*what-if*) secara *in-memory* tanpa merusak dataset penelitian asli.

**Cara Menggunakan:**
1. Geser slider **alpha** (`0,00` sampai `1,00`) pada panel kiri untuk menyeimbangkan bobot `CRITIC` dan `MEREC`, lalu klik **Reset 0.5** jika ingin kembali ke nilai seimbang baseline.
2. Pada panel kanan **Simulator "What-If" Kebijakan Pembangunan (In-Memory)**, pilih **Kecamatan Target** (contoh: `#21 Cibingbin (C3)`).
3. Isi nilai target intervensi pada kolom **Target Jarak Faskes Terdekat (km)** (misal `5.0`), **Target Akomodasi OSM (3 km)** (misal `5`), **Target Akses Transportasi (3 km)** (misal `2`), serta opsional **Target Total POI OSM 3 km**.
4. Klik tombol **Hitung Ulang Simulasi** untuk langsung melihat lonjakan peringkat `MARCOS`, `TOPSIS`, dan `MABAC` (pada skenario Cibingbin di atas, peringkat melonjak `#21 -> #14`).
5. Jika skenario rapat ingin diarsipkan ke basis data SQLite, ubah nama skenario pada kotak input lalu klik **Simpan Skenario**.

#### 3B. Matriks Peringkat Lengkap 32 Kecamatan

![Matriks Peringkat Lengkap 32 Kecamatan untuk MARCOS, TOPSIS, dan MABAC](docs/screenshots/05_mcdm_ranking_table.png)

**Fungsi:** Menyajikan daftar urutan lengkap seluruh `32` kecamatan beserta skor dan peringkat pada ketiga metode komparatif (`MARCOS`, `TOPSIS`, dan `MABAC`), yang ikut diperbarui seketika setiap kali slider `alpha` digeser atau simulasi *what-if* dijalankan.

**Cara Menggunakan:**
1. Gulir tabel **Matriks Peringkat Lengkap 32 Kecamatan** di bagian bawah halaman untuk memeriksa pergeseran posisi setiap kecamatan setelah simulasi atau perubahan bobot `alpha`.

---

### 4. Menu 4: Asisten Kebijakan RAG & Penampil PDF (`4. Asisten Kebijakan RAG`)

#### 4A. Tanya-Jawab Kebijakan Berbasis Mode Ganda & Streaming SLM Lokal

![Asisten Kebijakan RAG Menjawab Kasus Cibingbin dengan Model SLM Lokal](docs/screenshots/06_rag_assistant_cibingbin.png)

**Fungsi:** Menghubungkan profil angka spasial MCDM kecamatan dengan `32` entri korpus peraturan daerah dan statistik resmi BPS. Mendukung dua mode kerja: **Strict Retrieval (Zero-LLM)** untuk kutipan langsung bebas risiko halusinasi dan respons sub-detik, serta **SLM Synthesis (Ollama SSE)** untuk sintesis jawaban terstruktur yang mengalir (*streaming*) menggunakan model lokal `1,5B-7B` dan langsung diperiksa oleh verifikator otomatis.

**Cara Menggunakan:**
1. Pilih salah satu tombol pertanyaan cepat di atas (misalnya **Prioritas Pemerataan Cibingbin**) atau ketik pertanyaan Anda sendiri pada kotak input.
2. Atur parameter pencarian dan model:
   - **Filter Kecamatan:** pilih kecamatan spesifik (mis. `#21 Cibingbin (C3)`) atau kosongkan untuk lingkup kabupaten.
   - **Mode Jawaban:** pilih `Strict Retrieval (Zero-LLM)` atau `SLM Synthesis (Ollama SSE)`.
   - **Model SLM Lokal:** pilih salah satu dari `qwen2.5:1.5b`, `qwen2.5:3b`, `llama3.2:3b`, atau `qwen2.5:7b`.
   - **Mode Pencarian & Jumlah Rujukan (`top_k`):** pilih `Hybrid (BM25 + FAISS CPU)`, `Hybrid + Cross-Encoder`, `BM25`, atau `Dense FAISS`, serta `top_k`.
3. Klik **Tanya Asisten** dan tunggu aliran jawaban hingga telemetri (`Retrieval CPU`, `TTFT`, `Kecepatan`, `Peak VRAM`, serta status `VERIFIED` / `PARTIAL_WARNING` / `Cek Angka`) dan daftar kartu **Dokumen Rujukan** muncul di kolom kanan.

#### 4B. Penampil Dokumen PDF Resmi JDIH BPK (`PdfViewerModal`)

![Penampil PDF Resmi Perda Kuningan No. 26 Tahun 2011 RTRW di Dalam Aplikasi](docs/screenshots/07_pdf_viewer_modal.png)

**Fungsi:** Memverifikasi langsung pasal peraturan asli di dalam aplikasi tanpa mengunduh file manual, dengan pembatasan daftar putih ketat terhadap tepat `5` berkas PDF resmi yang bersumber dari JDIH BPK dan kementerian terkait.

**Cara Menggunakan:**
1. Klik tombol **Buka PDF Pasal Asli** pada salah satu dokumen rujukan di Menu 4 (atau klik kode dokumen biru `[RTRW_011]`, `[RIPPARKAB_006]`, dan sejenisnya pada Menu 1 atau Menu 5), atau pilih salah satu dari lima chip di bagian **Daftar Putih 5 PDF Peraturan Resmi (JDIH BPK)**.
2. Baca dokumen lengkap beserta pratinjau halaman di modal pop-up, klik **Tab Baru** bila ingin membuka di tab browser penuh, atau klik ikon tutup (`X`) untuk kembali ke halaman kerja.

---

### 5. Menu 5: Rekomendasi, Audit Kepatuhan, Monitoring & KunReview (`5. Rekomendasi & KunReview`)

#### 5A. Matriks Rekomendasi Kebijakan Dua Jalur (13 Klaster E3)

![Matriks Rekomendasi Kebijakan Dua Jalur untuk 13 Klaster Prioritas](docs/screenshots/08_recommendations_matrix.png)

**Fungsi:** Merangkum strategi aksi kebijakan dua jalur yang menyeimbangkan pengendalian daya dukung pada koridor utama (`Top-10 MARCOS Leader`) dan percepatan pemerataan pada wilayah selatan-timur (`Southern-Eastern Equity Priority` koridor `C3`), lengkap dengan tombol ekspor dan rujukan dasar hukum PDF.

**Cara Menggunakan:**
1. Saring daftar rekomendasi menggunakan dropdown filter koridor (`Semua Koridor (13)`, `Koridor C1`, `Koridor C2`, atau `Koridor C3`).
2. Klik tag kode hukum berwarna biru (misalnya `[RTRW_011]`) di kolom kanan untuk langsung membuka dokumen PDF dasar hukumnya.
3. Klik **Unduh CSV** untuk mengolah tabel di spreadsheet, atau klik **Cetak Ringkasan Rapat** (`window.print()`) untuk mencetak bahan rapat pimpinan.

#### 5B. Panel Audit Kepatuhan, Snapshot Monitoring & Portal Survei KunReview

![Panel Audit Kepatuhan ToS Google & ODbL, Snapshot Monitoring SQLite, dan Formulir KunReview](docs/screenshots/09_compliance_monitoring_kunreview.png)

**Fungsi:** Mengawal kepatuhan hukum data secara otomatis (`6` pemeriksaan audit termasuk pelacak masa berlaku `12` bulan terhadap `2.945` `place_id`), menyimpan rekam jejak *snapshot* peringkat berkala ke SQLite, serta menampung input survei primer wisatawan (`KunReview`) berlisensi terbuka `CC-BY-4.0`.

**Cara Menggunakan:**
1. **Panel Audit Kepatuhan ToS Google & ODbL 1.0:** Pastikan seluruh indikator berada pada status `PASS` (kecuali `kunreview_primary_corpus` yang berstatus `SKIP` selama belum ada responden masuk) dan pantau penghitung `Masih Berlaku` vs `Kedaluwarsa`.
2. **Snapshot Monitoring Berkala (SQLite):** Masukkan label evaluasi dan kode triwulan (misalnya `Evaluasi Triwulan 2027-Q1` dan `2027-Q1`) lalu klik **Buat Snapshot** untuk mengabadikan metrik terkini.
3. **Portal Input Survei Primer KunReview (CC-BY-4.0):** Pilih `Kecamatan Tujuan`, `Rating (1-5)`, `Tanggal Kunjungan`, `Aspek Penilaian`, dan tulis `Ulasan Wisatawan`. Centang kotak persetujuan wajib (`consent_confirmed = true`) lalu klik **Simpan Survei KunReview**; sistem otomatis menyamarkan email, nomor telepon, dan NIK 16-digit sebelum disimpan, serta menyediakan tombol **Ekspor CSV**.

---

### 6. Menu 6: Lab Evaluasi SLM (`6. Lab Evaluasi SLM`)

![Laboratorium Evaluasi Perbandingan Model SLM Lokal pada Dataset 28 Kueri Kuningan](docs/screenshots/10_slm_benchmark_lab.png)

**Fungsi:** Menguji dan membandingkan keempat model SLM lokal (`qwen2.5:1.5b`, `qwen2.5:3b`, `llama3.2:3b`, `qwen2.5:7b`) beserta mode retrieval (`hybrid`, `hybrid_rerank`, `bm25`, `dense`) pada `28` pertanyaan resmi DMO Kabupaten Kuningan secara berurutan dengan pelepasan VRAM otomatis antar-model, guna menentukan model terbaik untuk perangkat keras yang tersedia.

**Cara Menggunakan:**
1. Pilih satu atau lebih tombol pada **Pilih Model Ollama (1-4)** dan **Mode Retrieval**.
2. Tentukan cakupan pada dropdown (`Uji Cepat (3 kueri)`, `Uji Asap (5 kueri)`, atau `Penuh (28 kueri)`) dan isi nama run.
3. Klik **Jalankan Benchmark SLM**. Progres eksekusi otomatis diperbarui berkala hingga status berubah menjadi `completed` dan memunculkan **Model Pemenang MVP Terkini**, **Papan Skor Komparasi Model SLM**, serta grafik sebar **Skor Kelayakan vs Latensi E2E (detik)**.
4. Gunakan dropdown riwayat run di kanan atas panel untuk meninjau hasil run sebelumnya yang tersimpan di `data\irtdss.db`, dan gulir bagian bawah untuk membaca seluruh `28` pertanyaan benchmark beserta `Gold DocID`.

---

### Alur Skenario Kerja End-to-End (Studi Kasus Kecamatan Cibingbin)

1. Buka **Menu 1 (`1. Peta GIS`)** lalu klik poligon **Kecamatan Cibingbin** di bagian timur peta: sistem menunjukkan peringkat `MARCOS #21` (`0,2599`), label `Rawan Longsor (Ps. 32)`, jarak faskes `17,77 km`, dan nol akomodasi dalam radius `3 km`.
2. Klik tombol **Simulasikan What-If** untuk langsung berpindah ke **Menu 3**, uji skenario perbaikan faskes ke `5,0 km`, `5` homestay, dan `2` titik transportasi: peringkat Cibingbin naik `+7` posisi ke `#14`.
3. Kembali ke kartu Cibingbin atau buka **Menu 4 (`4. Asisten Kebijakan RAG`)** untuk menanyakan alasan hukum prioritas Cibingbin: asisten menampilkan rujukan `[RTRW_011]` dan `[RTRW_002]` beserta tombol **Buka PDF Pasal Asli** guna memverifikasi pasal asli Perda RTRW.
4. Buka **Menu 5 (`5. Rekomendasi & KunReview`)** untuk mengekspor rencana aksi koridor `C3` beserta dasar hukumnya sebagai bahan rapat kebijakan.

---

## Kepatuhan Hukum & Tata Kelola Data

- **Google Maps Platform ToS Section 3.2.3:** Nol atribut per-tempat Google (`FORBIDDEN_GOOGLE_KEYS` / `FORBIDDEN_PER_PLACE_GOOGLE_CSV_KEYS`) pada API, antarmuka web, maupun 7 tabel SQLite. Indeks RAG dikunci pada `contains_google_text = false`.
- **OpenStreetMap & BPS:** Peta dan ekspor menyertakan atribusi resmi `(c) OpenStreetMap contributors (ODbL 1.0)` serta `HDX-BPS-2020 (CC-BY-IGO)`.
- **Daftar Putih PDF Peraturan:** Penampil PDF hanya melayani tepat `5` berkas PDF peraturan resmi di `source_pdfs/` dan menolak akses jalur bebas (*path traversal*).
- **Survei Primer KunReview:** Mewajibkan `consent_confirmed = true` dengan lisensi `CC-BY-4.0` dan redaksi otomatis pola PII (`[EMAIL]`, `[PHONE]`, `[NIK]`).

---

## Cara Instalasi & Menjalankan di Lingkungan Lokal (Windows / Drive D:)

**Prasyarat:** Repositori `gmaps-research-toolkit` sudah tersedia secara lokal, Python `3.12`, Node.js + npm, `uv`, serta `Ollama` dengan model lokal (`qwen2.5:1.5b`, `qwen2.5:3b`, `llama3.2:3b`, `qwen2.5:7b`) dan cache HuggingFace yang diarahkan ke Drive `D:`.

1. **Penyiapan awal environment (sekali saja):**
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\scripts\setup_env.ps1
   ```
2. **Menjalankan Backend (`:8020`) & Frontend Dev (`:5175`) bersamaan:**
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\scripts\run_dev.ps1
   ```
   Setelah berjalan, buka `http://127.0.0.1:5175` (dev server) atau `http://127.0.0.1:8020` (SPA terkompilasi) serta `http://127.0.0.1:8020/docs` untuk dokumentasi OpenAPI.
3. **Menjalankan uji verifikasi backend dan build frontend:**
   ```powershell
   D:\OpenBot-Venvs\irtdss-kuningan\Scripts\pytest.exe -v backend\tests
   cd frontend
   npm run build
   ```
4. **Menjalankan Benchmark SLM via CLI:**
   ```powershell
   D:\OpenBot-Venvs\irtdss-kuningan\Scripts\python.exe .\scripts\run_slm_benchmark.py --smoke 3 --models qwen2.5:1.5b,llama3.2:3b --modes hybrid
   ```

---

## Rencana & Panduan Persiapan Deploy Live (VPS / Home Server Proxmox VE)

Aplikasi ini sudah dirancang agar backend FastAPI (`backend/app/main.py`) dapat langsung menyajikan hasil *build* statis frontend (`frontend/dist`) dari satu port tunggal (`:8020`), sehingga sangat mudah dipublikasikan ke VPS Linux maupun VM Ubuntu di Proxmox VE.

### Pilihan Topologi Deployment

| Mode Deployment | Infrastruktur Target | Kemampuan Modul | Catatan Teknis |
|---|---|---|---|
| **Mode A: Ringan CPU-Only** | VPS standar atau VM Ubuntu Proxmox tanpa GPU *passthrough* | Modul 1, 2, 3, 5, PDF Viewer, dan Mode **Strict Retrieval (Zero-LLM)** berjalan penuh dan cepat (`< 200 ms`). | Retrieval vektor (`multilingual-e5-base` + FAISS) sudah berjalan di CPU. Untuk Mode Synthesis LLM, Anda bisa memilih tanpa Ollama (Strict Mode), menjalankan `qwen2.5:1.5b` di CPU (butuh RAM memadai), atau menghubungkan `OLLAMA_BASE_URL` melalui tunnel privat (WireGuard / Cloudflare Tunnel) ke mesin lokal ber-GPU. |
| **Mode B: Penuh On-Premise GPU** | VM Proxmox VE dengan GPU *passthrough* (minimal `8 GB` VRAM) atau server ber-GPU | Semua 6 modul termasuk streaming 4 SLM lokal (`1,5B-7B`) dan Lab Evaluasi SLM berjalan penuh di server. | Pertahankan kunci GPU tunggal (`asyncio.Lock`) dan `keep_alive: 0` agar model `qwen2.5:7b` tidak kehabisan VRAM saat bergantian dengan model lain. |

### 4 Penyesuaian Teknis Sebelum Go-Live Produksi

1. **Konfigurasi Variabel Lingkungan Linux (`.env`):** Salin `.env.example` ke `.env` di server, lalu sesuaikan path Windows ke path direktori Linux, misalnya `GMAPS_TOOLKIT_ROOT=/opt/gmaps-research-toolkit`, `IRTDSS_DB_PATH=/var/lib/irtdss/irtdss.db`, `HF_HOME=/var/cache/irtdss/huggingface`, dan `OLLAMA_BASE_URL=http://127.0.0.1:11434`. Pastikan `frontend/dist` sudah dibangun (`npm run build`) sebelum menyalakan `uvicorn`.
2. **Penyesuaian Origin CORS & Reverse Proxy:** Saat ini `backend/app/main.py` hanya mengizinkan origin lokal `127.0.0.1`/`localhost`. Jika aplikasi disajikan melalui Nginx, Caddy, atau Cloudflare Tunnel di belakang satu domain yang sama (mis. `https://irtdss.domain-anda.id`), FastAPI melayani SPA sekaligus `/api/v1/*` dalam satu origin sehingga tetap aman; jika diakses lintas subdomain, tambahkan domain produksi pada `allow_origins` atau konfigurasi lingkungan.
3. **Ketersediaan Paket & Berkas Referensi:** Pasang `gmaps-research-toolkit` mode *editable* beserta `5` berkas PDF peraturan resmi di `source_pdfs/` pada direktori `GMAPS_TOOLKIT_ROOT` server, serta pastikan direktori data SQLite (`data/irtdss.db`) memiliki izin tulis bagi service `systemd`.
4. **Pengamanan & Pembatasan Akses Publik:** Sebelum membuka ke internet publik, pasang lapisan autentikasi atau pembatasan akses (misalnya Cloudflare Access, HTTP Basic Auth di Nginx, atau *rate limit*) khususnya pada endpoint berat seperti `POST /api/v1/rag/query/stream` dan `POST /api/v1/benchmark/runs` agar antrean GPU/CPU tidak dieksploitasi pihak luar.

---

## Panduan Sinkronisasi Git Manual (Git Bash / CMD)

Untuk memelihara atau memperbarui repositori ini di GitHub (`https://github.com/adimhsd/irtdss-kuningan`), gunakan perintah manual berikut secara berurutan dari direktori akar proyek:

```bash
git status
git add -A
git commit -m "chore: update dokumentasi atau fitur lokal"
git push origin main
```
