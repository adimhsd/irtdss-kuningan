# Intelligent Regional Tourism Decision Support System (IRTDSS) Kuningan

Prototipe MVP **Intelligent Regional Tourism Decision Support System (IRTDSS) Kuningan** adalah aplikasi web sistem pendukung keputusan spasial dan kebijakan kepariwisataan daerah (cetak biru operasional **SIMPARDA** berdasarkan Perbup Kabupaten Kuningan No. 90 Tahun 2020 Pasal 41 dan Pasal 47). Aplikasi ini dibangun langsung di atas pustaka tervalidasi [`gmaps-research-toolkit`](https://github.com/adimhsd/gmaps-research-toolkit) (Mode Editable) serta mendukung penyedia LLM ganda untuk fitur Policy RAG: **Ollama** lokal dan **OpenAI (ChatGPT API)** untuk deployment server tanpa GPU.

---

## Ringkasan Temuan Utama & Hasil Verifikasi

- **Cakupan Data Spasial, Indeks Vektor & Kepatuhan Penuh:** Mengintegrasikan `32` poligon kecamatan Kabupaten Kuningan (`HDX-BPS-2020`), `361` titik fasilitas terbuka OpenStreetMap (`ODbL 1.0`), `2.945` allowlist Place ID yang hanya diagregasi di level zona kecamatan (`0` atribut per-tempat Google yang ditampilkan maupun disimpan), `32` entri korpus kebijakan ringkas, serta seluruh teks penuh `5` PDF peraturan resmi JDIH BPK dan Kemenparekraf (`243` halaman total, `242` halaman berteks aktif -> `144` chunk terindeks di FAISS persisten bersama `32` entri korpus = `176` vektor, `768` dimensi pada CPU).
- **Ketimpangan Spasial Utara-Selatan (`1,93x`):** Koridor `C1` (Konservasi Ciremai, median MARCOS `0,4902`) dan `C2` (Kota & Penyangga, median `0,3817`) unggul jauh di atas koridor pemerataan selatan-timur `C3` (median `0,2300`), dengan peringkat `#1` Kecamatan Kuningan (`0,787502`) dan Kecamatan Cibingbin di peringkat `#21` (`0,259939`) akibat jarak fasilitas kesehatan terdekat `17,77 km`, nol akomodasi OSM dalam radius `3 km`, serta status rawan longsor Pasal 32.
- **Dampak Simulasi *What-If*:** Simulasi *in-memory* pada Kecamatan Cibingbin dengan target jarak layanan kesehatan `5,0 km`, `5` akomodasi OSM, dan `2` titik akses transportasi menaikkan peringkat Cibingbin sebesar **+7 peringkat** (`MARCOS #21 -> #14`, skor `+0,059258`, `TOPSIS #26 -> #14`, `MABAC #27 -> #14`) tanpa mengubah data riset dasar.
- **Verifikasi Backend & Frontend:** `21 passed in 80.82s` pada `pytest` (`18` uji inti dan mock OpenAI sebelumnya ditambah `3` rangkaian uji indeks vektor 5 PDF: deteksi PDF hasil scan tanpa teks, chunking `500-800` token dengan overlap dan deteksi Pasal, idempotensi SHA-256, blokir *path traversal*, pencarian cepat, integrasi RAG `[PDF_..., Hal. X]`, serta persistensi lintas restart), serta `tsc -b && vite build` lulus dengan `0` galat dalam `6,19 detik`.
- **Uji Live Ollama & Uji Asap Lab SLM (`RUN_B2327CC871`):** Pada GPU `NVIDIA T1000 8 GB` dengan embedding CPU (`intfloat/multilingual-e5-base`), uji asap `3` kueri mode `hybrid` menghasilkan `Recall@3 = 1,000` dan `0,0%` halusinasi DocID untuk `qwen2.5:1.5b` (skor komposit `46,70`, `69,7 tok/s`, puncak VRAM `2.313,6 MiB`) dan `llama3.2:3b` (skor komposit `39,84`, `36,5 tok/s`, puncak VRAM `3.636,7 MiB`). Catatan objektif evaluasi awal: nilai `Citation F1` keduanya masih `0,000` karena model kecil kerap menghilangkan tanda kurung siku `[DOC_ID]`, sehingga evaluasi penuh `28` kueri bersama `qwen2.5:7b` dan `qwen2.5:3b` tersedia di Menu 6 untuk memilih model default terbaik.

---

## Arsitektur Sistem & Tech Stack

```mermaid
flowchart LR
    T["gmaps-research-toolkit<br/>32 Kec, 361 OSM POI, 5 PDF"] --> BE["Backend FastAPI (:8020)<br/>MCDM + CPU RAG + Audit ToS"]
    SQL[("SQLite WAL<br/>data/irtdss.db")] <--> BE
    OLL["Ollama Lokal (:11434)<br/>1.5B-7B GPU Lock + NVML"] <--> BE
    OAI["OpenAI ChatGPT API<br/>SSE Streaming (Server/Cloud)"] <--> BE
    BE --> FE["Frontend React + Vite (:5175)<br/>Leaflet, Recharts, PDF Viewer"]
```

- **Backend (`127.0.0.1:8020`):** Python `3.12` (`D:\OpenBot-Venvs\irtdss-kuningan`), FastAPI, Uvicorn, SQLite WAL (`data\irtdss.db`), CPU-only PyTorch + `faiss-cpu` + `intfloat/multilingual-e5-base` + `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`. Seluruh indeks teks vektor berjalan di CPU agar VRAM GPU penuh tersedia untuk inferensi SLM atau berjalan ringan di VPS tanpa GPU.
- **Frontend (`127.0.0.1:5175` dev / `:8020` SPA produksi):** React `19`, TypeScript, Vite, Tailwind CSS v4, Leaflet, Recharts, TanStack React Query.
- **Penyedia LLM Ganda (`LLM_PROVIDER=ollama|openai`):**
  - **Ollama Lokal (`127.0.0.1:11434`):** `qwen2.5:1.5b`, `qwen2.5:3b`, `llama3.2:3b`, `qwen2.5:7b` dengan pengunci `asyncio.Lock` GPU tunggal, pelepasan VRAM otomatis (`keep_alive: 0`) saat pergantian model, dan pemantauan VRAM NVML.
  - **OpenAI ChatGPT API (`https://api.openai.com/v1`):** `gpt-4o-mini` (default), `gpt-4o`, `gpt-4.1-mini`, dan `gpt-4.1-nano` melalui streaming SSE (`httpx`), dirancang untuk server tanpa GPU lokal, dilengkapi *fallback* otomatis ke Mode Strict Retrieval jika terjadi galat `401`/`429`/timeout.

---

## Pratinjau Antarmuka & Panduan Penggunaan Setiap Menu

Aplikasi terbagi menjadi tujuh tab navigasi utama dan satu jendela penampil PDF peraturan resmi. Di bagian kanan tajuk atas selalu tampil lencana status `Audit Kepatuhan Google ToS & OSM: PASS` dan status ketersediaan model `Ollama Siap (4 SLM)` atau penyedia OpenAI aktif.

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

**Fungsi:** Menghubungkan profil angka spasial MCDM kecamatan dengan `32` entri korpus peraturan daerah/BPS dan `144` chunk teks penuh dari `5` PDF resmi yang tersimpan di indeks vektor persisten (`data/vector_index/pdf_chunks.faiss`). Mendukung tiga pilihan operasi: **Strict Retrieval (Zero-LLM)** untuk kutipan langsung bebas risiko halusinasi, **SLM Lokal (Ollama SSE)** (`1,5B-7B`), serta **OpenAI (ChatGPT API SSE)** (`gpt-4o-mini` dan keluarga `gpt-4o`/`gpt-4.1`) dengan penguatan prompt *few-shot* agar model wajib menyertakan tag `[DOC_ID]` beserta halaman `[PDF_..., Hal. X]` jika rujukan berasal dari potongan PDF penuh.

**Cara Menggunakan:**
1. Pilih salah satu tombol pertanyaan cepat di atas (misalnya **Prioritas Pemerataan Cibingbin**) atau ketik pertanyaan Anda sendiri pada kotak input.
2. Atur parameter pencarian, penyedia, dan model:
   - **Filter Kecamatan:** pilih kecamatan spesifik (mis. `#21 Cibingbin (C3)`) atau kosongkan untuk lingkup kabupaten.
   - **Mode Jawaban:** pilih `Strict Citation (Zero-LLM)` atau `LLM Synthesis (SSE)`.
   - **Penyedia LLM:** pilih `Ollama Lokal (GPU)` atau `OpenAI (ChatGPT API)` (opsi OpenAI otomatis dinonaktifkan dengan pesan panduan bila `OPENAI_API_KEY` di `.env` masih kosong).
   - **Model:** pilih model lokal (`qwen2.5:1.5b`, `qwen2.5:3b`, `llama3.2:3b`, `qwen2.5:7b`) atau model OpenAI (`gpt-4o-mini`, `gpt-4o`, `gpt-4.1-mini`, `gpt-4.1-nano`).
   - **Mode Pencarian & Jumlah Rujukan (`top_k`):** pilih `Hybrid (BM25 + FAISS CPU)`, `Hybrid + Cross-Encoder`, `BM25`, atau `Dense FAISS`, serta `top_k`.
3. Klik **Tanya Asisten** dan tunggu aliran jawaban hingga telemetri (`Retrieval CPU`, `TTFT`, `Latensi E2E`, `Kecepatan`, `Token`, `Peak VRAM` yang dilewati untuk OpenAI, serta status `VERIFIED` / `PARTIAL_WARNING` / `Cek Angka`) dan daftar kartu **Dokumen Rujukan** muncul di kolom kanan.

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

**Fungsi:** Menguji dan membandingkan keempat model SLM lokal (`qwen2.5:1.5b`, `qwen2.5:3b`, `llama3.2:3b`, `qwen2.5:7b`) serta model pembanding opsional **OpenAI API** (`gpt-4o-mini`, `gpt-4o`, `gpt-4.1-mini`, `gpt-4.1-nano`) pada `28` pertanyaan resmi DMO Kabupaten Kuningan. Untuk model Ollama lokal, pelepasan VRAM otomatis tetap dijalankan; untuk model OpenAI, pemantauan VRAM dilewati dan sistem mencatat pemakaian token beserta peringatan biaya sebelum eksekusi.

**Cara Menggunakan:**
1. Pilih satu atau lebih tombol pada **Model Ollama Lokal** dan (opsional jika kunci API tersedia) **Model Pembanding OpenAI**, serta pilih **Mode Retrieval**.
2. Jika memilih model OpenAI, periksa kotak **Peringatan Biaya OpenAI API** yang menghitung perkiraan jumlah panggilan API sebelum menjalankan benchmark.
3. Tentukan cakupan pada dropdown (`Uji Cepat (3 kueri)`, `Uji Asap (5 kueri)`, atau `Penuh (28 kueri)`) dan isi nama run.
4. Klik **Jalankan Benchmark Model**. Progres eksekusi otomatis diperbarui berkala hingga status berubah menjadi `completed` dan memunculkan **Model Pemenang MVP Terkini**, **Papan Skor Komparasi Model** (termasuk kolom Penyedia, Token, E2E ms, dan Peak VRAM), serta grafik sebar **Skor Kelayakan vs Latensi E2E (detik)**.
5. Gunakan dropdown riwayat run di kanan atas panel untuk meninjau hasil run sebelumnya yang tersimpan di `data\irtdss.db`, dan gulir bagian bawah untuk membaca seluruh `28` pertanyaan benchmark beserta `Gold DocID`.

---

### 7. Menu 7: Indeks Vektor Dokumen (`7. Indeks Vektor Dokumen`)

#### 7A. Statistik Indeks Persisten & Manajemen Vektorisasi 5 PDF Resmi

![Tampilan Status Indeks Vektor 5 PDF Resmi dan Statistik FAISS CPU](docs/screenshots/11_vector_index_manager.png)

**Fungsi:** Mengelola proses ekstraksi teks per halaman (`pypdf`), pemecahan chunk `500-800` token dengan *overlap* dan deteksi nomor `Pasal`, penyematan vektor di CPU menggunakan `intfloat/multilingual-e5-base` (`768` dimensi dengan prefix `passage: `), serta penyimpanan atomik ke berkas FAISS (`data/vector_index/pdf_chunks.faiss`, ukuran `432,0 KB`) dan metadata SQLite (`vector_index_documents` dan `vector_index_chunks`) tanpa memakai VRAM GPU Ollama.

**Ringkasan Hasil Indeks 5 PDF Resmi Saat Ini (`144` Chunk PDF + `32` Korpus = `176` Vektor):**

| Berkas PDF Resmi (Allowlist) | Prefix Chunk | Halaman Berteks / Total | Jumlah Chunk | Status & Catatan |
|---|---|---|---|---|
| `01_perbup_kuningan_90_2020_ripparkab_2020_2028.pdf` | `PDF_RIPPARKAB` | `32 / 32` | `19` | `Selesai` |
| `02_perda_kuningan_26_2011_rtrw_2011_2031.pdf` | `PDF_RTRW` | `95 / 95` | `64` | `Selesai` |
| `03_perda_kuningan_02_2013_penyelenggaraan_kepariwisataan.pdf` | `PDF_PERDA02` | `32 / 33` | `19` | `Selesai` (halaman `25` kosong/hanya nomor halaman, dilewati aman) |
| `04_perbup_kuningan_31_2020_aplikasi_dtw.pdf` | `PDF_DTW` | `8 / 8` | `5` | `Selesai` |
| `05_permenparekraf_09_2021_destinasi_pariwisata_berkelanjutan.pdf` | `PDF_PERMEN09` | `75 / 75` | `37` | `Selesai` |

#### 7B. Uji Pencarian Cepat Top-K Chunk & Loncat Halaman PDF

![Status Lengkap 5 PDF dan Hasil Uji Pencarian Cepat Chunk Pasal Perda RTRW](docs/screenshots/12_vector_index_search.png)

**Cara Menggunakan:**
1. Klik **Bangun Semua** di kanan atas untuk mengindeks seluruh 5 PDF secara idempoten (berkas yang hash SHA-256-nya belum berubah akan otomatis dilewati dalam hitungan milidetik). Gunakan **Bangun Ulang Semua** bila ingin memaksa ekstraksi dan vektorisasi ulang.
2. Pada tabel per dokumen, klik **Bangun Indeks** atau **Bangun Ulang** untuk memproses satu berkas tertentu, atau klik **Lihat PDF** untuk membuka dokumen lengkap. Jika ada PDF hasil pindai (scan gambar tanpa lapisan teks) atau halaman kosong, kotak peringatan akan tampil otomatis di kolom **Status Indeks**.
3. Pada panel **Uji Pencarian Cepat Indeks Vektor**, pilih contoh kueri cepat atau ketik kata kunci sendiri, atur filter PDF, mode pencarian (`Hybrid (RRF)`, `Dense FAISS CPU`, atau `BM25 Saja`), serta `Top-K`, lalu klik **Cari**.
4. Klik tombol **Buka PDF (Hal. X)** pada setiap kartu hasil untuk langsung melompat ke halaman target di `PdfViewerModal`. Chunk yang terindeks otomatis ikut digabungkan ke pencarian hybrid **Menu 4 (Asisten Kebijakan RAG)** dengan sitasi `[PDF_..., Hal. X]`.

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

## Konfigurasi Penyedia LLM (OpenAI ChatGPT API & Ollama Lokal)

Agar IRTDSS Kuningan dapat dijalankan di server atau VPS tanpa GPU maupun di komputer lokal dengan GPU, fitur RAG mendukung dua penyedia LLM yang dikonfigurasi melalui berkas `.env` (sudah dikecualikan dari Git melalui `.gitignore`).

### Lokasi Berkas & Daftar Variabel

- **Path absolut `.env` lokal:** `D:\WorkSpace\irtdss-kuningan\.env` (disalin dari `.env.example` dengan placeholder kosong).
- **Aturan keamanan:** Jangan pernah membagikan, mencatat di log, atau melakukan *commit* nilai `OPENAI_API_KEY` ke Git. Endpoint `GET /api/v1/health` hanya melaporkan status boolean `openai_configured` (`true`/`false`) serta `llm_provider` aktif tanpa pernah menampilkan isi kunci.

| Variabel `.env` | Nilai Default | Fungsi |
|---|---|---|
| `LLM_PROVIDER` | `ollama` | Penyedia aktif (`ollama` atau `openai`). Otomatis jatuh ke `ollama` bila `OPENAI_API_KEY` kosong. |
| `OPENAI_API_KEY` | *(kosong)* | Kunci API rahasia OpenAI Anda (`sk-...`). Wajib diisi untuk mengaktifkan opsi OpenAI. |
| `OPENAI_MODEL` | `gpt-4o-mini` | Model OpenAI default yang dipilih pada endpoint dan antarmuka Asisten RAG. |
| `OPENAI_BASE_URL` | `https://api.openai.com/v1` | Endpoint API kompatibel OpenAI. |
| `OPENAI_TIMEOUT_S` | `60` | Batas waktu tunggu respons OpenAI (detik) sebelum sistem beralih ke Mode Strict Retrieval. |

### Langkah Mengaktifkan OpenAI API

1. Buka berkas `D:\WorkSpace\irtdss-kuningan\.env` di editor teks Anda.
2. Isi variabel `OPENAI_API_KEY=` dengan kunci API OpenAI milik Anda (jangan dibungkus spasi berlebih).
3. Ubah `LLM_PROVIDER=ollama` menjadi `LLM_PROVIDER=openai` (atau biarkan `ollama` bila ingin tetap memakai Ollama sebagai default dan memilih OpenAI hanya lewat dropdown antarmuka).
4. Mulai ulang backend FastAPI (`scripts\run_dev.ps1` atau `uvicorn`) dan pastikan `/api/v1/health` menampilkan `"llm_provider": "openai"` serta `"openai_configured": true`.

### Perlindungan Privasi & Fallback Otomatis

- **Batas Data ke OpenAI:** Hanya potongan korpus kebijakan publik resmi (`kuningan_public_policy_corpus.csv`) dan pertanyaan pengguna yang sudah disaring pola PII (`anonymize_pii()`) yang dikirim ke OpenAI. Data Google Maps, agregat zona Google (`zone_google_*`), dan profil mentah eksternal tidak pernah dikirim.
- **Fallback Andal:** Jika kunci tidak valid (`HTTP 401`/`403`), kuota habis (`HTTP 429`), atau koneksi *timeout*, backend menampilkan pesan ramah tanpa membocorkan kunci dan otomatis beralih ke **Mode Strict Retrieval (Zero-LLM)** agar pengguna tetap menerima jawaban terverifikasi beserta rujukan pasal `[DOC_ID]`.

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
4. **Membangun dan memeriksa indeks vektor 5 PDF via CLI:**
   ```powershell
   D:\OpenBot-Venvs\irtdss-kuningan\Scripts\python.exe .\scripts\build_vector_index.py
   D:\OpenBot-Venvs\irtdss-kuningan\Scripts\python.exe .\scripts\build_vector_index.py --status
   D:\OpenBot-Venvs\irtdss-kuningan\Scripts\python.exe .\scripts\build_vector_index.py --force --query "KSK Cibingbin longsor Pasal 32"
   ```
5. **Menjalankan Benchmark SLM via CLI:**
   ```powershell
   D:\OpenBot-Venvs\irtdss-kuningan\Scripts\python.exe .\scripts\run_slm_benchmark.py --smoke 3 --models qwen2.5:1.5b,llama3.2:3b --modes hybrid
   ```

---

## Rencana & Panduan Persiapan Deploy Live (VPS / Home Server Proxmox VE)

Aplikasi ini sudah dirancang agar backend FastAPI (`backend/app/main.py`) dapat langsung menyajikan hasil *build* statis frontend (`frontend/dist`) dari satu port tunggal (`:8020`), sehingga sangat mudah dipublikasikan ke VPS Linux maupun VM Ubuntu di Proxmox VE.

### Pilihan Topologi Deployment

| Mode Deployment | Infrastruktur Target | Kemampuan Modul | Catatan Teknis |
|---|---|---|---|
| **Mode A: Ringan CPU-Only + OpenAI API** | VPS standar atau VM Ubuntu Proxmox tanpa GPU *passthrough* | Seluruh 6 modul berjalan penuh! Retrieval vektor (`multilingual-e5-base` + FAISS) berjalan di CPU, sementara sintesis bahasa alami menggunakan **OpenAI ChatGPT API** (`LLM_PROVIDER=openai`) atau Mode **Strict Retrieval (Zero-LLM)**. | Tidak memerlukan GPU lokal maupun Ollama di server. Cukup isi `OPENAI_API_KEY` dan atur `LLM_PROVIDER=openai` di berkas `.env` server. |
| **Mode B: Penuh On-Premise GPU** | VM Proxmox VE dengan GPU *passthrough* (minimal `8 GB` VRAM) atau server ber-GPU | Semua 6 modul termasuk streaming 4 SLM lokal (`1,5B-7B`) dan Lab Evaluasi SLM berjalan penuh di server. | Pertahankan kunci GPU tunggal (`asyncio.Lock`) dan `keep_alive: 0` agar model `qwen2.5:7b` tidak kehabisan VRAM saat bergantian dengan model lain. |

### 4 Penyesuaian Teknis Sebelum Go-Live Produksi

1. **Konfigurasi Variabel Lingkungan Linux (`.env`):** Salin `.env.example` ke `.env` di server, lalu sesuaikan path Windows ke path direktori Linux, misalnya `GMAPS_TOOLKIT_ROOT=/opt/gmaps-research-toolkit`, `IRTDSS_DB_PATH=/var/lib/irtdss/irtdss.db`, `HF_HOME=/var/cache/irtdss/huggingface`, dan `OLLAMA_BASE_URL=http://127.0.0.1:11434`. Pastikan `frontend/dist` sudah dibangun (`npm run build`) sebelum menyalakan `uvicorn`.
2. **Penyesuaian Origin CORS & Reverse Proxy:** Saat ini `backend/app/main.py` hanya mengizinkan origin lokal `127.0.0.1`/`localhost`. Jika aplikasi disajikan melalui Nginx, Caddy, atau Cloudflare Tunnel di belakang satu domain yang sama (mis. `https://irtdss.domain-anda.id`), FastAPI melayani SPA sekaligus `/api/v1/*` dalam satu origin sehingga tetap aman; jika diakses lintas subdomain, tambahkan domain produksi pada `allow_origins` atau konfigurasi lingkungan.
3. **Ketersediaan Paket, Berkas Referensi & Indeks Vektor:** Pasang `gmaps-research-toolkit` mode *editable* beserta `5` berkas PDF peraturan resmi di `source_pdfs/` pada direktori `GMAPS_TOOLKIT_ROOT` server, lalu jalankan `python scripts/build_vector_index.py` sekali di server agar `data/vector_index/pdf_chunks.faiss` terbentuk secara persisten sebelum menyalakan service `systemd` (pastikan direktori `data/` memiliki izin tulis).
4. **Pengamanan & Pembatasan Akses Publik:** Sebelum membuka ke internet publik, pasang lapisan pembatasan akses dan kunci endpoint admin. Repositori ini telah dilengkapi templat deploy produksi pada direktori `deploy/` untuk domain `https://irtdss.adi-muhamad.my.id/`:
   - **Konfigurasi produksi (`deploy/.env.example`):** Menyetel `PUBLIC_DEMO_MODE=true` (mode default **Strict Retrieval Zero-LLM**, Menu 6 disembunyikan, penulisan log chat ke SQLite dinonaktifkan), `ADMIN_TOKEN` (header `X-Admin-Token`) untuk mengunci `POST /api/vector-index/rebuild`, `/api/v1/index/build*`, `/api/v1/benchmark/*`, serta endpoint tulis SQLite (`/api/v1/mcdm/scenarios`, `/api/v1/monitoring/snapshots`, `/api/v1/kunreview/submissions`), sementara simulator *What-If* (`/api/v1/mcdm/simulate`) tetap terbuka *in-memory*.
   - **Rate limiter berlapis:** FastAPI menyediakan *sliding-window rate limiter* per IP (`RATE_LIMIT_HEAVY_PER_MIN=15`, `RATE_LIMIT_LLM_PER_MIN=6`) dan `deploy/nginx/irtdss-kuningan.conf` menambahkan `limit_req` Nginx, TLS Let's Encrypt, header keamanan HTTP, serta dukungan SSE tanpa *buffering*.
   - **Unit Systemd 1 Worker & Swap (`deploy/systemd/irtdss-kuningan.service`, `deploy/scripts/setup_swap.sh`):** Memakai **tepat 1 worker Uvicorn** (`--workers 1`) karena model embedding + Cross-Encoder CPU memakai sekitar `2,75 GB` RAM, dilengkapi panduan lengkap langkah demi langkah di [`deploy/DEPLOY_VPS.md`](deploy/DEPLOY_VPS.md).

---

## Panduan Sinkronisasi Git Manual (Git Bash / CMD)

Untuk memelihara atau memperbarui repositori ini di GitHub (`https://github.com/adimhsd/irtdss-kuningan`), gunakan perintah manual berikut secara berurutan dari direktori akar proyek:

```bash
git status
git add -A
git commit -m "chore: update dokumentasi atau fitur lokal"
git push origin main
```
