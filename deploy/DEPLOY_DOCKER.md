# Panduan Deploy Docker IRTDSS Kuningan di VM Ubuntu Proxmox

Panduan ini menyiapkan aplikasi IRTDSS Kuningan dalam satu kontainer Docker untuk VM Ubuntu Proxmox dengan spesifikasi 2 vCPU, 6 GB RAM, 4 GB swap, serta mode sintesis OpenAI API saja tanpa Ollama.

Dengan mengaktifkan `RAG_LAZY_LOAD_MODELS=true` dan `RAG_IDLE_UNLOAD_MINUTES=20`, kontainer hanya memakai sekitar 180-250 MB RAM saat standby atau melayani modul GIS/Analytics/MCDM, memuat model embedding dan cross-encoder (~2,75 GB puncak) hanya saat ada kueri Policy RAG, lalu melepas memori kembali ke kernel Linux (`malloc_trim(0)`) sesudah idle 15-20 menit.

---

## 1. Prasyarat VM Ubuntu Proxmox & Swap 4 GB

1. Pastikan Docker Engine dan Docker Compose plugin (v2.24+) sudah terpasang di VM Ubuntu (`docker compose version`).
2. Periksa swap saat ini; jika belum tersedia 4 GB swap, jalankan skrip bawaan:
   ```bash
   free -h
   swapon --show
   # Jika swap masih 0 atau < 4 GB:
   sudo bash deploy/scripts/setup_swap.sh 4
   ```

---

## 2. Clone Kedua Repositori & Siapkan Direktori Data

Letakkan kedua repositori berdampingan (misalnya di `/opt`):

```bash
cd /opt
git clone https://github.com/adimhsd/gmaps-research-toolkit.git
git clone https://github.com/adimhsd/irtdss-kuningan.git
cd /opt/irtdss-kuningan
mkdir -p data/vector_index
sudo chown -R 10001:10001 data
```

Direktori `gmaps-research-toolkit` akan di-mount secara *read-only* (`:ro`) ke `/opt/gmaps-research-toolkit` di dalam kontainer.

---

## 3. Konfigurasi `.env.docker` (OpenAI API & Admin Token)

1. Salin templat konfigurasi Docker:
   ```bash
   cp deploy/.env.docker.example .env.docker
   chmod 600 .env.docker
   ```
2. Hasilkan token admin acak:
   ```bash
   openssl rand -hex 32
   ```
3. Edit `.env.docker` dan isi minimal variabel berikut:
   - `ADMIN_TOKEN=<hasil_openssl_rand>`
   - `OPENAI_API_KEY=<kunci_api_openai_anda>`
   - `CORS_ALLOW_ORIGINS=https://irtdss.adi-muhamad.my.id`
   - `RAG_IDLE_UNLOAD_MINUTES=20` (dapat diatur antara `15` sampai `20` sesuai kebutuhan)
4. **Saran Keamanan Biaya OpenAI:** Aktifkan *hard budget cap* bulanan pada menu **OpenAI Billing Limits** (misalnya USD 5-10/bulan) selain batas laju bawaan `RATE_LIMIT_LLM_PER_MIN=6` per IP.

---

## 4. Inisialisasi 1 Kali: Unduh Model & Bangun Indeks Vektor 5 PDF

Bangun image terlebih dahulu, lalu jalankan perintah satu kali dengan `HF_HUB_OFFLINE=0` untuk mengunduh model HuggingFace ke named volume persisten `irtdss_hf_cache` dan membangun indeks FAISS 5 dokumen PDF:

```bash
cd /opt/irtdss-kuningan
docker compose --env-file .env.docker build

docker compose --env-file .env.docker run --rm -e HF_HUB_OFFLINE=0 irtdss \
  python scripts/build_vector_index.py

docker compose --env-file .env.docker run --rm -e HF_HUB_OFFLINE=0 irtdss \
  python -c "from sentence_transformers import CrossEncoder; CrossEncoder('cross-encoder/mmarco-mMiniLMv2-L12-H384-v1', device='cpu'); print('CrossEncoder siap')"
```

Pastikan `.env.docker` tetap menyetel `HF_HUB_OFFLINE=1` agar kontainer produksi berjalan 100% offline dari volume cache lokal.

---

## 5. Jalankan Layanan & Verifikasi Reverse Proxy

1. Jalankan kontainer di latar belakang:
   ```bash
   docker compose --env-file .env.docker up -d
   docker compose ps
   ```
   Kontainer hanya mengikat port loopback `127.0.0.1:8020` sehingga tidak terekspos langsung ke publik sebelum melewati reverse proxy.
2. Pada **Nginx** host atau **Nginx Proxy Manager**, arahkan domain `https://irtdss.adi-muhamad.my.id` ke `http://127.0.0.1:8020` dengan *header* proxy dan `proxy_buffering off` agar streaming SSE Policy RAG berjalan mulus:
   ```nginx
   location / {
       proxy_pass http://127.0.0.1:8020;
       proxy_http_version 1.1;
       proxy_set_header Host $host;
       proxy_set_header X-Real-IP $remote_addr;
       proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
       proxy_set_header X-Forwarded-Proto $scheme;
       proxy_set_header Connection "";

       # Wajib nonaktif agar SSE streaming token Policy RAG tidak tertahan buffer
       proxy_buffering off;
       proxy_cache off;
       proxy_read_timeout 120s;
   }
   ```
   Contoh konfigurasi Nginx lengkap dengan header CSP, limit request, dan SSL juga tersedia di `deploy/nginx/irtdss-kuningan.conf`.

---

## 6. Pemantauan RAM Lazy/Idle & Uji Endpoint

1. **Cek status awal tanpa memuat model ML:**
   ```bash
   curl -s http://127.0.0.1:8020/api/v1/health | python3 -m json.tool
   ```
   Pastikan terlihat `"lazy_load_enabled": true`, `"idle_unload_minutes": 20.0`, `"total_documents"` akurat (32 korpus + chunk PDF), dan `"models_loaded": {"embedder": false, "reranker": false}`.
2. **Pantau konsumsi RAM kontainer saat standby, saat kueri RAG, dan sesudah idle 20 menit:**
   ```bash
   docker stats irtdss-kuningan
   ```
   Saat standby awal RAM berada di kisaran ratusan MB, naik sementara ketika ada kueri Policy RAG (`models_loaded` menjadi `true`), lalu kembali turun otomatis sesudah `RAG_IDLE_UNLOAD_MINUTES` menit tanpa aktivitas RAG (HEALTHCHECK `/api/v1/health` tidak membangunkan model).
3. **Verifikasi pengaman akses & rate limiter:**
   ```bash
   # Halaman utama & dashboard harus HTTP 200
   curl -s -o /dev/null -w "%{http_code}\n" https://irtdss.adi-muhamad.my.id/
   curl -s -o /dev/null -w "%{http_code}\n" https://irtdss.adi-muhamad.my.id/dashboard

   # Endpoint admin tanpa X-Admin-Token harus HTTP 403
   curl -s -o /dev/null -w "%{http_code}\n" -X POST https://irtdss.adi-muhamad.my.id/api/vector-index/rebuild

   # Uji rate limiter endpoint berat (> 15 req/menit per IP -> HTTP 429)
   for i in $(seq 1 18); do
     curl -s -o /dev/null -w "req $i -> %{http_code}\n" \
       -X POST https://irtdss.adi-muhamad.my.id/api/v1/mcdm/simulate \
       -H "Content-Type: application/json" \
       -d '{"alpha":0.5,"overrides":[{"destination_id":"KEC_CIBINGBIN","criteria":{"nearest_health_km":5.0}}]}'
   done
   ```
