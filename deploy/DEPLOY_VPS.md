# Panduan Deploy VPS Produksi: IRTDSS Kuningan (`https://irtdss.adi-muhamad.my.id/`)

Dokumen ini berisi panduan langkah demi langkah untuk menayangkan aplikasi **IRTDSS Kuningan** sebagai live demo publik bagi reviewer jurnal dan responden SUS pada domain `https://irtdss.adi-muhamad.my.id/`.

---

## 1. Arsitektur Pengamanan & Kebutuhan Sumber Daya VPS

Pada mode publik (`PUBLIC_DEMO_MODE=true`), sistem menerapkan pertahanan berlapis agar aman dari penyalahgunaan kuota LLM, eksploitasi CPU/RAM, maupun perubahan basis data:

1. **Mode Default Strict Retrieval (Zero-LLM):** Pertanyaan RAG dijawab secara deterministik dari indeks 5 PDF dan DataStore MCDM tanpa memanggil OpenAI atau Ollama (`ENABLE_OPENAI_SYNTHESIS=false`, `ENABLE_OLLAMA_SYNTHESIS=false`). Jika suatu saat dibutuhkan, sintesis OpenAI/Ollama dapat dinyalakan melalui env flag dan tetap terikat batas rate limit ketat.
2. **Pembatasan Laju Ganda (Nginx + FastAPI):**
   - Nginx membatasi endpoint berat (`/api/v1/rag/*`, `/api/v1/index/search`, `/api/v1/mcdm/simulate`) sekitar `15` permintaan/menit per IP (`burst=5`).
   - Backend FastAPI menerapkan *sliding-window rate limiter* lapis kedua per IP (`RATE_LIMIT_HEAVY_PER_MIN=15`, `RATE_LIMIT_LLM_PER_MIN=6`) dengan respons `HTTP 429` dan header `Retry-After`.
3. **Kunci Token Admin (`ADMIN_TOKEN` via `X-Admin-Token`):**
   - Seluruh operasi tulis database (`POST /api/v1/mcdm/scenarios`, `DELETE /api/v1/mcdm/scenarios/{id}`, `POST /api/v1/monitoring/snapshots`, `POST /api/v1/kunreview/submissions`), pembangunan indeks vektor (`POST /api/vector-index/rebuild`, `POST /api/v1/index/build*`), serta seluruh endpoint Lab Benchmark SLM (`/api/v1/benchmark/*`) wajib menyertakan header `X-Admin-Token` yang cocok. Tanpa token valid, server menolak dengan `HTTP 403`.
   - Simulator **What-If MCDM** (`POST /api/v1/mcdm/simulate`) tetap berjalan 100% *in-memory* tanpa menulis ke SQLite sehingga aman dicoba publik.
   - Menu 6 (**Lab Evaluasi SLM**) disembunyikan di frontend saat `PUBLIC_DEMO_MODE=true`.
4. **Kapasitas RAM & Aturan 1 Worker Uvicorn:**
   - Model embedding CPU `intfloat/multilingual-e5-base` dan Cross-Encoder `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` membutuhkan sekitar **2,75 GB RAM per proses worker**.
   - Karena itu unit Systemd wajib memakai **TEPAT 1 worker** (`--workers 1`).
   - **Target VPS minimum:** **4 GB RAM** (disarankan), atau **2 GB RAM + 4 GB swap** (dengan menjalankan skrip `deploy/scripts/setup_swap.sh`).

---

## 2. Prasyarat DNS & Firewall (UFW)

1. Arahkan DNS **A Record** (dan AAAA jika memakai IPv6) untuk `irtdss.adi-muhamad.my.id` ke IP publik VPS Ubuntu Anda (Ubuntu 24.04 LTS / 22.04 LTS).
2. Buka port HTTP, HTTPS, dan SSH melalui UFW:
   ```bash
   sudo ufw allow OpenSSH
   sudo ufw allow 80/tcp
   sudo ufw allow 443/tcp
   sudo ufw enable
   sudo ufw status
   ```

---

## 3. Penyiapan Swap 4 GB & Paket Dasar Ubuntu

Jalankan perintah berikut di VPS sebagai user `sudo`:

```bash
sudo apt-get update
sudo apt-get install -y git python3.12 python3.12-venv python3-pip nginx certbot python3-certbot-nginx curl openssl
```

Jika Node.js `>= 20` belum terpasang untuk membangun frontend Vite:

```bash
curl -fsSL https://deb.nodesource.com/setup_20.x | sudo -E bash -
sudo apt-get install -y nodejs
node -v
npm -v
```

Buat user layanan non-root `irtdss` dan siapkan direktori aplikasi:

```bash
sudo useradd --system --shell /usr/sbin/nologin --home-dir /opt/irtdss-kuningan irtdss || true
sudo mkdir -p /opt/irtdss-kuningan /opt/gmaps-research-toolkit /var/cache/irtdss /var/www/certbot
```

Clone kedua repositori (sesuaikan URL jika memakai SSH key atau HTTPS token):

```bash
sudo git clone https://github.com/adimhsd/gmaps-research-toolkit.git /opt/gmaps-research-toolkit
sudo git clone https://github.com/adimhsd/irtdss-kuningan.git /opt/irtdss-kuningan
```

Aktifkan swap 4 GB (wajib pada VPS 2 GB RAM, sangat disarankan juga pada VPS 4 GB RAM sebagai cadangan saat proses startup/build indeks):

```bash
sudo bash /opt/irtdss-kuningan/deploy/scripts/setup_swap.sh 4
```

---

## 4. Instalasi Python Venv (CPU-Only) & Konfigurasi `.env`

1. Buat virtual environment di `/opt/irtdss-kuningan/.venv` dan pasang PyTorch CPU serta dependensi backend:
   ```bash
   sudo python3.12 -m venv /opt/irtdss-kuningan/.venv
   sudo /opt/irtdss-kuningan/.venv/bin/pip install --upgrade pip
   sudo /opt/irtdss-kuningan/.venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch
   sudo /opt/irtdss-kuningan/.venv/bin/pip install -e /opt/gmaps-research-toolkit \
     "fastapi>=0.115" "uvicorn[standard]>=0.30" "httpx>=0.27" "pydantic>=2.7" \
     "psutil>=6.0" "nvidia-ml-py>=12.0" "faiss-cpu>=1.8" "sentence-transformers>=3.0" \
     "pypdf" "python-dotenv"
   ```

2. Buat berkas `.env` produksi dari templat VPS:
   ```bash
   sudo cp /opt/irtdss-kuningan/deploy/.env.example /opt/irtdss-kuningan/.env
   ```

3. Buat token admin acak yang kuat:
   ```bash
   openssl rand -hex 32
   ```
   Salin hasil token tersebut, buka `/opt/irtdss-kuningan/.env`, lalu isi `ADMIN_TOKEN=<hasil_token>`. Pastikan pula:
   - `PUBLIC_DEMO_MODE=true`
   - `DEFAULT_RAG_MODE=strict_retrieval`
   - `ENABLE_OPENAI_SYNTHESIS=false`
   - `ENABLE_OLLAMA_SYNTHESIS=false`
   - `CORS_ALLOW_ORIGINS=https://irtdss.adi-muhamad.my.id`
   - `RATE_LIMIT_HEAVY_PER_MIN=15`

4. Kunci izin berkas `.env` agar hanya dapat dibaca oleh `root` dan user `irtdss`:
   ```bash
   sudo chown root:irtdss /opt/irtdss-kuningan/.env
   sudo chmod 640 /opt/irtdss-kuningan/.env
   ```

---

## 5. Unduh Model CPU Sekali & Bangun Indeks Vektor 5 PDF

Saat pertama kali menyiapkan server, model `intfloat/multilingual-e5-base` dan `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` perlu diunduh sekali ke `/var/cache/irtdss/huggingface`.

1. Unduh model dan bangun indeks 5 PDF dengan `HF_HUB_OFFLINE=0` sementara:
   ```bash
   sudo HF_HUB_OFFLINE=0 \
     HF_HOME=/var/cache/irtdss/huggingface \
     HUGGINGFACE_HUB_CACHE=/var/cache/irtdss/huggingface/hub \
     TORCH_HOME=/var/cache/irtdss/torch \
     GMAPS_TOOLKIT_ROOT=/opt/gmaps-research-toolkit \
     IRTDSS_DB_PATH=/opt/irtdss-kuningan/data/irtdss.db \
     IRTDSS_VECTOR_INDEX_DIR=/opt/irtdss-kuningan/data/vector_index \
     /opt/irtdss-kuningan/.venv/bin/python /opt/irtdss-kuningan/scripts/build_vector_index.py

   sudo HF_HUB_OFFLINE=0 \
     HF_HOME=/var/cache/irtdss/huggingface \
     HUGGINGFACE_HUB_CACHE=/var/cache/irtdss/huggingface/hub \
     TORCH_HOME=/var/cache/irtdss/torch \
     /opt/irtdss-kuningan/.venv/bin/python -c "from sentence_transformers import CrossEncoder; CrossEncoder('cross-encoder/mmarco-mMiniLMv2-L12-H384-v1', device='cpu'); print('CrossEncoder siap')"
   ```

2. Pastikan `/opt/irtdss-kuningan/.env` tetap menyetel `HF_HUB_OFFLINE=1` agar restart layanan berlangsung cepat secara offline.

3. Atur kepemilikan direktori data dan cache untuk user `irtdss`:
   ```bash
   sudo mkdir -p /opt/irtdss-kuningan/data/vector_index
   sudo chown -R irtdss:irtdss /opt/irtdss-kuningan/data /var/cache/irtdss
   sudo chown -R root:irtdss /opt/irtdss-kuningan/backend /opt/irtdss-kuningan/scripts /opt/gmaps-research-toolkit
   ```

---

## 6. Build Frontend Produksi (`PUBLIC_DEMO_MODE=true`)

Bangun bundel statis Vite dengan `PUBLIC_DEMO_MODE=true` agar Menu 6 disembunyikan dan mode Strict Retrieval aktif sejak muatan awal:

```bash
cd /opt/irtdss-kuningan/frontend
sudo npm ci
sudo PUBLIC_DEMO_MODE=true npm run build
sudo chown -R root:www-data /opt/irtdss-kuningan/frontend/dist
```

---

## 7. Aktivasi Unit Systemd (1 Worker Uvicorn)

```bash
sudo cp /opt/irtdss-kuningan/deploy/systemd/irtdss-kuningan.service /etc/systemd/system/irtdss-kuningan.service
sudo systemctl daemon-reload
sudo systemctl enable --now irtdss-kuningan
sudo systemctl status irtdss-kuningan --no-pager
```

Periksa log hingga backend siap mendengarkan `127.0.0.1:8020`:

```bash
sudo journalctl -u irtdss-kuningan -n 50 --no-pager
curl -s http://127.0.0.1:8020/api/v1/health | python3 -m json.tool
```

Pastikan pada output `/api/v1/health` tertulis `"public_demo_mode": true`, `"default_rag_mode": "strict_retrieval"`, dan `"admin_auth_configured": true`.

---

## 8. Konfigurasi Nginx & Sertifikat HTTPS Let's Encrypt (Certbot)

1. Pasang konfigurasi bootstrap HTTP sementara agar Nginx mau menyala sebelum sertifikat SSL ada:
   ```bash
   sudo cp /opt/irtdss-kuningan/deploy/nginx/irtdss-kuningan.http-bootstrap.conf /etc/nginx/sites-available/irtdss-kuningan.bootstrap.conf
   sudo ln -sf /etc/nginx/sites-available/irtdss-kuningan.bootstrap.conf /etc/nginx/sites-enabled/irtdss-kuningan.conf
   sudo rm -f /etc/nginx/sites-enabled/default
   sudo nginx -t && sudo systemctl reload nginx
   ```

2. Terbitkan sertifikat Let's Encrypt dengan Certbot mode webroot (ganti alamat email Anda):
   ```bash
   sudo certbot certonly --webroot -w /var/www/certbot -d irtdss.adi-muhamad.my.id --agree-tos -m admin@adi-muhamad.my.id --non-interactive
   ```

3. Pasang konfigurasi Nginx HTTPS produksi lengkap (`limit_req`, header keamanan, SSE tanpa buffering, file statis `dist`):
   ```bash
   sudo cp /opt/irtdss-kuningan/deploy/nginx/irtdss-kuningan.conf /etc/nginx/sites-available/irtdss-kuningan.conf
   sudo ln -sf /etc/nginx/sites-available/irtdss-kuningan.conf /etc/nginx/sites-enabled/irtdss-kuningan.conf
   sudo nginx -t && sudo systemctl reload nginx
   ```

4. Pastikan timer pembaruan otomatis Certbot aktif:
   ```bash
   sudo systemctl status certbot.timer --no-pager
   ```

---

## 9. Daftar Cek Verifikasi Go-Live

Jalankan pengujian dari komputer lokal Anda terhadap `https://irtdss.adi-muhamad.my.id`:

1. **Uji Mode Publik & Strict Retrieval (harus HTTP 200 tanpa token):**
   ```bash
   curl -sS https://irtdss.adi-muhamad.my.id/api/v1/health | python3 -m json.tool
   curl -sS -X POST https://irtdss.adi-muhamad.my.id/api/v1/rag/query \
     -H "Content-Type: application/json" \
     -d '{"question":"Kecamatan mana yang paling sedikit potensi wisatanya?","mode":"strict_retrieval"}' | head -c 400
   ```

2. **Uji Penguncian LLM Synthesis (harus HTTP 403 saat mode publik standar):**
   ```bash
   curl -i -sS -X POST https://irtdss.adi-muhamad.my.id/api/v1/rag/query \
     -H "Content-Type: application/json" \
     -d '{"question":"Mengapa Cibingbin diprioritaskan?","mode":"slm_synthesis"}'
   ```

3. **Uji Penguncian Endpoint Admin Tanpa Token (semua wajib HTTP 403):**
   ```bash
   curl -i -sS -X POST https://irtdss.adi-muhamad.my.id/api/vector-index/rebuild
   curl -i -sS https://irtdss.adi-muhamad.my.id/api/v1/benchmark/queries
   curl -i -sS -X POST https://irtdss.adi-muhamad.my.id/api/v1/mcdm/scenarios \
     -H "Content-Type: application/json" \
     -d '{"name":"Uji","alpha":0.5,"overrides":[{"destination_id":"KEC_CIBINGBIN","criteria":{"nearest_health_km":5}}]}'
   ```

4. **Uji Simulator What-If In-Memory Publik (harus HTTP 200 tanpa token):**
   ```bash
   curl -sS -X POST https://irtdss.adi-muhamad.my.id/api/v1/mcdm/simulate \
     -H "Content-Type: application/json" \
     -d '{"alpha":0.5,"overrides":[{"destination_id":"KEC_CIBINGBIN","criteria":{"nearest_health_km":5,"accommodation_3km":5}}]}' | head -c 400
   ```

5. **Uji Rate Limiter (`HTTP 429`):**
   Kirim 20 permintaan berturut-turut ke `/api/v1/mcdm/simulate` dalam satu menit; setelah batas `15 req/menit` (+ burst), server harus mengembalikan kode status `429`.

6. **Uji Antarmuka Browser:**
   Buka `https://irtdss.adi-muhamad.my.id/`, pastikan tab **6. Lab Evaluasi SLM** tidak tampil (termasuk saat membuka `?tab=benchmark`), Peta GIS, Analitik, Simulator What-If, Asisten RAG (default `Strict Citation (Zero-LLM)`), serta modal PDF berfungsi normal.

---

## 10. Pembaruan Rutin Aplikasi di VPS

```bash
cd /opt/irtdss-kuningan
sudo git pull origin main
cd /opt/irtdss-kuningan/frontend
sudo npm ci
sudo PUBLIC_DEMO_MODE=true npm run build
sudo chown -R root:www-data /opt/irtdss-kuningan/frontend/dist
sudo systemctl restart irtdss-kuningan
sudo systemctl reload nginx
```
