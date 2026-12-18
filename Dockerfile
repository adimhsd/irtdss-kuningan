FROM node:20-alpine AS frontend-builder

WORKDIR /build/frontend

COPY frontend/package*.json ./
RUN npm ci

ARG PUBLIC_DEMO_MODE=true
ENV PUBLIC_DEMO_MODE=${PUBLIC_DEMO_MODE} \
    VITE_PUBLIC_DEMO_MODE=${PUBLIC_DEMO_MODE}

COPY frontend/ ./
RUN npm run build


FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/backend:/opt/gmaps-research-toolkit/src \
    HF_HOME=/var/cache/irtdss/huggingface \
    HUGGINGFACE_HUB_CACHE=/var/cache/irtdss/huggingface/hub \
    TORCH_HOME=/var/cache/irtdss/torch \
    PIP_CACHE_DIR=/var/cache/irtdss/pip \
    OMP_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=2 \
    MKL_NUM_THREADS=2 \
    TOKENIZERS_PARALLELISM=false \
    MALLOC_ARENA_MAX=2 \
    TRUST_PROXY_HEADERS=true \
    PUBLIC_DEMO_MODE=true \
    LLM_PROVIDER=openai \
    ENABLE_OPENAI_SYNTHESIS=true \
    ENABLE_OLLAMA_SYNTHESIS=false \
    DEFAULT_RAG_MODE=slm_synthesis \
    RATE_LIMIT_ENABLED=true \
    RATE_LIMIT_WINDOW_SECONDS=60 \
    RATE_LIMIT_HEAVY_PER_MIN=15 \
    RATE_LIMIT_LLM_PER_MIN=6 \
    RAG_LAZY_LOAD_MODELS=true \
    RAG_IDLE_UNLOAD_MINUTES=20 \
    HF_HUB_OFFLINE=1 \
    LOG_RAG_CHATS_TO_DB=false \
    ENABLE_API_DOCS=false

RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 \
        curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch \
    && pip install --no-cache-dir \
        "fastapi>=0.115" \
        "uvicorn[standard]>=0.30" \
        "httpx>=0.27" \
        "pydantic>=2.7" \
        "psutil>=6.0" \
        "nvidia-ml-py>=12.0" \
        "faiss-cpu>=1.8" \
        "sentence-transformers>=3.0" \
        "pypdf" \
        "python-dotenv"

COPY pyproject.toml /app/pyproject.toml
COPY backend /app/backend
COPY scripts /app/scripts
COPY --from=frontend-builder /build/frontend/dist /app/frontend/dist

RUN groupadd -g 10001 irtdss \
    && useradd -m -u 10001 -g 10001 -s /usr/sbin/nologin irtdss \
    && mkdir -p /app/data/vector_index /var/cache/irtdss/huggingface/hub /var/cache/irtdss/torch /var/cache/irtdss/pip \
    && chown -R 10001:10001 /app/data /var/cache/irtdss

USER irtdss

EXPOSE 8020

HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8020/api/v1/health > /dev/null || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8020", "--workers", "1", "--proxy-headers", "--forwarded-allow-ips=*"]
