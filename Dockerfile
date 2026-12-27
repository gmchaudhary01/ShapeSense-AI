# Stage 1: Build the React + Vite + GSAP frontend (with exported 850 KB Float32 browser weights)
FROM node:22-alpine AS frontend-builder
WORKDIR /app/web

COPY web/package.json web/package-lock.json ./
RUN npm ci

COPY web/ ./
RUN npm run build

# Stage 2: Lean Python 3.12 + CPU-only PyTorch + FastAPI server serving both /api/* and React SPA
FROM python:3.12-slim AS runtime
WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1

COPY requirements-render.txt ./
RUN pip install --no-cache-dir -r requirements-render.txt

COPY api/__init__.py api/server.py ./api/
COPY models/ ./models/
COPY results/ ./results/
COPY --from=frontend-builder /app/web/dist ./web/dist

EXPOSE 8000

CMD ["sh", "-c", "uvicorn api.server:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
