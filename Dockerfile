# Offline demo in a container: FastAPI + ONNX Runtime on the CPU, no GPU and no internet needed at run time.
#
#   docker compose up --build            # then open http://localhost:8000 (API docs: /docs)
#
# The image holds only the code and its Python packages. The Türkiye tiles, the ONNX models and the result
# tables are mounted at run time (see docker-compose.yml): they are large and under non-commercial licences,
# so they are not baked into the image.
FROM python:3.11.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# rasterio's wheel bundles GDAL but links the system expat library, which the slim image no longer ships
RUN apt-get update \
    && apt-get install -y --no-install-recommends libexpat1 \
    && rm -rf /var/lib/apt/lists/*

# packages first, so a code change does not reinstall them; versions pinned as in requirements.txt
COPY demo/requirements.txt demo/requirements.txt
COPY requirements.txt requirements.txt
RUN pip install -r demo/requirements.txt -c requirements.txt

COPY demo/ demo/

# a non-root user; the cache folder must be writable by it
RUN useradd --create-home --uid 1000 demo && mkdir -p /cache && chown demo /cache
USER demo

ENV QD_DATA=/data \
    QD_MODELS=/models \
    QD_RESULTS=/results \
    QD_CACHE=/cache \
    QD_HOST=0.0.0.0 \
    QD_PORT=8000

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4)"

CMD ["python", "demo/app.py", "--no-browser"]
