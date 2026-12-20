# LSFR: one image for data preparation, indexing, retrieval, training and tables.
#
#   docker build -t lsfr .                              # GPU hosts (CUDA wheels)
#   docker build -t lsfr --build-arg TORCH_VARIANT=cpu .  # CPU only
#
# On arm64 hosts the CPU build is selected automatically.
#
# OPENBLAS_NUM_THREADS=1: the pipeline makes many small matrix calls, and
# OpenBLAS's own thread pool slows these down by an order of magnitude.
FROM python:3.12-slim

ARG TORCH_VERSION=2.13.0
ARG TORCH_VARIANT=cu130
ARG TARGETARCH

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TOKENIZERS_PARALLELISM=false \
    CUBLAS_WORKSPACE_CONFIG=:4096:8 \
    OPENBLAS_NUM_THREADS=1 \
    HF_HOME=/workspace/cache/huggingface \
    LSFR_HOME=/app \
    LSFR_DATA=/workspace/data \
    LSFR_CHECKPOINTS=/workspace/checkpoints \
    LSFR_OUTPUTS=/workspace/outputs

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates make \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

RUN if [ "$TARGETARCH" = "arm64" ] || [ "$TORCH_VARIANT" = "cpu" ]; then \
        pip install "torch==${TORCH_VERSION}" --index-url https://download.pytorch.org/whl/cpu; \
    else \
        pip install "torch==${TORCH_VERSION}" --index-url "https://download.pytorch.org/whl/${TORCH_VARIANT}"; \
    fi

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

# The weight manifest stays with the code; the weights themselves, the datasets
# and all outputs live on the mounted /workspace volume.
VOLUME ["/workspace"]

ENTRYPOINT ["python", "-m", "lsfr"]
CMD ["--help"]
