# Examples:
# CPU build (default):
#   docker build --arch amd64 -t scallops .
# GPU build:
#   docker build --arch amd64 --build-arg RAPIDS_VERSION=26.6.0 --build-arg RAPIDS_CUDA=cu12 \
#     --build-arg TF_CUDA=1 --build-arg TORCH_CUDA=cu126 -t scallops-gpu .
# Custom base image:
#   docker build --arch amd64 --build-arg BASE_IMAGE=python:3.14-slim-trixie -t scallops-custom .

ARG BASE_IMAGE=python:3.14-slim-trixie

# Extract single pins from requirements.txt: tensorflow, and numpy (an override so that
# CELLPOSE_VERSION=3.x, which caps numpy below 2.1, gets the core numpy). Each pin goes in
# its own file so a layer that copies it stays cached until that pin changes. grep fails
# the build if a pin is missing.
FROM ${BASE_IMAGE} AS pins
COPY requirements.txt /tmp/
RUN grep '^tensorflow==' /tmp/requirements.txt > /requirements.tensorflow.txt && \
    grep '^numpy==' /tmp/requirements.txt > /requirements.numpy-override.txt

FROM ${BASE_IMAGE}
COPY --from=docker.io/astral/uv:0.11.30 /uv /uvx /bin/
# Delete the PEP 668 marker file
RUN rm -f /usr/lib/python3.*/EXTERNALLY-MANAGED
RUN apt-get update -qq && \
    DEBIAN_FRONTEND=noninteractive apt-get install -qq --no-install-recommends -y \
      build-essential \
      git && \
    rm -rf /var/lib/apt/lists/*

ENV UV_SYSTEM_PYTHON=1 \
    UV_NO_CACHE=1 \
    UV_HTTP_TIMEOUT=300

WORKDIR /build

# Layers are ordered from least to most frequently changed, so pin bumps reuse the large
# layers above them. Each optional group copies only its own requirements file.

# TORCH=0 doesn't mean "no torch" while ufish or cellpose are enabled: they depend on it.
ARG TORCH="1"
# CUDA wheel tag of the PyTorch index (e.g. cu126), or 0 for CPU
ARG TORCH_CUDA="0"
RUN if [ "${TORCH}" = "1" ]; then \
      if [ "${TORCH_CUDA}" != "0" ]; then index="${TORCH_CUDA}"; else index="cpu"; fi && \
      uv pip install torch torchvision --index-url "https://download.pytorch.org/whl/${index}"; \
    fi

# TF_VERSION defaults to the tensorflow pin in requirements.txt
ARG TF_VERSION=""
ARG TF_CUDA="0"
COPY --from=pins /requirements.tensorflow.txt ./
RUN if [ -n "${TF_VERSION}" ]; then echo "tensorflow==${TF_VERSION}" > requirements.tensorflow.txt; fi && \
    if [ "${TF_CUDA}" = "1" ]; then extra="[and-cuda]"; else extra=""; fi && \
    uv pip install "tensorflow${extra}" -c requirements.tensorflow.txt

# e.g. 26.6.0
ARG RAPIDS_VERSION=""
# e.g. cu12
ARG RAPIDS_CUDA=""
RUN if [ -n "${RAPIDS_VERSION}" ]; then \
      uv pip install \
        "cudf-${RAPIDS_CUDA}==${RAPIDS_VERSION}" \
        "cuml-${RAPIDS_CUDA}==${RAPIDS_VERSION}" \
        "dask-cudf-${RAPIDS_CUDA}==${RAPIDS_VERSION}" \
        --extra-index-url https://pypi.nvidia.com; \
    fi

ARG UFISH="1"
COPY requirements.ufish.txt ./
RUN if [ "${UFISH}" = "1" ]; then uv pip install -r requirements.ufish.txt; fi

ARG DASK_ML_VERSION="2025.1.0"
RUN uv pip install "dask-ml==${DASK_ML_VERSION}"

# CELLPOSE_VERSION defaults to the pin in requirements.cellpose.txt
ARG CELLPOSE="1"
ARG CELLPOSE_VERSION=""
COPY requirements.cellpose.txt ./
COPY --from=pins /requirements.numpy-override.txt ./
RUN if [ "${CELLPOSE}" = "1" ]; then \
      if [ -n "${CELLPOSE_VERSION}" ]; then echo "cellpose==${CELLPOSE_VERSION}" > requirements.cellpose.txt; fi && \
      uv pip install -r requirements.cellpose.txt --overrides requirements.numpy-override.txt; \
    fi

# Core deps last so their pins win: each uv pip install can change already installed
# versions. tensorflow is installed above (possibly at TF_VERSION), so strip it here.
COPY requirements.txt ./
RUN grep -v '^tensorflow' requirements.txt > requirements.no-tf.txt && \
    uv pip install -r requirements.no-tf.txt

# requirements.txt pins every pyproject.toml dependency, so only build and install scallops
COPY . .
RUN uv pip install --no-deps . && rm -rf /build

ENV AWS_RETRY_MODE=adaptive \
    AWS_MAX_ATTEMPTS=10 \
    TF_CPP_MIN_LOG_LEVEL=2 \
    PYTHONUNBUFFERED=1
