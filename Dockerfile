# Examples:
# CPU build (default):
#   docker build --arch amd64 -t scallops  .
# GPU build:
#   docker build --arch amd64 --build-arg RAPIDS_VERSION=26.6.0 --build-arg RAPIDS_CUDA=cu12 \
#   --build-arg TF_CUDA=1 --build-arg TORCH_CUDA=cu126 -t scallops-gpu  .
# Custom base image:
#   docker build --arch amd64 --build-arg BASE_IMAGE=python:3.13-slim-bookworm -t scallops-custom  .

ARG BASE_IMAGE=python:3.13-slim-bookworm

# Extract single pins from the requirement files: numpy (cellpose < 4 override), tensorflow, and
# cellpose. Each pin goes in its own file so a layer that copies it stays cached until that
# pin changes. grep fails the build if a pin is missing
FROM ${BASE_IMAGE} AS pins
COPY requirements.txt requirements.cellpose.txt /tmp/
RUN mkdir /pins && \
    grep '^numpy==' /tmp/requirements.txt > /pins/numpy-override.txt && \
    grep '^tensorflow==' /tmp/requirements.txt | sed 's/^tensorflow==//' > /pins/tensorflow-version && \
    grep '^cellpose==' /tmp/requirements.cellpose.txt | sed 's/^cellpose==//' > /pins/cellpose-version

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

# install torch, doesn't actually mean "no torch" while ufish or cellpose are enabled.
ARG TORCH="1"
# CUDA wheel tag of the PyTorch index (e.g. cu126), or 0 for CPU
ARG TORCH_CUDA="0"
RUN if [ "${TORCH}" = "1" ]; then \
      if [ "${TORCH_CUDA}" != "0" ]; then \
        uv pip install torch torchvision --index-url https://download.pytorch.org/whl/${TORCH_CUDA}; \
      else \
        uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu; \
      fi \
    fi

# ordered from least to most frequently changed so pin bumps reuse the large layers above

# TF_VERSION defaults to the tensorflow pin in requirements.txt
ARG TF_VERSION=""
ARG TF_CUDA="0"
COPY --from=pins /pins/tensorflow-version ./
RUN TF_VERSION="${TF_VERSION:-$(cat tensorflow-version)}" && \
    if [ "${TF_CUDA}" = "1" ]; then \
      uv pip install tensorflow[and-cuda]==${TF_VERSION}; \
    else \
      uv pip install tensorflow==${TF_VERSION}; \
    fi

# 26.6.0
ARG RAPIDS_VERSION=""
# cu12
ARG RAPIDS_CUDA=""

RUN if [ "${RAPIDS_VERSION}" != "" ]; then \
      uv pip install \
        cudf-${RAPIDS_CUDA}==${RAPIDS_VERSION} \
        cuml-${RAPIDS_CUDA}==${RAPIDS_VERSION} \
        dask-cudf-${RAPIDS_CUDA}==${RAPIDS_VERSION} \
        --extra-index-url https://pypi.nvidia.com; \
    fi

# ufish
COPY requirements.ufish.txt ./
# install ufish?
ARG UFISH="1"
RUN if [ "${UFISH}" = "1" ]; then uv pip install -r requirements.ufish.txt; fi

# extra optional deps
ARG DASK_ML_VERSION="2025.1.0"
RUN uv pip install dask-ml==${DASK_ML_VERSION}

# install cellpose?
ARG CELLPOSE="1"
# CELLPOSE_VERSION defaults to the cellpose pin in requirements.cellpose.txt
ARG CELLPOSE_VERSION=""
COPY --from=pins /pins/numpy-override.txt requirements.cellpose.override.txt
COPY --from=pins /pins/cellpose-version ./
RUN if [ "${CELLPOSE}" = "1" ]; then \
      uv pip install --overrides requirements.cellpose.override.txt \
        cellpose==${CELLPOSE_VERSION:-$(cat cellpose-version)}; \
    fi

# core deps last so their pins win: each uv pip install can change already installed versions.
# tensorflow is installed in a prior step, so strip it from requirements.txt.

COPY requirements.txt ./
RUN grep -v '^tensorflow' requirements.txt > requirements.no-tf.txt && \
    uv pip install -r requirements.no-tf.txt

COPY . .

# requirements.txt pins every pyproject.toml dependency, so only build and install scallops
RUN uv pip install --no-deps . && rm -rf /build

ENV AWS_RETRY_MODE=adaptive \
    AWS_MAX_ATTEMPTS=10 \
    TF_CPP_MIN_LOG_LEVEL=2 \
    PYTHONUNBUFFERED=1
