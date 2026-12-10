# Dual-environment CUDA container for viral-aai-funnel (Stage-1 + Boltz-2.2.1 + optional Chai-1 v2)
# Build (default Stage-1 + Boltz-2):
#   docker build -t viral-aai-funnel .
# Build with optional Chai-1 v2:
#   docker build --build-arg INSTALL_CHAI1=1 -t viral-aai-funnel:dual .
FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04

ARG INSTALL_CHAI1=0
ENV DEBIAN_FRONTEND=noninteractive \
    CONDA_DIR=/opt/conda \
    PATH=/opt/conda/bin:$PATH \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl ca-certificates git build-essential libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN curl -fsSL https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -o /tmp/mc.sh \
    && bash /tmp/mc.sh -b -p "$CONDA_DIR" && rm -f /tmp/mc.sh \
    && conda clean -afy

WORKDIR /app
COPY requirements/ /app/requirements/

# Stage-1 environment (Python 3.12)
RUN conda create -y -n stage1 python=3.12 && \
    /opt/conda/envs/stage1/bin/pip install --no-cache-dir -r /app/requirements/stage1.txt

# Stage-2a Boltz-2.2.1 environment (Python 3.11)
RUN conda create -y -n boltz python=3.11 && \
    /opt/conda/envs/boltz/bin/pip install --no-cache-dir -r /app/requirements/boltz.txt

# Optional Stage-2b Chai-1 v2 isolated venv (reuses boltz torch/rdkit to save image space)
RUN if [ "$INSTALL_CHAI1" = "1" ]; then \
      /opt/conda/envs/boltz/bin/python -m venv --system-site-packages /opt/venv_chai1 && \
      /opt/venv_chai1/bin/pip install --no-cache-dir --no-deps -r /app/requirements/chai1.txt; \
    fi

COPY . /app
RUN /opt/conda/envs/stage1/bin/pip install --no-cache-dir --no-deps -e /app

ENV STAGE1_PY=/opt/conda/envs/stage1/bin/python \
    BOLTZ_BIN=/opt/conda/envs/boltz/bin/boltz \
    CHAI1_PY=/opt/venv_chai1/bin/python

ENTRYPOINT ["/opt/conda/envs/stage1/bin/viral-aai-predict"]
CMD ["--help"]
