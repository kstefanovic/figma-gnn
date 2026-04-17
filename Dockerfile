FROM runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Common utilities
RUN apt-get update && apt-get install -y --no-install-recommends \
      curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Install your non-torch deps
COPY requirements.txt /app/requirements.txt
RUN python -m pip install --upgrade pip && \
    python -m pip install -r /app/requirements.txt

# Install PyG extensions + torch_geometric matching the Torch+CUDA already in the image
# (PyG docs: install torch first, then pick the right wheel index) :contentReference[oaicite:2]{index=2}
RUN set -eux; \
    python -c "import torch; print('torch=', torch.__version__, 'cuda=', torch.version.cuda, 'is_available=', torch.cuda.is_available())"; \
    TORCH_VER="$(python -c "import torch; print(torch.__version__.split('+')[0])")"; \
    CUDA_TAG="$(python -c "import torch; v=torch.version.cuda; print('cpu' if v is None else 'cu' + v.replace('.',''))")"; \
    echo "Installing PyG wheels for torch-${TORCH_VER}+${CUDA_TAG}"; \
    python -m pip install -f "https://data.pyg.org/whl/torch-${TORCH_VER}+${CUDA_TAG}.html" \
      pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv; \
    python -m pip install torch_geometric

# Copy your repo
COPY . /app

# Add entrypoint
COPY scripts/entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod +x /usr/local/bin/entrypoint.sh

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
