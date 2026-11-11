# Thin runtime for kit-less Isaac Lab 3.0 (Newton) on ASU Sol.
# Sol runs Rocky 8 (glibc 2.28); usd-exchange needs glibc >= 2.34 and omniverseclient >= 2.35.
# This image only provides a newer glibc + system libs. Python, the uv venv and all code live on /scratch
# and are bind-mounted; the NVIDIA driver comes from the host via `apptainer exec --nv`.
FROM ubuntu:24.04
ENV DEBIAN_FRONTEND=noninteractive LANG=C.UTF-8
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl git git-lfs build-essential cmake ninja-build pkg-config \
        libgl1 libegl1 libglu1-mesa libglib2.0-0 libsm6 libxext6 libxrender1 libx11-6 libxcursor1 \
        libxi6 libxinerama1 libxrandr2 libxkbcommon0 libxt6 libusb-1.0-0 libgomp1 ffmpeg \
        python3.12-dev \
    && rm -rf /var/lib/apt/lists/*
