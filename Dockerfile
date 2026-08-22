# Ooredoo AI Framework — main app image (backend/app.py)
#
# Runs the FastAPI web app: Data Pipeline, LoRA & Quantization, Active
# Training, Benchmarking, Inference Test, Voice Chatbot, Executive Overview,
# User Management. Does NOT include Chatterbox TTS synthesis — that's a
# separate microservice (see tts_service/Dockerfile) on a deliberately
# different torch version, same split README.md documents for the two local
# venvs. This image mirrors the main venv, not venv-chatterbox.
#
# GPU access: this image does not bundle CUDA itself — the pip-installed
# torch wheel (cu121 build) already bundles the CUDA/cuDNN runtime libraries
# it needs. Run the container with GPU passthrough (`docker run --gpus all`,
# or docker-compose's `deploy.resources.reservations.devices`) and a host
# with matching NVIDIA drivers + the NVIDIA Container Toolkit installed —
# without both, torch.cuda.is_available() will correctly report False and
# every engine/trainer falls back to CPU (slow, but not a crash).

FROM python:3.11-slim

# ffmpeg: needed by librosa/soundfile for some audio formats (STT/TTS
# pipelines already depend on both at runtime, see requirements.txt).
# build-essential: some ML packages resolve to a source build rather than a
# prebuilt wheel depending on platform/arch — cheap insurance, removed after
# use isn't worth the complexity here since this is a training/dev image,
# not a minimal production slug.
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# PyTorch first, from its own index — matches README.md's own documented
# install order, NOT requirements.txt (which deliberately excludes torch,
# see that file's own header for why: pip would otherwise silently resolve
# a CPU-only build instead of the working cu121 GPU one).
RUN pip install --no-cache-dir torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 \
    --index-url https://download.pytorch.org/whl/cu121

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY backend/ backend/
COPY src/ src/
COPY frontend/ frontend/
COPY configs/ configs/
COPY data/ data/

# users_db.json, outputs/, mlruns/ are deliberately NOT copied — real
# credentials and generated artifacts belong in mounted volumes
# (docker-compose.yml), not baked into the image. backend/app.py's own
# load_db() creates one with a default directeur@ooredoo.tn / "admin"
# account if none exists yet — change that password via the app's own
# User Management page immediately after first boot.

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/api/health').status==200 else 1)"

CMD ["python", "backend/app.py"]
