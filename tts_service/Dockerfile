# Ooredoo AI Framework — TTS microservice image (tts_service/app.py)
#
# Standalone Chatterbox synthesis service, deliberately separate from the
# main app image — needs torch>=2.6.0, a real, hard version conflict with
# the main app's torch==2.5.1 (README.md's "Two environments" section, same
# reason venv-chatterbox exists locally). Build context for this Dockerfile
# is the REPO ROOT, not tts_service/ — it needs both tts_service/ and src/
# (tts_service/app.py imports from src/base and src/trainers). Build with:
#   docker build -f tts_service/Dockerfile -t ooredoo-tts-service .
#
# Install order below is NOT arbitrary — it's the exact 4-step sequence
# requirements-chatterbox-kaggle.txt's own header documents and proves
# necessary, adapted for a service that (unlike the Kaggle training script)
# genuinely needs fastapi/uvicorn. Skipping or reordering any step
# reproduces a real, already-diagnosed conflict.

FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 1) torch==2.6.0 + a torchvision/torchaudio build from the SAME minor line
#    — a mismatched torchvision crashes transformers the moment it touches
#    anything vision-related, even for pure audio work (confirmed on Kaggle,
#    see requirements-chatterbox-kaggle.txt's own header).
RUN pip install --no-cache-dir torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 \
    --index-url https://download.pytorch.org/whl/cu124

# 2) torchao removed — real, unsolvable conflict between chatterbox-tts's
#    own transformers==5.2.0 preference and torchao's torch>=2.11.0 floor.
#    use_4bit is never true for Chatterbox in this project, so torchao's
#    quantization features are never actually used.
RUN pip uninstall -y torchao || true

# 3) chatterbox-tts and everything else this service needs. This WILL bump
#    transformers to 5.2.0 as a side effect (chatterbox-tts's own declared
#    preference) — expected, corrected by step 4.
COPY tts_service/requirements-docker.txt tts_service/requirements-docker.txt
RUN pip install --no-cache-dir -r tts_service/requirements-docker.txt

# 4) transformers pinned back down — chatterbox-tts's T3 model only imports
#    long-stable classes (LlamaModel, LlamaConfig, GPT2Config, GPT2Model)
#    present well before 4.44.2; kept in sync with the main app's own pin
#    deliberately. Listing this directly alongside chatterbox-tts==0.1.7 in
#    one requirements file makes pip's resolver refuse the install outright
#    (confirmed ResolutionImpossible) — has to be a separate step.
RUN pip install --no-cache-dir transformers==4.44.2

COPY src/ src/
COPY tts_service/ tts_service/
COPY configs/ configs/

EXPOSE 8001

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8001/health').status==200 else 1)"

CMD ["python", "tts_service/app.py"]
