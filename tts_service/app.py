# tts_service/app.py
#
# NEW (§5.6, 2026-08-07) — standalone TTS microservice, deliberately
# separate from the main app, not a subprocess call into it.
#
# WHY THIS EXISTS AS ITS OWN SERVICE: chatterbox-tts needs torch>=2.6.0.
# The main app's venv is pinned to torch==2.5.1 — the exact same conflict
# that already forced venv-chatterbox to exist as a separate environment
# for TRAINING (§10 P5.0's Kaggle bug log, item 1). That conflict doesn't
# go away for inference. A subprocess-per-request into venv-chatterbox
# would dodge the version conflict but reload the entire model from
# scratch every single call — genuinely slow (the model alone took real,
# measurable seconds to load during training, §7.7), and awkward to
# containerize (two Python environments inside one process boundary).
# This runs as its own small FastAPI service instead: loads the model ONCE
# at startup, stays resident, the main app talks to it over plain HTTP —
# the same pattern any other microservice uses, and the one that actually
# maps cleanly onto separate Docker images later.
#
# RUN THIS WITH venv-chatterbox ACTIVATED, not the main venv:
#   (venv-chatterbox) python tts_service/app.py
# Needs tts_service/requirements.txt installed in venv-chatterbox first —
# see that file, it's a short, separate list from the main project's.
#
# ⚠️ Real values (adapter path, reference audio path) live in
# configs/inference_config.yaml, shared with the main app — NOT hardcoded
# here anymore. This is a separate process/venv from the main app, so it
# reads that same file independently rather than importing anything from
# the main app's code.
#
# ⚠️ model.generate()'s call shape (language_id="ar") is carried over from
# the original zero-shot baseline script's own usage (CLAUDE.md §10 P5.0),
# not independently re-confirmed via inspection this session the way
# prepare_conditionals()/text_to_tokens() were during training (§7.7). If
# generation fails or the signature has changed, that's the first thing to
# check, not a guess to keep iterating on blind.

import io
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

import yaml
from fastapi import FastAPI
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel


def _patch_alignment_stream_analyzer_repetition_check():
    """FIXED (OI-47, 2026-08-23) — a real, confirmed upstream bug in
    chatterbox-tts's own AlignmentStreamAnalyzer.step()
    (chatterbox/models/t3/inference/alignment_stream_analyzer.py), read
    directly from the installed package source, not guessed. Its own
    comment says the repetition check is for "3x same token in a row", and
    its own log message even admits "🚨 Detected 2x repetition" — but the
    actual check is `len(set(self.generated_tokens[-2:])) == 1`, which
    fires on just TWO consecutive identical tokens. Two consecutive
    identical speech tokens is a real, plausible pattern for a sustained
    vowel or a natural pause, not necessarily a hallucination loop — a
    strong candidate explanation for early generation cutoffs seen on real
    adapters (§7.16, 477/1000 steps).

    Full method copied verbatim from the installed package with ONE line
    changed (`[-2:]` -> `[-3:]`, matching what the method's own comment and
    log message already claim it does) rather than a smaller surgical
    patch — Python can't monkeypatch a single expression inside an existing
    method, only replace the whole method. Real, deliberate tradeoff: if
    upstream changes this method's other logic later, this patched copy
    goes stale silently. Safe to remove once chatterbox-tts fixes this
    upstream — check their changelog first (same convention as OI-41's
    speechbrain patch in tts_pipeline.py).

    REAL GENERATION TESTING DONE before trusting this (not just read-and-
    assume): a real adapter's real output was compared before/after this
    patch — see CLAUDE.md §7.26 for the actual comparison and what it did
    and didn't prove."""
    from chatterbox.models.t3.inference.alignment_stream_analyzer import AlignmentStreamAnalyzer
    import torch as _torch

    def _patched_step(self, logits, next_token=None):
        aligned_attn = _torch.stack(self.last_aligned_attns).mean(dim=0)
        i, j = self.text_tokens_slice
        if self.curr_frame_pos == 0:
            A_chunk = aligned_attn[j:, i:j].clone().cpu()
        else:
            A_chunk = aligned_attn[:, i:j].clone().cpu()

        A_chunk[:, self.curr_frame_pos + 1:] = 0
        self.alignment = _torch.cat((self.alignment, A_chunk), dim=0)

        A = self.alignment
        T, S = A.shape

        cur_text_posn = A_chunk[-1].argmax()
        discontinuity = not (-4 < cur_text_posn - self.text_position < 7)
        if not discontinuity:
            self.text_position = cur_text_posn

        false_start = (not self.started) and (A[-2:, -2:].max() > 0.1 or A[:, :4].max() < 0.5)
        self.started = not false_start
        if self.started and self.started_at is None:
            self.started_at = T

        self.complete = self.complete or self.text_position >= S - 3
        if self.complete and self.completed_at is None:
            self.completed_at = T

        last_text_token_duration = A[15:, -3:].sum()  # noqa: F841 — unused upstream too
        long_tail = self.complete and (A[self.completed_at:, -3:].sum(dim=0).max() >= 5)
        alignment_repetition = self.complete and (A[self.completed_at:, :-5].max(dim=1).values.sum() > 5)

        if next_token is not None:
            token_id = (
                next_token.item() if isinstance(next_token, _torch.Tensor) and next_token.numel() == 1
                else next_token.view(-1)[0].item() if isinstance(next_token, _torch.Tensor)
                else next_token
            )
            self.generated_tokens.append(token_id)
            if len(self.generated_tokens) > 8:
                self.generated_tokens = self.generated_tokens[-8:]

        # FIXED: [-3:] not [-2:] -- matches this check's own stated intent
        # ("3x same token in a row") and its own log message ("2x
        # repetition" was the upstream bug, not the intent).
        token_repetition = (
            len(self.generated_tokens) >= 3 and
            len(set(self.generated_tokens[-3:])) == 1
        )

        if token_repetition:
            repeated_token = self.generated_tokens[-1]
            logging.getLogger("chatterbox.models.t3.inference.alignment_stream_analyzer").warning(
                f"Detected 3x repetition of token {repeated_token}"
            )

        if cur_text_posn < S - 3 and S > 5:
            logits[..., self.eos_idx] = -2 ** 15

        if long_tail or alignment_repetition or token_repetition:
            logits = -(2 ** 15) * _torch.ones_like(logits)
            logits[..., self.eos_idx] = 2 ** 15

        self.curr_frame_pos += 1
        return logits

    AlignmentStreamAnalyzer.step = _patched_step


_patch_alignment_stream_analyzer_repetition_check()


def _load_inference_config():
    """Anchored to this file's own location, not the working directory the
    process happens to be started from — the exact class of bug that just
    caused a real, confirmed 404 in the main app (an unanchored relative
    path). tts_service/ and configs/ are siblings under the project root,
    so parent.parent from this file's own resolved location reaches it
    correctly regardless of CWD."""
    config_path = Path(__file__).resolve().parent.parent / "configs" / "inference_config.yaml"
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


_inference_config = _load_inference_config()
_tts_inference_cfg = _inference_config.get("tts", {})

TTS_ADAPTER_PATH = _tts_inference_cfg.get("adapter_path")
TTS_REFERENCE_AUDIO_PATH = _tts_inference_cfg.get("reference_audio_path")

_model = None


def _build_chatterbox_instance(adapter_path, reference_audio_path):
    """NEW (Inference Test feature) — the actual model-building sequence
    (base model → architecture check → LoRA apply → voice conditioning),
    extracted out of _ensure_loaded() and parameterized instead of reading
    the module-level TTS_ADAPTER_PATH/TTS_REFERENCE_AUDIO_PATH constants
    directly. Two callers: _ensure_loaded() below, building the ONE resident
    _model singleton at startup (unchanged behavior); POST /test further
    down, building a THROWAWAY instance from an arbitrary adapter_path for
    one inference-test call, discarded right after. Same logic, one place —
    this project's own "shared logic must not be duplicated" rule, applied
    to what used to be inlined only inside _ensure_loaded()."""
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS

    device = "cpu"  # confirmed constraint, not a guess: this doesn't fit
                     # the local GPU even for pure inference (the original
                     # zero-shot test's own finding, CLAUDE.md §10 P5.0).
                     # Slower than GPU would be, but the only option that
                     # actually works on this hardware.
    print(f"Loading Chatterbox base model (device={device})...", flush=True)
    model = ChatterboxMultilingualTTS.from_pretrained(device=device)

    # "t3" confirmed as the real attribute name via direct inspection
    # during training (§7.7) — not a guess here.
    if adapter_path and Path(adapter_path).exists():
        # FIXED (OI-46, 2026-08-20): checks the adapter's own recorded
        # architecture (written by *_trainer.py's save_model() — see
        # speecht5_trainer.py, chatterbox_trainer.py) BEFORE loading —
        # refuses loudly on a CONFIRMED mismatch instead of the silent
        # "missing adapter keys" warning + untrained-sounding audio this
        # bug was originally found from. Deliberately does NOT require
        # the file to exist: older adapters saved before this fix
        # existed — including the real, hard-won Kaggle Chatterbox
        # adapter this service actually uses — never wrote one, and
        # treating "missing" the same as "confirmed wrong" would break
        # something that already works correctly. Only a real, confirmed
        # mismatch refuses; an absent record just can't be checked, and
        # says so instead of guessing either way.
        arch_file = Path(adapter_path) / "architecture.json"
        if arch_file.exists():
            import json
            with open(arch_file, encoding="utf-8") as f:
                recorded_arch = json.load(f).get("architecture")
            if recorded_arch != "chatterbox":
                raise RuntimeError(
                    f"Refusing to load {adapter_path!r} — its own recorded "
                    f"architecture is {recorded_arch!r}, not 'chatterbox'. This "
                    f"service only serves Chatterbox T3 adapters. Loading it "
                    f"anyway would silently produce untrained-sounding audio "
                    f"(OI-46) — deploy a Chatterbox run instead, or point "
                    f"tts.adapter_path at a real Chatterbox adapter."
                )
        else:
            print(f"⚠️ {adapter_path!r} has no architecture.json — can't "
                  f"confirm it's actually a Chatterbox adapter (older adapters, "
                  f"saved before this check existed, won't have one). If audio "
                  f"sounds untrained after this loads, this is the first thing "
                  f"to check.", flush=True)

        from peft import PeftModel
        print(f"Loading trained TTS adapter from {adapter_path}", flush=True)
        model.t3 = PeftModel.from_pretrained(model.t3, adapter_path)
    else:
        print(f"⚠️ adapter_path={adapter_path!r} missing or not found on "
              f"disk — using the UNTRAINED base Chatterbox model.", flush=True)

    if reference_audio_path and Path(reference_audio_path).exists():
        print(f"Building voice conditioning from {reference_audio_path}", flush=True)
        model.prepare_conditionals(reference_audio_path, exaggeration=0.5)
    else:
        print(f"⚠️ reference_audio_path={reference_audio_path!r} missing "
              f"or not found — generation will fail until this is set "
              f"to a real local audio clip.", flush=True)

    return model


def _ensure_loaded():
    """Loads once, on first call. Deliberately NOT lazy-per-request like
    STTEngine/LLMEngine's ensure_loaded() pattern in spirit is — but here
    it's called eagerly at startup (see lifespan() below), not on first
    request, so the service is already fast by the time anything real
    hits it, not just from the second request onward."""
    global _model
    if _model is not None:
        return
    _model = _build_chatterbox_instance(TTS_ADAPTER_PATH, TTS_REFERENCE_AUDIO_PATH)
    print("✅ TTS service ready", flush=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # CHANGED (2026-08-07): was @app.on_event("startup") — deprecated in
    # current FastAPI in favor of this lifespan pattern. Switched
    # proactively, not reactively: fastapi is now unpinned in
    # requirements.txt (see that file's own header for why), so it'll
    # likely resolve to a much newer version than before, and on_event
    # risks being removed outright in a version we haven't tested against.
    _ensure_loaded()  # startup
    yield
    # (no shutdown cleanup needed)


app = FastAPI(title="Ooredoo TTS Service", lifespan=lifespan)


class SynthesizeRequest(BaseModel):
    text: str


class TestSynthesizeRequest(BaseModel):
    text: str
    adapter_path: str
    reference_audio_path: str | None = None


@app.post("/test")
async def test_synthesize(request: TestSynthesizeRequest):
    """NEW — backs the Inference Test feature for Chatterbox-architecture
    runs (backend/app.py's POST /api/inference-test/tts/{run_id}, via
    TTSClient.test_synthesize()). Builds a THROWAWAY instance from an
    ARBITRARY adapter_path via _build_chatterbox_instance() — the same
    function _ensure_loaded() uses for the resident _model — but never
    reads or writes _model, TTS_ADAPTER_PATH, or TTS_REFERENCE_AUDIO_PATH.
    The Voice Chatbot's own /synthesize path is completely unaffected by
    calling this."""
    reference_audio_path = request.reference_audio_path or TTS_REFERENCE_AUDIO_PATH
    if not reference_audio_path or not Path(reference_audio_path).exists():
        return JSONResponse(status_code=400, content={
            "status": "error",
            "message": "No reference_audio_path available for this test — pass one "
                       "explicitly or set tts.reference_audio_path in "
                       "configs/inference_config.yaml.",
        })

    test_model = None
    try:
        test_model = _build_chatterbox_instance(request.adapter_path, reference_audio_path)
        import soundfile as sf
        wav = test_model.generate(request.text, language_id="ar")
        wav_np = wav.detach().cpu().numpy() if hasattr(wav, "detach") else wav

        buf = io.BytesIO()
        sf.write(buf, wav_np.squeeze(), test_model.sr, format="WAV")
        buf.seek(0)
        return StreamingResponse(buf, media_type="audio/wav")
    except Exception as e:
        return JSONResponse(status_code=500, content={"status": "error", "message": str(e)})
    finally:
        if test_model is not None:
            del test_model
        import gc
        gc.collect()


@app.post("/synthesize")
async def synthesize(request: SynthesizeRequest):
    _ensure_loaded()  # no-ops if startup already handled it; a real guard if not

    if not TTS_REFERENCE_AUDIO_PATH or not Path(TTS_REFERENCE_AUDIO_PATH).exists():
        return JSONResponse(status_code=500, content={
            "status": "error",
            "message": "TTS_REFERENCE_AUDIO_PATH isn't set to a real file — "
                       "see this service's own startup warnings.",
        })

    try:
        import soundfile as sf
        wav = _model.generate(request.text, language_id="ar")
        wav_np = wav.detach().cpu().numpy() if hasattr(wav, "detach") else wav

        buf = io.BytesIO()
        sf.write(buf, wav_np.squeeze(), _model.sr, format="WAV")
        buf.seek(0)
        return StreamingResponse(buf, media_type="audio/wav")
    except Exception as e:
        return JSONResponse(status_code=500, content={"status": "error", "message": str(e)})


@app.get("/health")
async def health():
    return {"status": "ok", "model_loaded": _model is not None}


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("TTS_SERVICE_PORT", 8001))
    uvicorn.run(app, host="0.0.0.0", port=port)