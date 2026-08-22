# src/inference/speecht5_engine.py
#
# NEW (2026-08-20) — real SpeechT5 TTS inference, in-process, unlike
# Chatterbox. Deliberately NOT a separate microservice: Chatterbox needed
# one because chatterbox-tts requires torch>=2.6.0, a real conflict with
# the main venv's torch==2.5.1 — see tts_client.py's own header. SpeechT5
# has no such conflict; it has been TRAINING successfully in the main
# venv, on torch==2.5.1, all session (Grid Search, Optuna, every real run
# in CLAUDE.md §7.12/§7.14) — the entire reason for a separate process
# never applied here. This mirrors STTEngine/LLMEngine's BaseEngine
# pattern directly instead.
#
# Every mechanism below is grounded in this project's own real, already-
# working code, not invented: model/vocoder loading and the core
# generate() call come from speecht5_trainer.py's own load_model()/
# inference() (never wired to a route before now); x-vector speaker-
# embedding extraction comes from tts_pipeline.py's own Gold-building
# step, so the embedding this engine computes matches what the model was
# actually trained to expect.

from pathlib import Path
from typing import Optional

from src.inference.base_engine import BaseEngine


class SpeechT5Engine(BaseEngine):
    """Wraps SpeechT5 for real TTS synthesis. Small enough (~145M total
    params, confirmed from this project's own training logs) to sit
    alongside STTEngine/LLMEngine in the same process without repeating
    Chatterbox's memory problems — see base_engine.py's own header for
    the STT/LLM sizing precedent this follows."""

    def __init__(
        self,
        config: dict,
        model_id: Optional[str] = None,
        adapter_path: Optional[str] = None,
        reference_audio_path: Optional[str] = None,
        device: str = "cpu",
        max_length: int = 1024,
    ):
        super().__init__(device=device)
        self.config = config
        self.model_id_override = model_id  # NEW — same override mechanism
                                            # STTEngine/LLMEngine already have;
                                            # SpeechT5 never had one until the
                                            # Inference Test feature needed it
                                            # (a tested run's own adapter_config.json
                                            # base_model_name_or_path is the real,
                                            # authoritative source, not this config's
                                            # default — see inference_test_service.py)
        self.adapter_path = adapter_path
        self.reference_audio_path = reference_audio_path
        self.max_length = max_length
        self.processor = None
        self.vocoder = None
        self._speaker_embedding = None  # computed once on first real use, cached after
        self._loaded_adapter_path = None  # tracks what's ACTUALLY resident right
                                           # now, distinct from self.adapter_path
                                           # (what's currently requested) — lets
                                           # refresh() below detect a real change

    def load(self):
        from transformers import SpeechT5ForTextToSpeech, SpeechT5Processor, SpeechT5HifiGan

        model_cfg = self.config.get("model", {})
        model_id = self.model_id_override or model_cfg.get("model_id", "microsoft/speecht5_tts")
        vocoder_id = model_cfg.get("vocoder_id", "microsoft/speecht5_hifigan")
        print(f"Loading TTS base model: {model_id} (device={self.device})", flush=True)

        self.processor = SpeechT5Processor.from_pretrained(model_id)
        model = SpeechT5ForTextToSpeech.from_pretrained(model_id)

        # FIXED (2026-08-20) — real bug found in live testing: a genuine
        # size mismatch loading the adapter (checkpoint expected a 337-row
        # embed_tokens, the freshly-loaded base model only had 81 rows).
        # Root cause: speecht5_trainer.py extends the tokenizer's
        # vocabulary with the Arabic Unicode block and resizes the
        # model's embeddings BEFORE ever applying LoRA (see that file's
        # own load_model()) — this engine skipped that step entirely,
        # loading the adapter straight onto an unextended base model.
        # Uses the exact same shared function training does
        # (extend_tokenizer_for_arabic, src/base/text_utils.py) rather
        # than reimplementing something similar — that function's own
        # docstring is explicit that training and inference MUST agree on
        # identical token ids for identical characters, or the mismatch
        # corrupts silently instead of crashing loudly the way this one
        # did.
        from src.base.text_utils import extend_tokenizer_for_arabic
        num_added = extend_tokenizer_for_arabic(self.processor.tokenizer)
        if num_added > 0:
            model.resize_token_embeddings(len(self.processor.tokenizer))
            print(f"✅ Extended tokenizer vocabulary with {num_added} Arabic character(s)", flush=True)

        if self.adapter_path and Path(self.adapter_path).exists():
            from peft import PeftModel
            print(f"Loading trained TTS adapter from {self.adapter_path}", flush=True)
            model = PeftModel.from_pretrained(model, self.adapter_path)
        elif self.adapter_path:
            print(f"⚠️ adapter_path={self.adapter_path!r} given but doesn't exist on "
                  f"disk — using the UNTRAINED base model. Check the path.", flush=True)
        else:
            print("⚠️ No adapter_path given — using the UNTRAINED base SpeechT5 model.",
                  flush=True)

        model = model.to(self.device)
        model.eval()
        self.model = model

        self.vocoder = SpeechT5HifiGan.from_pretrained(vocoder_id).to(self.device)
        self.vocoder.eval()

        self._loaded_adapter_path = self.adapter_path
        print(f"✅ SpeechT5 model ready (device={self.device})", flush=True)

    def refresh(self, adapter_path, reference_audio_path=None):
        """FIXED (2026-08-20) — part of tts_router.py's uniform TTS engine
        contract. Real bug this closes, found in live testing: routing
        (which engine to use) updated immediately on a Benchmarking
        deploy, correctly, but this engine's OWN adapter_path never did —
        it was only ever read once, at process startup, then silently
        reused forever. A genuinely new SpeechT5 deploy never actually
        took effect until a full restart, directly contradicting what
        this whole registry redesign was supposed to fix. Only forces a
        real reload when the adapter has actually changed — a same-adapter
        call stays cheap, reusing what's already resident, the same as
        before this fix."""
        if adapter_path != self._loaded_adapter_path:
            self.adapter_path = adapter_path
            if reference_audio_path is not None and reference_audio_path != self.reference_audio_path:
                self.reference_audio_path = reference_audio_path
                self._speaker_embedding = None  # a changed voice clip invalidates the cached embedding too
            self._loaded = False  # forces the next ensure_loaded() to actually call load() again
            self.load()
            self._loaded = True

    def _get_speaker_embedding(self):
        """Computed once, cached — same reference-audio concept as
        Chatterbox's own reference_audio_path (voice conditioning), but a
        genuinely different mechanism under the hood: this extracts a
        real x-vector via speechbrain, exactly the way tts_pipeline.py's
        own Gold-building step already does it (confirmed from that file's
        real source, not guessed), so the embedding used at inference
        time matches the kind of embedding the model was actually trained
        against."""
        if self._speaker_embedding is not None:
            return self._speaker_embedding

        import torch
        import librosa

        if not self.reference_audio_path or not Path(self.reference_audio_path).exists():
            raise RuntimeError(
                f"reference_audio_path={self.reference_audio_path!r} missing or not "
                f"found on disk — SpeechT5 needs a real reference clip to know which "
                f"voice to speak in, the same way Chatterbox does."
            )

        waveform, _ = librosa.load(self.reference_audio_path, sr=16000)

        # FIXED (2026-08-20), superseding an earlier, narrower attempt —
        # real evidence from two consecutive live tests: a lazy import of
        # speechbrain.integrations.k2_fsa crashed first; stubbing that one
        # module specifically fixed it, but immediately revealed a
        # SECOND, different one (speechbrain.integrations.nlp) crashing
        # the exact same way. That pattern — fix one name, the next one
        # in the same list surfaces — means this isn't really about k2 or
        # nlp specifically. speechbrain's own module-level code appears to
        # register several optional, deprecated-redirect lazy modules
        # unconditionally (the accompanying UserWarnings list at least
        # four: speechbrain.pretrained, k2_integration, wordemb,
        # lobes.models.huggingface_transformers), and something —
        # likely inspect's own introspection, given those warnings'
        # exact origin — touches ALL of them, regardless of whether the
        # actual functionality being used (plain x-vector extraction)
        # ever needs any of them.
        #
        # Real fix: patch the actual failure point — LazyModule's own
        # ensure_module(), matching CLAUDE.md's own OI-41 precedent for a
        # different LazyModule Windows bug, same class of upstream
        # fragility, same "patch the framework boundary once" response —
        # rather than keep stubbing individual names one at a time as
        # each new one surfaces. Any lazy import that fails now returns a
        # harmless empty stub instead of crashing; genuinely used
        # functionality (the actual Xvector model, its real weights)
        # isn't touched by this at all — only imports that were already
        # failing outright get a soft landing instead of a hard crash.
        import types
        from speechbrain.utils.importutils import LazyModule

        if not getattr(LazyModule, "_ooredoo_patched", False):
            _original_ensure_module = LazyModule.ensure_module

            def _safe_ensure_module(self, stacklevel):
                try:
                    return _original_ensure_module(self, stacklevel)
                except Exception as e:
                    print(f"⚠️ speechbrain optional lazy import failed ({e}) — "
                          f"using an empty stub instead. Expected for optional "
                          f"integrations (k2, certain NLP/HF backends) this "
                          f"project doesn't use.", flush=True)
                    return types.ModuleType("speechbrain_lazy_stub")

            LazyModule.ensure_module = _safe_ensure_module
            LazyModule._ooredoo_patched = True

        from speechbrain.inference.speaker import EncoderClassifier
        spk_model_name = "speechbrain/spkrec-xvect-voxceleb"
        savedir = f"/tmp/{spk_model_name.replace('/', '_')}"

        # FIXED (2026-08-20) — real crash found in live testing: [WinError
        # 1314], speechbrain's default fetching strategy tries to SYMLINK
        # files from the HF cache into savedir, which Windows refuses
        # without elevated privileges (confirmed as a known,
        # speechbrain-documented issue, not something specific to this
        # setup). local_strategy=COPY_SKIP_CACHE is the documented fix —
        # copies instead of symlinking. One honest caveat, not verified
        # against the exact installed version here: speechbrain has at
        # least one reported case of this parameter being silently
        # ignored in some versions, so this doesn't assume the first
        # attempt works — falls back to omitting savedir entirely (using
        # the HF cache directly, per speechbrain's own PR #2727) if the
        # first attempt still hits the same class of error.
        try:
            from speechbrain.utils.fetching import LocalStrategy
            speaker_model = EncoderClassifier.from_hparams(
                source=spk_model_name,
                run_opts={"device": self.device},
                savedir=savedir,
                local_strategy=LocalStrategy.COPY_SKIP_CACHE,
            )
        except (OSError, TypeError, ImportError) as e:
            print(f"⚠️ speechbrain fetch with local_strategy failed ({e}) — "
                  f"retrying without savedir, using the HF cache directly.", flush=True)
            speaker_model = EncoderClassifier.from_hparams(
                source=spk_model_name,
                run_opts={"device": self.device},
            )
        with torch.no_grad():
            embeddings = speaker_model.encode_batch(torch.tensor(waveform).unsqueeze(0))
            embeddings = torch.nn.functional.normalize(embeddings, dim=2)
            embeddings = embeddings.squeeze().cpu()

        self._speaker_embedding = embeddings.unsqueeze(0).to(self.device)
        return self._speaker_embedding

    def synthesize(self, text: str):
        """Returns (audio_array, sample_rate) — a different shape than
        tts_client.py's synthesize() (which returns raw WAV bytes
        directly from the microservice), since this generates a raw
        tensor in-process rather than proxying an already-encoded file.
        The route calling this is responsible for WAV-encoding the
        result, the same way it already trusts tts_client for the
        Chatterbox path."""
        self.ensure_loaded()
        import torch

        speaker_embeddings = self._get_speaker_embedding()
        inputs = self.processor(text=text, return_tensors="pt").to(self.device)

        with torch.no_grad():
            # max_length caps generation steps — without it a long/pathological
            # input can walk past the model's positional-encoding buffer (crashes
            # at 1877 steps) instead of just cutting off. See OPEN_TASKS_HANDOFF §1.3.
            speech = self.model.generate(
                inputs["input_ids"],
                speaker_embeddings=speaker_embeddings,
                vocoder=self.vocoder,
                max_length=self.max_length,
            )

        return speech.cpu().numpy(), 16000

    def synthesize_wav_bytes(self, text: str) -> bytes:
        """ADDED (2026-08-20) — the uniform interface
        src/inference/tts_router.py's registry expects from every TTS
        engine. WAV-encoding lives here now, not in the route calling
        this — the route shouldn't need to know each engine's own raw
        output shape (this returns a numpy array + sample rate;
        tts_client.py's own synthesize() returns bytes directly from an
        HTTP call) to use it. Each engine owns getting itself to the one
        shared shape (bytes) the registry's callers can all rely on."""
        import io
        import soundfile as sf

        audio_array, sample_rate = self.synthesize(text)
        buf = io.BytesIO()
        sf.write(buf, audio_array, sample_rate, format="WAV")
        return buf.getvalue()