# src/inference/tts_router.py
#
# NEW (2026-08-20) — resolves which TTS engine handles a given
# architecture. This is the inference-side mirror of two patterns this
# project already established elsewhere: resolve_trainer_class()
# (src/base/, training side) and resolve_tts_architecture_entry()
# (config_manager.py, config side). Same convention both already follow:
# architecture lives as a key in a table, never as a string compared in
# scattered if/elif branches. A route or caller asks "give me the engine
# for architecture X" and gets it, or a clear, fail-loud error — it never
# needs to know how many architectures exist or what any of them are
# called internally.
#
# Reusability is the actual point of this file, not a nice-to-have: this
# project's own stated purpose is a reusable framework — someone deploying
# this for a different TTS model shouldn't need to edit app.py's route
# logic at all. They register a new engine here, once, and every existing
# caller (the /api/tts/synthesize route, and anything built later) picks
# it up automatically.
#
# Every engine registered here must expose synthesize_wav_bytes(text: str)
# -> bytes — a single, uniform contract regardless of how wildly different
# the underlying engines are internally (TTSClient proxies an HTTP call
# to a separate process; SpeechT5Engine generates in-process and encodes
# its own output). The registry doesn't care how an engine gets its bytes,
# only that it can.

from typing import Dict


class TTSEngineRegistry:
    """A small, explicit registry — plain dict-backed, not decorator
    magic, matching config_manager.py's own established style
    (AVAILABLE_TARGET_MODULES, LORA_PRESETS are plain dicts, not a
    metaprogramming system)."""

    def __init__(self):
        self._engines: Dict[str, object] = {}

    def register(self, architecture: str, engine) -> None:
        self._engines[architecture] = engine

    def resolve(self, architecture: str):
        engine = self._engines.get(architecture)
        if engine is None:
            raise ValueError(
                f"No TTS engine registered for architecture={architecture!r}. "
                f"Registered architectures: {list(self._engines.keys())}. "
                f"Same fail-loud convention resolve_trainer_class() already "
                f"uses — never silently falls back to a different, wrong "
                f"architecture (that silent-fallback shape is exactly what "
                f"OI-46 was built to stop happening)."
            )
        return engine

    def default_architecture(self) -> str:
        """The safe fallback when a deployed adapter has no recorded
        architecture.json at all (every pre-fix adapter, including the
        real Kaggle Chatterbox adapter currently in use) — chatterbox,
        matching this project's real history: it existed before SpeechT5
        did, so "no record" has only ever meant "predates the recording
        mechanism", not "ambiguous which of several architectures.""" 
        return "chatterbox"