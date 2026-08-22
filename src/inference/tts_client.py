# src/inference/tts_client.py
#
# NEW (§5.6, 2026-08-07) — thin HTTP client for the standalone TTS
# microservice (tts_service/app.py). Deliberately NOT a BaseEngine
# subclass, unlike STTEngine/LLMEngine: those load and run a model
# directly in this process; this doesn't load anything at all — it just
# makes HTTP calls to a separate service that does. Genuinely different
# job (proxy a request vs. own a model's lifecycle), so it doesn't inherit
# BaseEngine's "load a local model" contract — see base_engine.py's own
# header for the same reasoning applied to why it isn't built on
# BaseTrainer either.
#
# WHY A SEPARATE SERVICE INSTEAD OF LOADING CHATTERBOX HERE: chatterbox-tts
# needs torch>=2.6.0; this project's main venv is pinned to torch==2.5.1 —
# the same conflict that already forced venv-chatterbox to exist for
# training (§10 P5.0). tts_service/app.py runs in venv-chatterbox, loads
# the model once at its own startup, stays resident — this client just
# talks to it over plain HTTP, no subprocess, no shared environment.

import os

import requests


class TTSClient:
    def __init__(self, service_url: str = None):
        # Env var, not hardcoded — so pointing this at a different host
        # later (a docker-compose network, a separate machine) is a config
        # change, not a code change.
        self.service_url = service_url or os.environ.get("TTS_SERVICE_URL", "http://localhost:8001")

    def synthesize(self, text: str, timeout: float = 900.0) -> bytes:
        """Returns raw WAV audio bytes. CHANGED (2026-08-08, third time):
        was 600s. A real request still timed out at exactly 600s — but the
        TTS service's own log showed that specific generation finishing in
        573s, UNDER the timeout. Most likely explanation: the service
        processes one request at a time and never cancels abandoned ones,
        so a real backlog from earlier testing likely made this request
        wait in queue before generation even started, not that generation
        itself was too slow. 900s gives real margin above the worst
        generation-only time measured (573s) plus some queue tolerance —
        but restarting the service to clear any backlog before testing
        again matters at least as much as this number does."""
        try:
            response = requests.post(
                f"{self.service_url}/synthesize",
                json={"text": text},
                timeout=timeout,
            )
        except requests.exceptions.ConnectionError as e:
            raise RuntimeError(
                f"Could not reach the TTS service at {self.service_url} — is "
                f"tts_service/app.py actually running, in venv-chatterbox, on "
                f"the right port? {e}"
            ) from e
        except requests.exceptions.Timeout as e:
            raise RuntimeError(
                f"TTS service at {self.service_url} didn't respond within "
                f"{timeout}s — possibly still loading the model on first "
                f"request if it wasn't already warm. {e}"
            ) from e

        if response.status_code != 200:
            raise RuntimeError(f"TTS service returned an error: {response.text}")

        return response.content

    def synthesize_wav_bytes(self, text: str) -> bytes:
        """ADDED (2026-08-20) — the uniform interface
        src/inference/tts_router.py's registry expects from every TTS
        engine, regardless of how different they are internally. A thin
        alias, not a rewrite: synthesize() already returns raw WAV bytes,
        so there's nothing to change here, just a name every registered
        engine shares."""
        return self.synthesize(text)

    def test_synthesize(self, adapter_path: str, text: str,
                         reference_audio_path: str = None, timeout: float = 900.0) -> bytes:
        """NEW (Inference Test feature) — calls tts_service's POST /test,
        which builds a THROWAWAY Chatterbox instance from an ARBITRARY
        adapter_path and discards it afterward. Never touches the resident
        _model the Voice Chatbot's own synthesize()/synthesize_wav_bytes()
        calls use — this is a genuinely separate remote endpoint, not a
        parameterized version of synthesize() above. Same connection-error/
        timeout handling as synthesize(), since it's the same kind of
        potentially-slow, CPU-only remote call."""
        try:
            response = requests.post(
                f"{self.service_url}/test",
                json={"text": text, "adapter_path": adapter_path,
                      "reference_audio_path": reference_audio_path},
                timeout=timeout,
            )
        except requests.exceptions.ConnectionError as e:
            raise RuntimeError(
                f"Could not reach the TTS service at {self.service_url} for a "
                f"test run — is tts_service/app.py running, in venv-chatterbox, "
                f"on the right port? {e}"
            ) from e
        except requests.exceptions.Timeout as e:
            raise RuntimeError(
                f"TTS service test run at {self.service_url} didn't respond "
                f"within {timeout}s. {e}"
            ) from e

        if response.status_code != 200:
            raise RuntimeError(f"TTS service test run returned an error: {response.text}")

        return response.content

    def refresh(self, adapter_path, reference_audio_path=None) -> None:
        """Part of tts_router.py's uniform TTS engine contract — a
        deliberate no-op here. tts_service (a separate process, its own
        venv) owns its own adapter/reference-audio state independently,
        reading configs/inference_config.yaml on its own startup — this
        client genuinely has nothing to refresh. Exists so the route
        calling this can call refresh() unconditionally on whatever
        engine the registry resolved to, without needing to know or care
        which specific engine it got back."""
        pass

    def health_check(self) -> bool:
        """Cheap way for the main app to check if the TTS service is even
        reachable before attempting a real (slow) synthesis call."""
        try:
            response = requests.get(f"{self.service_url}/health", timeout=5.0)
            return response.status_code == 200
        except requests.exceptions.RequestException:
            return False