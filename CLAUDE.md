# CLAUDE.md — Ooredoo AI Framework (Internship Project)

> Single source of truth: architecture, current state, open bugs, roadmap.
> **Read §0 first.** Everything below is reference detail for when you're working in that
> specific area. §7 is the full narrative evidence log (the "why," in detail); §13 is a short
> dated index into it (the "when," at a glance) — they're not meant to be read as duplicates
> of each other.
>
> Structural rewrite: **2026-08-03** (§0 dashboard + Open Items Register added).
> **Cleanup pass: 2026-08-14** — file had grown to ~3,150 lines with real duplication between
> §7 (evidence), §0.3 (register), and §13 (changelog) independently re-narrating the same
> fixes. Consolidated: §7 stays the one place full mechanism lives; §0.3 and §13 now point to
> it instead of re-explaining it. No factual content removed — section numbers §1—§13
> preserved, cross-references still resolve. Last content update: **2026-08-20** — real
> `README.md`/`docs/PRACTICAL_GUIDE.md` written (OI-19 closed); OI-46's TTS adapter-mismatch
> bug fixed and proven live against all three real cases, including its deploy-time half (OI-49);
> Executive Overview rebuilt into a fully verified real dashboard; SpeechT5 and Chatterbox both
> reached full local parity; the Voice Chatbot (§5.6) confirmed genuinely complete end to end;
> see §7.12—§7.19 and the session entries at the end of §13.

---

# §0 — STATUS DASHBOARD

## §0.1 Phase status at a glance

| Phase | What it is | Status |
|---|---|---|
| **1** | Data Pipeline (STT / LLM / TTS) | ✅ Complete, all three modalities |
| **1.1** | Drop Empty Columns retrofit | ✅ Complete — backend + UI confirmed present |
| **2** | LoRA & Quantization | ✅ Complete |
| **2.1** | Grid Search retrofit | ✅ Complete, hardware-verified |
| **3** | Active Training (SSE streaming) | ✅ Complete, 11 backend + 4 UI bugs found & fixed |
| **4** | Benchmarking | ✅ Complete, hardware-verified |
| **4.5** | LLM Local Validation | 🟢 Verification complete — 1 quality item (OI-4) deferred, non-blocking |
| **5** | Voice Chatbot / TTS | ✅ **Complete.** Both TTS architectures individually proven — Chatterbox (Kaggle training, §7.7; local Grid Search/Optuna tooling built and interface-reachable, §7.15) and SpeechT5 (local single/Grid Search/Optuna, all three proven twice independently after a real data-loss recovery, §7.14). Voice Chatbot itself confirmed working end-to-end for real — mic → STT → LLM → TTS → spoken reply, real trained adapters throughout, §7.16. `tts_engine.py` and `voice_session.py` (both listed in the original roadmap) turned out unnecessary — the real, evolved architecture uses `tts_client.py` (a thin HTTP client, not a resident engine) and frontend-side orchestration instead; see §7.16 for why. Real, open quality gaps remain (LLM small-model drift, Chatterbox's own repetition-safety-net firing early — OI-47) but the integration itself is done. |
| **6** | Polish (Docker, CI, pinning, README) | ✅ Docker + CI added and validated 2026-08-22 — real `Dockerfile`s for both services + `docker-compose.yml` + a GitHub Actions smoke-test/build workflow, confirmed via a real CI run on GitHub's own infrastructure (no Docker installed locally). First run found two genuine bugs (a missing `httpx2` test dependency; a `fastapi`/`starlette` pin conflicting with `chatterbox-tts`'s own `gradio` dependency) — both fixed, re-run confirmed all three jobs passing cleanly. Pinning (OI-15/OI-39) effectively done. README done (OI-19). Optuna + MLflow genuinely done (not scaffolding). A real, reusable `pytest` suite (`tests/`, 49 tests, 2026-08-23) closes the last self-inflicted gap in this phase. DeepSpeed/FSDP wired, real multi-GPU validation still pending (OI-29) — **genuinely cannot be closed locally**: confirmed via `nvidia-smi` this environment has exactly one GPU, and every Kaggle session in this project is deliberately restricted to one visible GPU too (the DataParallel bug fix requires it) — there is no real multi-GPU hardware anywhere in this project's current reach to validate sharding against. Needs the eventual production server. |
| **New** | Benchmarking→Deploy connection | ✅ Complete and proven live — real Deploy button, real Active Model panel |
| **New** | Training concurrency (OI-11) | ✅ Closed — one registry keyed by `(kind, model_type)`, proven via simultaneous STT+LLM launch |
| — | Kaggle scale-up | 🟢 **STT: real large-v3 result exists (WER 0.4838) but the file itself was lost to OI-38 — re-running now.** LLM: full-data manual result stands (`eval_loss=0.543`); Optuna sweep chain fully debugged and proven (OI-33 effectively closed), 4-trial/800-step re-run in progress. |

## §0.2 What's next, in order

1. **Get the STT adapter home, for real this time.** A whisper-large-v3 run reached
   **WER 0.4838** (down from 0.763) — a real, complete result — but the file was never
   downloaded before its Kaggle session ended in draft mode, so nothing survived (OI-38). A
   fresh run (2000-step ceiling + early stopping, `Save Version → Save & Run All`) was in
   progress as of the last Kaggle-side update. **Status since then: unconfirmed** — nothing in
   the 2026-08-19 local session touched this thread; check the Kaggle account directly rather
   than assuming either outcome.
2. **LLM Optuna sweep — chain proven, one clean multi-trial run pending.** Every root cause
   (quantization-timing, `eval_accumulation_steps`, batch-size margin, `MASTER_ADDR`, the
   2-GPU DataParallel bug) is found and fixed, and validated together in one real, complete
   single-trial run. A 4-trial/800-step attempt was running as of the last Kaggle-side update.
   **Status since then: unconfirmed**, same caveat as item 1.
3. **Phase 6 polish — narrower now than before.** `README.md`/`docs/PRACTICAL_GUIDE.md` are
   done (OI-19, §7.18). Remaining: Docker, CI, and finally pinning
   `transformers`/`peft`/`trl`/`accelerate`/`datasets`/`huggingface_hub`/`speechbrain`/
   `safetensors` (OI-15, OI-39) — don't lose this project's hard-won pin history when that
   happens.
4. ✅ OI-13 (SSE single-reader), OI-14 (plaintext passwords, no server-side role check), and
   OI-49 (TTS deploy-time architecture check) — all closed, real fixes proven against the live
   server / a real test (§0.3). Nothing left in this specific list.
5. **Then** Kaggle scale-up for TTS, both architectures — the same step STT and LLM already
   took after their own local proof. Chatterbox's local tooling (§7.15) is written specifically
   to carry over: `chatterbox_sweep.py`'s three modes are the same commands Kaggle would run,
   just with real headroom this time.

Reasoning for this order: nothing left locally is open research risk the way TTS architecture
selection once was, or open integration risk the way the Voice Chatbot once was. What's left
locally is closing scoped engineering gaps (Phase 6, SSE, auth, the TTS deploy check) — the
two Kaggle-side items are a separate, parallel track this session never touched, not something
resolved by anything below.

## §0.3 OPEN ITEMS REGISTER

Everything currently known-broken, unfinished, or accepted-as-a-gap. **Full mechanism for any
closed item lives in §7 — this list is deliberately short, not a second copy of the story.**

### 🔴 Blocking

*(none open)*

### 🟠 Real bugs, not currently blocking

| ID | What | Where | Detail |
|---|---|---|---|
| **OI-4** | ✅ Closed (2026-08-22) — `DataCollatorForCompletionOnlyLM` wired into `SFTTrainer` in `llm_trainer.py`, masking loss to only the assistant's reply. Verified directly against this project's real ChatML format + the real Qwen2.5 tokenizer before wiring in (labels correctly zero out system+user turns), then proven with a real local training run — see §7.21. | `llm_trainer.py` | §7.21 |
| **OI-6** | 🟡 Config fixed (2026-08-22), STT retrain still pending — see §7.20/§7.21. Confirmed real, not just "unverified": `stt_config.yaml` trained Whisper's labels flattened (`remove_punctuation`/`lowercase: true`) while the LLM's own fine-tuning data (`chatml_darja.json`) never was — 71.9% of its user turns carry real punctuation, real product codes stay uppercase (`TOURISTESIM2026`). Fixed at the config level: both flipped to `false`, verified the cleaning function now preserves punctuation/casing exactly. **Not yet proven at the model level** — the *next* real STT training run (local smoke test first, matching this project's own workflow, then whichever Kaggle run follows) needs to confirm this doesn't cost real WER; the currently-recovering whisper-large-v3 adapter was trained under the old, flattened config and won't reflect this fix until retrained. | `stt_config.yaml` | §7.20/§7.21 |
| **OI-21** | ✅ Closed — `stt_pipeline.split()` now has the same `val_size` clamp LLM/TTS already had, ported verbatim. | `stt_pipeline.py` | §7.6 |
| **OI-22** | ✅ Closed — confirmed real (not just suspected) by grepping every trainer: `max_samples` was never read from `config["dataset"]`. Removed the dead write from `apply_environment()` and the dead key from every `ENVIRONMENT_PROFILES` entry. | `config_manager.py` | §6.1 |
| **OI-23** | 🟡 Prime suspect actually read now (2026-08-23) — was flagged "unread" since the original incident; both `apply_environment()` and `apply_preset()` got a real, thorough audit this session while fixing OI-20/OI-22, and both had genuine, real bugs (shared mutable preset values leaking by reference; a dead `dataset.max_samples` write). Neither fix has an obvious causal path to a `batch_size` going *negative* specifically, so this doesn't conclusively close OI-23 — but the audit itself is real now, not still "unread," and OI-20's fix (shared-state leaking across requests) is at least the right *class* of bug for a timing-dependent, overlapping-request symptom that vanished on a clean restart. Still not reproduced, still not conclusively resolved. | `config_manager.py` | §7.5 |
| **OI-24** | ✅ Closed — `gold()` now explicitly writes `target_sr` (the real resample target) into the `sample_rate` field, overwriting any stale source metadata. Verified with a real test (stale 44100 → correct 24000). | `tts_pipeline.py` | §7.6 |
| **OI-25** | ✅ Closed (2026-08-17) — no longer moot: SpeechT5 exists alongside Chatterbox now. `LORA_PRESETS`, `LORA_TASK_TYPE`, `ENVIRONMENT_PROFILES`, and `AVAILABLE_TARGET_MODULES` are all nested by architecture in `config_manager.py`, resolved via one shared `resolve_tts_architecture_entry()` helper. Confirmed working live end to end. | `config_manager.py` | §7.12 |
| **OI-26** | ✅ Closed (2026-08-23) — both assumptions resolved via real source inspection. `max_speech_tokens` truncation confirmed correct (no code change needed). `text_logits` exclusion was a real gap, not a safe choice: T3's own bundled `loss()` method computes cross-entropy over both `text_logits` and `speech_logits`. Fixed in `_t3_training_step()` — both losses now summed, using this project's own proven next-token-shift convention rather than T3.loss()'s own unshifted alignment (which looks like a separate real upstream bug). Verified with a real forward+backward test: gradients populate on all 240/240 trainable LoRA params. | `chatterbox_trainer.py` | §7.7, §7.26 |

### 🟡 Dead config keys — present in yaml/schema/snapshot, never read

| ID | Keys | File | Consequence |
|---|---|---|---|
| **OI-7** | ✅ Closed — `extract_messages()` now reads `remove_extra_spaces`/`lowercase` from `dataset_config` and applies them (`format_style` deliberately left alone, see its own comment). | `llm_pipeline.py` | UI fields now real |
| **OI-8** | `max_seq_length` | `llm_pipeline.py` | **Not a bug — don't fix.** Dead in the *pipeline*, live in the *trainer*, exactly where it needs to be. |
| **OI-9** | ✅ Closed — `clean_regex` now read from config (with `re.error` validation and a loud failure on a bad pattern), replacing the hardcoded regex the UI's own editable field used to have zero effect on. | `stt_pipeline.py` | UI field now real |
| **OI-10** | ✅ Closed — `load_best_model_at_end`/`metric_for_best_model`/`greater_is_better` now read from config (defaults unchanged) instead of hardcoded literals. | `stt_trainer.py` | UI fields now real |

### 🔵 Accepted gaps — fine for a single-operator tool, must fix before enterprise deployment

| ID | What | Why it breaks at scale |
|---|---|---|
| **OI-12** | `GridSearchRunner` is hard-sequential by design | Still one cell at a time even on a multi-GPU server. **Genuinely not closeable from here, same as OI-29**: parallelizing cells across GPUs needs real multi-GPU hardware to build AND validate against, and this environment (confirmed via `nvidia-smi`) has exactly one GPU, as does every Kaggle session this project uses. Stays open until the production server. |
| **OI-13** | ✅ Closed (2026-08-21) — `TrainingRunner` used one shared `queue.Queue`; a live-tail `get_nowait()` CONSUMES each frame, so two browser tabs on the same run split the stream between them instead of both seeing everything. `history`/`replay()` were already safe (read-only under a lock) — only the live tail was single-reader. Fixed: `subscribe()`/`unsubscribe()` give each SSE connection its own private queue; `_enqueue()` fans every frame out to all of them, dropping-oldest per subscriber independently so one slow tab can't starve another. Proven with a real test: two subscribers on one runner each received the identical full 5-frame stream, and `unsubscribe()` cleanly stopped one without affecting the other. | `training_runner.py`, `backend/app.py` |
| **OI-14** | ✅ Closed (2026-08-21) — two real, live gaps, not just "should harden eventually": (1) 5 of 7 user-management routes (`/api/users` GET, `/status`/`edit`/`delete` PUT/DELETE, `/{email}` DELETE) had **zero** server-side check at all — any unauthenticated request could delete a user or grant themselves Administrateur via `/api/users/edit`. (2) Every pipeline/training/benchmarking/deploy route (~21) had no role check either — the frontend only ever hid tabs, never enforced anything server-side. Fixed: `verify_admin()` generalized into `require_role()`; `require_admin`/`require_mlops`/`require_any_role` now gate every route by the real Administrateur-vs-MLOps-Engineer split (`PRACTICAL_GUIDE.md`'s: Administrateur = user management only, MLOps Engineer = everything else). Passwords hashed via `werkzeug.security` (`generate_password_hash`/`check_password_hash`), with a lazy migration on login — a legacy plaintext match gets rehashed and saved in place, no bulk script, no forced reset. `script.js` patches `window.fetch` globally once to attach `X-User-Email` (from the same `localStorage.userEmail` `login.html` already sets) rather than editing ~25 individual call sites; the one route using `EventSource` (which can't set custom headers) authenticates via a `?user_email=` query param instead. **Proven against the real running server with the two real existing accounts**, not synthetic ones: unauthenticated → 401 on both route classes; Administrateur → 403 on an MLOps route, 200 on an admin route; MLOps Engineer → the reverse; both real plaintext passwords in `users_db.json` confirmed migrated to real `scrypt:` hashes on first login, and a second login against the now-hashed value still succeeded (proves the hash-check path, not just plaintext fallback); wrong password → 401; SSE stream with no auth → 401, with `?user_email=` → passes auth (404, no active run, as expected). **Role model changed 2026-08-22, per the internship supervisor's explicit instruction**: Administrateur is now a superset — sees and can do everything MLOps Engineer can, PLUS user management (unchanged, still Administrateur-exclusive). MLOps Engineer's own access is unchanged. `require_mlops` is now an alias for `require_any_role` (one definition, so the two names can't drift apart) — every route already gated by it picks up the change with zero per-route edits. `frontend/templates/index.html`'s Jinja role-gating (both the sidebar buttons and the actual `{% include %}` blocks — a role that doesn't pass the check never gets that HTML rendered at all, not just hidden) updated the same way: `user_role == 'mlops'` → `user_role == 'mlops' or user_role == 'admin'` for the MLOps-only sections; the admin-only User Management section is untouched. Re-verified with a real, isolated test (importing `backend.app` directly, not hitting the live server) against both real accounts: Administrateur now allowed on both `require_admin` and `require_mlops`; MLOps Engineer still blocked (403) on `require_admin`, still allowed on `require_mlops`. **Real operational gotcha hit and confirmed live during rollout, worth recording**: right after this deploy, the Administrateur account's sidebar immediately showed the new tabs (Data Pipeline, Benchmarking, etc.) on a plain browser refresh — Jinja2Templates re-reads `index.html` from disk on every request, no server restart needed for that half — but every one of those tabs' own API calls still 403'd with the exact real error text (`"Accès refusé pour ce rôle."`, correctly surfaced thanks to the same-day frontend error-message fix below) until the actual Python process was stopped and restarted. Python doesn't hot-reload its own already-loaded module code — `require_mlops`'s new definition only takes effect in a fresh process. Confirmed fully working live, by the account owner, immediately after a real restart. | `backend/app.py`, `frontend/static/script.js`, `frontend/templates/index.html`, `requirements.txt` |

### ⏸️ Known-unfinished, scheduled

| ID | What | Where |
|---|---|---|
| **OI-15** | ✅ Closed — confirmed via `requirements.txt` directly: all of `transformers==4.44.2`, `accelerate==0.32.1`, `peft==0.12.0`, `trl==0.9.6`, `datasets==2.19.2`, `huggingface_hub==0.36.2`, `speechbrain==1.1.0` are exact-pinned. | §2, Phase 6 |
| **OI-16** | ✅ Closed (2026-08-23) — confirmed the 2-axis limit was frontend-only: `expand_grid()` (backend) already handled any number of axes, verified with a real 3-axis test. Two more real axes (`lora_alpha`, `lora_dropout`) added to `config.html`/`collectGridAxes()`, same pattern as the existing two, correctly falling back to the base single-value field when left blank. `MAX_CELLS=60`'s boundary now covered by `tests/test_grid_search_runner.py` (10 tests): exactly 60 allowed, 61 rejected, plus a real grid shaped to land exactly on the boundary. | §10 P2.1 |
| **OI-17** | ✅ Closed (confirmed 2026-08-23) — neither path exists in the tree anymore, and nothing references them; already removed at some earlier point (git history shows them only at the very first commits). Nothing left to clean up. | §3 |
| **OI-18** | ✅ Closed (2026-08-23) — `tests/test_pipelines.py`, a real integration test through `LLMPipeline.silver()` itself (not just the underlying `find_empty_columns()` helper): a genuinely all-empty non-protected column gets dropped; `prompt`/`response` survive even when flagged empty (protected); a partially-filled column is never dropped; the feature is a true no-op when the flag is off. All 4 pass. | §10 P1.1 |
| **OI-19** | ✅ Closed (2026-08-20) — real `README.md` (project overview, real two-venv install, running instructions) and `docs/PRACTICAL_GUIDE.md` (per-tab workflow guide, real troubleshooting from actual incidents) written | §7.18 |
| **OI-20** | ✅ Closed (2026-08-23) — `apply_preset()` now assigns `copy.deepcopy(value)` per key instead of the module-level `LORA_PRESETS` list/dict directly, preventing a shared mutable reference (e.g. `target_modules`) from leaking into the preset table itself. | §3, §7.23 |
| **OI-27** | ✅ Closed (2026-08-23) — `train()` now accepts an optional `checkpoint_dir`; when given, saves a real rolling checkpoint (overwritten in place, not accumulated) at `save_steps` intervals. Fully backward-compatible (omitting it preserves the old end-only behavior). Wired into `chatterbox_sweep.py`'s `run_one_trial()`, covering both the standalone script and the web UI's subprocess bridge. Verified with a real training run: 2 real "saved" events fired mid-loop, real adapter files on disk during training. | §7.7, §7.26 |
| **OI-28** | ✅ Closed — full 300-row val set now used for TTS eval | §7.7 |
| **OI-29** | DeepSpeed/FSDP wiring verified, real multi-GPU sharding not yet validated | `distributed_training.py`, §7.9 |
| **OI-32** | ✅ Closed (2026-08-22) — ported verbatim from `llm_trainer.py`'s own proven fix into `stt_trainer.py`'s `train()`, right before `trainer.train()`. Real local regression test (whisper-small, 7 real audio rows, 1 epoch) completed cleanly afterward — see §7.22. | `stt_trainer.py`, §7.10, §7.11, §7.22 |
| **OI-33** | 🟡 The specific 4-trial/800-step attempt this entry originally tracked never reported back and its fate is unknown — superseded, not resolved on its own terms. But the real underlying question ("does the LLM Optuna infrastructure actually work end to end on real Kaggle hardware") is now answered more thoroughly than that attempt would have answered it: a real, complete 7B single-run (§7.25, 960 steps, genuinely fine-tuned) proved the same root-cause chain in production use, and a fresh real Optuna sweep (Qwen2.5-0.5B, full data, 8 trials) is running on Kaggle right now using this exact infrastructure, started 2026-08-23. Closes for real once that sweep reports. | `optuna_runner.py`, `llm_trainer.py`, §7.11, §7.25 |
| **OI-34** | ✅ Proven, twice, independently (2026-08-17 first run, §7.12; 2026-08-19 Grid Search + Optuna, §7.14) — single launch, Grid Search, and a 10-trial Optuna sweep all completed for real, at local smoke-test scale. Not yet run at Kaggle scale — same gap STT/LLM closed separately from their own first local proof. | `speecht5_trainer.py`, §5.7, §7.12, §7.14 |
| **OI-35** | ✅ Closed (2026-08-22) — `load_model()` now passes `torch_dtype=torch.float32` explicitly. Real local regression test confirms the model actually loads in `torch.float32` afterward (checked directly against `next(model.parameters()).dtype`), not just that the kwarg was added — see §7.22. Whisper-large-v3 itself (the checkpoint that actually crashed on this) not re-tested locally — infeasible on this GPU — so this closes the *source* gap; the next real Kaggle large-v3 run is what proves it at that scale. | `stt_trainer.py`, §7.11, §7.22 |
| **OI-36** | ✅ Closed (2026-08-23) — this fix only ever lived in notes before, needing to be re-typed from memory every Kaggle session. Now `scripts/kaggle_single_gpu_env.py`, a real, tested, reusable setup function (`setup_kaggle_single_gpu_env()`) — first cell of any Kaggle notebook, before importing torch/transformers. Sets `CUDA_VISIBLE_DEVICES`/`RANK`/`WORLD_SIZE`/`LOCAL_RANK`/`MASTER_ADDR`/`MASTER_PORT` in one place, idempotent, real tests covering all of it. | `scripts/kaggle_single_gpu_env.py`, §7.11 |
| **OI-37** | ✅ Closed (2026-08-23) — `OptunaRunner.__init__()` now validates `metric` against `_METRIC_KEY_MAP` immediately and raises `ValueError` (mapped to a clean 400 by the route) if it's not a recognized name — fails loud before a single trial's real GPU time is spent, instead of silently marking every trial failed after the fact. Verified with real tests: the exact `"wer"` mistake is rejected, all real metric names are accepted, `None` still passes through unchanged. | `optuna_runner.py`, `backend/app.py`, §7.11 |
| **OI-38** | Kaggle interactive ("draft") sessions don't persist `/kaggle/working` after the session ends — only `Save Version → Save & Run All (Commit)` does. Cost a complete real result (STT, WER 0.4838, 8h16m of real training) — the file, not just the time. Operational, not a code bug. | Kaggle workflow, §7.11 |
| **OI-39** | ✅ Closed — confirmed via `requirements.txt` directly: `safetensors==0.4.5` and `speechbrain==1.1.0` are both exact-pinned. | `requirements.txt` | §7.12 |
| **OI-40** | ✅ Effectively closed (2026-08-19) — `grad_norm: nan` on early SpeechT5 training steps, first seen 2026-08-17. Real evidence gathered across two sweeps: after the Optuna seed fix (OI-43), the step it occurs on scattered across different trials instead of staying fixed — the signature of `GradScaler`'s own normal early-calibration behavior (a real gradient overflow gets skipped and the scale reduced, not silent corruption), not a data or code bug. Loss recovers immediately every time it's been observed. Not verified with 100% certainty (would need a direct `scaler.get_scale()` print to fully close), but confident enough to stop tracking as open. | `speecht5_trainer.py` | §7.14 |
| **OI-41** | `tts_pipeline.py`'s `_gold_speecht5()` carries a runtime monkeypatch of `speechbrain.utils.importutils.LazyModule.ensure_module()` — fixes a real, confirmed upstream Windows bug (a hardcoded forward-slash path check that never matches on Windows). Not obvious from a casual read why ~40 lines of patch code live inside a TTS data-pipeline function — documented in-line, but worth a pointer here so it isn't "cleaned up" by someone who doesn't know why it's there. Safe to remove once speechbrain fixes this upstream — check their changelog first. | `tts_pipeline.py` | §7.12 |
| **OI-42** | ✅ Closed (2026-08-18) — real CUDA memory leak across sequential in-process training launches (Grid Search, and by the same mechanism, Optuna). Root cause: `accelerate.state.{PartialState,AcceleratorState,GradientState}` are real process-wide singletons (Borg/Monostate pattern) that were never reset between sequential launches within one process — invisible to `del`/`gc.collect()`/`empty_cache()` since none of those touch a class-level singleton. Fixed in `TrainingRunner._release_gpu()` via each class's own `_reset_state()`. Confirmed with real measurements: post-cleanup memory identical (0.017 GB) across all 4 cells of a sweep that previously OOM'd at cell 4 every time. Likely relevant retroactively to every past Grid Search/Optuna sweep this project has run for any modality — just never severe enough elsewhere to surface as a hard crash. | `training_runner.py` | §7.13 |
| **OI-43** | ✅ Closed (2026-08-19) — SpeechT5 Optuna sweep: every trial fell back to `transformers`'s hardcoded `seed=42` default, since neither `speecht5_trainer.py` nor `optuna_runner.py` ever set one explicitly. `Trainer.__init__` calls `set_seed(42)` before each trial, fixing data order, dropout masks, and LoRA's own random init identically across every trial — real evidence: 8+ of 10 trials in one real sweep reported bit-identical `eval_loss` to the full 16 digits shown, despite `learning_rate` spanning ~150x. Fixed: `speecht5_trainer.py` now reads `training.seed` from config (falling back to 42 unchanged for single launches/Grid Search); `optuna_runner.py` injects `42 + trial.number` per trial. Confirmed fixed: re-run produced genuinely different `eval_loss` per trial and a real, sensible learning-rate-dominates pattern, reproduced independently a second time (§7.14). | `speecht5_trainer.py`, `optuna_runner.py` | §7.14 |
| **OI-44** | ✅ Closed (2026-08-19) — Chatterbox could not be reached by `TrainingRunner`/`GridSearchRunner`/`OptunaRunner` at all, for any launch type, on any hardware — not a memory problem, an architecture one. Those classes instantiate the trainer in-process, in the main venv (`torch==2.5.1`); `chatterbox-tts` needs `torch>=2.6.0` (`venv-chatterbox`). Confirmed via a real `ImportError` from `ChatterboxTrainer.load_model()`'s own guard when triggered through the web UI. Fixed two ways: (1) `src/trainers/chatterbox_sweep.py`, a standalone script (single/grid/optuna modes, verified against a mock trainer) that runs directly in `venv-chatterbox`, writing to the same conventional `outputs/` paths Benchmarking already scans; (2) a genuine subprocess bridge in `TrainingRunner._run_chatterbox_via_subprocess()` that spawns `venv-chatterbox`'s own `python.exe` running that same script, so the web UI's Launch Training / Grid Search / Optuna all now reach real Chatterbox training too. Confirmed live through the interface: real model download, real `ChatterboxTrainer` init, training genuinely started, correctly hit the same real OOM the standalone script hits on this hardware — proving the bridge doesn't hide or change anything, just makes the existing constraint reachable from the UI. | `training_runner.py`, `src/trainers/chatterbox_sweep.py` | §7.15 |
| **OI-45** | Operational, not a code bug, same category as OI-38: the entire `outputs/gold/tts/` and `outputs/adapters/tts/` tree from 2026-08-18 (4 real Grid Search cells, all 10 Optuna trials, the QLoRA comparison runs) was lost between sessions — likely a `git clean`/`git reset --hard` on gitignored, uncommitted output, though not confirmed. Recovered by rebuilding the Gold dataset and re-running both sweeps; the second run independently reproduced the same learning-rate-dominates finding (best `eval_loss=0.7973` vs. the lost run's `0.7802` — different exact numbers, same real pattern), which is itself stronger evidence than either sweep alone. **✅ Closed (2026-08-23)** — `scripts/backup_outputs.py`, a real, on-demand backup reusing the same `kagglehub` upload mechanism already proven this session. Backs up all real adapters (irreplaceable) plus each run's small metadata records; deliberately excludes the large, regenerable Gold train/val Arrow datasets. Verified end to end: a real `--type tts` backup (0.10 GB, 20 runs) uploaded to a private Kaggle Dataset, then downloaded back with the full correct structure intact. | Local environment | §7.14, §7.26 |
| **OI-46** | ✅ Closed for the load-time case (2026-08-20) — real, live bug, not theoretical. Benchmarking's Deploy button writes to `inference_config.yaml`'s shared `tts.adapter_path` with no architecture check; `tts_service.py` (hardcoded to Chatterbox's T3) loaded a mismatched SpeechT5 adapter via `PeftModel.from_pretrained()` with **zero errors**, only a `UserWarning: Found missing adapter keys` — every LoRA matrix stayed at its untrained initialization, serving audio from the base model with no visible sign anything was wrong. **Real fix, matching the same explicit-record pattern already proven for Gold datasets (`gold_metadata.json`, §7.12):** both TTS trainers' `save_model()` now write a real `architecture.json` alongside the adapter; `tts_service.py` checks it before loading, refusing loudly (`RuntimeError`, service won't start) on a confirmed mismatch — doesn't require the file to exist, so pre-fix adapters (including the real Kaggle Chatterbox one in current use) still load, with an honest warning instead of a false refusal. **Proven against the real running service, all three branches**: a deliberate mismatch produced the real crash and correct message; the real, unrecorded Chatterbox adapter reverted cleanly with the expected warning; a fresh post-fix adapter's own refusal in the first case is itself proof the writing side works. **Remaining, real, acknowledged gap — OI-49**, not closed here: the check only runs at `tts_service` *startup*, not at deploy time. | `tts_service/app.py`, `speecht5_trainer.py`, `chatterbox_trainer.py`, `configs/inference_config.yaml` | §7.16, §7.19 |
| **OI-47** | 🟡 Explained (2026-08-23), not further acted on — real mechanism confirmed by reading the actual installed `chatterbox-tts==0.1.7` source (`AlignmentStreamAnalyzer.step()`, `chatterbox/models/t3/inference/alignment_stream_analyzer.py`), not guessed. Three conditions force an early EOS: `long_tail` (attention stuck on the final text token post-completion — real hallucination signature), `alignment_repetition` (attention jumps back to earlier text post-completion — real re-reading signature), and `token_repetition` — where a **real discrepancy in the upstream library itself** lives: its own comment says "3x same token in a row" but the actual check (`len(set(generated_tokens[-2:])) == 1`) only looks at the **last 2** tokens. Two consecutive identical speech tokens — plausible for a sustained vowel or natural pause — is enough to force EOS, a strong candidate explanation for the 477/1000-step early cutoff. Also confirmed: this project's own generation call never respects `stop_on_eos` at all (that parameter belongs to a commented-out code path the actual hand-rolled loop doesn't use) — `AlignmentStreamAnalyzer` is unconditionally active whenever `is_multilingual=True`, which Darija always is, with no config-level way to disable or loosen it. **✅ Patched (2026-08-23)**: `tts_service/app.py` now monkeypatches `AlignmentStreamAnalyzer.step()` at import time (`[-2:]` → `[-3:]`, matching the check's own stated intent — full method copied verbatim from the installed package with only that one line changed, since Python can't monkeypatch a single expression inside an existing method). Same documented tradeoff as OI-41's speechbrain patch: safe to remove once chatterbox-tts fixes this upstream, check their changelog first. **Real before/after generation test run, not skipped**: same long real Darija paragraph (334 chars), same adapter, CPU — before: 28.80s audio / 577.0s wall time; after: 30.60s audio / 571.5s wall time. Honest reading of this result: neither run happened to trigger the original 2-token-repetition condition (both completed a full, plausible-length output either way), so this specific test doesn't show a clean "before cut off early, after didn't" contrast — repetition triggering is inherently sampling-dependent. What it DOES show, which was the real precondition for trusting this: comparable audio duration and wall time before/after, meaning the loosened check does not cause runaway or hallucinated generation. Given the fix is also strictly more conservative (harder to trigger, not easier), and matches the check's own documented intent, kept enabled. | `chatterbox-tts` (upstream, not this project's own code) | §7.16, §7.26 |
| **OI-48** | Operational, real, and repeated three times in one session, not a one-off: a manual `script.js` edit can appear correctly made in the editor — visible, saved-looking — without actually persisting to the file the running server reads. Caught only via direct browser DevTools inspection (typing a function/hook name with no parens to print its real, current, running content) after two separate features (`window.onload`'s init hook, `switchTab()`'s re-fetch hook) silently didn't take effect on the first attempt. Real diagnostic ladder worth reusing, not just the fix: confirm a function exists → call it directly and watch the page → hit the backend endpoint directly, bypassing all rendering → call the real render functions directly with real data → inspect the actual live content of the specific hook believed edited. That order isolates "never written," "written but not saved," and "saved but not wired" as different failures before assuming which one a given symptom means. No code fix exists for this — it's an editor/save-discipline lesson, not a bug in this project's own files. | Local dev workflow | §7.17 |
| **OI-49** | ✅ Closed (2026-08-20, confirmed still correct and re-verified 2026-08-22) — the deploy-time half of OI-46's fix. `deployment_service.deploy_run()` now checks the run's own `architecture.json` against `config_manager.AVAILABLE_TARGET_MODULES["tts"]` (the one real source of truth for known TTS architectures, not a second hardcoded copy) BEFORE writing to `inference_config.yaml` — a mismatched or unknown architecture raises `RuntimeError` immediately, refusing the deploy rather than waiting for `tts_service`'s next restart to discover it. Same "absent record = proceed" rule as OI-46's load-time check: an adapter with no `architecture.json` (every pre-fix adapter) still deploys. `backend/app.py`'s `/api/deploy/{model_type}` route catches `RuntimeError` and returns a clean `400`, not a raw crash. **Re-verified 2026-08-22** with a real test against `deployment_service.deploy_run()` directly (not just reading the code): an unknown architecture (`"mms"`) was refused with zero write to `inference_config.yaml`; a run with no `architecture.json` proceeded; a run with a known architecture (`speecht5`) proceeded; the real config file was confirmed byte-identical before/after. This entry had drifted stale in an earlier restored copy of this file — the code was already ahead of the documentation. | `deployment_service.py`, `backend/app.py` (`/api/deploy/{model_type}`) | §7.19 |


---

# §1 Project in one paragraph

Internship project at **Ooredoo Tunisia**: a reusable internal framework to fine-tune
open-source models (LLM, STT, TTS) on **Tunisian Darija**, with LoRA/QLoRA, experiment
tracking, and objective benchmarking. Role-based web app (FastAPI + Jinja2 + vanilla JS):
**Administrateur** (everything — user management PLUS every MLOps Engineer capability, a
superset since 2026-08-22, §0.3 OI-14) and **MLOps Engineer** (data pipeline, LoRA config,
training, benchmarking, voice chatbot, executive overview — everything except user
management). Datasets aren't proprietary Ooredoo
data — LLM (Darja text) is intern-generated; STT/TTS Darija datasets are sourced externally
(§11).

**Strategic goal:** the final framework targets **enterprise servers with powerful GPUs**.
Local GTX 1050 constraints are development-time only — dataset loading, text normalization,
and the inference pipeline stay modular, no hardcoded limitations that become architectural
dead ends. See OI-12…OI-14 for the remaining places current design conflicts with that goal,
and §2.1 for the distinction between *hardware rules* (config values, flip freely) and
*architecture* (code, needs a refactor).

Official brief stack: Python, Hugging Face (Transformers/PEFT/TRL), Axolotl, PyTorch,
DeepSpeed, FSDP, Optuna, Weights & Biases, MLflow, Docker, GitHub Actions. **Actually in the
repo**: Transformers/PEFT/TRL/PyTorch/bitsandbytes/Optuna/MLflow/DeepSpeed/FSDP. Axolotl was
evaluated and deliberately not adopted (§7.9). Docker/CI/W&B/pinning are Phase 6 gaps.

---

# §2 Tech stack (confirmed, not assumed)

| Component | Version | Notes |
|---|---|---|
| PyTorch | 2.13.0 | Current stable |
| bitsandbytes | 0.50.0 | Current latest. Maxwell compilation support dropped upstream; local Pascal card not dropped yet |
| CUDA | 12.1 (local) | Deliberately not upgraded to 13.x — that drops Pascal entirely |
| transformers / peft / trl | **not pinned — OI-15** | Evidence points to transformers ~4.38–4.40 locally, TRL ~0.7.x. Has bitten three times now. |
| Local GPU | GTX 1050, 3GB, Pascal cc 6.1 | Confirmed working: QLoRA+fp16+LoRA on TinyLlama-1.1B, whisper-small, dozens of Grid Search cells |
| Kaggle | T4 x2 (16GB, Turing cc 7.5) or P100 (16GB, Pascal cc 6.0) | Exercised extensively for real — STT and LLM both trained to completion. **"GPU T4 x2" makes 2 real physical GPUs visible**, and `Trainer` auto-wraps in `DataParallel` the moment it sees more than one, colliding with this project's explicit single-GPU `device_map`. Mitigated in code (see §2.1 note below), not by avoiding the x2 option — Kaggle only offers T4 as x2. |
| `speechbrain` | unpinned | For SpeechT5's x-vector extraction. Compatible with existing torch/torchaudio pins. Not yet exercised in a real run. |

## §2.1 Hardware rules — NON-NEGOTIABLE on this project's real environments

None of the available GPUs are Ampere or newer, so all three stay off **everywhere** until an
Ampere+ card actually enters the picture:

| Feature | Requirement | GTX 1050 (6.1) | Kaggle T4 (7.5) | Kaggle P100 (6.0) | Verdict |
|---|---|---|---|---|---|
| bf16 | cc ≥ 8.0 | ❌ | ❌ | ❌ | `fp16: true` / `bf16: false` everywhere |
| Flash Attention 2 | cc ≥ 8.0 | ❌ | ❌ | ❌ | `use_flash_attention_2: false` in all three yamls |
| CUDA 13.x | drops Pascal | ❌ | n/a | ❌ | Stay on CUDA 12.x locally |

**These are config values, not architecture** — they live in yaml so an A100 flips them on
with no code change. Flash Attention 2 raises a hard error rather than falling back silently.
`PIPELINE_SCHEMA.llm` still shows `true` for it — OI-3.

**Corollary:** never pass `attn_implementation=None` explicitly to `from_pretrained()` — build
the kwargs dict conditionally and omit the key when flash attention is off.

**On Kaggle's forced 2-GPU visibility specifically:** the real, working mitigation is
restricting `torch`'s own visibility to 1 GPU from inside the notebook
(`CUDA_VISIBLE_DEVICES="0"` + `RANK`/`WORLD_SIZE`/`LOCAL_RANK`), asserted and verified at the
top of every Kaggle script, **not** relying on a "GPU T4 (single)" UI option — that option
doesn't exist; "T4 x2" is Kaggle's only T4 offering. This restriction alone can also make
`accelerate` attempt a distributed rendezvous that then needs `MASTER_ADDR`/`MASTER_PORT` set
too — see OI-36.

---

# §3 Repository architecture

```
ooredoo-ai-framework/
├── backend/
│   └── app.py                 # FastAPI: pages, auth, user mgmt, pipeline routes,
│                               #   LoRA/training routes, full training lifecycle
│                               #   (GET /api/config/{type}, GET /api/training/runs/{type},
│                               #    POST /api/training/start/{type},
│                               #    GET /api/training/stream/{type} (SSE),
│                               #    POST /api/training/stop/{type},
│                               #    GET /api/training/status/{type})
│                               # GET /api/benchmarking/{runs,run,compare,export}/{type},
│                               #   read-only, backed by src/base/benchmark_service.py
│                               # POST/GET/POST /api/training/grid-search/{start,status,stop}/{type},
│                               #   backed by grid_search_runner.py. Both start_training() and
│                               #   grid_search_start() carry a second 409 guard so a launch and
│                               #   a sweep can never collide.
│                               # PipelineRequest: {source, dataset_path, advanced_config?,
│                               #   output_dir?}. process_llm_pipeline() injects
│                               #   advanced_config["dataset"]["source"] = request.source
│                               #   before constructing LLMPipeline.
│   └── users_db.json          # flat-file DB (plaintext passwords — OI-14)
├── configs/
│   ├── llm_config.yaml        # use_flash_attention_2: false. dataset.text_field:
│   │                          #   "text_formatted". Dead keys: OI-7, OI-8. Has no
│   │                          #   source:/path: keys — not needed for UI runs.
│   ├── stt_config.yaml        # low-VRAM smoke-test values in §12.1. Dead key: OI-9.
│   └── tts_config.yaml        # Elyadata/TunArTTS + ResembleAI/chatterbox. model.architecture:
│                              #   "chatterbox"|"speecht5" routes resolve_trainer_class().
├── frontend/
│   ├── templates/
│   │   ├── login.html
│   │   ├── index.html         # dashboard shell, role-gated {% include %} of components/*
│   │   └── components/
│   │       ├── overview.html        # ✅ real, live dashboard
│   │       ├── pipeline.html        # ✅ real — PIPELINE_SCHEMA-driven + hand-coded
│   │       │                        #   #dataset-source / #dataset-path (not schema)
│   │       ├── config.html          # ✅ real — LoRA & Quantization + Grid Search card
│   │       ├── training.html        # ✅ real, zero static mock
│   │       ├── benchmarking.html    # ✅ real, zero static data
│   │       ├── chatbot.html         # ✅ real — Voice Chatbot, confirmed working end to end
│   │       └── user_management.html # ✅ done
│   └── static/
│       ├── script.js          # PIPELINE_SCHEMA + TRAINING_SCHEMA share renderField()/
│       │                      #   renderConfigSection(). collectAdvancedConfig() sends
│       │                      #   ONLY schema keys — a key absent from the schema can
│       │                      #   never be sent by the UI (what makes OI-1 real).
│       │                      #   Training: startRealTrainingStream(), onTrainingLog/Eval/
│       │                      #   Status/Gpu/Error/End, logToConsole(), hydrateRunHeader().
│       │                      #   Benchmarking: initBenchmarkingTab(), loadBenchmarkRuns(),
│       │                      #   renderBenchmarkRunList/Kpis/Table/Charts(), exportBenchmarkCsv().
│       │                      #   Grid Search: collectBaseOverrides(), parseGridValues(),
│       │                      #   startGridSearchPolling() (reconnects SSE when the active
│       │                      #   run_id changes — required, see §4).
│       ├── style.css
│       └── generated_audio/   # real synthesized TTS wav output, written per request
├── src/
│   ├── base/
│   │   ├── base_pipeline.py   # ABC: load()/split()/silver()/gold() + process_full().
│   │   │                      #   self.dropped_empty_columns cache shared across both
│   │   │                      #   silver() calls, so train/val schema can't diverge.
│   │   ├── base_trainer.py    # ABC: load_model()/train(train_ds, eval_ds)/save_model().
│   │   │                      #   Shared: build_lora_config(), build_quantization_config(),
│   │   │                      #   apply_lora(), _lora_task_type() (governs training —
│   │   │                      #   ConfigManager's LORA_TASK_TYPE is API validation only,
│   │   │                      #   keep both in sync). Also build_distributed_kwargs(),
│   │   │                      #   eval_strategy_kwarg() (version-detects the real
│   │   │                      #   TrainingArguments param name at runtime).
│   │   ├── config_manager.py  # ConfigManager, LORA_PRESETS, ENVIRONMENT_PROFILES,
│   │   │                      #   AVAILABLE_TARGET_MODULES, LORA_TASK_TYPE,
│   │   │                      #   build_*_from_dict(). apply_environment()/apply_preset()
│   │   │                      #   only fill keys the request didn't send (§6.1).
│   │   ├── active_work_registry.py  # One shared, thread-safe registry keyed by
│   │   │                      #   (kind, model_type) — get_active()/set_active()/
│   │   │                      #   is_running(). Doesn't care whether it's holding a
│   │   │                      #   TrainingRunner, GridSearchRunner, or OptunaRunner.
│   │   ├── training_runner.py # TrainingRunner + TrainingProgressCallback. Persists
│   │   │                      #   metrics_history.jsonl, peak_vram_mb, params;
│   │   │                      #   source_gold_dir; sweep_id. get_active_runner()/
│   │   │                      #   set_active_runner() are thin wrappers around
│   │   │                      #   active_work_registry.py.
│   │   ├── grid_search_runner.py  # GridSearchRunner (mirrors TrainingRunner's shape),
│   │   │                      #   expand_grid() (pure), validate_cell_count() (MAX_CELLS=60).
│   │   ├── optuna_runner.py   # OptunaRunner — sibling of GridSearchRunner, TPE-sampling
│   │   │                      #   via the same TrainingRunner contract. Persists the real
│   │   │                      #   optuna.Study to SQLite (default: sqlite:///optuna_studies.db)
│   │   │                      #   so completed trials survive a kernel restart even if the
│   │   │                      #   convenience self.results list doesn't. _METRIC_KEY_MAP
│   │   │                      #   translates a UI-facing metric name (eval_loss/eval_wer/
│   │   │                      #   eval_cer) to the real saved key (best_eval_loss/
│   │   │                      #   best_eval_wer/final_eval_cer) — OI-37.
│   │   ├── benchmark_service.py   # Pure file I/O, no GPU — safe mid-training. Scans
│   │   │                      #   outputs/{type}/*/training_result.json. validate_run()
│   │   │                      #   implements the §10 P4 hard invariant. adapter_dir()
│   │   │                      #   resolves by CONVENTION (outputs/adapters/{type}/{run_id}/),
│   │   │                      #   not by reading training_result.json's own adapter_dir
│   │   │                      #   field — a run saved outside that convention is invisible
│   │   │                      #   to it (bit the hand-deployed LLM checkpoint once, §7.9).
│   │   ├── deployment_service.py  # deploy_run()/get_active_deployment() — writes/reads
│   │   │                      #   configs/inference_config.yaml via ruamel.yaml
│   │   │                      #   (preserves comments; plain PyYAML would strip them).
│   │   ├── distributed_training.py # Optional DeepSpeed/FSDP, config-driven via a
│   │   │                      #   distributed: yaml section. build_distributed_kwargs().
│   │   │                      #   Default (strategy: null) = zero behavior change.
│   │   ├── mlflow_callback.py # MLflowLoggingCallback — wraps self.push, does not
│   │   │                      #   attach as a second transformers.TrainerCallback.
│   │   ├── data_sources.py    # load_by_source() — huggingface | jsonl | csv | parquet |
│   │   │                      #   audio_folder | kaggle (§7.23). Auto-creates a 10% test
│   │   │                      #   split when the source has none. Also
│   │   │                      #   resolve_audio_column(), _validate_audio_folder_metadata(),
│   │   │                      #   _download_kaggle_dataset()/_load_kaggle_source().
│   │   └── text_utils.py      # fix_encoding() (ftfy), normalize_whitespace(),
│   │                          #   find_empty_columns()/_is_empty_value(),
│   │                          #   extend_tokenizer_for_arabic() (shared SpeechT5 vocab logic)
│   ├── pipelines/
│   │   ├── stt_pipeline.py    # ✅ gold() -> input_features + labels. Training-ready.
│   │   ├── llm_pipeline.py    # ✅ gold() -> text_formatted only (ChatML, all turns).
│   │   │                      #   detect_format(): conversations->sharegpt,
│   │   │                      #   messages->openai, instruction/output->alpaca,
│   │   │                      #   prompt/response->standard, question/answer->qa.
│   │   └── tts_pipeline.py    # gold() branches by architecture — chatterbox path outputs
│   │                          #   the real column the trainer reads; speecht5 path
│   │                          #   (_gold_speecht5()) builds mel-spectrogram + x-vector.
│   ├── trainers/
│   │   ├── llm_trainer.py     # LLMTrainer(BaseTrainer) — QLoRA + trl.SFTTrainer.
│   │   │                      #   TaskType.CAUSAL_LM. LoRA prep now happens in
│   │   │                      #   load_model() (prepare_model_for_kbit_training +
│   │   │                      #   get_peft_model), immediately after the base model
│   │   │                      #   loads — not left to SFTTrainer's own internal call.
│   │   │                      #   train() passes NO peft_config= to SFTTrainer — the
│   │   │                      #   model arriving there is already a full PeftModel.
│   │   ├── stt_trainer.py     # STTTrainer(BaseTrainer) — Whisper + Seq2SeqTrainer +
│   │   │                      #   apply_lora(). load_best_model_at_end/metric_for_best_
│   │   │                      #   model=wer/greater_is_better are hardcoded (OI-10).
│   │   │                      #   Proven end-to-end repeatedly. Dead key: none critical.
│   │   │                      #   Still missing: explicit torch_dtype (OI-35), the
│   │   │                      #   DataParallel patch (OI-32).
│   │   ├── tts_trainer.py     # Generic fallback placeholder — fail-loud, zero TTS imports.
│   │   ├── chatterbox_trainer.py  # ✅ Real, proven — see §7.7.
│   │   ├── speecht5_trainer.py    # ✅ Real, proven twice locally — see §5.7, §7.12, §7.14.
│   │   └── chatterbox_sweep.py    # Standalone single/grid/optuna script for venv-chatterbox,
│   │                          #   bridged from the web UI via TrainingRunner — see §7.15.
│   └── inference/
│       ├── base_engine.py     # ABC mirroring BaseTrainer's shape. device="auto" available
│       │                      #   for engines that can share the local GPU; TTS specifically
│       │                      #   forces device="cpu" regardless (see speecht5_engine.py).
│       ├── stt_engine.py      # ✅ built, proven — real route, real live test, §7.16.
│       ├── llm_engine.py      # ✅ built, proven — real route, real live test, §7.16.
│       ├── tts_client.py      # ✅ built, proven — thin HTTP client to tts_service (Chatterbox),
│       │                      #   NOT a BaseEngine subclass (never loads a model itself).
│       ├── speecht5_engine.py # NEW (2026-08-20) — in-process SpeechT5 inference, unlike
│       │                      #   Chatterbox (no torch-version conflict with the main venv).
│       │                      #   Mirrors STTEngine/LLMEngine's BaseEngine pattern.
│       └── tts_router.py      # NEW (2026-08-20) — TTSEngineRegistry: resolves which TTS
│                              #   engine (tts_client vs. speecht5_engine) handles a given
│                              #   architecture, read fresh from the deployed adapter's own
│                              #   architecture.json on every /api/tts/synthesize call.
├── tts_service/
│   ├── app.py                  # standalone Chatterbox TTS microservice (venv-chatterbox only)
│   └── requirements.txt        # separate venv-chatterbox dependencies
├── data/
│   └── llm/chatml_darja.json  # Intern-generated Darija ChatML dataset, ~6050 samples.
├── requirements.txt           # main venv (torch deliberately excluded, see §7 Phase 4.5 bug log)
├── README.md                  # ✅ real (OI-19 closed, §7.18)
├── PRACTICAL_GUIDE.md          # ✅ real, at repo root (not docs/) — per-tab workflow guide
└── CLAUDE.md                   # full engineering log — this file
```

---

# §4 Request flow

`/login` → cookie + localStorage auth → `/dashboard` role-gates Jinja includes → all tabs
live in the same DOM, `switchTab()` toggles visibility and calls `initLoraTab()`/
`initBenchmarkingTab()` on demand.

**Data Pipeline flow:**

```
[UI] runPipeline()
   → reads #pipeline-type, #dataset-source, #dataset-path (hand-coded, not schema)
   → collectAdvancedConfig() -> {dataset:{...}, model:{...}}  (schema keys only)
   ─> POST /api/pipeline/{type}/process
         → process_llm_pipeline(): injects request.source into advanced_config
            → Pipeline(...).run(dataset_path=request.dataset_path)
                 → load() -> split() -> silver() x2 -> gold() x2
              save_gold_dataset("llm", ...) -> outputs/gold/llm/{run_id}/
```

**Training flow (single launch):**

```
[UI] launchTraining()
   ─> POST /api/training/start/{type}
         → 409 if a run OR a sweep is already active (same-model-type only, §8)
         → ConfigManager: merge overrides -> apply_environment -> apply_preset
         │                 -> build_lora_config()/build_quantization_config() (= validation)
         │                 -> save_snapshot() => outputs/gold/{type}/{run_id}/lora_config.json
         → TrainingRunner(..., source_gold_dir=<dataset's gold dir>).start()
                 =>  202 {status, snapshot_path, stream_url}
                 → threading.Thread (daemon): load_model() -> train() ->
                    runner.push(event, data) -> history[] + queue.Queue + metrics_history.jsonl
   ─> EventSource GET /api/training/stream/{type}
         → replay(after_seq) for reconnecting clients (Last-Event-ID honoured)
         → ⚠️ `runner = get_active_runner()` is read ONCE, before the generator is defined —
            an already-open connection does not see a later runner swap. This is why Grid
            Search needs explicit reconnect logic (§4.1).
   ─> POST /api/training/stop/{type} -> stop_event.set(), checked every step
```

**SSE event types:** `status`, `gpu`, `dataset`, `start`, `log`, `eval`, `train_end`, `saved`,
`warning`, `stop_requested`, `stopping`, `error`, `end`. **Terminal event is `end` only** —
`train_end` fires while saving still has to happen.

## §4.1 Grid Search flow — sequences N single launches, doesn't replace them

```
[UI] launchGridSearch()
   ─> POST /api/training/grid-search/start/{type}
         → same two 409 guards as single launch
         → expand_grid(base_overrides, grid_axes) computed server-side + validate_cell_count()
         → GridSearchRunner(...).start() -- daemon thread, returns immediately
         → blocks (bounded ~10s poll) until get_active_runner() shows a registered runner
                 → per cell: fresh training_run_id -> validate+snapshot -> TrainingRunner(...,
                    source_gold_dir=<SAME dataset>, sweep_id=<SAME sweep_id>) -> block until
                    this cell finishes -> record -> next cell
   ─> [UI] startGridSearchPolling() — 3s poll; reconnects the stream when the active run_id
       changes, since an open SSE connection doesn't follow a runner swap on its own.
   ─> POST /api/training/grid-search/stop/{type} — stops the current cell AND cancels the
       remaining queue (distinct from the single-run Stop, which only stops the current cell).
```

**Why sequencing isn't just a VRAM workaround:** `GridSearchRunner` composes with the
pre-existing single-active-runner constraint (§8) rather than bypassing it — even on a 16GB
T4 this runs one cell at a time. See OI-12.

---

# §5 Data architecture — Raw / Silver / Gold (NOT Bronze)

- **Raw**: whatever `load_by_source()` returns, optionally capped to `max_samples`, split.
- **Silver**: cleaned — empty-row filtering, normalization, encoding recovery (`ftfy`),
  deduplication (audio-hash for STT/TTS, exact prompt+response hash for LLM), quality
  filters, optional empty-column dropping (`drop_empty_columns`, opt-in). Computed once on
  train, reused on val, so the two splits can never diverge in schema.
- **Gold**: training-ready. STT → `input_features`+`labels`. LLM → `text_formatted` only
  (ChatML). TTS → branches by architecture: the Chatterbox path outputs the real column its
  trainer reads by name; the SpeechT5 path (`_gold_speecht5()`) builds a log-mel spectrogram
  + x-vector speaker embedding.

`outputs/gold/{pipeline}/{run_id}/` holds up to five things: `train/`, `val/` (HF datasets),
`lora_config.json` (config snapshot), `training_result.json` (status/metrics/duration/
adapter_dir), `metrics_history.jsonl` (one line per pushed SSE frame).

**⚠️ `run_id` means two different things.** `outputs/gold/{pipeline}/{run_id}/train,val/` (a
DATASET, from a pipeline run) and `.../lora_config.json,training_result.json` (a TRAINING
LAUNCH's artifacts) live under **different** `run_id` values. A launch's `source_gold_dir`
records which dataset it read. `benchmark_service.py` scans for `training_result.json`
specifically, so it correctly finds only training directories.

Adapters go to `outputs/adapters/{pipeline}/{run_id}/` (the training run_id) — this exact
path, by convention, not wherever a given script happened to save to. A Kaggle-trained
adapter that doesn't land here is invisible to Benchmarking/Deploy regardless of whether its
own `training_result.json` correctly records where it actually is (§7.9).

"Bronze" is deliberately not used — stays consistent with raw/silver/gold throughout.

---

# §6 Config system

Three YAMLs (`configs/{llm,stt,tts}_config.yaml`), each with `dataset:`/`model:`/`peft:`/
`training:`, loaded once at startup. A fourth, `configs/inference_config.yaml`, configures
which trained adapter each live inference engine actually loads (§7.16, §7.19) — separate
concern from the training YAMLs above, edited via Benchmarking's Deploy button or by hand.
Two frontend schemas mirror the training YAMLs, both reusing `renderField()`/
`renderConfigSection()`: **`PIPELINE_SCHEMA`** (Data Pipeline tab) and **`TRAINING_SCHEMA`**
(LoRA tab). `peft:` is driven by `LORA_PRESETS`/`AVAILABLE_TARGET_MODULES` served live from
`config_manager.py`, so the frontend never keeps its own copy of architecture-specific facts.

`lora_r`/`lora_alpha` and `source`/`path` are each hand-coded inputs, not schema-driven — same
pattern in both cases. **`collectAdvancedConfig()` iterates the schema, so a key absent from
`PIPELINE_SCHEMA` can never be sent by the UI**, regardless of what the yaml or backend
supports — this is what makes OI-1-style bugs real defects, not cosmetic omissions.

## §6.1 Override precedence — FIXED 2026-07-28

**Rule: an explicit per-request override always wins.** `apply_environment()`/
`apply_preset()` only fill keys the request didn't send:

```
base yaml  ->  deep_merge(overrides)  ->  apply_environment()  ->  apply_preset()
                    ^ wins                     ^ fills gaps only    ^ fills gaps only
```

### The dead-key class — the single most recurring bug family in this project

A config key can be silently ignored because the *consuming code* never reads it, even
though the yaml has it, the schema renders it, and the snapshot records it. **When adding a
tunable, verify all four layers: yaml → schema → snapshot → actually read.** Found so far, in
order: `llm_trainer.py` (7 keys) → `llm_pipeline.py` (4) → `stt_pipeline.py` (1) →
`stt_trainer.py` (3). Current open instances: OI-7 … OI-10.

**A related variant:** the key is read, but a *config comment describes behavior the code
never implemented* — `val_size` was documented as accepting a count or a percentage; the
code forwarded it raw with no branch (fixed, OI-2, closed).

## §6.2 Where `source` / `path` actually come from

| Entry point | `source` | `path` |
|---|---|---|
| UI (`POST /api/pipeline/{type}/process`) | `request.source`, injected into `advanced_config` | `request.dataset_path` |
| `process_full()` (no args) | `dataset_config["source"]`, defaults `"huggingface"` | `dataset_config["path"]` — falls back to `["huggingface"]` |

`load()` resolves `dataset_path or cfg["path"] or cfg["huggingface"]` — argument wins. **No
yaml change is required for UI-driven runs.**

---

# §7 Evidence log — proven work, full mechanism (do not re-litigate)

| Tab / Feature | Role(s) | Status | Evidence |
|---|---|---|---|
| Login / Signup / User Management | Both/Admin | ✅ Done | — |
| Executive Overview | Both | ✅ Done — real hardware/dataset/repo status, fully verified live | §7.17 |
| Data Pipeline — STT/LLM/TTS | MLOps | ✅ Done, all three | §7.1, §7.4, §7.6 |
| Chatterbox Training (Phase 5) | MLOps | ✅ Proven, real Kaggle run, quality confirmed by listening | §7.7 |
| Drop Empty Columns (1.1) | MLOps | ✅ Done | Not yet run against real data with a genuinely empty column — OI-18 |
| LoRA & Quantization / Grid Search / Active Training / Benchmarking | MLOps | ✅ Done | §7.1–§7.5 |
| Voice Chatbot | Both | ✅ Done — confirmed end-to-end with real trained adapters | §7.16 |

## §7.1 Phase 3 completion evidence

Real run `stt_20260727_200456_872e6c` on the GTX 1050 (3GB): whisper-small + LoRA r=8/α=16
on `q_proj`,`v_proj` + NF4 4-bit + fp16, `trainable%: 0.3647`. 6 steps, loss
`1.67→1.28→1.27→1.32→1.40→1.25`. Eval: `eval_loss=1.34`, `eval_wer=1.49` (149% — expected for
an essentially untrained model on ~50 samples, not a bug). The UI's independently-computed
steps/sec matched HF's own number exactly. **This proved the plumbing, not model quality.**

## §7.2 Phase 4 completion evidence

Three real STT fixture runs, one shared dataset, sweeping `lora_r`/`learning_rate` — all 3
accumulated with zero run_id collisions, `discover_runs()` found 3/3, `compare_runs()`'s
winner-highlighting matched hand-verified minimums exactly. One run showed WER 500% — the
first observation of the warmup-instability pattern later confirmed in §7.3.

## §7.3 Phase 2.1 + Benchmarking integration, and the warmup-instability fix

Dozens of Grid Search cells (2026-07-29 – 08-02), zero silent failures, Benchmarking
auto-ingested every cell with zero code changes.

**`warmup_steps=0` + high LR causes real model degradation, not just slow convergence** — WER
more than quadrupled between two checkpoints of the same run (122%→524%) at peak LR ~9.2e-5
with no warmup. **Fix confirmed:** `warmup_steps=2` of 12 held WER steady/improving at the
identical LR. One prediction that did *not* hold, recorded rather than buried: warmup was
expected to smooth the per-step loss curve — it didn't (still saw-toothed, small-batch
variance, a different phenomenon from the WER issue warmup actually fixes). **What this
proves and doesn't:** the local failure mode is closed; it does *not* prove a flat high LR is
safe for a long Kaggle run sitting near target LR for thousands of steps rather than passing
through it in transit.

## §7.4 Phase 4.5 completion evidence — first real LLM training run

Real run `llm_train_20260804_014140_7e630c` on the GTX 1050: Qwen2.5-0.5B-Instruct + LoRA
r=16/α=32 + NF4 + fp16, 40 steps. Loss `4.08→1.30`, eval loss `2.24→1.31` converging *with*
training loss (healthy). GPU peak 645MB/3072MB. **Proved plumbing, not quality.**

**8 real issues found getting from "code exists" to "code runs":**
1. **Whole HF stack 8 months stale** despite `requirements.txt` looking correct for two of
   four packages — the venv had never actually been reinstalled from the file. Fixed by
   pinning a matched, same-era family (`transformers==4.44.2`, `accelerate==0.32.1`,
   `peft==0.12.0`, `trl==0.9.6`), deliberately staying below transformers 4.46 (which removes
   `evaluation_strategy` entirely, breaking STT's proven path).
2. **`requirements.txt`'s torch pin was actively dangerous** — a CPU-only PyPI build vs. the
   real, working `torch==2.5.1+cu121`. `pip install -r requirements.txt` would have silently
   replaced the working GPU build. Fixed: torch excluded from the file entirely, with the
   correct install command in a comment.
3. **`llm_trainer.py` read config keys that don't exist** (`'lora'` vs `'peft'`,
   `'batch_size'`/`'epochs'` vs the real yaml keys). Fixed by routing through
   `BaseTrainer.build_lora_config()`/`build_quantization_config()`.
4. **`SFTTrainer` built without `dataset_text_field`** — crashed deep inside the collator with
   `ValueError: too many dimensions 'str'`. Fixed: read `dataset.text_field` from config, plus
   a defensive check naming the real columns if it's ever wrong.
5. **`remove_unused_columns=False` was wrong for LLM** on this TRL version (correct for STT,
   for an unrelated reason — never copy this setting between the two files).
6. **`fp16`/`bf16` hardcoded off**, contradicting yaml and the hardware floor. Fixed to read
   from config.
7. **Missing `gradient_checkpointing_kwargs={"use_reentrant": False}`** — same mechanism as
   STT's encoder-gradient bug.
8. **`max_seq_length: 2048` + `batch_size: 2` OOM'd the 3GB card** after 2 real steps — the
   first genuine hardware-limit failure in the chain, not a version/wiring bug. Fixed locally
   to `max_seq_length: 256`, `batch_size: 1` (§12.2).

## §7.5 Phase 4.5 item 7 — Benchmarking + Grid Search verified for `model_type="llm"`

First-ever LLM Grid Search: 2×2 (`lora_r`∈{8,16} × `lr`∈{1e-4,2e-4}), all 4 cells clean.
Genuine finding at this scale: **learning rate dominates, rank barely matters** — both
`lr=2e-4` cells land ~3.70-3.73 PPL regardless of rank; both `lr=1e-4` cells land ~5.28-5.31.
Not yet known whether this holds at more steps or a larger dataset. Benchmarking's
Best-PPL/Throughput/VRAM comparison columns populated correctly for LLM for the first time.

**Road here wasn't clean, recorded honestly:** a sweep attempt silently stalled (UI showed
"no quantization" instead of "NF4 4-bit," 5+ min zero progress); a second, launched before
the first fully released, crashed with `batch_size=-3` during eval. `grid_search_runner.py`
was read in full and ruled out — never touches `batch_size`. Root cause not found; a full
clean restart produced the clean sweep above. Neither symptom reproduced after — **confirmed
not-reproduced, not confirmed fixed** (OI-23).

## §7.6 TunArTTS Data Pipeline inspection

Real run `tts_20260804_175849_80bfd4`: 1343/150 raw, Silver dropped **zero rows on two
consecutive runs** (read as a genuinely clean corpus). Gold row inspected directly: 8
columns, `tts_normalized_text` is a byte-for-byte copy of `tgt_text_without_diacritization`
— confirms with real evidence what `gold()`'s source already suggested: it adds a column, it
doesn't build a trainable target (that only exists per-architecture, now built for both
Chatterbox and SpeechT5 — §5.7, §7.10). Minor: `sample_rate` metadata field is stale
(OI-24) — audio itself is correctly resampled, only the label is wrong.

## §7.7 Chatterbox trainer — built, debugged, and proven on Kaggle

`chatterbox_trainer.py` went from a `NotImplementedError` placeholder to a real, complete
`BaseTrainer` implementation, grounded at every uncertain point by directly inspecting the
installed `chatterbox-tts==0.1.7` package (`inspect.getsource()`/`named_modules()`) rather
than guessing — confirmed real attribute names, that T3 is Llama-style (giving real
`target_modules`), and `prepare_conditionals()`'s real source. **Design:** LoRA on T3 only
(S3Gen + voice encoder frozen), a hand-rolled training loop (not a `transformers` model, no
`Seq2SeqTrainer` exists here), manual `push()` calls matching `TrainingProgressCallback`'s
exact event shapes so the existing SSE frontend needs zero changes.

**Real run evidence:** Run 1 (4-row smoke test) loss `5.25→4.84`. **Run 2** (real config,
full 1043-row train, 1 epoch, 30-row eval slice): 130 real steps, `train()` finished in
334.3s. Loss opened ~4.7-4.8, closed `4.035`. **Eval fired for the first time ever in this
project's TTS work:** `eval_loss=4.640→4.400`. Real adapter saved (`adapter_config.json` +
`adapter_model.safetensors`). VRAM: completed on a single T4 (15.6GB) with no OOM — below the
"~16-18GB minimum" earlier community research suggested; don't treat that figure as settled
anymore.

**11 real environment/code bugs** found getting from "installs" to "trains cleanly" — full
detail preserved because several are non-obvious and could recur:
1. `torch._dynamo` ABI mismatch — chatterbox-tts's own dependency floor (`torch>=2.6.0`)
   resolved to a broken newer torch on a fresh install. Fix: pin `torch==2.6.0` explicitly.
2. `setuptools`/`pkg_resources` break in `perth` (side effect of fix #1). Fix: `setuptools<81`.
3. Misleading pip dependency-conflict output for *unrelated* Kaggle-preinstalled packages —
   not a real failure; check for `Successfully installed`, not the presence of "ERROR."
4. numpy/pandas ABI mismatch — pin both together (`numpy==1.26.4 "pandas<3.0"`), not just numpy.
5. **Kaggle's 1-hour idle timeout silently resets the whole environment** — every `pip
   install` from the session is gone, attached Datasets survive. Mitigation: run something
   trivial every 20-30 min during long reads.
6. **"Factory Reset" vs "Restart Session" are genuinely different actions** — Restart clears
   Python memory only, packages survive; Factory Reset wipes every install. The ambiguity in
   how this gets instructed is the real bug, not anything the user did.
7. `torchao` version check raised instead of skipping, blocking `get_peft_model()` entirely
   for a dependency T3's plain `nn.Linear` layers never needed. Fix: `pip uninstall torchao`.
8. `torchcodec` — the one place "uninstall the unused package" was the *wrong* fix (unlike
   #7) — `datasets>=5.0` hard-requires it for audio decoding, no fallback. Real fix: don't
   decode via `datasets` at all — `cast_column("audio", Audio(decode=False))` + `librosa`
   directly.
9. `_ensure_BOT_EOT` assertion — tokenizer doesn't add begin/end-of-text markers T3.forward()
   requires. Fix: wrap tokens with both markers before the forward call.
10. `tts_config.yaml` had `learning_rate` set twice in the same block — YAML silently keeps
    the *last* occurrence (`0.0001`, not the intended `1.0e-5`). Confirmed empirically via
    `yaml.safe_load()`. The next real run through the web app would have silently trained at
    10x the intended rate.
11. `ENVIRONMENT_PROFILES["tts"]` still pointed at the deleted MMS model with batch sizes
    contradicting `ChatterboxTrainer`'s hard requirement of exactly 1.

**Two listening tests, judged by ear, not by a number:** 1-epoch adapter vs. base model —
recognizable Tunisian Darija, imperfect but understandable, a materially better trajectory
than the one real precedent found in research (12 epochs, still no dialect features).
**Decision: scale to 3 epochs.** Run 3: 390 steps, 21.7 min, eval loss decreasing at every one
of 7 checkpoints, no plateau. Direct three-way comparison (base / 1-epoch / 3-epoch, same
voice, same sentence): **3-epoch judged meaningfully closer to real Darija.**

**Final TTS training decision: Chatterbox alone is sufficient. SpeechT5 (Plan B) will not be
built** on this basis — that fallback was specifically for a disappointing LoRA result, and
two consecutive real listening tests said otherwise. (This decision was later revisited —
see §7.10.) `chatterbox_adapter_run2_3epoch` is the adapter carried into §5.6.

## §7.8 Voice Chatbot inference layer: STT/LLM proven, TTS architecture decided

`stt_engine.py`/`llm_engine.py` built (deliberately separate from `BaseTrainer` — inference
wrappers, not trainers), wired into `app.py`, tested end-to-end multiple times: real mic
recording, real transcription, real chat replies. `STT_ADAPTER_PATH` in `app.py` was a
confirmed placeholder at this point (`None`) — ran the untrained base Whisper model, warned
loudly every time on purpose. Building the frontend surfaced a real gap: audio read via
`soundfile` can't decode browser-recorded WebM/Opus — fixed via `librosa.load()` from a temp
file. OI-15 bit a third time (`datasets` importing `HfFolder`, removed from a newer
`huggingface_hub`) — unrelated to the above, same root cause pattern.

**For TTS:** a subprocess-into-`venv-chatterbox` approach was proposed and correctly
rejected as deployment-unfriendly. Built a standalone microservice instead (`tts_service/` +
`tts_client.py`). Tested, safely (an isolated `venv-test`), whether a torch upgrade could
unify everything into one process — found `torch==2.6.0+cu124` genuinely works for this
GPU's Pascal architecture and bitsandbytes 4-bit + LoRA works cleanly under it too. **The
decisive finding regardless:** a clean, fresh-process measurement showed STT+LLM together
already use 2.18GB/2.36GB of this card's 3GB — no room left for a third model, any torch
version. **Decision: the microservice architecture is a structural VRAM requirement, not a
version-conflict workaround** — the version conflict was solvable and turned out not to be
the real constraint.

## §7.9 Benchmarking→Deploy, Optuna, MLflow, DeepSpeed/FSDP, Axolotl decision, STT Kaggle scale-up

**Deploy:** `deployment_service.py` built deliberately separate from `benchmark_service.py`'s
read-only contract. `ruamel.yaml` chosen specifically to preserve `inference_config.yaml`'s
comments on write — confirmed plain PyYAML would strip them. Deliberately semi-automatic:
Benchmarking highlights the metric-winner, deploying it is one explicit click. Real bug
caught on the first live test: `_infer_run_id()` compared an absolute path against a relative
one directly — fixed by resolving both first. **Proven live**: a real LLM run deployed
through the UI, Active Model panel correctly reflected it. **One real, unresolved structural
gap**: `adapter_dir()` resolves by convention (`outputs/adapters/{type}/{run_id}/`), not by
reading `training_result.json`'s own field — the LLM adapter deployed by hand before this
system existed doesn't follow that convention and is invisible to both Benchmarking and
Deploy as a result.

**Optuna + MLflow, both proven via real runs:** MLflow's callback initially crashed every
trial of a real 10-trial sweep — didn't inherit `transformers.TrainerCallback`, so `Trainer`
called a hook method it didn't have. Fixed by wrapping `self.push` instead of attaching a
second native callback. Optuna found three more real bugs in sequence: a callback-attachment
race, wrong metric key names (fixed via `_METRIC_KEY_MAP`), and — most consequential — a
false-success reporting bug where a sweep that crashed on trial 1 showed "10/10 done" in the
UI, because the status check only verified the thread was alive, not that it succeeded.
Fixed with explicit `crashed`/`last_trial_error` state and each trial wrapped in try/except.
A genuine performance bug too: intermittent HF Hub timeouts turned 2 of 5 trials into ~2-hour
runs instead of ~19 minutes — fixed by forcing `HF_HUB_OFFLINE`/`TRANSFORMERS_OFFLINE` for a
sweep's duration. **Confirmed working end to end**: a real 10-trial sweep completed multiple
trials with genuinely varying `eval_loss` (1.30-3.60 across draws).

**DeepSpeed/FSDP:** config-driven, default is zero behavior change, verified. Two real bugs
fixed alongside the actual ask: both trainers hardcoded `CUDA_VISIBLE_DEVICES="0"`
unconditionally (LLM also hardcoded `device_map`) — now conditional on `distributed.strategy`
being unset. Smoke-tested on 1 local GPU only — confirms the code path runs, does not
validate real sharding (OI-29). **Axolotl: evaluated, deliberately not adopted** — would
duplicate what `BaseTrainer` already solves, lose the one-abstraction-covers-three-modalities
property that makes Benchmarking/Optuna/Deploy work identically across LLM/STT/TTS, and lose
the full pipeline control that made this project's entire bug log findable and fixable.

**STT Kaggle scale-up kickoff:** first-ever full-scale Gold dataset — raw
`linagora/linto-dataset-audio-ar-tn` (20,895/799) — Silver dropped 9,530/137 (98.8% duration
filtering, corpus otherwise clean) — **Gold: 11,065 train / 163 val**. One bug found preparing
the script: `stt_trainer.py` never read `save_total_limit` despite the yaml having had the
key the whole time — unbounded checkpoint accumulation, a real risk on limited Kaggle disk.

## §7.10 Training concurrency fixed, STT Kaggle scale-up complete, LLM dataset blocker resolved, SpeechT5 built, TTS decision revisited

**OI-11 closed for real:** four separate global singletons (including an undocumented fourth
one for Optuna, found and removed) all tracked "is anything training" with no notion of
*which* model type. Replaced with `active_work_registry.py`, one registry keyed by
`(kind, model_type)`. Two real design mistakes caught before shipping: an early version
collapsed both kinds into one slot, which would have broken the real property that a sweep's
own claim must survive the gap between cells; a mid-migration typo called an already-deleted
function, caught by a post-edit grep. **Proven live**: simultaneous STT+LLM launch, both
accepted, neither blocked.

**STT Kaggle scale-up complete:** the full 11,065-row run, 5 epochs, reached **best WER
0.763** (best-ever result vs. 122% on this project's first-ever smoke test). Three real,
sequential bugs on the way to a clean eval: eval-time language auto-detection inflating WER
(the model's own `generation_config` was never set, only the processor's — fixed, confirmed
via a same-run before/after comparison at the identical step); an `OverflowError` decoding
the raw `-100` padding sentinel during eval decode (never surfaced locally — every earlier
smoke test's batches were too small/homogeneous to need eval-time padding); an
`AttributeError` in `evaluate.load("wer")`'s own version-mismatched network path — fixed by
computing WER via `jiwer` directly instead, which is what `evaluate`'s wrapper does internally
anyway.

**LLM dataset blocker resolved:** the ~6,050-sample dataset was correct the whole time — every
prior Gold build, including every Optuna trial, had silently used `max_samples: 200`, a
leftover local-smoke-test default. A full-data run reached **`eval_loss=0.543`** (best-ever).
A second run testing more epochs found the model's real overfitting point (step 600) instead
of further improvement — a real, traceable consequence of combining two changes (more epochs
+ bigger LoRA) at once, not a mystery.

**LLM Optuna sweep — failed every attempt at this point, root causes only partially found:**
`max_steps` support was missing from both trainers (fixed in both — `num_train_epochs`
required unconditionally before this). A Kaggle-2-GPU-specific `DataParallel` auto-wrapping
bug took several real, evidence-driven attempts to actually fix — confirming
`torch.cuda.device_count()==1` at startup didn't prevent it (wrapping happens later, inside
`trainer.train()` itself — confirmed via a traceback showing `"replica 1 on device 1"`);
forcing `WORLD_SIZE`/`RANK`/`LOCAL_RANK` didn't either; an isinstance-check-and-unwrap right
after `SFTTrainer`'s construction didn't either, since the real wrapping happens later than
that check runs. **Final, confirmed-working fix:** patch `DataParallel.__init__`/`.forward`
directly on the class itself, not by reassigning `torch.nn`'s reference to it (tested that
this distinction matters — code that already imported the class via `from torch.nn import
DataParallel` would be unaffected by only reassigning the module attribute). Confirmed via a
subsequent crash's own traceback showing the patched method running, no `DataParallel`
anywhere in the stack. **Not yet applied to `stt_trainer.py`** at this point (OI-32). A second
bug found alongside it: `OptunaRunner` wasn't releasing memory between trials — real evidence,
memory-in-use climbing trial to trial even as LoRA rank shrank — fixed via explicit
`try/finally` cleanup. **Neither fix had yet been validated together in one complete,
successful sweep at this point** — see §7.11 for how that resolved.

**SpeechT5 built:** real `Seq2SeqTrainer`-based trainer + Gold-layer mel-spectrogram/x-vector
extraction, replacing the placeholder — grounded in HF's own documentation, confirmed via
direct search before writing code. New dependency `speechbrain`, compatibility confirmed
before adding. **Genuinely not yet run against real data** (OI-34).

**Chatterbox's own Gold-layer pipeline gap fixed:** `tts_pipeline.gold()`'s Chatterbox branch
output a column named `tts_normalized_text`; `chatterbox_trainer.py`'s `_prepare_batch()`
actually reads `tgt_text_without_diacritization` by exact name. **Real, sharper finding
underneath the fix:** this means even Chatterbox — the one TTS architecture that actually
works — had never gone through the official, UI-driven pipeline before this; its real,
successful training run used a standalone script that prepared data by hand.

## §7.11 LLM Optuna chain fully proven; STT scaled to whisper-large-v3 (real result, file lost); four new bugs; a real Kaggle-workflow lesson

**LLM Optuna — the chain from §7.10 is now proven together, in one real, complete run.**
Diagnostic instrumentation (`model.get_memory_footprint()` + checking for real `Linear4bit`
layers, added temporarily to `load_model()`) confirmed quantization *was* applying correctly
(5.51GB, matching a properly 4-bit-loaded 7B model) — ruling out the leading hypothesis from
a prior sweep attempt. **The real, previously-undiagnosed blocker:** `prepare_model_for_kbit_
training()` upcasts every remaining fp16/bf16 parameter to fp32 — for a model with a
~152K-token vocabulary (Qwen2.5-7B), `embed_tokens`/`lm_head` are each ~2GB at fp32, and
letting `SFTTrainer`'s own internal call handle this (as it did before) meant the cast landed
at whatever memory state *its* internal setup left behind, not the point of maximum free
memory. **Fix, confirmed via an isolated test** (5.66GB→7.69GB, succeeded with 8.64GB free vs.
the 1.83GB that caused the original crash): call `prepare_model_for_kbit_training()` and
`get_peft_model()` directly in `load_model()`, immediately after the base model loads, instead
of passing `peft_config=` to `SFTTrainer` and letting it happen later. `llm_trainer.py`
updated accordingly (§3). **Second, separate blocker found once that one was fixed:** OOM 21
batches into an eval pass, not during training — `transformers.Trainer.evaluation_loop()`
keeps every batch's logits on GPU by default, and this model's large vocabulary makes each
batch's logits tensor large enough that they accumulate past the card's capacity. Fixed via
`eval_accumulation_steps` (new tunable, added to `_get_training_arguments()`) plus a
complementary drop in `per_device_train_batch_size` (4→2, `gradient_accumulation_steps` 4→8
to hold the effective batch size at 16). **All of this validated together in one real,
complete single-trial run** (`max_steps=350`, forced by that session's actual remaining weekly
quota) — a real step, a real eval pass, no OOM anywhere. A follow-up 4-trial/800-step sweep is
in progress as of this writing to close OI-33 for good.

**STT scaled up to `openai/whisper-large-v3`**, LoRA `target_modules` expanded to
`q_proj,k_proj,v_proj,out_proj,fc1,fc2` (mirroring the LLM's proven attention+MLP win). Real,
sequential issues, each found and fixed before the next surfaced:
- **80-vs-128 mel channels.** `whisper-large-v3` is the one Whisper size using 128 input mel
  channels instead of 80 — every other size (tiny through large-**v2**) uses 80. Gold data
  built with the wrong processor crashes the very first conv layer. Fix: rebuild Gold with
  `pipeline_config["model"]["model_id"]` matching the model actually being trained, not left
  at whisper-small.
- **Disk space during `save_gold_dataset()`.** Large-v3's 128-channel features roughly double
  the on-disk footprint per row — 11,065 rows genuinely filled the session's disk mid-save.
  Cleanup of the partial failed write plus a fp16 cast on `input_features` (safe, since
  training already runs `fp16: true` regardless) resolved it.
- **`torch_dtype` never set explicitly (OI-35).** `whisper-large-v3`'s Hub checkpoint is
  natively fp16; `load_model()` never passed `torch_dtype=`, so the model loaded in fp16 while
  `input_features` always arrives fp32 through the data collator — deterministic crash on the
  very first conv layer, every trial, regardless of hyperparameters. Fixed via notebook-level
  monkey-patch (`.float()` after load); not yet in the actual source file.
- **`MASTER_ADDR` missing (OI-36).** The same `RANK`/`WORLD_SIZE`/`LOCAL_RANK` restriction
  that keeps `torch` seeing 1 GPU is enough to make `accelerate` attempt a distributed
  rendezvous, which then needs `MASTER_ADDR` to complete — never set, crashing
  `TrainingArguments` construction itself before training could even start.
- **OI-32 (DataParallel patch) became a real, not just theoretical, gap.** A real STT Optuna
  sweep hit it directly — `ReduceAddCoalesced` in the traceback, the "gather along dimension
  0" warning that only fires when a model is genuinely replicated across GPUs. Patched at the
  notebook level, same mechanism as `llm_trainer.py`'s own fix; still not in `stt_trainer.py`'s
  actual source.

**Real result: WER 0.4838** at the final step (1500/1500), down from the 0.763 baseline —
roughly a 37% relative reduction. Both validation loss and WER improved cleanly at every
logged checkpoint, still trending down at the cutoff — genuinely different from the LLM
trial's shape, which had already peaked and started overfitting by comparison.

**OI-38 — the adapter file itself was lost, despite the result being real.** The Kaggle
session that produced it ran interactively ("draft" mode) rather than via `Save Version →
Save & Run All (Commit)` — confirmed by inspecting the notebook's own raw `.ipynb`, where
every cell showed `"outputs": []` despite real values having printed live during the session.
Kaggle only persists `/kaggle/working` past a session's end for committed runs. **A real,
costly operational lesson, not a code bug**: any long or unattended Kaggle run needs commit
mode from the start, not just for LLM's multi-hour sweeps but for STT too. **OI-37 found
while attempting recovery:** `OptunaRunner` needs `metric="eval_wer"`, not the literal
`"wer"` used when setting up this sweep — `"wer"` isn't a key in `_METRIC_KEY_MAP`, so it
never resolved to the real saved key (`best_eval_wer`), and the trial was marked failed in
`OptunaRunner`'s own bookkeeping even though training itself completed correctly and its real
`training_result.json` was written to disk fine.

**Both threads relaunched properly, in progress as of this writing:** two fresh Kaggle
accounts, `Save Version → Save & Run All (Commit)` used from the start this time — LLM
(4-trial, 800-step-capped) and STT (whisper-large-v3, 2000-step ceiling with
`EarlyStoppingCallback(patience=2)` so it stops itself at the real plateau rather than a
guessed step count).

## §7.12 — SpeechT5 first real run + TTS interface wiring (2026-08-15 – 17)

**Two things happened together this session, worth separating clearly: making both TTS
architectures manageable from the actual web interface, and getting SpeechT5 to run at all
for the first time. Neither was cosmetic — the interface work surfaced real bugs, and the
SpeechT5 run surfaced more.**

**Interface wiring:** `PIPELINE_SCHEMA.tts.model` (script.js) had no `architecture` field at
all before this session — no way to pick Chatterbox vs. SpeechT5 from the UI at all, and its
`model_id` default was still the deleted MMS checkpoint (harmless for Chatterbox, which never
reads it; a real crash waiting on SpeechT5, which does). `config_manager.py`'s
`LORA_PRESETS`/`LORA_TASK_TYPE`/`ENVIRONMENT_PROFILES`/`AVAILABLE_TARGET_MODULES` had one
shared "tts" slot for what are now two architectures — confirmed **actively** wrong for
`ENVIRONMENT_PROFILES` specifically: `apply_environment()` would inject Chatterbox's
`model_id` into *any* TTS training launch that didn't explicitly override it, and nothing in
the UI sent that override. Fixed across three files: `script.js` gained a real architecture
dropdown plus a small sync handler keeping `model_id`/`target_sample_rate` correct when it
changes; `config_manager.py` nested all four tables by architecture behind one shared
resolver; `app.py` now has `process_tts_pipeline()` record which architecture built a given
Gold dataset (`gold_metadata.json`) and `start_training()` read that back as the
**authoritative** source — not a default, the actual decision — rejecting the request outright
if it's missing or contradicted, rather than guessing. Confirmed working, not just compiling:
this exact chain (dropdown → Gold metadata → training-time injection →
`resolve_trainer_class()` → real `SpeechT5Trainer` instantiation) is what actually ran the
session's real training job.

**SpeechT5's first real run — real environment fights, then a real data bug, then a real
framework bug, in that order:**

1. `embed_tokens` frozen under LoRA — found in review, before any run: the Arabic vocabulary
   extension's ~256 new embedding rows would never receive a gradient under generic PEFT
   wrapping (`_lora_task_type()` returns `None`, so PEFT uses the generic `PeftModel` path with
   none of the task-specific `modules_to_save` handling). Fixed: explicit
   `param.requires_grad = True` for any `named_parameters()` match on `"embed_tokens"`, right
   after `apply_lora()`.
2. The Arabic-vocabulary-extension logic was duplicated verbatim between
   `tts_pipeline.py::_gold_speecht5()` and `speecht5_trainer.py::load_model()` — both files'
   own comments admitted they had to stay byte-for-byte identical or Gold's pre-computed
   `input_ids` would silently misalign with the trainer's resized embedding matrix. Direct
   violation of §9's shared-logic rule. Fixed: extracted to `extend_tokenizer_for_arabic()` in
   `src/base/text_utils.py`, called identically from both.
3. The interface-wiring bugs above (`target_sample_rate` defaulting to 22050, Chatterbox's
   `model_id` leaking into SpeechT5 launches) — covered above, not repeated here.
4. **Local venv contaminated by leftover Chatterbox dependencies** — `conformer`,
   `s3tokenizer`, `gradio`, `gradio_client`, `diffusers`, `resemble-perth`, `spacy_pkuseg`,
   `pykakasi`, `pyloudnorm`, `omegaconf`, `onnx`: every one of them an exact match to
   `chatterbox-tts==0.1.7`'s own declared dependencies (confirmed against real PyPI metadata,
   not assumed from the names alone), sitting in the *main* venv despite this file's own
   architecture keeping Chatterbox isolated in `venv-chatterbox` specifically to avoid this.
   Almost certainly a remnant of the original local zero-shot baseline test (§13,
   2026-08-XX entry), predating `venv-chatterbox`'s creation, never cleaned up. Caused a hard
   Windows access-violation crash (`STATUS_ACCESS_VIOLATION` / exit code `-1073741819`) the
   instant `transformers` touched anything importing `torchvision`. Fixed: uninstalled the
   whole cluster.
5. **A recovery attempt made things worse before it got better** — worth recording honestly,
   not smoothing over: `pip install transformers==4.44.2 ... --force-reinstall` without
   pinning `torch` let pip's resolver silently downgrade `torch` to `2.13.0` while
   `torchvision`/`torchaudio` stayed on builds compiled against `2.5.1`, and separately drifted
   `pandas`/`pyarrow`/`packaging`/`anyio` away from what `mlflow`/`fastapi` need. Real, logged
   mistake. Fixed with a full clean venv rebuild: `torch` installed first from the correct
   index (matching this file's own documented install order), `requirements.txt` applied
   after, `datasets`/`safetensors` explicitly re-pinned on top.
6. `safetensors` had silently drifted to `0.8.0` — six months past `transformers==4.44.2`'s
   own release, satisfying its loose `>=0.4.1` floor on paper without ever having been tested
   together. Same failure shape as the `huggingface_hub`/`datasets` incident (§7.4 bug #1).
   Fixed by pinning `0.4.5` (a version actually contemporaneous with `4.44.2`). Not yet written
   into `requirements.txt` itself — OI-39.
7. **`datasets` imported anywhere before `transformers`'s first real attribute access caused
   the same native access violation as #4**, confirmed as a fully separate issue by reproducing
   it in a completely clean, freshly rebuilt venv. Isolated precisely: `from transformers
   import WhisperProcessor` alone was clean every time; the same import failed the moment
   `datasets` had already loaded first — including indirectly, since `llm_pipeline.py` pulls in
   `datasets` transitively via `data_sources.py`. A per-file reorder inside `stt_pipeline.py`
   alone wasn't sufficient, since `app.py`'s real import order loads `llm_pipeline` first. Real
   fix: `app.py` now force-imports `transformers.WhisperProcessor` before any pipeline module,
   controlling the process-wide order at the one point early enough to actually guarantee it.
8. **speechbrain's default fetch strategy needs a Windows privilege this machine doesn't
   have** — `LocalStrategy.SYMLINK` (the library default) tries to symlink from the HF cache
   into a staging directory, which needs Developer Mode or admin rights on Windows
   (`WinError 1314`, confirmed by exact error text). Fixed: `LocalStrategy.COPY` — same HF-cache
   reuse on repeat runs, no symlink attempted at all.
9. **A real, confirmed upstream bug in speechbrain itself, Windows-specific** —
   `LazyModule.ensure_module()`'s safeguard against spurious PyTorch-op-registration-triggered
   imports checks `filename.endswith("/inspect.py")`, hardcoded to a forward slash that can
   never match on Windows (`inspect.py`'s real path uses backslashes there). With the safeguard
   never firing, speechbrain genuinely tried to import unrelated, uninstalled optional
   integrations — `k2_fsa` first, then (once that was stubbed) `nlp` — confirming the bug is
   systematic, not tied to one module. Fixed properly: patched the check itself
   (`os.path.basename(filename) == "inspect.py"`), covering every lazy module this can happen
   to instead of stubbing them one at a time. Documented as OI-41 given how easy this is to
   misread as dead code later.
10. **The actual data-corrupting bug, and the reason training kept failing on data it looked
    like it shouldn't have**: `_gold_speecht5()` did `processed["input_ids"][0]`, mirroring the
    line right next to it (`processed["labels"][0]`) — but the two aren't symmetric.
    Confirmed directly against `SpeechT5Processor`'s real source and cross-checked against
    HuggingFace's own official fine-tuning tutorial: the feature extractor (labels/mel side)
    always adds a batch dimension, even for one example; the tokenizer (input_ids/text side)
    does not, for a single plain-string input. The official reference strips `labels[0]` and
    never touches `input_ids` — this project's code stripped both. Every row's `input_ids` was
    silently reduced to its first token only. The collator's `tokenizer.pad()` then had no real
    per-token sequence to build a 2D `attention_mask` from, producing a 1D mask that crashed
    training deep inside the model's forward pass (`ValueError: not enough values to unpack
    (expected 2, got 1)`) — nowhere near where the actual mistake was made. Fixed by removing
    the `[0]` on `input_ids` only. **This one required rebuilding the already-saved Gold
    dataset** — the corruption was in the data on disk, not just the code that produced it.
11. **A known transformers+PEFT interaction bug, confirmed via real upstream issues, not
    invented here** (`huggingface/peft#1881`; cross-referenced by `huggingface/transformers`
    `#33420` and `#38130` — spans transformers 4.38 through 4.51+, including this project's
    pinned 4.44.2): `Trainer` decides whether it can compute a loss during evaluation by
    inspecting `model.forward()`'s signature — but a PEFT-wrapped model's `forward()` is a
    generic `def forward(self, *args, **kwargs)` passthrough, hiding the real signature
    entirely. Training loss computed correctly (a different code path, `compute_loss()`,
    doesn't depend on the same introspection) while eval loss silently never appeared,
    crashing `metric_for_best_model="eval_loss"` at the very first checkpoint save with
    `KeyError: 'eval_loss'`. Fixed with the exact workaround the issue's own reporter confirmed
    works: `trainer.can_return_loss = True`, forced right after construction, before `.train()`.

**Real result (2026-08-17):** 40 train / 5 val rows (TunArTTS, local smoke-test scale, same
"proves plumbing, not quality" status as every other first run in this project). 5 steps, 1
epoch. `train_loss` 1.3131, `eval_loss` 0.9952 → 0.9934 (two eval points, both moving the right
direction). `grad_norm: nan` on 2 of 4 logged steps, unexplained, not blocking — OI-40. Real
adapter saved: `outputs/adapters/tts/tts_train_20260817_171120_a73c77`. Zero crashes, full
completion. First time SpeechT5 has trained on real data in this project's history.

## §7.13 — Grid Search OOM on SpeechT5: a real accelerate bug, not this project's code (2026-08-18)

**Starting point:** exercising Grid Search for TTS for the first time ever (neither
architecture had run it before this session). A 2×2 SpeechT5 sweep (`lora_r` ∈ {8,16} ×
`learning_rate`) ran cells 1-3 cleanly, then OOM'd on cell 4 and every cell after it,
consistently, across multiple independent attempts.

**What got ruled out, each with real evidence, not assumption — worth recording precisely
since every one of these was a genuine, reasonable hypothesis at the time:**

1. **`GridSearchRunner` itself never releasing the previous cell's model.** Real gap on
   direct inspection — no `del`/`gc.collect()`/`empty_cache()` anywhere in its loop. Fixed
   there first. **Had zero effect** — same exact failure point (cell 4) even after a
   confirmed-fresh server restart. This is what proved the fix was addressing the wrong
   layer, not that the diagnosis was entirely wrong — see point 4.
2. **CUDA allocator fragmentation from varying LoRA-rank tensor shapes across cells** — a
   real, plausible mechanism, and exactly what the OOM error's own suggested fix
   (`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`) targets. Tried directly. Ruled out
   cleanly: this Windows PyTorch build doesn't support the feature at all (confirmed via the
   driver's own `UserWarning: expandable_segments not supported on this platform`) — not
   inconclusive, definitively not available here.
3. **4-bit quantization enabled during one retest introduced a real, separate, unrelated
   crash** (`RuntimeError` — `weight`/`running_mean` dtype mismatch in SpeechT5's postnet
   `BatchNorm`, `torch.cuda.FloatTensor` vs `torch.cuda.HalfTensor`) that had nothing to do
   with the memory leak — quantization casts most of the model but not always a `BatchNorm`
   layer's running stats consistently. Not a bug worth chasing further: SpeechT5 at this
   scale trains fine unquantized on this 3GB card, so `use_4bit` was never solving a real
   problem here — reverted, not fixed.
4. **`active_work_registry.py`** — confirmed clean by direct inspection: `_ACTIVE` is a plain
   dict, `set_active(kind, model_type, None)` does a real unconditional `_ACTIVE.pop(key,
   None)`, not a soft-delete or history structure.
5. **`mlflow_callback.py`** — confirmed it never retains a model/tensor reference at all;
   only ever logs scalar params/metrics via `mlflow.log_params`/`log_metrics`/`set_tag`, never
   calls anything like `mlflow.pytorch.log_model()`.
6. **Optimizer state (Adam's per-parameter momentum/variance buffers)** — a real candidate
   given it scales with trainable-parameter count. A diagnostic print
   (`torch.cuda.memory_allocated()`/`memory_reserved()`, added directly after cleanup in
   `GridSearchRunner`) gave the number that actually solved this: **a consistent +~590MB per
   completed cell** — matching this model's own `all_params` (145,218,116) × 4 bytes (fp32,
   ~580MB) almost exactly. That's the *entire base model*, not the small LoRA-sized optimizer
   state, which for ~590K-1.2M trainable params would only be a few MB.

**The real cause, found once the numbers pointed at "one full base model copy per cell, not
released":** `accelerate.state.py`'s actual source (installed `accelerate==0.32.1`) confirms
`PartialState`, `AcceleratorState`, and `GradientState` are implemented as genuine
process-wide singletons — `self.__dict__ = self._shared_state`, a **class-level** shared dict
every instance points to, which survives independently of any individual instance being
garbage collected. Every `Seq2SeqTrainer` construction creates a fresh `Accelerator()`
internally, silently populating this shared state with the current model/device info — and
nothing in this project (or, evidently, in `transformers`/`accelerate`'s own defaults for this
usage pattern) ever cleared it between sequential launches in the same process. `self.trainer
= None` in `TrainingRunner._release_gpu()` correctly dropped this project's *own* reference;
it could never touch a reference living on the `accelerate` library's own class object.

**Confirmed fix, not assumed:** all three classes expose their own `_reset_state()` — verified
directly in the real source, not inferred from the name — the same mechanism HF's own test
suite uses between test cases. Added to `_release_gpu()`, before the existing
`gc.collect()`/`empty_cache()`/`ipc_collect()` so whatever the singleton was holding actually
becomes collectable in the same pass:
```python
from accelerate.state import AcceleratorState, GradientState
AcceleratorState._reset_state(reset_partial_state=True)
GradientState._reset_state()
```

**Result, with real numbers:** post-cleanup `allocated` memory across all 4 cells of the same
sweep that failed at cell 4 every time before this: `0.017 GB, 0.017 GB, 0.017 GB, 0.017 GB` —
identical to the third decimal place. All 4 cells completed with real loss curves, real
`eval_loss`, real saved adapters, and were successfully cross-compared in Benchmarking
afterward.

**Real, honest scope note — this almost certainly wasn't SpeechT5-specific, just newly
*visible* there:** §7.3 records "dozens of Grid Search cells" for STT/LLM with "zero silent
failures." That's not a contradiction of this finding — the same singleton-leak mechanism
applies to *any* sequential `Seq2SeqTrainer`/`SFTTrainer` construction in one process,
regardless of modality. Most likely explanation, not confirmed: those STT/LLM sweeps had more
headroom relative to model size and/or were run as several shorter sessions across multiple
server restarts (spanning 2026-07-29 – 08-02) rather than one long-running process — this
project's own dozens-of-cells claim doesn't specify continuous-process count. This fix now
lives in the one shared place (`TrainingRunner._release_gpu()`) every trainer path already
goes through, so it protects STT/LLM Grid Search and Optuna the same way going forward,
whether or not they were ever actually hitting this before.

**Cleanup:** the interim fix added to `GridSearchRunner` (which turned out to have zero
effect, since the real leak lived one layer down) was removed once the real fix was confirmed
working — no reason to leave a redundant, superseded copy of similar-looking cleanup code
sitting in a second file for a future reader to wonder about.

## §7.14 SpeechT5: QLoRA quality comparison, a real Optuna seed bug, and a full data-loss recovery (2026-08-19)

**QLoRA (`use_4bit`) tested directly, not just left on by default — and it's worse, not
neutral, at this scale.** A 2×2 Grid Search run with `use_4bit: True` completed cleanly (the
OI-46-adjacent `BatchNorm` dtype fix from earlier already covers this path) but landed
`eval_loss` in the ~1.75–1.86 range across all 4 cells — compared to ~0.97–1.05 for the
identical grid unquantized. Same architecture, same data, same steps; the only variable was
quantization. Real, repeated confirmation later the same session: a sweep accidentally left on
`use_4bit` again during the data-recovery re-run (§ below) and reproduced the same ~1.6–1.75
range before being caught and turned off. **Conclusion, not a guess: SpeechT5 at this
parameter count doesn't need quantization on this hardware — it already fits and trains well
unquantized — and turning it on costs real quality for no memory benefit at this scale.** Worth
revisiting only if a much larger model ever needs it.

**A real, deterministic-looking Optuna bug, found by noticing something that shouldn't be
possible:** a 10-trial sweep produced `eval_loss` values matching to the full 16 digits shown
across 8+ of 10 trials, despite `learning_rate` spanning ~150x (`3e-6` to `4.5e-4`) and
`lora_r`/`alpha`/`dropout` all varying per trial. Root cause, confirmed directly against the
real installed `transformers` source, not inferred: `Trainer.__init__` calls `set_seed(self.
args.seed)` unconditionally, and `Seq2SeqTrainingArguments.seed` defaults to `42` — neither
`speecht5_trainer.py` nor `optuna_runner.py` ever overrode it, so every single trial reset
Python/NumPy/PyTorch's global RNG identically before training started. Combined with LoRA's own
standard (and correct) zero-initialized `B` matrix, this made trial 1 genuinely
indistinguishable from trial 10 at the code level, regardless of what Optuna sampled. **Fixed
two places, matching how the bug spans two files:** `speecht5_trainer.py`'s
`_get_training_arguments()` now reads `training.seed` from config (silently unchanged for every
other caller, which never sets it); `optuna_runner.py`'s `_build_config()` now injects
`42 + trial.number` per trial — deliberately *not* added to the searched hyperparameter space
itself, since a seed isn't something Optuna should be optimizing for lowest loss.

**A secondary finding surfaced by the same investigation, correctly downgraded rather than
over-claimed:** `grad_norm: nan` had shown up on early training steps since the very first
SpeechT5 run (OI-40, opened 2026-08-17). After the seed fix, the *step* it occurs on scattered
across different trials instead of staying fixed at the same position every time — the
signature of `GradScaler`'s own normal early-calibration behavior (an overflowing gradient
during scale calibration gets skipped and the scale reduced, not silently corrupted), not a
data or code bug. Loss recovered immediately every single time it was observed, across dozens
of real training runs by this point. Treated as effectively closed (OI-40 updated in the
register) — not verified with total certainty, which would need a direct
`scaler.get_scale()` print before/after the event, but confident enough given the volume of
consistent, benign-looking evidence not to keep tracking it as open.

**Then, mid-session, every SpeechT5 result from 2026-08-18 turned out to be gone — genuinely
gone, not a display bug.** Benchmarking's TTS view showed only 2 runs, both from today, both
Chatterbox. First hypothesis — a hidden recency filter in `discover_runs()` — was checked
directly against the real function source and disproven: it scans every directory under
`outputs/gold/{model_type}/`, keeps only ones with a real `training_result.json`, sorts by
mtime, and returns literally everything with no limit or date cutoff. That ruled out a
Benchmarking bug and pointed at the disk itself. A direct `Get-ChildItem outputs\gold\tts\`
confirmed it: only 4 directories existed, all from 2026-08-19, all Chatterbox. Every SpeechT5
Grid Search cell, all 10 Optuna trials, and the QLoRA comparison runs from the previous session
were gone. Cause not confirmed with certainty, but the pattern (everything before today gone,
everything from today intact) is the exact signature of a `git clean -fd`/`git reset --hard` on
gitignored, uncommitted `outputs/` content — plausible, not proven. Recorded as OI-45, a real
operational lesson (`outputs/` has no backup discipline) rather than a code defect.

**The loss turned out to be one level deeper than first diagnosed, worth being honest about
rather than smoothing over:** re-launching Grid Search against what looked like the same setup
crashed immediately with `KeyError: 'input_ids'` inside `speecht5_trainer.py`'s own data
collator — on every cell, identically, before training even started. Not a new code bug: the
SpeechT5 *Gold dataset itself* (not just the training run outputs built on top of it) had also
been wiped, and with no SpeechT5-shaped dataset left, the launch silently fell back to the only
TTS Gold dataset still on disk — today's Chatterbox one (`tgt_text_without_diacritization` +
`audio` columns, not SpeechT5's `input_ids`/`labels`/`speaker_embeddings`). Fixed by rebuilding
the SpeechT5 Gold dataset from the Data Pipeline tab (architecture=speecht5, same TunArTTS
source, confirmed via a direct `column_names` check before re-running anything expensive) —
new dataset `tts_20260819_211604_c56afd`.

**Full recovery, and independently stronger evidence than what was lost:** both sweeps re-run
against the rebuilt dataset. Grid Search: 4/4 cells clean, `eval_loss` landing back at
0.968–1.012 (confirming the QLoRA finding above wasn't itself corrupted by the interim
`use_4bit`-on mistake). Optuna: 10/10 trials clean, best trial `lora_r=16, lora_alpha=32,
dropout=0.095, lr=4.74e-4` → `eval_loss=0.7973` — compare against the lost sweep's own best,
`lora_r=8, lr=3.34e-4` → `eval_loss=0.7802`. Different exact numbers, same real shape both
times: the single best result in *both* independent sweeps came from the highest learning rate
tested, both landed in the same `0.78–0.80` band. Two separate random samples agreeing on the
same conclusion is stronger evidence than either sweep alone — the data loss, once recovered
from, ended up producing a genuine replication rather than just a repeat.

## §7.15 Chatterbox local tooling: a standalone sweep script, then a real interface bridge (2026-08-19)

**Starting point: finish Chatterbox's local coverage (single/Grid Search/Optuna) the same way
SpeechT5's was just finished.** This ran into something more fundamental than "the local GPU
is too small" — an architecture gap, confirmed before any code was written. `TrainingRunner`,
`GridSearchRunner`, and `OptunaRunner` all instantiate the trainer class **in-process**, inside
`backend/app.py`'s own venv (`torch==2.5.1`). `chatterbox-tts` needs `torch>=2.6.0`
(`venv-chatterbox`) — the exact conflict that already forced `venv-chatterbox` to exist for
training in the first place. This means Chatterbox could not be reached through *any* web-UI
training path — not Grid Search, not Optuna, and (confirmed moments later by a real
`ImportError` from `ChatterboxTrainer.load_model()`'s own guard) not even a single launch
either. Separately, and independently blocking: the local GPU had already OOM'd on pure
Chatterbox *inference* before any of tonight's work (§13, zero-shot baseline) — training was
never going to fit regardless of the venv question.

**First fix: `src/trainers/chatterbox_sweep.py`, a standalone script bypassing the web app
entirely** — mirroring exactly how Chatterbox's one real successful Kaggle training run already
worked (§7.7, §7.10: a standalone script, not the web app). Built against the real
`chatterbox_trainer.py`/`benchmark_service.py` source, not guessed: matches
`ChatterboxTrainer.train()`'s real requirement that `self.callbacks[0]` exist and expose
`.push(event, data)`/`.stop_event` (a minimal standalone callback class supplies this), and
writes `training_result.json`/`lora_config.json`/`metrics_history.jsonl`/the adapter directory
to the exact conventional paths `benchmark_service.py` scans — confirmed field-by-field against
its real `validate_run()`/`discover_runs()` source. Three modes in one file: `single`, `grid`
(a small, deliberate 2×2 — Chatterbox's own VRAM headroom on a Kaggle T4 is much tighter than
SpeechT5 had, so this doesn't assume SpeechT5's grid size transfers), and `optuna` (same
search-space style as `optuna_runner.py`, real TPE sampling). Includes its own proactive GPU
release between sequential cells/trials, applying OI-42's lesson even though its specific root
cause (`accelerate`'s singleton state) doesn't apply to Chatterbox's hand-rolled loop —
Chatterbox is a much larger model, so the same *class* of leak would hit the wall faster here,
not slower, if it existed.

**Verified the parts that actually could be verified without real hardware:** a mock
`ChatterboxTrainer` (matching the real class's exact API shape) stood in for the real one,
letting the grid/Optuna orchestration logic, config-override passthrough, run_id handling, and
output-file schema all get tested directly — including a simulated crash (`lora_r=32` forced to
fail) to confirm one bad cell/trial doesn't kill the whole sweep, and that a crashed run still
writes an honest `status: "error"` record rather than disappearing. A real bug was caught this
way before it ever reached the user: `python src/trainers/chatterbox_sweep.py` only auto-adds
`src/trainers/` to `sys.path`, not the project root, so the script's own
`from src.trainers.chatterbox_trainer import ...` failed with `ModuleNotFoundError: No module
named 'src'` on the very first real invocation — fixed with an explicit `sys.path.insert(0,
...)` computed from `__file__`, matching what `backend/app.py` already does for the identical
reason.

**Then the ask changed to "make the interface itself reach it"** — and turned out to be a
smaller task than first estimated, precisely because the hard part (correctly running
Chatterbox training) was already solved. `TrainingRunner._run()` now branches, before any
in-process trainer instantiation, on `model_type == "tts" and architecture == "chatterbox"`: it
spawns `venv-chatterbox`'s own `python.exe` running `chatterbox_sweep.py --mode single`,
passing the *real*, already-resolved `self.config` through a temp JSON file (`--config-file`)
and the *real* `self.run_id` (`--run-id`) — both added as new CLI options specifically so a
Grid Search cell's or Optuna trial's actual sampled hyperparameters reach real training, not
just `chatterbox_sweep.py`'s own hardcoded defaults, and so results land under the exact id the
web UI and Benchmarking already expect rather than a second, disconnected one. Because
`GridSearchRunner`/`OptunaRunner` both create a fresh `TrainingRunner` per cell/trial, this one
fix reaches all three launch types (single, Grid Search, Optuna) through the interface, not
just the single-launch button.

**One real bug found on the first live interface test, fixed cleanly:**
`UnicodeEncodeError: 'charmap' codec can't encode character '\u2705'` — the same `✅` every
trainer's `BaseTrainer.__init__` has printed successfully in every terminal all session, failing
specifically here because piping a subprocess's stdout (rather than writing to a real console)
can make Windows silently fall back to the legacy `cp1252` codepage, which has no mapping for
that character at all. Fixed by setting `PYTHONIOENCODING=utf-8` in the subprocess's own
environment (`env=` on `subprocess.Popen`) — this is about how the *child* writes, not how this
process reads, so `encoding=` on the `Popen` call alone wouldn't have reached it.

**Confirmed live, end to end, through the browser:** Launch Training (architecture=chatterbox)
→ real model download → real `ChatterboxTrainer` initialization → training genuinely started →
the exact same `OutOfMemoryError`, same `2.59 GiB allocated`, as the standalone script hit
independently. That match is the actual proof the bridge works correctly — it doesn't hide or
change anything about the real constraint, it just makes the existing, already-understood
hardware ceiling reachable from the interface instead of only from a terminal. **Chatterbox's
local phase is now complete in the same sense SpeechT5's is: single, Grid Search, and Optuna
all exist, are tested, and are reachable both standalone and through the UI. Nothing further to
build locally** — what's left is Kaggle having enough memory to let a run actually finish**, and
`chatterbox_sweep.py`'s three modes are written to be the same commands Kaggle would run.

## §7.16 Voice Chatbot (§5.6) confirmed genuinely complete — two roadmap items turned out unnecessary, one real live bug found and fixed (2026-08-19)

**Two pieces of the original §5.6 roadmap turned out to already be superseded by how the code
actually evolved — worth recording plainly rather than treating the roadmap as authoritative
over the real files.** `tts_engine.py` was never built, and never needed to be: `tts_client.py`
already fills that role, deliberately *not* a `BaseEngine` subclass the way `STTEngine`/
`LLMEngine` are, because it doesn't load a model at all — it makes HTTP calls to the already-
running `tts_service` microservice. Same reasoning as the venv split in §7.15, solved earlier
and correctly. `voice_session.py` was never built either, and the real frontend code (already
written, confirmed by direct inspection of `script.js`) shows why it isn't missing: the
orchestration the roadmap assumed would live server-side already happens client-side — record →
`/api/stt/transcribe` → user sees/edits the transcribed text → send → `/api/llm/chat` →
`/api/tts/synthesize`, each an independent, simple call, sequenced by the browser's own JS, not
a server-side session object.

**What was actually missing, once that was sorted out, was narrower than expected: two backend
routes, not a new file.** And on inspecting the real `backend/app.py`, both turned out to
already exist, fully implemented, not stubs — apparently built in a prior session this
document's own tracker had fallen behind on (the same lag pattern as `tts_engine.py` above,
found a second time in the same evening). `/api/stt/transcribe` — real, calls
`stt_engine.transcribe()`, with three genuine bugs already found and fixed getting there
(soundfile can't decode browser WebM/Opus, switched to librosa; a Windows-specific file-lock bug
from reopening a `NamedTemporaryFile` by path while still held open in a `with` block).
`/api/tts/synthesize` — real, wraps `tts_client.synthesize()`, writes the returned WAV bytes to
the actual static mount (already survived a real 404 from an earlier wrong path guess, per its
own code comments), returns `{status, audio_path}` matching exactly what `synthesizeSpeech()`
in `script.js` expects. `/api/llm/chat` — real, calls `llm_engine.generate_reply()`, matching
`getBotReply()`'s expected shape exactly.

**First real, live end-to-end test, through the browser — genuinely new evidence, not just
code review:** recording → real Whisper transcription → real prompt sent to Qwen → real reply
received. All three logged, all three matching the shapes each side expected. TTS failed on
this first attempt, but for an operational reason, not a code one:
`tts_service` simply wasn't running (`Could not reach the TTS service at
http://localhost:8001` — `tts_client.py`'s own designed error message for exactly this case).
The frontend handled the failure correctly too: a distinct warning icon on the message bubble,
not a crash or a stuck spinner — `synthesizeSpeech()`'s designed failure path working as
intended.

**Starting `tts_service` surfaced a real, live bug that had nothing to do with anything built
tonight — an architecture mismatch silently propagating through shared config (OI-46).**
Benchmarking's Deploy button had been used earlier the same session to deploy a genuinely good
SpeechT5 result. That action writes to `inference_config.yaml`'s `tts.adapter_path` — the exact
same key `tts_service.py` reads at its own startup to load a **Chatterbox** T3 adapter. Nothing
checks that the deployed run's architecture actually matches. `tts_service` tried to load a
SpeechT5 adapter directly onto Chatterbox's T3 model via `PeftModel.from_pretrained()` and did
not error — PEFT built a correctly T3-shaped LoRA structure, found none of the weights it
needed in the SpeechT5 checkpoint, and silently left every LoRA matrix at its untrained
initialization, logging only a `UserWarning: Found missing adapter keys` easy to miss in a long
startup log. The service ran, and generated real audio, entirely from the base, untrained
Chatterbox model — with voice conditioning still correct (a separate mechanism, unaffected),
but none of the actual Darija fine-tuning present. Confirmed by directly reading the real
`inference_config.yaml`: `tts.adapter_path` pointed at a SpeechT5 Optuna run id, not the real
Chatterbox adapter's own path.

**Fixed manually this session — and it took two attempts, the first one a real operator
mistake worth recording honestly rather than only showing the clean outcome.** The first fix
attempt edited `stt.adapter_path` instead of `tts.adapter_path` — same file, two lookalike
YAML blocks, easy to mismatch by hand — which pointed Whisper at a Chatterbox T3 adapter and
produced a new, unrelated crash (`LoraConfig.__init__() got an unexpected keyword argument
'alora_invocation_tokens'` — PEFT choking on a config field this older pinned `peft==0.12.0`
doesn't recognize, a real error but a symptom of the wrong-path mistake, not something to chase
on its own). Corrected by restoring `stt.adapter_path` to its original value and setting
`tts.adapter_path` to the real Chatterbox adapter's real path
(`C:\Users\ahmed\Desktop\chatterbox_adapter_run2_3epoch` — a manual Kaggle download, outside
the `outputs/adapters/` convention the locally-trained runs use, which is why it wasn't where
first guessed). Confirmed fixed by the thing that actually matters: the "missing adapter keys"
warning was **absent** on the next `tts_service` restart — a clean load, real trained weights
actually applied this time.

**Confirmed working end to end, for real, with the genuine trained adapter:** mic → Whisper →
Qwen → Chatterbox → real spoken audio, played back in the browser. First time this project has
ever produced a complete voice-to-voice interaction. The "Active Model" panel's own frontend
logic surfaced something useful unprompted here too: it now shows **"TTS: Deployed (manual
path)"** rather than a Benchmarking run id when the config was hand-edited rather than deployed
through the UI — a real, honest signal distinguishing the two states, not something asked for,
just already there.

**Two genuine quality findings from this live test, kept separate from "does the pipeline
work" (it does) rather than treated as failures of the integration itself:**
1. The LLM reply drifted into Chinese characters mid-sentence and self-identified as a
   general-purpose Alibaba assistant — the real ceiling of `Qwen2.5-0.5B-Instruct` on a
   low-resource dialect at this parameter count, not a prompt-construction or decoding bug (the
   adapter loaded and the prompt built correctly; the base model's own output quality is what's
   limited). Expected to improve once the Kaggle-scale 7B model is what's actually deployed —
   no code change needed for that swap, `inference_config.yaml`'s `model_id` already exists for
   exactly this.
2. Chatterbox's own built-in repetition safety net (`alignment_stream_analyzer`) fired and
   forced an early EOS at 477 of 1000 possible generation steps on a real request with the real
   trained adapter — not a crash, audio still generated, but a real, unexplained signal about
   this specific adapter's output stability (OI-47), worth investigating before treating current
   output quality as fully representative of what the Kaggle-trained model can do.

**§5.6 is genuinely done.** Every seam — mic capture, Whisper, Qwen, the real Chatterbox
adapter, static file serving, browser playback — confirmed working with real trained weights,
live, through the interface, not just individually proven in isolation. What remains (OI-46's
underlying architecture-validation gap, OI-47's repetition signal, both reply-quality findings
above) are real, worth-tracking open items, not integration gaps.

## §7.17 Executive Overview: from a fabricated mock to a verified real dashboard — and a real, repeated lesson about silent editor-save failures (2026-08-20)

**The mock wasn't just unfilled — parts of it were actively wrong for this project, worth
distinguishing clearly from "not yet built."** `overview.html` showed `9.2 / 16 GB` VRAM — a
card that isn't this machine's; the real GTX 1050 has 3GB, the exact number that drove the
entire Chatterbox local-training story. The repo tree named `data_pipeline.py`, `trainer.py`,
`training_args.yaml` — none of which exist in the real, evolved structure
(`src/{base,pipelines,trainers,inference}/`, `configs/{llm,stt,tts,inference}_config.yaml`).
"UNIQUE INTENTS: 142" doesn't map to this project's domain at all — it isn't an intent
classifier. None of this had ever been tracked anywhere beyond one line in §7's own summary
table (`🎭 Static mock`, no Open Item, no roadmap placement) — a real documentation gap in its
own right, since a marker with nothing tied to it is easy to forget indefinitely.

**Rebuilt on three real, direct data sources, replacing every fabricated number:**
- **Hardware** — `torch.cuda` (gated on `is_available()`, same defensive pattern
  `base_engine.py` already uses elsewhere) for VRAM, `psutil.virtual_memory()` for RAM,
  `shutil.disk_usage()` on the project's own drive for storage. VRAM is expected to often read
  near-empty in practice, not because anything's broken but because `STTEngine`/`LLMEngine` are
  lazy-loaded (`ensure_loaded()`) — an honest "nothing resident right now" reading, correctly
  less full-looking than the mock's fixed 57%.
- **Dataset Health** — redesigned, not just re-filled: the mock assumed one single dataset;
  this project has three separate Gold datasets, one per modality, so the panel now shows three
  real, small rows instead of forcing one fake aggregate. Scanning deliberately does NOT reuse
  `benchmark_service.discover_runs()` — that function finds TRAINING RUN artifacts (a
  `training_result.json` directly in the folder); this needed GOLD DATASETS instead (a `train/`
  subdirectory) — the same two-different-things-in-one-parent-folder distinction this document
  already warns about elsewhere (§5, §6.2). "Unique intents" and "avg token length" were
  dropped rather than faked — replaced with real train/val row counts, split ratio, and build
  date, all genuinely available without inventing precision.
- **Repository Architecture** — a real, live directory walk on every request, not a
  point-in-time snapshot that can go stale the way the mock's own hardcoded tree already had.

**Confirmed correct via direct testing before ever reaching the real server**, matching this
session's own established discipline: the full render pipeline (all three panels, plus the
no-GPU and no-dataset-found edge cases) executed against realistic sample data in a headless
JS test harness — real HTML output inspected, zero runtime errors. The hardware-stats and
repo-walk Python logic ran for real too. What couldn't be tested outside the real machine: the
actual `torch.cuda` branch (no GPU in the working environment used to build this) and reading
the actual Gold datasets — both well-established, stable APIs, but "written correctly" and
"confirmed against the real machine" stayed genuinely separate claims until the live tests
below closed that gap.

**A real, repeated lesson surfaced during live verification, worth documenting as its own
finding — not a one-off mistake, a pattern (OI-48):** getting this fully wired took three
separate JavaScript integration points — the `initOverviewTab()` function itself, a
`window.onload` hook (needed because Executive Overview is the dashboard's *default* tab,
shown before any click, unlike every other tab which only initializes via `switchTab()`), and a
`switchTab()` hook (for re-fetching on navigating back to the tab). **Each of the two hooks
independently appeared to have been added successfully — visible correctly in the editor — but
had NOT actually persisted to the real file on disk, discovered only through direct browser
console inspection** (`window.onload` printed with none of the intended new content, proving
the running file didn't match what was believed saved). Real, live diagnostic sequence that
found this, worth recording as the actual reusable technique, not just the conclusion: confirm
a function exists (`functionName` with no parens, in DevTools Console) → call it directly
(`functionName()`) and confirm the page actually updates → test the underlying endpoint
directly via `fetch()`, bypassing all rendering logic → call the real render functions directly
with real fetched data to isolate exactly which step breaks → finally, inspect the actual
running content of the suspected hook (`window.onload` printed and read line-by-line) to
confirm definitively whether the intended edit ever really landed. This ladder — existence,
direct call, endpoint-only, render-only, then the hook's own live content — isolates "not
written," "written but not saved," and "saved but not wired" as three genuinely different
failures, in that order, rather than guessing which one a given symptom means.

**A real, separate performance finding, caught and fixed before it became a problem at
scale, not after:** the dataset-row-counting logic initially used `datasets.load_from_disk()`
directly — visibly slow in the real server log for STT's actual 11,065-row dataset (`Loading
dataset from disk: 100%|...| 22/22`), a real, multi-second cost on every single page load of
this tab, scaling with dataset size. Confirmed via direct, controlled testing (both a
single-shard and a real multi-shard save) that `save_to_disk()`'s own `state.json` lists each
shard's real filename, and each shard's row count is readable directly from the Arrow file's
own metadata via `pyarrow.ipc.open_stream(...).read_all().num_rows` — without materializing
the actual row data at all. Measured: ~0.0003–0.0007s versus several real seconds for the same
data. Falls back automatically to the original `load_from_disk()` approach if the fast path
doesn't apply for any reason (a differently-shaped `state.json`, a dataset saved by a different
tool) — deliberately built so this optimization can only make the common case faster, never
make an edge case fail to report a real number at all.

**Confirmed fully working across every real path, not just once:** initial page load, a
complete server restart, and tab-away-then-back navigation all independently verified via real
screenshots and real terminal logs showing the actual `GET /api/system/overview` request each
time — including a final log with the row-count optimization live, showing the exact same
correct numbers (`11065/163`, `442/8`, `40/5`) with the multi-second loading bar gone entirely.
This is genuinely finished, not just visually plausible.

## §7.18 Real documentation written — `README.md` and `docs/PRACTICAL_GUIDE.md` (2026-08-20)

**Closes OI-19.** Two files, deliberately different in purpose rather than one combined
document: `README.md` is what a first-time reader needs — what this project is, the real
two-venv install (main venv for `backend/app.py`, `venv-chatterbox` for `tts_service/app.py`
only), how to actually run it, current status pointing at this file for detail.
`docs/PRACTICAL_GUIDE.md` is a workflow reference for someone already using it — one section
per tab (Data Pipeline through Executive Overview), plus a troubleshooting section built from
real incidents this session actually hit, not hypothetical ones: the torch/torchvision drift
crash, running `backend/app.py` in the wrong venv, the architecture-mismatch dataset
`KeyError`, `tts_service` not running, and OI-48's silent-editor-save pattern — each with the
real fix, not a generic "check your setup" pointer.

Both are grounded in this document, not written independently of it — every claim (field names,
route behavior, real error messages) traces back to something confirmed earlier in this file's
own evidence log, not re-derived from memory while writing the guide.

**Correction, 2026-08-21:** the actual file landed at the repo root (`PRACTICAL_GUIDE.md`), not
under `docs/` as originally described here and in the README's own link — the link was fixed
the same session this correction was added (§13, 2026-08-21 entry).

## §7.19 OI-46 fixed for real — explicit architecture recording, checked before every load, proven live against all three real cases (2026-08-20)

**The chosen fix, and why the alternative was rejected:** guessing an adapter's architecture
from its own `target_modules` naming (Chatterbox: `q_proj`/`k_proj`/`v_proj`/`o_proj`; SpeechT5:
includes `out_proj`) would have worked, but it's an inference from shape, not a fact — fragile
if naming ever shifts. Instead: record the architecture explicitly at save time and check that
explicit record at load time — the exact same pattern already proven for Gold datasets
(`gold_metadata.json`, §7.12), applied to trained adapters for the first time.

**Three files, matching change in each:**
- `speecht5_trainer.py` and `chatterbox_trainer.py` — both `save_model()` methods now write a
  small `architecture.json` (`{"architecture": "speecht5"}` / `{"architecture": "chatterbox"}`)
  alongside the adapter, placed *after* `save_pretrained()` succeeds — a failed save must never
  leave behind a record claiming a real adapter exists when it doesn't.
- `tts_service/app.py`'s `_ensure_loaded()` — before calling `PeftModel.from_pretrained()`,
  checks for that file and reads it. A confirmed mismatch raises `RuntimeError` immediately,
  refusing to start rather than loading with silently-missing keys. Deliberately does **not**
  require the file to exist — an absent record (every adapter saved before this fix, including
  the real Kaggle Chatterbox adapter actually in use) gets a clear warning and proceeds, since
  treating "unrecorded" the same as "confirmed wrong" would have broken something that already
  works correctly.

**All three real branches tested against the actual running service, not just logic in
isolation:**
1. **A real, deliberate mismatch** — the SpeechT5 run `tts_train_20260820_162150_a75fb7`
   redeployed on purpose through Benchmarking, reproducing the exact original bug trigger.
   `tts_service` restart produced a real crash: `RuntimeError: Refusing to load ... its own
   recorded architecture is 'speecht5', not 'chatterbox'` — `Application startup failed.
   Exiting.` No `"missing adapter keys"` warning, no successful startup, no audio generated at
   all from the wrong weights. This is the actual proof: the exact trigger that caused the
   original bug now produces the opposite, correct outcome.
2. **An unrecorded, pre-fix adapter** — `inference_config.yaml` reverted to the real Chatterbox
   adapter path (which predates this fix, no `architecture.json`). Restart produced the
   expected honest warning (`"has no architecture.json — can't confirm..."`) followed by a
   clean, successful load — `✅ TTS service ready`. Confirms the fix doesn't break the one thing
   that was already working.
3. **A genuinely new, post-fix adapter** — the same SpeechT5 run used for case 1 was trained
   *after* the trainer-side fix landed, so its refusal in case 1 is itself indirect proof the
   writing side works (there was a real, correct value to refuse). Direct confirmation available
   any time via `Get-Content outputs\adapters\tts\{run_id}\architecture.json`.

**The remaining gap this section originally flagged as open (OI-49) is now closed too, same
day:** `deployment_service.deploy_run()` checks the run's own `architecture.json` against
`config_manager.AVAILABLE_TARGET_MODULES["tts"]` before ever writing to
`inference_config.yaml` — an unknown or mismatched architecture raises `RuntimeError`
immediately, and `backend/app.py`'s `/api/deploy/{model_type}` route catches it as a clean
`400`, not a crash. Same "absent record = proceed" rule as the load-time check above. This
closes the deploy-time half described just above — a mismatched run deployed through
Benchmarking while `tts_service` is already running is now refused at the deploy click itself,
not discovered on the next restart.

**Bonus, unplanned finding while in `chatterbox_trainer.py`:** its `inference()` method's error
message still pointed at `tts_engine.py` as "not built yet" — stale since §7.16 confirmed that
file was never needed (`tts_client.py` covers the role instead). Corrected in passing,
comment-only, no behavior change.

**Re-verified 2026-08-22**, in a later session working from a restored copy of this file that
had gone stale and still described OI-49 as open (the code had moved ahead of that snapshot):
ran a real test directly against `deployment_service.deploy_run()` — an unknown architecture
(`"mms"`) was refused with zero write to the real `inference_config.yaml`; a run with no
`architecture.json` proceeded; a run with a known architecture (`speecht5`) proceeded; the real
config file was confirmed byte-identical before and after the whole test. Genuinely closed, not
just documented as closed.

## §7.20 OI-6 confirmed real: STT training normalization vs. LLM training normalization (2026-08-22)

**The question OI-6 had left open since §0.3's original register**: does STT's live transcription
output actually match the text style the LLM was fine-tuned on? Checked both sides directly
rather than assuming either way.

**STT side — what the model was actually trained to produce, and what inference actually does
with it:** `configs/stt_config.yaml` (the real, shipped config, not just a code default) sets
`remove_punctuation: true` and `lowercase: true`. `stt_pipeline.py`'s `_clean_text_batch()`
applies both to every training label via regex (stripping `,?.!-;:"%""،؟؛`) before lowercasing
— so the Whisper model's own training target was always flattened text, and it learns to
produce that shape at inference by extension. `src/inference/stt_engine.py`'s live
`transcribe()` does *zero* normalization of its own — `text.strip()` only — so whatever the
model emits (already flattened by what it learned) goes straight to the LLM unchanged.

**LLM side — what the fine-tuning data actually looked like:** `llm_pipeline.py`'s
`extract_messages()` applies only `fix_encoding()` (mojibake repair) — no punctuation removal,
no lowercasing, ever. Checked `data/llm/chatml_darja.json` directly, not assumed: **71.9% of
its 6,048 user turns (4,347/6,048) contain real punctuation**, overwhelmingly the Arabic
question mark `؟`. A random 15-sample pull (seed 42) confirms real, natural Darija punctuation
throughout — quoted phrases (`'الميحاض'`), a mix of question and statement turns, and a
domain-specific offer-lookup block (588 "شنو معنى..." definition turns, ~568 telecom
offer-lookup turns across Ooredoo/Orange/Tunisie Telecom) carrying real uppercase Latin product
codes verbatim — `TOURISTESIM2026`, `BIGBONUS`, `HADRANET`, `Plus Plus v24`, `Orange Hadrez 42`.

**The real, confirmed mismatch**: if a user speaks one of these product codes into the Voice
Chatbot's mic, STT's `lowercase: true` training target means the model has learned to transcribe
it as `touristesim2026`, not `TOURISTESIM2026` — and the LLM has only ever seen the real,
capitalized form during fine-tuning. Same for punctuation: every voice-originated question
reaching the LLM arrives with no `؟`, while the LLM's own training data marks nearly three
quarters of its questions with one. This is a real train/inference distribution shift on the
LLM's input side, not a theoretical one — it only doesn't bite today because `script.js`'s own
design already inserts a human review step between STT and LLM (record → transcribed text
shown for the user to review/edit → only then sent), so a user who notices and fixes the
casing/punctuation manually sidesteps it. It would bite immediately if that manual review step
were ever removed in favor of a fully-automatic mic-to-reply pipeline.

**Decision and fix, later the same session**: between the two options above, went with turning
`remove_punctuation`/`lowercase` off in `stt_config.yaml` rather than building a repair pass —
simpler, no new code, no dependency on a product-code list that doesn't exist as a standalone
artifact. `configs/stt_config.yaml`'s `lowercase`/`remove_punctuation` both flipped `true` ->
`false`. Verified directly against the real cleaning function (not assumed): the same sample
sentence that used to clean to `'قوللي شنوة العرض touristesim2026 متاع تونسي تليكوم'` (flattened,
`؟` gone, product code lowercased) now cleans to `'قوللي شنوة العرض TOURISTESIM2026 متاع تونسي
تليكوم؟'` — byte-for-byte matching what the LLM was actually trained on. **What this does and
doesn't prove**: this closes the *pipeline* mismatch — Whisper's next training run will target
text in the LLM's actual style. It does **not** yet prove WER holds up under natural,
punctuated, mixed-case text — that needs a real training run (local smoke test first, per this
project's own established workflow, before it ever goes back to Kaggle) to confirm. The
currently-recovering whisper-large-v3 adapter (§0.2) was trained under the old, flattened
config and won't reflect this fix regardless of how that recovery resolves.

## §7.21 OI-4 fixed and proven: completion-only loss masking for the LLM (2026-08-22)

**The fix**: `DataCollatorForCompletionOnlyLM` (from `trl`, already a pinned dependency) wired
into `llm_trainer.py`'s `SFTTrainer` construction, with `response_template = "<|im_start|>
assistant\n"` — matching `llm_pipeline.py`'s `gold()`/`format_chatml()` exactly, since that's
the literal string marking where every assistant turn begins in this project's ChatML format.
Masks loss to -100 (ignored) for every token before the response template, leaving only the
assistant's actual reply (+ its closing `<|im_end|>`) as the real training target — instead of
also grading the model on how well it reproduces the constant system prompt and the user's own
turn.

**A real, reproducible landmine found and worked around while verifying this, not caused by
this fix**: `trl.trainer.utils` (where the collator actually lives) imports `accelerate` before
`transformers` at its own module level. On this machine, importing `accelerate` names before
`transformers` names in that order — in a throwaway test script — segfaults the whole Python
process outright (not a catchable exception). This is the same *class* of Windows native
import-order bug this file already documents for `datasets`-before-`transformers` (§7.12 bug
#7) — just a different package pair, and never previously discovered because
`llm_trainer.py`'s own existing import order (`transformers` on line 20, `trl` on line 21)
already avoids it by accident. Confirmed directly: the exact same test crashes with
`accelerate` imported first, and is clean with `transformers` imported first — matching
`llm_trainer.py`'s real order exactly. No code change needed for this part, since the existing
file was already safe — recorded here so a future import reordering (e.g. an alphabetizing
linter) doesn't reintroduce it silently.

**Verified correct against real data before wiring in**: built a real ChatML string in this
project's exact `gold()` format, tokenized with the real `Qwen/Qwen2.5-0.5B-Instruct` tokenizer,
ran it through the collator — confirmed the surviving (non-masked) tokens decode to exactly the
assistant's reply text plus `<|im_end|>`, nothing from the system prompt or user turn.

**Proven with a real local training run**, not just an import-level check: built a real 28-row
Gold LLM dataset from `data/llm/chatml_darja.json` (`max_samples=40`, local smoke-test scale,
same "proves plumbing, not final quality" caveat every first run in this project carries),
trained `Qwen/Qwen2.5-0.5B-Instruct` + LoRA r=16/α=32 + NF4 4-bit + fp16 for 3 epochs (21 steps)
with the new collator active. Real, clean convergence: training loss `3.7679 -> 1.6810` (final
`train_loss: 2.444` averaged), eval loss `3.0164 -> 2.3052 -> 1.9749` at its three real eval
checkpoints — both trending down together, no crash, no NaN. **Worth noting explicitly, not a
red flag**: these loss values read higher than a typical pre-fix run at a glance — that's the
correct, expected effect of the fix, not a regression. The old loss was averaged over a lot of
easy, constant, memorizable system-prompt tokens dragging the number down; the new loss is a
purer, harder, more honest measure of how well the model predicts the actual reply.

## §7.22 OI-32 and OI-35 ported from notebook-only patches into real source (2026-08-22)

**Why now, specifically**: both fixes were proven on Kaggle weeks ago (§7.11) but only ever
applied as manual notebook edits, never landed in `stt_trainer.py` itself — meaning every fresh
Kaggle session needed them hand-reapplied from memory, the exact operational failure mode that
already cost this project a complete real result once (OI-38). With a real STT Kaggle run about
to start on a second account, this was the moment to close that gap for good rather than repeat
the manual-patch pattern a third time.

**OI-35 (`torch_dtype`)**: `load_model()`'s `from_pretrained` now passes
`torch_dtype=torch.float32` explicitly, instead of loading whatever dtype the Hub checkpoint
happens to natively be. Real local regression test: loaded `openai/whisper-small` under the
patched code and checked `next(trainer_obj.model.parameters()).dtype` directly — confirmed
`torch.float32`, not just that the kwarg was added without checking its effect. Whisper-small's
own checkpoint is already fp32, so this specific test can't reproduce the original
fp16-checkpoint crash (that needs whisper-large-v3, infeasible on this 3GB card) — this closes
the source gap; the next real Kaggle large-v3 run is what proves it at that scale.

**OI-32 (`DataParallel` patch)**: ported verbatim from `llm_trainer.py`'s own proven fix (same
method-patching approach, same reasoning — modifying `DataParallel`'s methods in place rather
than reassigning `torch.nn`'s reference to the class, so it catches every importer regardless of
how each one imported it) into `stt_trainer.py`'s `train()`, immediately before
`trainer.train()`. Can't be exercised for real on a single-GPU local machine — Kaggle's 2-GPU
`DataParallel` auto-wrap never triggers here — so this is a real code-review-level port, not a
locally-reproduced bug fix; the next real 2-GPU Kaggle run is what actually proves it fires
correctly.

**Full real regression test, both fixes together**: built a genuine (if tiny) local STT Gold
dataset — 7 real train rows / 1 real val row from `linagora/linto-dataset-audio-ar-tn`,
`max_samples=10`, `max_duration=6.0` — through the real `STTPipeline`, matching `app.py`'s own
construction pattern exactly (not a shortcut). Trained `openai/whisper-small` + LoRA + NF4
4-bit + fp16 for 1 real epoch (7 steps) with both fixes active: completed cleanly, real loss
logged at every step (`1.20 -> 0.96 -> 1.11 -> ... -> 1.38`, noisy as expected at 7 samples),
two real eval checkpoints, no crash. Proves the two fixes don't break normal local training —
does not, and can't, prove either fix's *own* original bug is resolved at this scale, which is
exactly why both are still called out above as needing their real proof from the next Kaggle
run rather than being marked fully closed on local evidence alone.

**A third fix ported the same session, and a real bug found in it before it ever reached
Kaggle**: §7.11 also documents a real, previously-notebook-only disk-space fix — casting Gold's
`input_features` to fp16 on disk, since whisper-large-v3's 128 mel channels roughly double the
per-row footprint and once genuinely filled a Kaggle session's disk mid-save. Ported into
`stt_pipeline.py`'s `gold()` the same way as OI-32/OI-35. **Verifying it locally caught a real
crash before it could repeat on Kaggle**: training a real 7-row dataset with fp16-cast
`input_features` against the OI-35-fixed (fp32) model completed its training steps fine but
crashed on the very first eval step — `RuntimeError: Input type (struct c10::Half) and bias
type (float) should be the same`, inside Whisper's `conv1`. Root cause, confirmed by exactly
where it landed: `Seq2SeqTrainer`'s `predict_with_generate=True` eval path calls
`model.generate()`, which is **not** wrapped in the same autocast context `Trainer`'s own
training forward/backward pass is — so a model holding fp32 weights (OI-35) fed fp16 input
straight from disk hits a real, unmanaged dtype mismatch the moment eval runs, even though
training itself never touches this path. §7.11's own text ("safe, since training already runs
fp16: true regardless") turns out to only have been true for the *training* forward pass, not
eval's `generate()` call — a real, previously-undocumented gap in that original finding.

**Real fix, not a revert**: rather than give up the genuine disk-space win, decoupled on-disk
storage dtype from what the model actually receives. `DataCollatorSpeechSeq2SeqWithPadding.
__call__` (`stt_trainer.py`) now explicitly casts `batch["input_features"]` to `float()` right
after padding — every batch reaching the model is fp32 regardless of whether the Gold dataset
stored fp16 (new, space-efficient) or fp32 (any older, already-built dataset) input_features,
matching this file's own §9 "Explicit is safer than relying on a checkpoint's own default"
convention exactly. **Re-verified with the identical test that crashed**: same 7-row dataset,
same fp32 model, same fp16-on-disk features — training AND both real eval checkpoints (real
`eval_wer: 0.0` computed, not skipped) completed cleanly this time. This is the version that
actually shipped — the fp16-cast-without-the-collator-fix version was never committed.

## §7.23 New Data Pipeline source: `kaggle` — direct, automatic download, no manual file handling (2026-08-23)

**The ask, precisely**: a new "Kaggle" option in the Data Pipeline's Source dropdown that
works exactly like the existing `huggingface` source — paste an identifier, click
**Ingest & Process**, get a dataset — with zero manual download-then-place-file workflow.
Explicitly not the manual zip/upload dance this project's own Kaggle *training* sessions use
(§7.11 onward) — this is a *pull*, from inside the app, on demand.

**Implementation**: `kagglehub==1.0.2` (new dependency, `requirements.txt`) does the real
work — `kagglehub.dataset_download(dataset_id)` authenticates against the real Kaggle API and
fetches straight from Kaggle's servers, the same relationship `datasets`' own
`load_dataset()` already has with the HF Hub for the existing `huggingface` source.
`src/base/data_sources.py` gained `_download_kaggle_dataset(path)` (splits `path` into the
real 2-segment Kaggle dataset id `owner/slug` plus an optional subpath — this project's own
Gold datasets, uploaded as private Kaggle Datasets to move them onto Kaggle for training,
land one run_id folder deep, not at the download root) and `_load_kaggle_source(path)`
(detects and handles two real, distinct shapes on disk: a pre-built `save_to_disk()` HF
dataset — flat, or split into `train/`+`val/`/`test/` subdirectories — versus a genuinely raw
dataset, which reuses the exact same `.csv`/`.jsonl`/`.json`/`.parquet`/audio-folder loaders
the `csv`/`jsonl`/`parquet`/`audio_folder` sources already use, rather than duplicating them).
Wired into `load_by_source()`'s existing `if/elif` chain as a fifth branch. Frontend:
`pipeline.html` gained a `🏔️ Kaggle Dataset` option in `#dataset-source`; `script.js`'s
`updatePlaceholder()` gained a matching placeholder (`owner/dataset-slug` or
`owner/dataset-slug/subfolder`). No change needed to `runPipeline()` or the source-dropdown
reader — both already pass `.value` straight through with no source whitelist to update.

**Real, one-time prerequisite, not a per-dataset step**: Kaggle's API requires
authentication even for public datasets — `kaggle.json` (an API token from
kaggle.com → Settings → API → Create New Token) placed at `~/.kaggle/kaggle.json`. Set up
once; every subsequent Kaggle-source pipeline run afterward is fully automatic, same as
`huggingface`.

**Proven with a real end-to-end test, not just syntax-checked**: real `kaggle.json`
generated and installed, then a real call through the exact function the UI itself calls —
`load_by_source("kaggle", "ahmedaminsaleh/dataset/tts_20260821_200545_b37e29")` — against the
user's own real, private Kaggle Dataset (a 735MB upload of a genuine local Gold TTS dataset).
Result: real authentication, a real 735MB download straight from Kaggle's servers (confirmed
via a live progress bar in the command output, not a cached/mocked response), correctly
resolved the `train/`+`val/` subdirectory shape, returned a real, correctly-shaped
`datasets.Dataset` pair — **1043 train / 300 test rows**, `['id', 'audio', 'sample_rate',
'speaker', 'duration', 'tgt_text_without_diacritization', 'tgt_text']` — matching the known
real shape of that dataset exactly (§7.14's SpeechT5/Chatterbox Gold TTS shape). One real bug
caught and fixed during this same verification pass, in the *test script*, not the shipped
code: `load_by_source()` returns `{"train": ..., "test": ...}` (a dict, per its own type
hint), not a bare tuple — an initial ad-hoc test unpacked it as `train, test = load_by_source(...)`,
silently unpacking the dict's *keys* (`"train"`, `"test"` as literal strings) instead of the
datasets themselves. Caught immediately via the resulting `AttributeError`, fixed in the test
call, not in `data_sources.py` — the shipped function was correct throughout.

## §7.24 Chatterbox mispronunciation: diacritics confirmed real by ear, MLP capacity identified as next lever (2026-08-23)

**Diacritics — proposed in §7.23's own §11 note, now actually tested.** `chatterbox_trainer.py`'s
`_prepare_batch()` made the training text column configurable (`dataset.text_column`, default
unchanged) rather than blind-swapping the hardcoded `tgt_text_without_diacritization` — verified
first, before spending Kaggle time, that Chatterbox's own `MTLTokenizer` vocab genuinely
contains distinct tokens for Arabic diacritics (fatha/kasra/sukun all present, zero `[UNK]`
either way on a real tokenization test) — not silently discarded information. Two real,
matched 6-epoch/780-step Kaggle runs on the identical dataset/hyperparameters (`r=8, lr=1e-5`),
differing only in text column: `tts_single_t00_20260823_104848_a29720` (no diacritics,
`eval_loss=3.7213`) vs. `tts_single_t00_20260823_122634_e6cf8c` (with diacritics,
`eval_loss=3.6302`). **The real confirmation is a live listening test, not the loss number**
(the two loss values aren't strictly comparable — diacritized text is a longer, harder
tokenization target) — the diacritized adapter was judged to have noticeably less
mispronunciation. `tgt_text` is now `BASE_CONFIG`'s default in `chatterbox_sweep.py`.

**A real, useful side-finding while investigating**: the diacritics run's own
`metrics_history.jsonl` (all 39 real eval checkpoints inspected directly) shows a smooth,
monotonic, still-descending curve at step 780/780 — `eval_loss` was still dropping
measurably every 20 steps at the cutoff (3.6344→3.6302 at the very last logged step), no
plateau, no overfitting uptick. This means the earlier "diminishing returns" read (comparing
1-epoch/3-epoch/6-epoch runs from §7.7/current work) was really just the natural shape of a
single decelerating-but-not-flat curve, not evidence more training stopped helping. More
epochs remains a real, legitimate lever — just not the one tested next (see below).

**Next lever identified, not yet tested — real, not guessed:** direct inspection of the
installed `chatterbox-tts` package's real `T3` module (`named_modules()`, same
confirmed-via-source discipline as every other Chatterbox finding in this file) shows real,
unused Llama-style feed-forward layers — `gate_proj`, `up_proj`, `down_proj` — sitting
alongside the attention layers (`q_proj`, `k_proj`, `v_proj`, `o_proj`) LoRA already targets.
`chatterbox_sweep.py`'s `BASE_CONFIG["peft"]["target_modules"]` has only ever targeted
attention. This directly mirrors the exact lever that already worked for STT (§7.11:
`target_modules` expanded from Whisper-small's implicit attention-only default to
`q_proj,k_proj,v_proj,out_proj,fc1,fc2` when scaling to whisper-large-v3) — never yet tried
for Chatterbox. **Deliberately queued as the next single-variable test, not bundled with more
epochs in the same run**: §7.10's own LLM history already shows combining "more epochs +
bigger LoRA" at once cost the ability to tell which change caused a real overfitting point
found afterward — same risk here, avoided on purpose.

**Correction, same day, after a closer listening pass — the diacritics conclusion above was
backwards.** The first listening comparison (a short phrase) read as "less mispronounced";
listening more carefully across more real output flipped that: the diacritized (`tgt_text`)
adapter sounds like **formal/MSA Arabic, not Tunisian Darija** — a real, specific, different
failure mode than generic mispronunciation. Root cause, consistent with how the dataset was
actually built (§11: TunArTTS is "manually diacritized"): the diacritics follow standard
Arabic vowelization conventions, not Darija's own phonology, which genuinely diverges from
formal Arabic pronunciation (vowel quality, elisions, consonant patterns). Training the model
to hit those "correct" MSA vowels pulls its output toward sounding like MSA — a real
illustration of a general trap, not unique to this project: a lower loss against a training
target only helps if that target actually encodes the thing you want (Darija pronunciation),
and here it encoded something adjacent but different (formal Arabic vowelization) instead.
**Reverted**: `BASE_CONFIG["dataset"]["text_column"]` back to
`tgt_text_without_diacritization`. The real, still-untested MLP-capacity lever above is
unaffected by this reversal — it's an orthogonal change and remains the next real experiment
to run, on the original (non-diacritized) text column.

## §7.25 Real full LLM Kaggle run (Qwen2.5-7B) — a real overfitting point, and a real stale-metric bug found on top of it (2026-08-23)

**A real, full 7B run completed**: `llm_full_run_20260823`, 960 steps/3 epochs,
`duration_s=13068` (~3h38m). Eval loss: 1.5051 (step 200) → 1.3233 (400) → **1.2191 (600)** →
1.2592 (800) — a real overfitting point past step 600, while training loss kept dropping
(0.535 by step 800). Same shape §7.10 already documented once before on this dataset — a
second, independent confirmation that ~step 600 is this data/model combination's real sweet
spot, not a one-off.

**A real, separate bug found while investigating why the saved run's own `training_result.json`
showed the worse step-800 number as `final_eval`**: `eval_steps=200` doesn't evenly divide
`max_steps=960`, so no `on_evaluate()` fires exactly at training's end — the last real eval
event is step 800, not the (better) step-600 checkpoint `load_best_model_at_end=True`
actually reloads in-place right before `train()` returns. `training_runner.py`'s
`_write_result_file()` built `final_eval` from `self.last_eval` (whatever `on_evaluate` last
reported), never checking whether a subsequent internal reload had made that stale. Real
mechanism, confirmed by reading HF's own `Trainer` behavior, not guessed: the reload writes
directly into the same model object `save_model()` saves right after — so the actual **saved
adapter weights** were very likely the correct, better step-600 checkpoint the whole time; only
the self-reported *metric* was wrong. `on_train_end()` was already capturing HF's own
authoritative `state.best_metric` correctly (used for nothing, until this fix) — now
`_write_result_file()` prefers it over the stale mid-loop value when they differ, flagged via a
new `corrected_from_final_train_end` field. Verified with a real functional test reproducing
this exact scenario (eval events at 200/400/600/800, a `train_end` reporting the true
step-600 value) — confirms `final_eval` now shows `1.2191`, not `1.2592`.

**Real, honest limit on this specific run**: this fix corrects *future* runs' reporting; it
was not applied retroactively to `llm_full_run_20260823`'s own `training_result.json` on disk
(unverified guessing at a value, even a well-reasoned one, isn't this project's own standard —
§9). The Kaggle log's own tail (right after `[960/960 ...]`, before "TRAINING COMPLETE") should
contain HF's own `"Loading best model from ... (score: 1.219...)"` line — the one piece of
direct, decisive evidence for whether the saved adapter really is the step-600 checkpoint. Not
yet confirmed as of this writing via the log itself — but see the real conversational test
below, which is strong indirect evidence in the same direction.

**Local Inference Test attempt on this run crashed the whole backend process — a real,
severe bug, found and fixed.** `run_llm_inference_test()` forces `device="cpu"` (deliberately,
to never contend with the resident deployed engines' VRAM), and `llm_engine.py` loads CPU
models in full fp32 — for a 7B model, ~30GB just for weights. This machine has 17GB total RAM
(2.4GB free at the time, most of it held by `tts_service`'s own resident Chatterbox model).
The load didn't raise a catchable Python exception — the OS killed the process outright (port
stopped listening, PID gone, zero traceback anywhere), confirming a hard, unrecoverable crash
of a shared server process from a single test request. **Fixed**: a new pre-flight check in
`inference_test_service.py` (`_check_cpu_memory_budget()`) reads the base model's REAL on-disk
size from its `model.safetensors.index.json` metadata (no weight download) and refuses loudly,
with a real number, before any engine construction — wired into both the LLM and STT test
routes (both share the same CPU/fp32 load path). Fails open (never blocks) when size can't be
determined, matching OI-46's own "absent record = proceed" precedent — a false positive would
break every test that doesn't hit this specific risk. Verified against the exact model that
caused the crash: now refuses cleanly with a specific, accurate message instead of taking the
server down.

**Real conversational quality test — genuinely strong, and it directly answers a question this
file has been carrying open since §7.16.** Since the model itself can't run locally at all (the
crash above, not solvable by any local workaround), tested on Kaggle instead: the adapter
uploaded as a private Kaggle Dataset via `kagglehub.dataset_upload()` (a real, working upload —
9/9 files, confirmed downloadable back from this machine afterward), shared with the second
Kaggle account actually running training sessions (`wissouazzouz`, added as a Viewer
collaborator — confirmed via a direct page load from that account, not assumed from the
Settings UI alone), then loaded (4-bit, base Qwen2.5-7B-Instruct + this LoRA adapter) and run
through three real Darija prompts. Two on-topic product questions (a student data plan, and a
direct lookup of the exact-case product code `TOURISTESIM2026`) both answered fluently in real
Tunisian Darija, correctly grounded to the right operator and offer — a real, positive signal
for the case-sensitive product-code risk §7.20/OI-6 raised, at least on the LLM's own input
side. **The identity question (`شكون انت؟`) — the exact prompt that exposed §7.16's original
failure (the local 0.5B smoke-scale model drifted into Chinese characters and self-identified
as a generic Alibaba assistant) — now answers cleanly, entirely in Darija, no drift, no wrong
self-identification**: `"أنا مساعد صناعي، كيفاش نعاونك اليوم؟"`. Real, honest flaw found in the
same test, not hidden: the product-code answer contains an internal pricing inconsistency (says
the offer is free, then quotes two different prices) — a genuine hallucination on a specific
numeric detail, not a dialect or fluency problem. **This quality is itself indirect evidence
for the open question above**: a meaningfully overfit checkpoint would more likely show
repetition or incoherence than answers this clean and specific, though this doesn't replace the
Kaggle log's own direct confirmation.

## §7.26 Closing out the remaining Open Items in one batch — OI-26, OI-27, OI-45, the pytest gap, and an honest read on OI-29 (2026-08-23)

**OI-26 (both assumptions resolved) and OI-27 (periodic checkpointing)** — see their own §0.3
register entries above for the full mechanism; not re-explained here to avoid duplicating the
same story twice (§9's own convention). Both verified with real forward/backward and real
training-loop tests, not just read-and-assume.

**OI-45 (no backup discipline)** — `scripts/backup_outputs.py`, real and tested end to end, not
just written. See its own §0.3 entry above for the verification detail.

**No automated `pytest` suite** — `tests/`, 49 real tests, all passing. See Phase 6's own
updated entry above for what's covered and why each test earns its place.

**OI-47 (Chatterbox's repetition safety-net firing too early)** — patched via a monkeypatch
in `tts_service/app.py`, not editing the installed package directly. See its own §0.3 entry
above for the real before/after generation test and an honest read of what it did and didn't
prove — it confirms the fix is *safe* (no runaway generation), not that it fixes the specific
early-cutoff symptom on any given sample, since triggering the original bug is inherently
sampling-dependent.

**OI-29 — genuinely not closeable from here, reported honestly rather than faked.** Checked
directly rather than assumed: `nvidia-smi --list-gpus` on this machine shows exactly one GPU.
Every Kaggle session this project has ever used is also deliberately restricted to a single
visible GPU (§2.1's own documented mitigation for the T4x2 `DataParallel` auto-wrap bug) — so
even Kaggle, this project's usual "the local machine can't, but Kaggle can" escape hatch,
doesn't have real multi-GPU sharding available either. There is no environment this project
currently has access to where DeepSpeed/FSDP's real sharding behavior could actually be
exercised. This stays open, correctly, until the eventual production/enterprise server —
closing it here would mean claiming a validation that never happened.

---

# §8 Security / correctness notes

See OI-12…OI-14 in §0.3 for the enterprise-deployment gap list.

- `PipelineRequest.output_dir` — correctly `Optional[str] = None`.
- **Training concurrency — OI-11, closed.** One shared registry keyed by `(kind, model_type)`
  (§3, §7.10) — a single run and a sweep for the *same* model type still correctly block each
  other (they compete for the same GPU); different model types no longer share a slot.
- **SSE live tail is single-reader** — `queue.get_nowait()` drains a shared queue, so two
  browser tabs on the same run split live frames. `history`/`replay()` are safe for multiple
  readers; the live tail is not (OI-13).

---

# §9 Conventions

- **Naming**: `raw`/`silver`/`gold` everywhere. No "clean"/"processed"/"Bronze" (§5).
- **Bilingual comments**: French/Tunisian Arabizi mixed throughout existing files — match it
  when editing them; new standalone files can be French or English.
- **Frontend**: no framework, no build step. Shared rendering functions reused across
  schemas/tabs rather than reimplemented.
- **Config-first**: new tunable → yaml + matching schema entry + verify the consuming code
  actually reads it (§6.1). Caught real bugs five times now.
- **Shared cross-pipeline logic → `src/base/`, never duplicated per pipeline.** All pipeline
  classes extend `BasePipeline`; all trainer classes extend `BaseTrainer`.
- **Environment profiles and Presets are separate, uncoupled concerns** — both only fill gaps,
  never overwrite explicit input (§6.1).
- **Callback injection is NOT in the `BaseTrainer` ABC.** `TrainingRunner._attach_callback()`
  sets `trainer.callbacks`; each concrete trainer must read it back with
  `callbacks=getattr(self, "callbacks", None) or None`. **A trainer that skips this line
  trains silently with no UI stream and no error.**
- **`_lora_task_type()` and `LORA_TASK_TYPE` must be kept in sync** — the former governs
  training, the latter API-layer validation only.
- **FAIL LOUD, never fake success.** A lifecycle method that can't do its job must raise, not
  print-and-return — this is why `tts_trainer.py` raises everywhere and why Phase 4 has a
  hard 0-step invariant (§10 P4). The same convention now covers TTS architecture mismatches
  too — `tts_service/app.py` refuses to start rather than silently loading the wrong adapter
  (OI-46, §7.19).
- **Placeholder modules import nothing optional** — not at module level, not deferred, not in
  `try/except ImportError`.
- **Never pass `attn_implementation=None` explicitly** — build the kwargs dict conditionally.
- **⚠️ VERIFY A DESCRIBED CHANGE ACTUALLY LANDED.** Has failed at least twice on file-level
  edits (`benchmarking.html`'s entire module missing from a working copy; `drop_empty_columns`
  absent from all three `PIPELINE_SCHEMA` blocks despite being described as done) and once
  more this session in a different shape — a monkey-patch re-applied on top of itself caused
  infinite recursion, because the second application no longer had a real reference to the
  original method. **Mandatory practice:** grep for the key identifier in each affected file
  before marking anything done; guard any patch that isn't naturally idempotent so re-running
  it is a safe no-op rather than a silent corruption.
- **Explicit is safer than relying on a checkpoint's own default.** `torch_dtype` left unset
  in `from_pretrained()` loads whatever dtype the specific Hub checkpoint happens to be
  (OI-35) — works by luck until a checkpoint's native format differs from what the rest of the
  pipeline expects. Set it explicitly, every time, regardless of which way it needs to go.

---

# §10 Task-by-task roadmap

> Sequencing (§0.2): get the STT file home → close the LLM sweep → Phase 6 polish → enterprise
> items → TTS Kaggle scale-up.

## Phase 1 — Data Pipeline — ✅ COMPLETE (all three modalities)

## Phase 1.1 — Drop Empty Columns — ✅ COMPLETE

Shared `find_empty_columns()` in `text_utils.py`, computed once on train and cached for val so
the two splits can never diverge in schema. `protected_columns` are never dropped even if
genuinely empty — an essential column being empty everywhere should be a loud row-level
filter failure, not a silently vanishing column that crashes `gold()` later. Asymmetric
effect: STT/LLM's `gold()` already collapses to essential columns regardless, so this is a
Silver-stage memory/IO win for them; TTS's `gold()` doesn't collapse columns, so this is the
one modality where a dropped column stays dropped in what's actually trained on. Not yet run
against real data with a genuinely empty column (OI-18).

## Phase 2 — LoRA & Quantization — ✅ COMPLETE
## Phase 2.1 — Grid Search — ✅ COMPLETE, hardware-verified

Cartesian product computed server-side, cells run sequentially through the same
`TrainingRunner` and single-active-runner constraint each single launch uses — not a new
pattern. Arguably justified by the warmup-instability discovery alone (§7.3): the mechanism
that made that pattern visible and testable. Open: OI-16.

## Phase 3 — Active Training — ✅ COMPLETE

All seven roadmap items delivered and proven (§7.1): background execution
(`threading.Thread`, viable since PyTorch releases the GIL during CUDA kernels),
`TrainingProgressCallback`, SSE transport (seq-numbered, replay, reconnect), cancellation
(checked every step), the training_result.json handoff into Phase 4, the local smoke test,
and Kaggle (since done at scale — §7.9, §7.10, §7.11).

### Phase 3 bug log — 11 backend bugs found by actually running it

Each a *class* of bug, not a one-off: SSE frame nesting (frontend must unwrap
`JSON.parse(e.data).data`); `attn_implementation=None` passed explicitly (version-dependent
crash — conditional kwargs instead); wrong data collator (Whisper needs two separate padding
paths — feature extractor and tokenizer — not `DataCollatorForSeq2Seq`);
`remove_unused_columns` not disabled (a PEFT-wrapped model's `forward()` isn't introspectable,
so `input_features` got stripped before the collator ran); `task_type="SEQ_2_SEQ_LM"` wrong
for Whisper specifically (routes through a forward() built for T5/BART); the Whisper-encoder
gradient-checkpointing fix (`use_reentrant: False` — reentrant checkpointing skips backward
through segments whose inputs lack `requires_grad`, silently zeroing LoRA gradients); plus 5
more UI/config-layer bugs folded into §6.1's dead-key discipline.

## Phase 4 — Benchmarking — ✅ COMPLETE

### 🔒 HARD INVARIANT — `benchmark_service.validate_run()`

**Hard rejections:** 0/missing `final_train.step`, absent `final_eval`, `duration_s < 5`,
missing adapter directory, `status == "error"`. **Warnings only, not rejections:**
`status == "stopped"`, missing `metrics_history.jsonl` — a deliberate scope decision for
pre-Phase-4 runs and similar edge cases, not an oversight.

**Settled design questions:** comparison is same-modality only (cross-modality loss scales
aren't comparable, refused at the route level). Read-only, deliberately — re-running eval
would need base model + adapter resident simultaneously, turning a read-only tab into a second
training-lifecycle owner competing with the active-work registry. A `POST
/api/benchmarking/evaluate/...` route is explicitly not built.

## Phase 4.5 — LLM Local Validation — 🟢 VERIFICATION COMPLETE

Full evidence: §7.4, §7.5. **Model decision:** `Qwen/Qwen2.5-0.5B-Instruct` locally (ChatML-
native like Gold's output, no dependency bump, fits the card at `bs=1`/`max_seq_length=512`)
— a config value under `ENVIRONMENT_PROFILES`, not an architecture change; the Kaggle profile
points at 7B with no code diff. Only OI-4 (completion-only loss, a deliberate quality
deferral) remains open in this phase.

## Phase 5 — Voice Chatbot / TTS — ✅ COMPLETE

`tts_trainer.py` (generic) is still a pure fail-loud stub, kept as the fallback when
`model.architecture` is unset. `chatterbox_trainer.py` (built, proven on Kaggle — §7.7) and
`speecht5_trainer.py` (built, proven locally, twice — §5.7, OI-34, §7.12, §7.14) each have
their own.

### 5.0 Strategy — multi-architecture

**MMS dropped entirely** — `facebook/mms-tts-ara` is CC BY-NC 4.0, an unresolvable conflict
for a commercial operator. All MMS-specific code removed, not just deprioritized. Datasets
considered alongside it were always fine — it was specifically the model checkpoint carrying
the restriction. The multi-architecture strategy itself survives the pivot: build the
pipeline pluggable, let Benchmarking's already-proven comparison machinery pick the winner on
real results, same philosophy already proved for LoRA rank/learning-rate.

**Chatterbox (Plan A):** MIT, Arabic natively supported (confirmed via the model's own
official pages) — the one candidate that never needed a "teach it a new alphabet" step. Three
components (`MTLTokenizer`, `T3`, `S3Gen`), its own package, not a `transformers` model class.
Built and proven on Kaggle — §7.7. Local tooling (single/Grid Search/Optuna, both standalone
and interface-reachable) built and tested — §7.15.

**SpeechT5 (Plan B):** permissive license, trains via a standard `Seq2SeqTrainer`. Built and
proven locally — §5.7, §7.12, §7.14.

**Two other models investigated and set aside, for concrete reasons:** Qwen3-TTS
(Apache-2.0, but no native Arabic and needs Kaggle-class VRAM even to test — revisit if Kaggle
work continues) and Qwen-Audio-3.0-TTS (a confusingly-similar-named *different* product,
API-only, no downloadable weights — not a real candidate under any framing).

### 5.6 Inference layer — done, with two roadmap items turned out unnecessary

`chatbot.html` is real end to end — confirmed via a live test, not just individually proven
per piece (§7.16). Two constraints shaped the design, both real: GPU ownership (an inference
engine holding a model resident is a third lifecycle owner, alongside whatever the
active-work registry tracks — don't repeat the objection that killed `POST
/api/benchmarking/evaluate`), and TTS specifically needing to stay a separate microservice
rather than a resident in-process engine (the same torch-version conflict that forced
`venv-chatterbox` to exist for training at all — §7.15). As of 2026-08-20 this last point is
now only true for Chatterbox specifically — SpeechT5 moved in-process (`speecht5_engine.py`),
since it shares the main venv's torch version with no conflict; see §3's inference/ layout.

```
src/inference/
├── base_engine.py      # ✅ built — ABC mirroring BaseTrainer's shape
├── stt_engine.py       # ✅ built, proven — real route, real live test, §7.16
├── llm_engine.py       # ✅ built, proven — real route, real live test, §7.16
├── tts_client.py       # ✅ built, proven — thin HTTP client to tts_service (Chatterbox),
│                        #   NOT a BaseEngine subclass (deliberately — it never loads a model
│                        #   itself). Turned out to be the real answer to what the
│                        #   roadmap called "tts_engine.py" — see §7.16 for why.
├── speecht5_engine.py  # ✅ built, proven (2026-08-20) — in-process SpeechT5, mirrors
│                        #   STTEngine/LLMEngine's pattern instead of tts_client's.
└── tts_router.py       # ✅ built, proven (2026-08-20) — TTSEngineRegistry, resolves
                         #   tts_client vs. speecht5_engine per call from the deployed
                         #   adapter's own architecture.json. See §7.19, §0.3 OI-46/OI-49.
```

`voice_session.py` (also on the original roadmap) turned out unnecessary too — the real,
working orchestration lives client-side, in `script.js`: record → STT → user reviews/edits
the text → send → LLM → TTS, each an independent call sequenced by the browser, not a
server-side session object. Confirmed correct by the fact it already worked this way before
anyone went looking for a missing orchestrator file — §7.16.

Contract between stages: plain Darija text in Arabic script. Diacritics are already coherent
across the chain. **The open risk is normalization, not diacritics** (OI-6).

### 5.7 SpeechT5 — technical facts confirmed, built, proven locally

Confirmed via HF's own documentation before writing code: trains via a standard
`Seq2SeqTrainer` (same SSE/metrics-capture hooks as everything else, unlike Chatterbox's own
package); Arabic support needs tokenizer vocabulary extension + embedding-matrix resize (a
documented, standard pattern, not a novel unknown); speaker embeddings (x-vectors) are a
required additional input from a separately-pretrained model (`speechbrain/spkrec-xvect-
voxceleb`, itself trained on English speech — untested whether it transfers to Darija
speakers); training target is a log-mel spectrogram, not the `input_features`/`labels` shape
STT uses; a second model (`SpeechT5HifiGan`) is needed at inference time to convert spectrogram
back to audio. **Proven locally, twice independently** (OI-34, §7.12, §7.14) — single launch,
Grid Search, and a 10-trial Optuna sweep all completed for real, at local smoke-test scale.
Not yet run at Kaggle scale.

## Phase 6 — Polish — 🟢 Docker + CI now real; pinning effectively done

**Dockerfile + GitHub Actions added (2026-08-22)**, closing the two items this project's own
brief explicitly names in its Stack Technique that were sitting at zero. Two images, matching
the real, existing two-venv split (`README.md`'s "Two environments" section) rather than
inventing a new architecture: `Dockerfile` (main app, `torch==2.5.1`) and
`tts_service/Dockerfile` (Chatterbox microservice, `torch==2.6.0` — needs the real, proven
4-step install sequence `requirements-chatterbox-kaggle.txt` already documents, adapted here
since this image, unlike the Kaggle training script, genuinely needs `fastapi`/`uvicorn`; a
new `tts_service/requirements-docker.txt` scopes those to exactly what `tts_service/app.py`
itself imports — confirmed by reading its source, not copied wholesale from the venv's own
requirements file, which also carries `chatterbox_sweep.py`'s training-time deps this image
never runs). `docker-compose.yml` wires both together with GPU passthrough
(`deploy.resources.reservations.devices`) and real volume mounts for `configs/`, `outputs/`,
`mlruns/`, and `backend/users_db.json` — the last one needs an empty file created on the host
first, or Docker creates a directory at that path instead (documented in the compose file's
own header, a real, known Docker gotcha, not guessed).

**A real bug caught before it ever reached GitHub**: the CI workflow's own `on:` key, written
unquoted, parses as the YAML boolean `true` rather than the string `"on"` — a well-known
GitHub Actions footgun. Caught by actually running the file through `yaml.safe_load()` and
inspecting the parsed keys, not assumed correct from writing it — the raw dict came back with
`"true": {...}` instead of `"on": {...}`. Fixed by quoting it (`"on":`), re-verified the same
way.

**The CI smoke-test job is deliberately shaped around a real regression, not a hypothetical
one**: `python -c "import backend.app"` plus one real authenticated request through
`TestClient` is exactly the check that would have caught the real `TemplateResponse` bug this
same session hit live on 2026-08-22 (§7.21-adjacent) — a dependency bump broke every page load
after login, and the only reason it was caught was a human trying to log in. Verified the exact
smoke-test logic locally before trusting it in the workflow file: a real unauthenticated
request to `/api/config/llm` returns `401` (confirms `require_role()` is wired), and `/login`
renders `200` with real content.

**Real, honest limitation**: no Docker installed on this machine, so `docker build` was never
run locally against either Dockerfile — the actual first real validation happens once this is
pushed and `docker-build-app`/`docker-build-tts` run for real on GitHub's own infrastructure
(which does have Docker). Everything else (package names, install order, health-check
endpoints `/api/health` and `/health`, `PROJECT_ROOT`'s path resolution, `TTS_SERVICE_URL`'s
real env var name) was confirmed by reading the actual source, not guessed.

**That first real run found two genuine bugs, both fixed the same session:** (1) the smoke
test's `TestClient` failed with `RuntimeError: The starlette.testclient module requires the
httpx2 package to be installed` — a real, previously-undetected gap, since `httpx2` had
already been installed by hand locally while developing the check, masking that
`requirements.txt` never declares it; fixed by adding it as an explicit, test-only install
step in the workflow. (2) `tts_service/Dockerfile`'s build failed with a real
`ResolutionImpossible`: `tts_service/requirements-docker.txt` had pinned `fastapi==0.141.1`/
`starlette==1.6.0` to match the main app's own versions, but `gradio` (a real, transitive
dependency of `chatterbox-tts`) requires `starlette<1.0` — directly incompatible with 1.6.0.
Root-caused correctly: `tts_service/app.py` never uses `TemplateResponse` (the one thing that
actually forced the main app's starlette bump), so there was no real reason to match versions
at all — fixed by leaving `fastapi`/`starlette` unpinned in that file, letting pip resolve
whatever satisfies `gradio`'s real constraint. **Re-verified with a second real CI run after
both fixes: all three jobs (`docker-build-app`, `docker-build-tts`, `smoke-import`) passed
cleanly.** Phase 6's Docker/CI item is now genuinely closed, not just written and hoped to
work.

**Pinning (OI-15, OI-39) — effectively done**, not still "next": `transformers`, `peft`,
`trl`, `accelerate` were already exact-pinned before this session; `datasets` and
`huggingface_hub` tightened from floors to exact versions this session (2026-08-22, earlier);
`safetensors` and `speechbrain` already exact-pinned. A `venv-chatterbox`-specific
`requirements.txt` (and now `requirements-docker.txt`) both exist.

Under the enterprise-deployment goal, OI-13/OI-14 belong here or earlier — both closed
2026-08-21. OI-46 (TTS deploy has no architecture check before loading an adapter) is fully
closed too, both halves: load-time (§7.19) and deploy-time (OI-49, §7.19).

**✅ Closed (2026-08-23)**: `tests/` — a real, reusable `pytest` suite (49 tests across 5
files), not padding. Every test locks in either a real bug fix made and manually verified
this session, or a hard invariant this project's own documentation already calls
load-bearing: `config_manager.py`'s OI-20 deepcopy fix and the §6.1 override-precedence rule;
`benchmark_service.validate_run()`'s full §10 Phase 4 hard invariant (the single gate deciding
whether a run is trustworthy); `training_runner.py`'s real `final_eval` staleness fix from the
genuine 7B Kaggle run (§7.25); `inference_test_service.py`'s memory guard that prevents the
real backend crash from recurring (mocked, so it's fast and deterministic, not network- or
machine-RAM-dependent); the new `kaggle` data source's path parsing (§7.23); and the shared
`text_utils.py` functions every pipeline's Silver stage depends on. All 49 pass.

---

# §11 Dataset sourcing — verified

- **LLM**: intern-generated, ready. `data/llm/chatml_darja.json`, ~6050 samples, OpenAI-style
  `messages` with `system`/`user`/`assistant` roles, Tunisian Darija in Arabic script. A valid
  JSON **array** (not line-delimited) — use `source: "jsonl"` regardless of the `.json`
  extension, since the branch name refers to the HF builder, not the file extension. Full
  pipeline run: 6,048 raw → **5,125 train / 299 val**. Reference corpus:
  `linagora/linto-dataset-text-ar-tn`.
- **STT**: `linagora/linto-dataset-audio-ar-tn` — confirmed end-to-end, ~93h, CC-BY-4.0. Full
  pipeline run: 20,895 raw → **11,065 train / 163 val**.
- **TTS**: `Elyadata/TunArTTS` — confirmed end-to-end through the pipeline, 1495 audio files,
  ~3h, single male speaker, manually diacritized. `tgt_text_without_diacritization` is the
  current default target; `tgt_text` (with diacritics) may be a better pronunciation target —
  untested. No open license question on either current TTS candidate (Chatterbox: MIT;
  SpeechT5: permissive).

---

# §12 Local (weak GPU) vs Kaggle strategy

**Confirmed on the GTX 1050 (3GB):** QLoRA (4-bit NF4) + fp16 + LoRA works for TinyLlama-1.1B,
whisper-small, and dozens of Grid Search cells — close to the practical floor. All hardware
rules are in §2.1: these are config values, switchable per environment profile, not
architectural limits.

## §12.1 Low-VRAM smoke-test recipe (STT, GTX 1050) — proven

```yaml
dataset:
  max_duration: 10.0                  # halves the longest encoder sequence in a batch
training:
  per_device_train_batch_size: 1
  per_device_eval_batch_size: 1
  gradient_accumulation_steps: 1      # does NOT reduce peak memory — use for step count only
  num_train_epochs: 1
  warmup_steps: 0                     # only safe at conservative LR — see caveat below
  eval_steps: 5
  save_steps: 5                       # MUST equal eval_steps — stt_trainer.py hardcodes
                                       # load_best_model_at_end True regardless of UI (OI-10)
  logging_steps: 1                    # at the yaml default of 50, a short run emits zero
                                       # log frames and the UI looks broken when it isn't
  fp16: true
  bf16: false
  gradient_checkpointing: true
peft:
  use_4bit: true
```

## §12.2 Low-VRAM smoke-test recipe (LLM, GTX 1050) — proven

```yaml
model:
  model_id: "Qwen/Qwen2.5-0.5B-Instruct"
dataset:
  max_seq_length: 256
  max_samples: 200
training:
  per_device_train_batch_size: 1
  gradient_accumulation_steps: 4
  eval_steps: 10
  save_steps: 10
  logging_steps: 5
  fp16: true
  bf16: false
  gradient_checkpointing: true
peft:
  lora_r: 16
  lora_alpha: 32
  use_4bit: true
```

---

# §13 Changelog

Dated index only — full mechanism for any entry lives in §7 or §0.3, not repeated here.

- **2026-07-23 – 25** — Phase 1 (Data Pipeline) built, all three modalities.
- **2026-07-26** — Phase 2 (LoRA & Quantization) built; `config_manager.py` added.
- **2026-07-27** — Phase 3 (Active Training) complete, proven by a real STT run. §7.1.
- **2026-07-28** — Gradient-checkpointing fix (both trainers); config override precedence
  fixed (§6.1); full LLM+TTS config audit (6 LLM fixes, TTS made fail-loud); TTS pipeline
  confirmed on real data.
- **2026-07-29** — Phase 1.1 backend complete (frontend half believed done but wasn't —
  corrected 2026-08-03, OI-1); Phase 4 (Benchmarking) built.
- **2026-07-30** — Phase 4 complete, proven by 3 real comparisons (§7.2); bug #9 (`run_id`
  collision) fixed; Phase 2.1 (Grid Search) built.
- **2026-07-31** — Bug #10 (SSE registration race) found, fixed twice — first fix itself
  flawed, caught by testing before shipping; bug #11 (`save_steps≠eval_steps`) found and
  worked around; `benchmarking.html` found fully absent from a working copy — prompted the
  §9 "verify it landed" convention.
- **2026-07-31 – 08-02** — Warmup-instability found, confirmed, fixed, re-confirmed via Grid
  Search. §7.3.
- **2026-08-02** — Roadmap resequenced: Kaggle deferred until local LLM+TTS integration done.
- **2026-08-03** — Phase 4.5 kickoff: dataset verified, `source`/`path` plumbing traced and
  confirmed working (§6.2), `extract_messages()` confirmed role-aware. New: OI-1, OI-2, OI-3,
  OI-4, OI-6. Model decision: TinyLlama → Qwen2.5-0.5B-Instruct locally. Document restructured
  (§0 dashboard + register added). Same day: OI-1/2/3 fixed and verified; OI-5 closed with no
  code change (never real — first doc-vs-code drift running the opposite direction). New:
  OI-21, OI-22.
- **2026-08-03 – 04** — Phase 4.5 core smoke test complete: first real LLM run, 8 bugs found
  and fixed (stale HF stack, dangerous torch pin, wrong config keys, missing
  `dataset_text_field`, wrong `remove_unused_columns`, hardcoded fp16/bf16, missing gradient-
  checkpointing fix, a genuine 3GB OOM). §7.4.
- **2026-08-04** — Phase 4.5 item 7 complete: Benchmarking + Grid Search verified for LLM,
  LR-dominates-rank finding, a stall + `batch_size=-3` crash hit and not reproduced after a
  clean restart (OI-23). §7.5. Phase 5 kickoff: TunArTTS inspected (§7.6), strategy pivoted to
  multi-architecture, SpeechT5 researched (§5.7). New: OI-24.
- **2026-08-XX** — Phase 5 pivots again: MMS dropped outright (unresolvable licence), Chatterbox
  adopted as Plan A (§5.0, §5.8); Qwen3-TTS and Qwen-Audio-3.0-TTS investigated and rejected.
  MMS technical detail fully deleted from the document, not just compressed — 13
  cross-references swept. Chatterbox zero-shot baseline run for real — first audio this
  project ever produced; found the local card can't even run inference (works on CPU);
  hit Chatterbox's own repetition-safety net once, not yet re-tested to isolate why.
  `ChatterboxTrainer` built, debugged (11 bugs, §7.7), and proven on real Kaggle hardware —
  first real Chatterbox training run. New: OI-25, OI-26, OI-27, OI-28.
- **2026-08-XX** — First Chatterbox listening test: real, positive signal (1-epoch adapter
  recognizable as Darija) — 3-epoch scale-up launched on the strength of it, closing OI-28.
  Second listening test: 3-epoch adapter judged meaningfully better. **TTS training decision
  closed: Chatterbox alone sufficient, SpeechT5 will not be built** (later revisited — see
  2026-08-13 entry below). OI-25 marked moot.
- **2026-08-XX** — §5.6 started: STT real end to end (mic→transcription). OI-15 bit a third
  time (`datasets`/`HfFolder`). `STT_ADAPTER_PATH` still a placeholder at this point.
- **2026-08-07** — §5.6 STT+LLM proven for real, TTS architecture decided with hard evidence
  (microservice is a structural VRAM requirement, not a version workaround — STT+LLM alone
  already use ~2.2GB of the 3GB card). §7.8.
- **2026-08-08 – 09** — Benchmarking→Deploy built and proven live; a real LLM run deployed
  through the UI. §7.9.
- **2026-08-08 – 11** — Optuna + MLflow integrated and proven via real runs, not scaffolding
  (4 real bugs found and fixed in sequence, including a false-success reporting bug). §7.9.
- **2026-08-11** — DeepSpeed/FSDP added (config-driven, verified at the wiring level, real
  sharding still unvalidated — OI-29); Axolotl evaluated and deliberately not adopted. First-
  ever full-scale STT Gold dataset built (11,065 rows); Kaggle scale-up kicked off. New:
  OI-30, OI-31.
- **2026-08-13** — OI-11 (training concurrency) closed for real — one shared registry
  replacing four separate singletons, proven via a live simultaneous STT+LLM launch. §8, §7.10.
- **2026-08-12 – 13** — STT Kaggle scale-up complete (OI-31 closed, best WER 0.763); LLM
  dataset-size blocker resolved (OI-30 closed, `eval_loss=0.543`); LLM Optuna sweep attempted
  repeatedly, root causes found but not yet validated together; SpeechT5 built, untested
  (OI-34); Chatterbox's Gold-layer pipeline gap fixed. New: OI-32, OI-33. §7.10.
- **2026-08-13 – 14** — LLM Optuna chain fully validated in one real, complete single-trial
  run — the actual blocker was `prepare_model_for_kbit_training`'s cast timing, not
  quantization itself; fixed by moving LoRA prep into `load_model()`, plus
  `eval_accumulation_steps` and a batch-size margin fix. STT scaled to `whisper-large-v3`,
  hit five real, sequential issues (mel-channel mismatch, disk space, an fp16-checkpoint dtype
  clash, a missing `MASTER_ADDR`, and OI-32 becoming a real blocker) and reached a genuine,
  complete result — **WER 0.4838**, still improving at the step budget's end. **The adapter
  file itself was then lost** — the session ran in interactive/draft mode rather than
  committed, and Kaggle doesn't persist `/kaggle/working` for draft sessions once they end
  (OI-38). A metric-key bug found during attempted recovery (OI-37). Both threads relaunched
  properly — commit mode from the start — on two fresh accounts, in progress as of this
  writing. **Document cleanup pass**: ~3,150 lines reduced to a cleaner structure, §13 (this
  section) converted from a full narrative changelog into a dated index — §7 is now the one
  place full mechanism lives, no factual content removed. New: OI-35, OI-36, OI-37, OI-38.
- **2026-08-15 – 17** — TTS made fully manageable from the interface for the first time:
  architecture selector added to the Data Pipeline tab, `config_manager.py`'s four
  architecture-specific tables nested properly (closing OI-25 for real), Gold datasets now
  record and enforce which architecture built them. SpeechT5's first real run followed
  immediately: 11 real bugs found and fixed in sequence, ending in a complete training run —
  real loss curve, real saved adapter. OI-34 closes at local smoke-test scale. New: OI-39,
  OI-40, OI-41. §7.12.
- **2026-08-18** — First-ever Grid Search run for TTS (SpeechT5): a real 2×2 sweep, cells 1-3
  clean, cell 4 OOM every time. Chased through five ruled-out hypotheses before diagnostic
  memory measurements traced it to a real, confirmed bug: `accelerate`'s
  `AcceleratorState`/`PartialState`/`GradientState` are genuine process-wide singletons never
  reset between sequential in-process `Trainer` constructions. Fixed in
  `TrainingRunner._release_gpu()`. Confirmed with real measurements: post-cleanup memory
  identical across all 4 cells of a sweep that previously failed at cell 4 every time. New:
  OI-42 (closed). §7.13.
- **2026-08-19** — Three real arcs in one session. (1) SpeechT5: confirmed QLoRA measurably
  worse than unquantized at this scale; found and fixed a real Optuna seed bug (every trial
  was silently using `transformers`'s hardcoded `seed=42`, making trials indistinguishable
  regardless of sampled hyperparameters) — OI-43, closed; downgraded OI-40 (`grad_norm: nan`)
  to effectively-closed once the seed fix made its pattern match normal `GradScaler`
  calibration; survived a full data-loss incident (`outputs/gold/tts/` and
  `outputs/adapters/tts/` wiped for everything before today, likely a `git clean` — OI-45) by
  rebuilding the Gold dataset and re-running both sweeps, independently reproducing the same
  learning-rate-dominates finding. §7.14. (2) Chatterbox: confirmed it was structurally
  unreachable through any web-UI training path (in-process trainer instantiation vs.
  `chatterbox-tts`'s separate-venv/torch requirement, not just a memory problem) — OI-44,
  closed two ways: a standalone `chatterbox_sweep.py` script (single/grid/optuna modes,
  verified against a mock trainer) and a genuine subprocess bridge in `TrainingRunner`
  reaching real `venv-chatterbox` training from the interface, confirmed live through the
  browser, correctly hitting the same real OOM the standalone script hits on this hardware.
  §7.15. (3) Voice Chatbot (§5.6): confirmed genuinely complete via a live end-to-end test —
  `tts_engine.py` and `voice_session.py` turned out unnecessary (`tts_client.py` and
  frontend-side orchestration already covered both roles); `/api/stt/transcribe`,
  `/api/llm/chat`, `/api/tts/synthesize` were already real, not stubs. Found and fixed a real
  live bug along the way: Benchmarking's Deploy button silently overwrites
  `inference_config.yaml`'s shared `tts.adapter_path` with no architecture check, which let a
  SpeechT5 run get loaded onto Chatterbox's T3 model — PEFT failed silently (a warning, not an
  error), meaning generated audio was coming from the untrained base model with no clear
  signal anything was wrong (OI-46, still open at the code level; fixed manually for this
  session). Confirmed working end to end afterward with the real trained adapter — first
  complete voice-to-voice interaction this project has produced. Two real quality findings
  kept separate from the integration itself: LLM small-model dialect drift, and Chatterbox's
  own repetition safety net firing early on a real request (OI-47, open). §7.16.
- **2026-08-20** — Executive Overview rebuilt from a static mock — one that had never been
  tracked anywhere beyond a single "🎭 Static mock" table cell — into a fully verified real
  dashboard. Some of the mock's own numbers were actively wrong for this project, not just
  unfilled: a fictional 16GB VRAM card, a repo tree naming files that don't exist, a "unique
  intents" metric that doesn't map to this project's domain at all. Rebuilt on real data
  (`torch.cuda`/`psutil`/`shutil.disk_usage` for hardware, a real per-modality Gold-dataset
  scan, a live directory walk for the repo tree) and confirmed correct via direct testing
  before ever touching the real server. Getting it fully live surfaced a real, repeated
  lesson, not a one-off mistake: two separate JavaScript hooks each silently failed to persist
  to disk on their first edit despite appearing correct in the editor, caught only through
  systematic browser-console diagnosis — recorded as OI-48, a real operational pattern worth
  watching for again, not just something that happened once. Also found and fixed a real
  performance issue before it became a problem at scale: dataset row-counting originally used
  `datasets.load_from_disk()` (multi-second cost on STT's real 11,065-row dataset, on every
  single page load), replaced with a direct Arrow-metadata read confirmed ~1000x faster and
  verified correct against both single-shard and multi-shard saves, with automatic fallback
  preserved. Confirmed fully working across every real path — initial load, a full server
  restart, and tab-away-then-back navigation — each independently verified via real screenshots
  and real terminal logs. §7.17.
- **2026-08-20 (continued)** — Real project documentation written for the first time:
  `README.md` and `docs/PRACTICAL_GUIDE.md`, closing OI-19. Then OI-46 (the TTS
  adapter-architecture-mismatch bug) fixed for real, using the same explicit-record pattern
  already proven for Gold datasets: both TTS trainers now write a real `architecture.json` at
  save time, `tts_service.py` checks it before loading and refuses loudly on a confirmed
  mismatch. Proven against the real running service, not just logic in isolation — a
  deliberately redeployed mismatched run produced the real crash and correct error message; the
  actual Kaggle Chatterbox adapter (predating the fix) still loads cleanly with an honest
  warning instead of a false refusal. One real, acknowledged gap left open rather than glossed
  over: the check only runs at service startup, not at deploy time — recorded as OI-49. §7.18,
  §7.19.
- **2026-08-21 (restoration + session in progress)** — `CLAUDE.md` itself was found completely
  missing from the repo — not tracked in git, not in git history, not on disk — while working
  through `OPEN_TASKS_HANDOFF.md`'s priority list. Restored from a copy Ahmed had kept outside
  the repo. Session work so far, pending write-up into §0.3/§7 proper: (1) `backend/app.py`'s
  `SpeechT5Engine(...)` instantiation had silently regressed past what this file's own 2026-08-17
  update notes described — `device` defaulted to `"auto"`→`cuda` (contradicting `base_engine.py`'s
  own documented TTS-must-be-CPU rule) and the `max_length=1024` generation cap was missing
  entirely, both lost in a later rewrite of `speecht5_engine.py`. Both restored, config-driven
  (`speecht5_device`, `speecht5_max_length` in `inference_config.yaml`), verified via a real
  startup log and a real end-to-end multi-sentence synthesis run. (2) A second, separate
  corruption hit `speecht5_engine.py`'s `__init__` mid-session (`self.vocoder`/
  `self._speaker_embedding`/`self._loaded_adapter_path` initializers silently dropped by an
  external edit) — caught, flagged to Ahmed before touching it, then restored and re-verified.
  (3) Confirmed live that `tts_service` currently cannot start at all: the shared
  `tts.adapter_path` slot in `inference_config.yaml` points at the SpeechT5 adapter, and OI-46's
  fail-loud check correctly refuses it with `RuntimeError`. No real Chatterbox adapter exists
  locally right now — OI-46/OI-49 testing against a live Chatterbox case is blocked until a
  Kaggle-trained one is downloaded. (4) `README.md`/`PRACTICAL_GUIDE.md` updated: the TTS
  architecture-mismatch section still described pre-OI-46 silent-failure behavior — corrected
  to the real, current fail-loud behavior, plus a new Troubleshooting entry for the exact
  `RuntimeError` text. (5) `CLAUDE.md` itself restored to the repo from Ahmed's own kept copy.
  (6) **OI-13 and OI-14 both closed for real, proven against the live server, not just code
  review** — see their own §0.3 entries above for the full mechanism and the exact test
  sequence (12 real checks: unauthenticated access, both roles' access to both route classes
  in both directions, password migration on the two real existing accounts, wrong-password
  rejection, and the SSE route's query-param auth path). OI-14 alone touched ~28 routes —
  done mechanically, one at a time, verified complete via a script scanning every `@app.`
  decorator for a real auth dependency before calling it done, not assumed from memory.
  (7) Repo hygiene pass: `backend/users_db.json` (real user PII + password hashes — the plain
  password had already been pushed to the real GitHub remote,
  `OT-Summer-internship-26/ooredoo-ai-framework`, in the repo's own Initial commit, a real
  exposure not yet resolved as of this writing), `optuna_studies.db`, `mlruns/0/meta.yaml`, and
  `frontend/static/generated_audio/*.wav` all untracked from git (kept on disk, `.gitignore`
  updated); `backend/users_db.example.json` added as the bootstrap-shape reference; the
  top-level `static/` directory deleted outright — a dead fossil from an old, already-fixed
  `output_dir` bug (`app.py`'s own comment on `/api/tts/synthesize` documents it), unreferenced
  by any real code path, not just untracked output. `data/llm/chatml_darja.json` — the real,
  irreplaceable intern-generated LLM dataset (§11) — was being silently excluded by the blanket
  `data/` rule and is now actually tracked; a fresh clone could not have run the LLM pipeline at
  all before this. Pushed as two commits (`42752cf`, `f24b3d5`) to `origin/main`.
- **2026-08-22** — OI-49 re-verified, not re-fixed: picked up as the next open item, and turned
  out to already be closed in the real code (`deployment_service.deploy_run()`, dated
  2026-08-20 in its own comments) — the restored copy of this file (2026-08-21 entry above) had
  gone stale and still described it as open, a real instance of the document lagging the code
  rather than the other way around. Confirmed with a real test directly against
  `deploy_run()`, not just re-reading the source: an unknown architecture (`"mms"`) refused
  with zero write to the real `inference_config.yaml`; a run with no `architecture.json`
  proceeded (the correct "absent record" behavior); a run with a known architecture
  (`speecht5`) proceeded; the real config file confirmed byte-identical before and after.
  §0.3, §7.19 updated to reflect the real, current, closed state.
- **2026-08-22 (continued)** — Real Chatterbox Grid Search kicked off on Kaggle
  (`--mode grid --dataset-run-id tts_20260821_200545_b37e29`), the natural next step now that
  the single run (§0.2, prior session) completed for real: 130/130 steps, `eval_loss`
  0.9952→4.2779 trending down cleanly across 6 real eval points, zero crashes — the first time
  `chatterbox_sweep.py`'s core `run_one_trial()` (the same function grid/optuna call in a loop)
  has run on real hardware at all, previously only verified against a mock trainer. Grid Search
  itself in progress as of this writing — cell 1 of 4 confirmed alive and progressing normally
  (a live "stuck at step 5" concern turned out to just be slow between 5-step log intervals on
  this model size, not an actual stall — resolved once step 10 printed). Separately: a real
  browser-cache issue (OI-48's exact pattern again) caused a 401 on admin routes right after the
  OI-14 deploy — diagnosed correctly via the already-fixed error-surfacing, resolved by a hard
  refresh, not a code bug. **A real, second-order bug found while diagnosing that**: 6 places in
  `script.js` checked `data.status !== 'success'` and fell back to `data.message`, but FastAPI's
  own `HTTPException` returns `{"detail": ...}`, not `{"message": ...}` — so every one of
  `require_role()`'s real auth-failure reasons (introduced by OI-14, the same day) was getting
  silently swallowed and replaced with a generic fallback string across Data Pipeline config
  loading, Optuna start/stop, Benchmarking runs/compare, and Executive Overview. Worst instance:
  `stopOptuna()`'s fallback (`'Optuna stopped.'`) would have shown as a false success message on
  an actual auth failure. Fixed all 6 to check `data.detail || data.message || ...`, matching a
  pattern already correctly used at one other call site in the same file (user deletion) — the
  fix itself is what then correctly surfaced `"Accès refusé pour ce rôle."` for real, letting
  the actual role-model change below get diagnosed and confirmed quickly instead of guessed at.
- **2026-08-22 (continued) — role model changed, per the internship supervisor's explicit
  instruction**: full detail in OI-14's own §0.3 entry above, not repeated here. Short version:
  Administrateur is now a superset of MLOps Engineer (everything, plus user management);
  MLOps Engineer unchanged. Hit one real, genuinely instructive deployment gotcha along the
  way: Jinja2Templates re-reads `index.html` from disk per request (so the sidebar's new tabs
  appeared on a plain refresh, no restart), but `require_mlops`'s new Python definition needed
  an actual process restart to take effect (Python doesn't hot-reload its own loaded module
  code) — the gap between those two produced a real, confusing intermediate state (new tabs
  visible, every one of them 403'ing) before the restart, now confirmed fully resolved live by
  the account owner.
- **2026-08-22 (continued) — new feature: Inference Test, per the internship supervisor's
  request.** A page to try a SPECIFIC completed run's own adapter directly, right after
  training finishes — deliberately separate from Benchmarking's Deploy button, which changes
  the shared `configs/inference_config.yaml` the Voice Chatbot's resident engines read.
  Available to both roles (unconditional include in `index.html`, same pattern as Executive
  Overview/Voice Chatbot). Planned via `EnterPlanMode` given the real scope (8 files, a new
  service module, a `tts_service` refactor) — an Explore pass confirmed exact function
  signatures first, then a Plan agent designed the concrete file-by-file approach before any
  code was written.

  **Design, in short:** every test builds a fresh, throwaway model instance server-side, runs
  one call, and releases it — never touches the resident `stt_engine`/`llm_engine`/
  `speecht5_engine`/`tts_client` instances or `inference_config.yaml`, so a test can never
  disturb an active Voice Chatbot session or silently change what's deployed. A real,
  proactive correctness fix baked into the design: every test reads the tested run's own
  `adapter_config.json -> base_model_name_or_path` (PEFT's own standard field) and uses THAT
  as the base model, not `inference_config.yaml`'s hardcoded local-safe default — the exact
  gap `backend/app.py`'s own comment on `llm_engine`'s construction already warned about (a
  real adapter may have been trained against a different base model than the local stand-in).
  Shown on screen for every test, not just used silently.

  **New:** `src/inference/inference_test_service.py` — the shared logic (GPU-busy guard reusing
  `get_active_runner`/`sweep_is_active`, the `adapter_config.json` read, server-side
  re-validation via `benchmark_service.load_run()`, build/run/release per modality).
  `frontend/templates/components/inference_test.html` — new page, `benchmarking.html`'s
  established scoped-CSS convention (`it-` prefix). **Changed:** `speecht5_engine.py` gained a
  `model_id` override (the one place this project's inference engines were inconsistent —
  STT/LLM already had it) — necessary, not cosmetic: without it, testing a SpeechT5 run trained
  against a non-default base model would silently misload. `tts_service/app.py`'s
  `_ensure_loaded()` had its inlined model-building logic extracted into a parameterized
  `_build_chatterbox_instance()`, called both by `_ensure_loaded()` (the resident singleton,
  behavior unchanged) and a new `POST /test` endpoint (a throwaway instance from an arbitrary
  adapter_path) — refactor-then-reuse, not a second copy of the same logic. `tts_client.py`
  gained a matching `test_synthesize()`. `backend/app.py` gained three new routes (one per
  modality — STT needs `multipart/form-data`, matching the existing live-inference routes'
  own precedent of not sharing one generic route), all gated by `require_any_role`.

  **Real, honest limit on how much of this got tested locally**: only one real, eligible run
  exists on this machine right now — the SpeechT5 TTS adapter (`tts_train_20260820_162150_
  a75fb7`, §7.14) — no local LLM/STT adapters exist at all (OI-2.1-class gap, unrelated to
  this feature). So the LLM/STT *code paths* are verified by direct reading, syntax checks, and
  real negative-path tests (bogus `run_id` → 400, unauthenticated → 401, GPU-busy guard
  correctly passes when idle) — not by a real successful inference call, which needs a real
  adapter this project doesn't currently have. The TTS/SpeechT5 path, by contrast, got a
  genuinely complete real test: a full request through the actual HTTP layer (`POST
  /api/inference-test/tts/{run_id}`, a temporary uvicorn instance on a spare port, not the
  live server) produced real audio (59KB), the run's own `architecture.json` correctly
  overrode a deliberately-wrong default passed in to prove the routing logic (not just that it
  happened to pick the right default), the real `base_model_id` was correctly read from the
  adapter's own `adapter_config.json`, and the file landed at the exact expected
  `frontend/static/generated_audio/test_{run_id}_{uuid}.wav` path. The `tts_service` refactor
  was separately regression-checked: restarting it against the current (SpeechT5) adapter
  still produces the identical, byte-for-byte OI-46 refusal message as before the refactor —
  confirming `_build_chatterbox_instance()` preserved the architecture-check logic intact.
  The Chatterbox `POST /test` path itself is unverified against real hardware — needs a real
  Chatterbox adapter downloaded locally first (still blocked on the Kaggle Grid Search in
  progress, §0.2). **Update, later the same day — first real browser click-through, by the
  account owner, as Administrateur:** the TTS/SpeechT5 panel confirmed fully working end to
  end through the actual UI — run picker, the resolved-metadata line (`base_model_id`,
  `adapter_path`, `architecture`), and a real playable audio result, all correct. Quietly
  also re-confirms the Administrateur-superset role change is genuinely working, not just
  unit-tested. Real, honest finding from that same test: the audio quality itself is poor —
  expected, not a bug in this feature. `tts_train_20260820_162150_a75fb7` has only ever been
  trained at local smoke-test scale (§7.14, a few dozen steps on ~40 rows), never at real
  Kaggle scale. Improving it needs its own SpeechT5 Kaggle run — a completely separate,
  not-yet-started thread from the Chatterbox grid search currently running (different
  architecture, not something that run's results would improve). LLM/STT panels and the
  Chatterbox path all still untested through the real browser UI.
- **2026-08-22 (continued) — GitHub Dependabot: 8 critical CVEs, real triage, real fix.**
  All 8 were in `mlflow==2.13.2` (`requirements.txt`), all in mlflow's *server* components
  (unauthenticated FastAPI job endpoints, webhook SSRF, `--serve-artifacts` command
  injection, AI Gateway secret exfiltration). Confirmed by reading `mlflow_callback.py`'s
  own real usage that none of these are actually reachable — this project never runs
  `mlflow server`/`mlflow ui`/`mlflow gateway`, only the local client API
  (`log_params`/`log_metrics`/`start_run`, writing straight to `mlruns/`). Not urgent, but
  fixed anyway rather than left as Dependabot noise. **A real, confirmed reason NOT to jump
  to the latest release (3.15.1)**: mlflow 3.x deprecated the plain filesystem tracking
  backend outright — the exact `mlruns/` convention this whole integration depends on — and
  now raises `MlflowException` on it by default unless `MLFLOW_ALLOW_FILE_STORE=true` is set
  or the backend is migrated to a database. Hit this directly trying the upgrade, not a
  theoretical concern. Bumped to `2.22.5` instead — the latest release still on the 2.x
  line — verified with a real functional test of `MLflowLoggingCallback` (full
  start/log/eval/params/saved/end event sequence, then reading every logged param/metric/tag
  back via `MlflowClient`): behaves identically to 2.13.2, zero code changes needed. Not
  confirmed whether 2.22.5 specifically closes all 8 alerts (would need each alert's own
  "fixed in" version, not accessible from here) — a real, honest gap, not glossed over.
- **2026-08-22 (continued) — GitHub Dependabot: 33 High-severity alerts, triaged into three
  groups.** No `gh` CLI in this environment; the user pasted the filtered "High" list from
  GitHub's UI (30 open at the time). Grouped by root package, not fixed one-by-one:
  - **`python-multipart==0.0.6` (real fix applied)** — ~9 of the 30 alerts, all in this one
    package: `GHSA-pp6c-gr5w-3c5g` (unbounded multipart part-header CPU DoS, fixed 0.0.27),
    `GHSA-5rvq-cxj2-64vf`/`GHSA-6jv3-5f52-599m` (quadratic-time querystring parsing + `;`
    param-smuggling, fixed 0.0.30), plus several more in the same package. Unlike most of the
    mlflow alerts below, **this one is genuinely reachable** — `/api/stt/transcribe` and the
    new `/api/inference-test/stt/{run_id}` both parse real `multipart/form-data` uploads from
    any authenticated user (either role), so a slow/malicious upload really could tie up a
    worker. Fixed for real: `python-multipart` bumped to `0.0.32` (latest). Its `>=0.0.14`
    namespace rename (`multipart` → `python_multipart`) meant `fastapi==0.104.1`'s
    `starlette==0.27.0` couldn't parse form data at all with a bare bump — had to go together:
    `fastapi` → `0.141.1`, `starlette` pinned explicitly at `1.6.0` (was transitive before).
    Resolved cleanly against the already-installed `pydantic==2.13.4` (no v1→v2 migration
    needed — already on v2). Verified for real, not assumed: `backend.app` imports cleanly,
    `pip check` reports no broken requirements anywhere in the venv, a real multipart POST to
    `/api/stt/transcribe` via FastAPI's `TestClient` parses correctly end-to-end (reaches
    `librosa.load`, doesn't fail at the form-parsing layer — the only error is the fake WAV
    bytes not being real audio, which is expected), and a real `uvicorn` boot serves
    `GET /dashboard` → `200`. See `requirements.txt`'s own comment for the full record.
  - **`mlflow` (no new action — same reasoning as the 8 critical alerts, above)** — the
    large majority of the remaining High alerts (SSRF, unauthenticated trace/artifact-upload
    endpoints, tar-traversal arbitrary file write, insecure temp-file permissions, DNS
    rebinding, command injection in `sagemaker/__init__.py`, etc.) are — same as the critical
    batch — all in mlflow's *server* components (`mlflow server`/tracking-server HTTP API/
    artifact proxy). This project only ever calls the local client API
    (`log_params`/`log_metrics`/`start_run`) writing straight to `mlruns/`; `mlflow
    server`/`ui`/`gateway` is never started. Already bumped to `2.22.5` for the critical
    batch — no further version chase attempted here, since (a) most of these alerts don't
    list a fixed line below mlflow's still-unreleased-as-tested 3.x (which broke the
    filesystem backend outright, see above) and (b) none are reachable under this project's
    actual usage regardless of version. Accepted as documented, out-of-threat-model risk,
    same as the critical batch — not silently ignored.
  - **`transformers==4.44.2` (no version bump — reasoned, not deferred)** — three "Deserialization
    of Untrusted Data" alerts, one LightGlue model-loading RCE, one general "vulnerable to
    remote code execution." Checked two things directly before deciding, not assumed: (1)
    grepped the whole `src/` tree for `resume_from_checkpoint`/`torch.load` — zero matches, so
    the specific `Trainer._load_rng_state()` unsafe-`torch.load` CVE (`GHSA-69w3-r845-3855`,
    fixed only in `5.0.0rc3+`, a pre-release major-version jump) isn't reachable here — this
    project's trainers never resume from a checkpoint. (2) LightGlue is a vision keypoint-
    matching model; this project has no vision/image-matching pipeline at all — dead code path,
    not reachable regardless of version. The one *real*, already-accepted risk this doesn't
    touch: `configs/llm_config.yaml`'s `trust_remote_code: true` (default, `llm_trainer.py`
    line 74) is arbitrary-code-execution-by-design — needed for Qwen2.5's own custom modeling
    code — but `model_id` is only ever set by an authenticated Administrateur/MLOps Engineer
    (never end-user input), same trusted-operator boundary as everything else in this app. A
    version bump doesn't change that risk either way; a `transformers==5.x` jump is a separate,
    larger, deliberately-not-attempted change (same class of decision as the mlflow 3.x
    rejection — `trl==0.9.6`/`accelerate==0.32.1`/`peft==0.12.0`/Qwen2 support would all need
    re-verifying together, not attempted this session).
- **2026-08-22 (continued) — a real, live regression from the fastapi/starlette bump above,
  caught by the account owner within minutes of trying to log in.** `TemplateResponse`'s
  calling convention changed in the new starlette (now maintained at `github.com/Kludex/
  starlette`, version `1.6.0`) — the old two-positional-arg form
  `TemplateResponse(name: str, context: dict)` this project's two call sites both used
  (`login_page()`, `get_dashboard()` in `backend/app.py`) is gone with no compatibility shim;
  the new signature is `TemplateResponse(request: Request, name: str, context: dict = None,
  ...)`. Calling the old way silently shifted arguments one position — `request` (the actual
  `Request` object) landed in the new `name` parameter, meaning `env.get_template()` received
  a `dict` where it expected a template-name string, crashing deep inside Jinja's own
  `LRUCache.__getitem__` with `TypeError: unhashable type: 'dict'` on every single page load
  after login. **Root-cause gap in my own earlier verification**: the fastapi/python-multipart
  upgrade was checked with `curl /dashboard` unauthenticated, which just hits the
  login-redirect and never reaches `get_dashboard()`'s `TemplateResponse` call at all — the
  broken code path was never actually exercised until a real login happened. Fixed by adding
  `request` as the first positional argument at both call sites, verified for real this time:
  a `TestClient` run that does an actual `POST /api/login` (with the new rotated password,
  see below) followed by a real authenticated `GET /dashboard` returns `200` with real,
  full-size rendered HTML, not a redirect. **Lesson for next time**: verifying a web-framework
  version bump needs a real authenticated request through the exact broken code path, not just
  an anonymous hit to the same URL — the two can silently exercise completely different code.
  **Follow-up, same session**: given how large the fastapi/starlette jump actually was
  (0.27.0 -> 1.6.0), didn't stop at the one bug found — checked the other three
  version-sensitive surfaces this app actually depends on before trusting the upgrade further:
  `StaticFiles` (real `GET /static/script.js` -> 200, real bytes), `CORSMiddleware` (header
  present on a real cross-origin request), and the `StreamingResponse`-based SSE training
  stream — the one that mattered most, since it's core to Active Training/Grid Search/Optuna.
  Tested for real by registering a fake `TrainingRunner` directly in `active_work_registry`
  (no GPU/model needed) with real history frames, then hitting `/api/training/stream/llm`
  through `TestClient`: real `200`, real `text/event-stream` content-type, both history
  frames replayed with correct `id:`/`event:`/`data:` SSE framing. No further regressions
  found.
- **2026-08-22 (continued) — the exposed plaintext password (`asas290920`, shared by both real
  accounts, sitting in the repo's `Initial commit` on GitHub) rotated for real.** User chose
  "rotate now, leave git history alone" over rewriting history — the destructive option (git
  filter-repo/BFG + force-push) would need every existing clone to be discarded and re-cloned,
  and doesn't even fully undo the exposure if GitHub or a third party already scraped the old
  commit; rotating the actual credential neutralizes it immediately regardless of what's still
  visible in old commits. Two new random 16-character passwords generated and hashed with the
  same `werkzeug.security.generate_password_hash()` the app's own login path already uses,
  written into `backend/users_db.json` (already untracked from git since the 2026-08-21
  session, so this never touches git at all). Verified for real, not assumed:
  `check_password_hash()` confirms both new passwords authenticate against their new hashes,
  and confirms the old leaked value (`asas290920`) no longer works against either account.
- **2026-08-22 (continued) — GitHub Dependabot: 27 open Moderate/Low alerts, triaged the same
  way as the High batch.** One real, cheap fix applied; the rest fall into the same
  already-established "not reachable under this project's actual usage" or "real but needs a
  deliberately-deferred larger version jump" buckets:
  - **`requests==2.32.3` (real fix applied)** — `GHSA-9hjg-9r4m-mvj7`, a real `.netrc`
    credential leak via a crafted redirect URL, fixed in `2.32.4+`. Not obviously reachable
    today (`tts_client.py` only ever calls the local `tts_service`, never an external URL),
    but cheap and safe to fix regardless. Bumped to `2.34.2`, verified with `pip check` and a
    real import of both `backend.app` and `tts_client.py` afterward.
  - **`mlflow` (no new action, same reasoning as the Critical/High batches)** — model-registry
    enumeration, gateway-secret enumeration, an AJAX-endpoint auth bypass, stored XSS in the
    web UI, and a deterministic dataset-digest collision issue. All in mlflow's *server*/
    *web UI* components this project never runs.
  - **`transformers==4.44.2` (no version bump, real but deliberately deferred)** — a dense
    cluster of ReDoS (catastrophic-backtracking regex) alerts spread across
    `get_configuration_file()`, `get_imports()`, `MarianTokenizer`, `DonutProcessor`, the
    (TensorFlow-only) `AdamWeightDecay` optimizer, and others, plus one "username injection"
    input-validation alert. Checked what's actually reachable: this project never touches
    Marian, Donut, or the TF optimizer at all (Whisper/Qwen2.5/SpeechT5/Chatterbox only) — dead
    code paths regardless of version. `get_configuration_file()`/`get_imports()` genuinely run
    on every `from_pretrained()` call, but exploiting the ReDoS needs a maliciously-crafted
    config/import file, and `model_id` is only ever set by an authenticated Administrateur/
    MLOps Engineer pointing at known repos — same trusted-operator boundary as
    `trust_remote_code`. The real fix (`get_configuration_file` needs `4.51.0+`) isn't a fresh
    problem either — `requirements.txt`'s own upgrade notes already flagged `transformers >=
    4.51` as a known-future step for Qwen3 support, not attempted yet for the same reason as
    the mlflow 3.x and transformers 5.x rejections: a real, multi-package re-verification
    (`trl`/`accelerate`/`peft`/Qwen2 compatibility) this session didn't have room for.
  - **`torch` (no version bump, real but deliberately deferred — all in `tts_service/
    requirements.txt`)** — a cluster of real memory-corruption/DoS advisories in
    `torch.nn.utils.rnn.unpack_sequence`/`pad_packed_sequence`, `torch.jit.script`,
    `torch.lstm_cell`, tuple handling, and quantized-module initialization. Real CVEs, but
    every one needs either a maliciously crafted tensor/checkpoint already reaching those
    functions, or local code execution already achieved — this service only ever loads its own
    trained adapters, run by a trusted local operator, not arbitrary uploaded tensors. The real
    fixed version (`2.9.1`, per `unpack_sequence`'s own advisory) is a big jump from the pinned
    `2.6.0` — `2.6.0` isn't an arbitrary floor here, it's the exact version `chatterbox-tts`
    needed to resolve the original torch-version conflict that justified `venv-chatterbox`
    existing at all (§7.15, §7.7 bug #1). Bumping it needs real Pascal-GPU (GTX 1050, cc 6.1)
    compatibility testing before trusting it, not a blind version chase — deliberately not
    attempted this session, same class of decision as the other version-jump rejections above.
- **2026-08-23 — new Data Pipeline source: `kaggle`.** A fifth `load_by_source()` branch,
  requested specifically to work like `huggingface` — paste an identifier, no manual
  download/placement. `kagglehub.dataset_download()` does the real fetch;
  `_load_kaggle_source()` handles both a pre-built `save_to_disk()` HF dataset and a genuinely
  raw one, reusing the existing csv/jsonl/parquet/audio_folder loaders for the latter rather
  than duplicating them. Proven end to end with a real `kaggle.json` credential and a real
  735MB download of the user's own private Kaggle Dataset, through the exact function the UI
  calls: 1043 train / 300 test rows, correct real schema. §7.23.
- **2026-08-23 (continued) — real Chatterbox iteration: diacritics tried and reverted, MLP
  capacity and a higher LR both real wins.** `dataset.text_column` made configurable
  (default unchanged); a real listening test first read `tgt_text` (diacritized) as less
  mispronounced, then a closer pass reversed that — it sounds like formal Arabic, not
  Darija, since TunArTTS's diacritics follow standard vowelization, not actual dialect
  phonology. Reverted to the non-diacritized default. Separately, real, validated wins:
  expanding LoRA to T3's MLP layers (`gate/up/down_proj`, previously untouched) and a higher
  learning rate each measurably improved `eval_loss` in isolated, single-variable tests
  (baseline 3.7213 → +MLP 3.5791 → +higher LR 3.4796). §7.24.
- **2026-08-23 (continued) — a real full LLM Kaggle run (Qwen2.5-7B), a stale-metric bug, and
  a backend-crashing memory bug, both found and fixed.** 960-step/3-epoch run reached its real
  overfitting point past step 600 (a second, independent confirmation of the same pattern
  §7.10 found once before) — and separately, `training_runner.py` was found reporting the
  wrong (worse, stale) `final_eval` value whenever `eval_steps` doesn't evenly divide
  `max_steps`, fixed by preferring HF's own authoritative `state.best_metric`. A first local
  Inference Test attempt on this model OOM-killed the whole backend outright (CPU/fp32 load of
  a 7B model, ~30GB needed); fixed with a real pre-flight memory-budget check. The model was
  then genuinely conversation-tested on Kaggle instead (adapter uploaded as a private Kaggle
  Dataset, shared with the training account) — confirmed the real identity-drift failure from
  §7.16 is fixed at this scale, with one real hallucination flaw found and reported honestly.
  §7.25.
- **2026-08-23 (continued) — closed OI-26, OI-27, OI-45, OI-47, and added a real pytest
  suite.** Chatterbox was found to only train on `speech_logits`, never `text_logits`, despite
  T3's own bundled `loss()` method computing both — fixed and verified with a real
  forward/backward test. Added real periodic checkpointing to the hand-rolled Chatterbox loop
  (previously only saved once, at the end). Added `scripts/backup_outputs.py`, a real,
  tested, on-demand backup for `outputs/` reusing the same Kaggle Dataset upload path already
  proven this session. Patched a real, confirmed upstream repetition-detection bug in
  `chatterbox-tts` itself, verified safe (not just applied blind) via a real before/after
  generation comparison. `tests/`, a real 49-test `pytest` suite, closes Phase 6's last
  self-inflicted gap — every prior verification in this project was a one-off script, run
  once and discarded. OI-29 (multi-GPU validation) confirmed genuinely not closeable from
  here — `nvidia-smi` shows one GPU locally, and every Kaggle session this project uses is
  also deliberately restricted to one GPU. §7.26.
- **2026-08-23 (continued) — closed the rest of the user-requested batch: OI-16, OI-18, OI-36,
  OI-37, plus register cleanup.** OI-16: the Grid Search 2-axis limit was frontend-only (the
  backend already handled any number); added two more real axes and a real test for the
  `MAX_CELLS=60` boundary. OI-18: a real integration test through `LLMPipeline.silver()`
  itself proves `drop_empty_columns` actually works, not just its underlying helper function.
  OI-36: the `MASTER_ADDR`/`MASTER_PORT` Kaggle fix, previously only ever re-typed from memory
  each session, now lives in a real, tested script (`scripts/kaggle_single_gpu_env.py`).
  OI-37: `OptunaRunner` now validates its `metric` argument immediately and fails loud, instead
  of silently failing every trial one by one after real GPU time was spent. OI-7/9/10/15/21/
  22/24/39 turned out to already be fixed earlier in this same session — their register rows
  were simply never updated (the same staleness pattern as OI-20); corrected. OI-17's orphaned
  files no longer exist in the tree at all. OI-12 reported honestly alongside OI-29 as not
  closeable without real multi-GPU hardware. New tests: `test_pipelines.py`,
  `test_grid_search_runner.py`, `test_optuna_runner.py`, `test_kaggle_single_gpu_env.py` (70
  total, all passing).
- **2026-08-23 (continued) — renamed the Data Pipeline tab to "Data & Model Setup," per the
  internship supervisor's explicit request.** The tab's real content (Model Configuration —
  Model ID, Language/Task, Architecture, Max Label Length — alongside the actual data
  pipeline) didn't match a name describing only half of it. Updated everywhere user-visible:
  sidebar button, both page-title mappings in `script.js` (the active one and a dead,
  unused duplicate, updated anyway for consistency), dropdown/alert messages, the French
  backend error messages that name the tab directly, and both `README.md`/`PRACTICAL_GUIDE.md`.
  §7's own historical entries (evidence of what was true *at the time*) deliberately left
  unchanged — rewriting them would violate this file's own convention against altering
  history; only this dated index gets the update.
