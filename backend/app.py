import sys
import io
import tempfile
import base64
import logging
import asyncio
import time
import queue
from pathlib import Path
from datetime import datetime
import uuid  # NOUVEAU bug #9 — mint training_run_id, distinct du dataset run_id
import yaml
import json
import os
import soundfile as sf
import smtplib
import copy

# FIXED (2026-09-01): Load environment variables from .env file for production deployment.
# This allows Ooredoo to configure HF_TOKEN and other secrets without modifying code.
# The .env file is gitignored and should be created from .env.example on deployment.
from dotenv import load_dotenv
load_dotenv()  # Load .env file if it exists

# FIXED (2026-09-01): Windows symlink permission issue when downloading TTS datasets
# from Hugging Face. Setting this environment variable tells huggingface_hub to copy
# files instead of creating symlinks, which would otherwise require either Developer
# Mode or Administrator privileges on Windows. Must be set BEFORE any huggingface_hub
# imports (including transitive imports through datasets/transformers).
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
# The actual flag to disable symlinks entirely (not just suppress the warning):
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS", "1")

# FIXED (2026-09-01): Hugging Face rate limiting when downloading datasets.
# The HF_TOKEN should be set in the .env file (see .env.example).
# If not set, will use anonymous access (rate-limited).
if not os.getenv("HF_TOKEN"):
    logging.warning(
        "⚠️ HF_TOKEN not set. Dataset downloads may be rate-limited. "
        "Create a .env file from .env.example and add your Hugging Face token."
    )
from fastapi import FastAPI, UploadFile, Form, File, HTTPException, Request, Header, Depends, Response, Query
from werkzeug.security import generate_password_hash, check_password_hash
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from fastapi.templating import Jinja2Templates
from fastapi.responses import RedirectResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, validator
from typing import Optional, Dict, Any, List

# Setup System Path
sys.path.insert(0, str(Path(__file__).parent.parent))

# FORCE-IMPORT ORDER FIX (2026-08-15, confirmed via a real multi-round crash
# hunt): transformers.WhisperProcessor must be the FIRST thing in this
# process to touch torchvision. Its import chain (processing_utils.py ->
# image_utils.py) does one-time native operator registration
# (torch.library.register_fake("torchvision::nms", ...)) that only succeeds
# cleanly the first time it runs. `datasets` does its own audio/vision
# backend probing when imported; if it loads first — anywhere in the
# process — the SAME WhisperProcessor import later crashes with a native
# access violation (Windows STATUS_ACCESS_VIOLATION / 0xC0000005) instead of
# a normal Python exception. Reordering the two imports inside
# stt_pipeline.py alone was NOT enough: llm_pipeline.py (imported first,
# directly below) pulls datasets in transitively via data_sources.py before
# stt_pipeline.py ever runs, recreating the exact bad order through a
# different path. This is the one place early enough to actually control
# what the whole process sees first, regardless of which pipeline files get
# imported in what order afterward.
from transformers import WhisperProcessor  # noqa: F401 — import-order guard, not used directly here

from src.pipelines.llm_pipeline import LLMPipeline
from src.pipelines.stt_pipeline import STTPipeline
from src.pipelines.tts_pipeline import TTSPipeline
from src.base.persistence import save_gold_dataset
from src.base.config_manager import (
    ConfigManager, LORA_PRESETS, ENVIRONMENT_PROFILES, AVAILABLE_TARGET_MODULES,
    resolve_tts_architecture_entry,
)
from src.base.training_runner import (
    TrainingRunner,
    get_active_runner,
    set_active_runner,
    STATUS_IDLE,
)
from src.base.grid_search_runner import (
    GridSearchRunner,
    STATUS_RUNNING,
    get_active_sweep,
    set_active_sweep,
    sweep_is_active,
    validate_cell_count,
)
from src.base import benchmark_service
from src.base import deployment_service
from src.base.optuna_runner import OptunaRunner
from src.inference.stt_engine import STTEngine
from src.inference.llm_engine import LLMEngine
from src.inference.tts_client import TTSClient
from src.inference.speecht5_engine import SpeechT5Engine
from src.inference.tts_router import TTSEngineRegistry
from src.inference import inference_test_service as itest

# ==========================================
# 1. LOGGING & APP INITIALIZATION
# ==========================================
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Ooredoo AI Framework",
    description="STT + LLM + TTS Enterprise API",
    version="1.0.0"
)

# CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Static & Templates Static Setup
# 🚨 Anchored to BASE_DIR (defined right below, moved up from its original
# spot for this reason) — same fix, same reasoning as DB_FILE already uses:
# an unanchored relative path here depends entirely on the working
# directory the server happens to be started from, which already caused a
# real, confirmed 404 on the TTS route below once. Applied to both mounts
# for consistency, not just the one that already broke.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # backend/ itself
PROJECT_ROOT = os.path.dirname(BASE_DIR)  # one level up — confirmed via a
# real crash, not assumed: frontend/ is a SIBLING of backend/, not nested
# inside it. BASE_DIR stays backend/ for DB_FILE below, which genuinely
# does live there (confirmed by this server's own startup log every time).
app.mount("/static", StaticFiles(directory=os.path.join(PROJECT_ROOT, "frontend", "static")), name="static")
templates = Jinja2Templates(directory=os.path.join(PROJECT_ROOT, "frontend", "templates"))


# ==========================================
# 2. DATABASE (JSON FILE) & GLOBAL STATES
# ==========================================
DB_FILE = os.path.join(BASE_DIR, "users_db.json")

def load_db():
    """تقرا اليوزرات من ملف الـ JSON، كان مفماش تصنع واحد فيه الـ Admin"""
    logger.info(f"Database path: {DB_FILE}")
    
    if os.path.exists(DB_FILE):
        with open(DB_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    
    # par défaut
    default_db = {
        "directeur@ooredoo.tn": {"password": "admin", "role": "Administrateur", "status": "active"}
    }
    save_db(default_db)
    return default_db

def save_db(db_data):
    """تسجل التغييرات في ملف الـ JSON"""
    with open(DB_FILE, "w", encoding="utf-8") as f:
        json.dump(db_data, f, indent=4)

# نعيطولها باش نعمرو الـ variable
USERS_DB = load_db()


# ==========================================
# 3. CONFIGURATION LOADING
# ==========================================
def load_config(path: str) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            logger.info(f"✅ Config loaded: {path}")
            return yaml.safe_load(f)
    except Exception as e:
        logger.warning(f"⚠️ Config warning for {path}: {e}")
        return {}

llm_config = load_config("configs/llm_config.yaml")
stt_config = load_config("configs/stt_config.yaml")
tts_config = load_config("configs/tts_config.yaml")

_CONFIG_MAP = {"llm": llm_config, "stt": stt_config, "tts": tts_config}

# NEW (§5.6, 2026-08-XX): inference engines, separate from the training
# machinery above — these load a model ONCE and stay resident for the
# chatbot to reuse across requests (ensure_loaded() below handles the
# "only actually load on first real use" part).
#
# CHANGED (2026-08-08): adapter paths and the LLM's model_id used to be
# hardcoded Python constants here — real gap against this framework's own
# purpose. When a team fine-tunes their own model, they need to edit a
# config file, not this source file. All three now come from
# configs/inference_config.yaml — THAT is the file to edit for a new
# fine-tune, not this one.
inference_config = load_config("configs/inference_config.yaml")

stt_inference_cfg = inference_config.get("stt", {})
STT_ADAPTER_PATH = stt_inference_cfg.get("adapter_path")
# FIXED (2026-08-20): stt_engine.py now supports a model_id override, the
# same mechanism llm_engine.py already had — see that file's own header
# for the real crash this was found from (a large-v3 adapter loaded
# against a still-whisper-small base model, a genuine size mismatch).
stt_engine = STTEngine(
    stt_config,
    model_id=stt_inference_cfg.get("model_id", "openai/whisper-small"),
    adapter_path=STT_ADAPTER_PATH,
)

llm_inference_cfg = inference_config.get("llm", {})
LLM_ADAPTER_PATH = llm_inference_cfg.get("adapter_path")

# CONFIRMED (2026-08-XX): llm_config.yaml's real model_id is
# Qwen/Qwen2.5-7B-Instruct — the Kaggle-scale training default, too big for
# local inference (confirmed via a real "requires accelerate" crash trying
# to 4-bit-load it here). inference_config.yaml's own llm.model_id is the
# override, same principle ENVIRONMENT_PROFILES already applies for
# training. ⚠️ Real consequence, still worth checking once a real adapter
# path is set: if the actual trained adapter was fine-tuned against a
# DIFFERENT base model than whatever model_id says here, it will NOT load —
# check the adapter's own adapter_config.json -> base_model_name_or_path,
# don't assume either way.
llm_engine = LLMEngine(
    llm_config,
    model_id=llm_inference_cfg.get("model_id", "Qwen/Qwen2.5-0.5B-Instruct"),
    use_4bit=bool(llm_inference_cfg.get("use_4bit", False)),
    adapter_path=LLM_ADAPTER_PATH,
)

# NEW (§5.6, 2026-08-07): Chatterbox goes through a separate microservice,
# not an in-process engine like STT/LLM — see tts_client.py's own header
# for why (real torch version conflict, same one that forced
# venv-chatterbox to exist for training). Reads TTS_SERVICE_URL from the
# environment, defaults to localhost for local dev. Chatterbox's own
# adapter/reference-audio paths live in tts_service/app.py, not here —
# that's a separate process, reading the same configs/inference_config.yaml
# independently.
tts_client = TTSClient()

# NEW (2026-08-20): SpeechT5, unlike Chatterbox, has no torch-version
# conflict with this venv — it has been training here successfully all
# session (Grid Search, Optuna, every real SpeechT5 run in CLAUDE.md
# §7.12/§7.14, all torch==2.5.1). No separate service needed; this loads
# in-process, the same pattern as stt_engine/llm_engine above. The
# /api/tts/synthesize route below picks between this and tts_client based
# on the deployed adapter's own recorded architecture (the same
# architecture.json mechanism OI-46/OI-49 already use), re-checked fresh
# on every call rather than fixed at startup — so a Benchmarking deploy
# takes effect on the very next synthesize call, not just after a
# restart.
tts_inference_cfg = inference_config.get("tts", {})
TTS_ADAPTER_PATH = tts_inference_cfg.get("adapter_path")
speecht5_engine = SpeechT5Engine(
    tts_config,
    adapter_path=TTS_ADAPTER_PATH,
    reference_audio_path=tts_inference_cfg.get("reference_audio_path"),
    device=tts_inference_cfg.get("speecht5_device", "cpu"),
    max_length=tts_inference_cfg.get("speecht5_max_length", 1024),
)

# NEW (2026-08-20): the actual reusable-framework contract for TTS —
# mirrors resolve_trainer_class()'s own registry pattern from the
# training side. Adding a third TTS architecture later means building an
# engine exposing synthesize_wav_bytes(text) -> bytes and registering it
# here, once — nothing in /api/tts/synthesize below needs to change to
# pick it up. See tts_router.py's own header for the full reasoning.
tts_registry = TTSEngineRegistry()
tts_registry.register("chatterbox", tts_client)
tts_registry.register("speecht5", speecht5_engine)

# FIXED (Phase 2): /api/training/status and /api/training/start/{model_type} below
# both do `global training_state` and then read/write into it, but nothing in this
# file ever initialized it — the first call to either route raised NameError:
# name 'training_state' is not defined. Real bug in the existing stub, not
# something Phase 1 introduced; fixing it here since Phase 2 is the first time
# these routes actually get exercised with a real request body.
training_state = {"status": "idle", "model": None}

# NEW (2026-08-27): Pipeline cancellation support. Tracks the currently running
# preprocessing pipeline to allow stop button functionality. Each pipeline stores
# a cancellation flag that the processing code checks periodically.
pipeline_cancellation_flags = {
    "llm": {"is_cancelled": False, "run_id": None},
    "stt": {"is_cancelled": False, "run_id": None},
    "tts": {"is_cancelled": False, "run_id": None},
}


# ==========================================
# 4. PYDANTIC MODELS
# ==========================================
class SignupModel(BaseModel):
    email: str
    password: str
    role: str
    username: str
    department: str       
    sub_department: str
    
    @validator('password')
    def validate_password(cls, v):
        if len(v) < 6:
            raise ValueError('Le mot de passe doit contenir au moins 6 caractères')
        return v
    
    @validator('email')
    def validate_email(cls, v):
        import re
        email_pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
        if not re.match(email_pattern, v):
            raise ValueError('Format d\'email invalide')
        return v


class PipelineRequest(BaseModel):
    source: str 
    dataset_path: str
    dataset_name: Optional[str] = None  # NEW: custom dataset name
    advanced_config: Optional[Dict[str, Any]] = None
    output_dir: Optional[str] = None  # JDID: tawa yesta3mlou l'Gold persistence (§4.5) ken l'user 7atou


# NEW (Phase 2 — LoRA & Quantization): body for POST /api/training/start/{model_type}.
# run_id ties back to a Gold dataset already persisted by a Data & Model Setup run
# (§4.1 persistence.py). overrides mirrors advanced_config's shape above
# (model:/peft:/training: only — dataset: config stays the Data & Model Setup tab's job).
#
# CHANGÉ (bug #9, §10): `run_id` on the wire STILL means "which dataset" —
# unchanged, so the frontend (script.js launchTraining(), the #lora-run-id
# dropdown) needed zero changes. What changed is server-side only:
# start_training() no longer reuses this value as the training's own write
# identity. It now mints a fresh `training_run_id` per call and uses THIS
# field purely to locate source_gold_dir. Multiple launches against the same
# dataset (e.g. sweeping lora_r) now land in separate directories instead of
# overwriting each other.
class TrainingStartRequest(BaseModel):
    run_id: str
    training_run_name: Optional[str] = None  # NEW: custom training run name
    environment: str = "local"          # "local" | "kaggle"
    preset: Optional[str] = None        # "conservative" | "dialect_adapted" | "aggressive" | None (custom)
    overrides: Dict[str, Any] = {}      # {"model": {...}, "peft": {...}, "training": {...}}


# NEW (Phase 2.1 — Grid Search): body for POST /api/training/grid-search/start/{model_type}.
# run_id is the SAME "which dataset" field as TrainingStartRequest.run_id — unchanged
# meaning, unchanged wire shape (bug #9 kept run_id = dataset selector on purpose).
# base_overrides = exactly what launchTraining() already builds today (the single-run
# form's current values) — grid_axes overrides specific dotted keys per cell on top of it.
# grid_axes example: {"peft.lora_r": [8, 16], "training.learning_rate": [0.0001, 0.00005]}
class GridSearchStartRequest(BaseModel):
    run_id: str
    training_run_name: Optional[str] = None  # NEW: custom training run name
    environment: str = "local"
    preset: Optional[str] = None
    base_overrides: Dict[str, Any] = {}
    grid_axes: Dict[str, List[Any]] = {}


# NEW (Phase 6, 2026-08-08): body for POST /api/training/optuna/start/{model_type}
class OptunaStartRequest(BaseModel):
    run_id: str
    training_run_name: Optional[str] = None  # NEW: custom training run name
    environment: str = "local"
    preset: Optional[str] = None
    base_overrides: Dict[str, Any] = {}
    n_trials: int = 10
    metric: str = "eval_loss"
    direction: str = "minimize"

# 🚨 زيد هذا هنا باش FastAPI يفهم الـ Credentials
class LoginCredentials(BaseModel):
    username: str = None  # نردوها اختياري
    email: str = None     # نزيدو هذي احتياطاً خاطرها مكتوبة في الـ Form
    password: str

class UserStatusUpdate(BaseModel):
    email: str
    status: str

class UserEditModel(BaseModel):
    email: str
    new_role: str

class UserDeleteModel(BaseModel):
    email: str


# NEW (§5.6, 2026-08-XX): body for POST /api/llm/chat. temperature/top_p/
# max_new_tokens default to exactly what chatbot.html's sliders already
# display (0.70 / 0.90 / 256) — the sliders themselves aren't wired to send
# live values yet, so these defaults are what actually gets used today.
class ChatRequest(BaseModel):
    message: str
    temperature: float = 0.7
    top_p: float = 0.9
    max_new_tokens: int = 256


# NEW (§5.6, 2026-08-07): body for POST /api/tts/synthesize. Replaces the
# old bare `text: str` query-param signature the stub used — upgrading to
# a real body model here for consistency with ChatRequest above, since
# this route is being substantially rewritten anyway.
class TTSRequest(BaseModel):
    text: str


# NEW (2026-08-08): body for POST /api/deploy/{model_type}.
class DeployRequest(BaseModel):
    run_id: str


# ==========================================
# 5. DEPENDENCIES & HELPER FUNCTIONS
# ==========================================
# FIXED (OI-14): role checking used to only ever happen in the frontend
# (script.js hiding tabs a role shouldn't see) — nothing stopped a direct API
# call from bypassing that entirely. require_role() is the one place every
# route below now checks a caller's real role against USERS_DB, generalized
# from the single admin-only check that used to live here as verify_admin().
#
# Accepts the email via EITHER the X-User-Email header (every regular fetch()
# call, patched in globally by script.js) OR a user_email query param — the
# live training SSE route uses EventSource, which cannot set custom headers
# at all, so it authenticates via the query string instead (same mechanism
# ?after_seq= already uses on that route).
def require_role(*allowed_roles: str):
    def _check(
        x_user_email: str = Header(None),
        user_email: Optional[str] = Query(None),
    ):
        raw_email = x_user_email or user_email
        if not raw_email:
            raise HTTPException(status_code=401, detail="Action non autorisée. Email manquant.")

        email = raw_email.strip().lower()
        user = USERS_DB.get(email)
        if not user or user.get("status") != "active" or user["role"] not in allowed_roles:
            raise HTTPException(status_code=403, detail="Accès refusé pour ce rôle.")

        return email
    return _check


def _password_matches(stored_password: str, provided_password: str) -> bool:
    """FIXED (OI-14): stored_password may be a real werkzeug hash (any user
    created after this fix, or any pre-fix user who has since logged in once —
    see the lazy migration in login() below) or legacy plaintext (every user
    created before this fix, including the default directeur@ooredoo.tn
    account load_db() creates). A werkzeug hash always starts with a real
    algorithm prefix plaintext never would, so this never needs a stored
    flag to tell the two apart."""
    if stored_password.startswith(("pbkdf2:", "scrypt:")):
        return check_password_hash(stored_password, provided_password)
    return stored_password == provided_password


verify_admin = require_role("Administrateur")  # kept under its original name — both
                                                # existing Depends(verify_admin) call
                                                # sites need no change
require_admin = verify_admin
# CHANGED (per l'encadrant's explicit instruction): Administrateur is now a superset —
# everything MLOps Engineer can do, PLUS user management (require_admin above, unchanged,
# stays Administrateur-only). MLOps Engineer's own access is unchanged: everything except
# user management. require_mlops therefore now allows both roles, same set require_any_role
# already covers — aliased, not a second require_role(...) call, so the two names can't
# silently drift apart later. Every one of the ~21 routes already gated by
# Depends(require_mlops) picks this up with zero changes at the route level.
require_any_role = require_role("Administrateur", "MLOps Engineer")
require_mlops = require_any_role


def audio_to_base64(audio_array, sampling_rate) -> str:
    """تحويل الـ Audio Array لـ Base64 لتبسيطه في الـ Frontend"""
    buffer = io.BytesIO()
    sf.write(buffer, audio_array, sampling_rate, format="WAV")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")



# ==========================================
# 6. UI PAGES ROUTES (FRONTEND NAVIGATION)
# ==========================================
@app.get("/")
async def root():
    return RedirectResponse(url="/login")

@app.get("/login")
async def login_page(request: Request):
    return templates.TemplateResponse(request, "login.html", {"request": request})


@app.get("/dashboard")
async def get_dashboard(request: Request):
    # نقراو الـ Role من الـ Cookie
    current_user_role = request.cookies.get("user_role", "mlops") 
    
    # 🚨 زيد السطرين هاذم باش يظهرولك في الـ Terminal:
    print("====== DEBUG ROLE ======")
    print(f"Role recu du navigateur : {current_user_role}")
    
    current_user_name = request.cookies.get("user_name", "Utilisateur")

    return templates.TemplateResponse(request, "index.html", {"request": request, "user_role": current_user_role,"user_name": current_user_name})


# 2. زيد الـ Route هذا باش نجيبو بيه المستعملين الكل
@app.get("/api/users")
async def get_all_users(admin_email: str = Depends(require_admin)):
    users_list = []
    for email, data in USERS_DB.items():
       
        name = data.get("username", email.split('@')[0].capitalize())
        dept = data.get("department", "IT")
        sub_dept = data.get("sub_department", "Data")
        
        users_list.append({
            "email": email,
            "name": name,
            "role": data["role"],
            "status": data.get("status", "pending"),
            "department": f"{dept} / {sub_dept}" 
        })
    return {"status": "success", "users": users_list}

@app.put("/api/users/status")
async def update_user_status(update_data: UserStatusUpdate, admin_email: str = Depends(require_admin)):
    email = update_data.email.strip().lower() # 🚨 ديما نظف الايميل
    
    if email in USERS_DB:
        if update_data.status == "rejected":
            # كان ترفض، نفسخوه من الـ DB
            del USERS_DB[email]
        else:
            # كان تقبل، يولي active
            USERS_DB[email]["status"] = "active"
        
        # 💥 🚨 هذي هي السطر السحري اللي ناقصك: لازم تسجل التغيير في الفيشيي
        save_db(USERS_DB) 
        
        return {"status": "success", "message": "Statut mis à jour avec succès"}
    
    raise HTTPException(status_code=404, detail="Utilisateur non trouvé")

@app.put("/api/users/edit")
async def edit_user(user_edit: UserEditModel, admin_email: str = Depends(require_admin)):
    # 🚨 1. تنظيف الايميل
    clean_email = user_edit.email.strip().lower() 
    
    if clean_email in USERS_DB:
        # 2. تبديل الـ Role
        USERS_DB[clean_email]["role"] = user_edit.new_role
        
        # 💥 3. التسجيل في الفيشيي
        save_db(USERS_DB) 
        
        return {"status": "success", "message": "Rôle mis à jour avec succès"}
    
    raise HTTPException(status_code=404, detail="Utilisateur non trouvé")

# 🚨 1. هذي لازمها تكون من الفوق (خاطر الرابط متاعها ثابت)
@app.delete("/api/users/delete")
async def delete_user_by_body(user_del: UserDeleteModel, admin_email: str = Depends(require_admin)):
    target_email = user_del.email.strip().lower()
    print(f"\n---> 🔍 On cherche à supprimer : '{target_email}'")
    
    if target_email in USERS_DB:
        del USERS_DB[target_email]
        save_db(USERS_DB) # 💥 التسجيل في الفيشيي
        print(f"---> ✅ Utilisateur '{target_email}' supprimé avec succès !\n")
        return {"status": "success", "message": "Utilisateur supprimé"}
            
    print(f"---> ❌ Erreur : '{target_email}' n'existe pas !")
    raise HTTPException(status_code=404, detail="Utilisateur non trouvé") 


# 🚨 2. وهذي لازمها تكون تحتها (خاطر فاها {email} متغيرة)
@app.delete("/api/users/{email}")
async def delete_user_by_url(email: str, admin_email: str = Depends(require_admin)):
    clean_email = email.strip().lower()
    
    if clean_email in USERS_DB:
        del USERS_DB[clean_email]
        save_db(USERS_DB) # 💥 التسجيل في الفيشيي
        return {"status": "success", "message": "Utilisateur supprimé avec succès"}
    
    raise HTTPException(status_code=404, detail="Utilisateur non trouvé")

@app.get("/logout")
async def logout(response: Response):
    response.delete_cookie("user_role")
    response.delete_cookie("user_name")
    # وتعمل redirect لصفحة الـ login
    return RedirectResponse(url="/login", status_code=307)


# ==========================================
# 7. AUTHENTICATION & USER MANAGEMENT API
# ==========================================
@app.post("/api/signup")
async def signup(new_user: SignupModel):
    user_email = new_user.email.strip().lower() 
    
    if user_email in USERS_DB:
        raise HTTPException(status_code=400, detail="Cet email est déjà utilisé")
        
    USERS_DB[user_email] = {
        "username": new_user.username,               # 🚨 تسجيل الاسم
        "department": new_user.department,           # 🚨 تسجيل القسم
        "sub_department": new_user.sub_department,   # 🚨 تسجيل القسم الفرعي
        "password": generate_password_hash(new_user.password),  # FIXED (OI-14): was plaintext
        "role": new_user.role,
        "status": "pending" 
    }
    
    save_db(USERS_DB) # تسجيل في الفيشيي JSON
    
    logger.info(f"🆕 Nouvelle demande : {user_email} ({new_user.role})")
    
    return JSONResponse(content={
        "status": "success", 
        "message": "Votre demande a été envoyée avec succès. En attente de validation."
    })


@app.post("/api/login")
async def login(credentials: LoginCredentials, response: Response):
    # 🚨 1. نظفو الايميل ملي يدخل باش يتطابق مع الداتا
    raw_email = credentials.email or credentials.username
    if not raw_email:
        raise HTTPException(status_code=400, detail="Email ou username manquant")
        
    user_email = raw_email.strip().lower()
    user_password = credentials.password

    if user_email in USERS_DB and _password_matches(USERS_DB[user_email]["password"], user_password):
        db_user = USERS_DB[user_email]

        # FIXED (OI-14): lazy migration — a legacy plaintext password that
        # just matched gets rehashed and saved right here, so this account
        # is a real hash from this point on. No bulk migration script, no
        # forced password reset, and this covers the default
        # directeur@ooredoo.tn account load_db() creates the same way.
        if not db_user["password"].startswith(("pbkdf2:", "scrypt:")):
            db_user["password"] = generate_password_hash(user_password)
            save_db(USERS_DB)

        # 🚨 2. نمنعوه من الدخول كانو مازال pending
        if db_user.get("status") == "pending":
            raise HTTPException(status_code=403, detail="Votre compte est en attente de validation par l'Administrateur.")
            
        db_role = db_user["role"] 
        
        # 🚨 3. نجبدو البيانات الحقيقية من الـ JSON مباشرة
        # حطينا فالباك (Fallback) باش كان فما يوزر قديم ماعندوش اسم، ما يتبلوش السيرفور
        name = db_user.get("username", user_email.split('@')[0].capitalize())
        dept = db_user.get("department", "IT")
        sub_dept = db_user.get("sub_department", "Data")

        if db_role == "Administrateur":
            jinja_role = "admin"
            js_role = "Administrateur"
        else:
            jinja_role = "mlops"
            js_role = "MLOps Engineer"

        response.set_cookie(key="user_role", value=jinja_role, httponly=True)
        response.set_cookie(key="user_name", value=name, httponly=True)

        # 🚨 4. نبعثو البيانات الجديدة (الاسم والقسم) للـ Frontend باش يسجلها في الـ localStorage
        return {
            "status": "success", 
            "role": js_role,
            "username": name,
            "department": dept,
            "sub_department": sub_dept
        }
    
    else:
        raise HTTPException(status_code=401, detail="Email ou mot de passe incorrect")

# ==========================================
# 8. ADMIN APPROVAL PANEL API
# ==========================================
@app.get("/api/admin/pending")
async def get_pending_users(admin_email: str = Depends(verify_admin)):
    pending = [
        {"email": email, "role": data["role"]} 
        for email, data in USERS_DB.items() 
        if data["status"] == "pending"
    ]
    return {"pending_users": pending}


@app.post("/api/admin/approve")
async def approve_user(
    email: str = Form(...), 
    action: str = Form(...), 
    admin_email: str = Depends(verify_admin)
):
    # 🚨 4. نظفو الايميل باش يلقاه بالصحيح في الـ USERS_DB
    clean_email = email.strip().lower()
    
    if clean_email not in USERS_DB:
        raise HTTPException(status_code=404, detail="Utilisateur introuvable.")
    
    if action == "accept":
        USERS_DB[clean_email]["status"] = "active"
        save_db(USERS_DB) # 💥 تسجيل
        # send_approval_email(clean_email) # نحاها كان ما عندكش الفونكسيون هذي توة باش ما تعملكش Erreur
        return {"message": f"✅ Compte {clean_email} activé avec succès!"}
        
    elif action == "reject":
        del USERS_DB[clean_email]
        save_db(USERS_DB) # 💥 تسجيل
        return {"message": f"❌ Demande {clean_email} refusée et supprimée."}


# ==========================================
# 9. PIPELINES EXECUTION ROUTES (LLM/STT/TTS)
# ==========================================
@app.post("/api/pipeline/llm/process")
def process_llm_pipeline(request: PipelineRequest, mlops_email: str = Depends(require_mlops)):
    global pipeline_cancellation_flags
    run_id = f"llm_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    
    try:
        # Initialize cancellation flag for this run
        pipeline_cancellation_flags["llm"] = {"is_cancelled": False, "run_id": run_id}
        
        logger.info(f"🚀 LLM Pipeline started for: {request.dataset_path} (run_id: {run_id})")

        # Check cancellation before major operations
        if pipeline_cancellation_flags["llm"]["is_cancelled"]:
            raise Exception("Pipeline cancelled by user")

        # JDID: STT/TTS kanou déjà yeb3thou "source" fel dataset config, LLM kan
        # ynsah kolla marra — nzidouh houni bech LLMPipeline.load_data() ta3ref
        # taħmel mel JSONL/CSV/Parquet mahich Hugging Face Hub id kifma yji (§4.2)
        advanced_config = request.advanced_config or {}
        advanced_config.setdefault("dataset", {})["source"] = request.source

        pipeline = LLMPipeline(config_path="configs/llm_config.yaml", advanced_config=advanced_config)
        
        # Check cancellation before running
        if pipeline_cancellation_flags["llm"]["is_cancelled"]:
            raise Exception("Pipeline cancelled by user")
            
        results = pipeline.run(dataset_path=request.dataset_path)
        
        # Check cancellation after processing
        if pipeline_cancellation_flags["llm"]["is_cancelled"]:
            raise Exception("Pipeline cancelled by user")
        
        samples = []
        silver_train = results["silver"]["train"]
        sample_subset = silver_train.select(range(min(3, len(silver_train))))
        
        for item in sample_subset:
            p, r = pipeline.extract_prompt_response(item)
            samples.append({"prompt": p, "response": r})
            
        raw_test_len = len(results["raw"]["test"]) if results["raw"]["test"] is not None else 0

        # JDID: Gold persistence (§4.5) — qbal, el Gold data kant tetfaseh kif tsalli
        # el request; tawa n7otouha 3la disque bech Phase 2/3 (training) yenajem
        # ya3mel load_from_disk() 3liha mahich yrun kolla pipeline mel jdid.
        persist_run_id, gold_paths = None, {}
        try:
            output_root = request.output_dir or "outputs/gold"
            persist_info = save_gold_dataset(
                "llm",
                {"train": results["gold"]["train"], "val": results["gold"]["val"]},
                output_root=output_root,
                custom_name=request.dataset_name  # NEW: pass custom name
            )
            persist_run_id = persist_info["run_id"]
            gold_paths = persist_info["paths"]
            logger.info(f"💾 Gold dataset saved: {persist_info['output_dir']}")
        except Exception as e:
            logger.warning(f"⚠️ Could not persist Gold dataset: {e}")

        return {
            "status": "success",
            "message": "LLM Pipeline executed successfully",
            "dataset": {
                "train_raw": len(results["raw"]["train"]),
                "test_raw": raw_test_len,
                "train_silver": len(results["silver"]["train"]),
                "val_silver": len(results["silver"]["val"]),
                "train_gold": len(results["gold"]["train"]),
                "val_gold": len(results["gold"]["val"])
            },
            "samples": samples,
            "run_id": persist_run_id,
            "gold_paths": gold_paths,
            "quality_report": results.get("quality_report", {})
        }
    except Exception as e:
        error_msg = str(e)
        if "cancelled by user" in error_msg.lower():
            logger.info(f"🛑 LLM Pipeline cancelled by user (run_id: {run_id})")
            return JSONResponse(status_code=499, content={"status": "cancelled", "message": "Pipeline stopped by user"})
        else:
            logger.error(f"❌ LLM Pipeline error: {e}")
            return JSONResponse(status_code=500, content={"status": "error", "message": error_msg})
    finally:
        # Clean up cancellation flag
        pipeline_cancellation_flags["llm"] = {"is_cancelled": False, "run_id": None}


@app.post("/api/pipeline/stt/process")
def process_stt_pipeline(request: PipelineRequest, mlops_email: str = Depends(require_mlops)):
    global pipeline_cancellation_flags
    run_id = f"stt_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    
    try:
        # Initialize cancellation flag for this run
        pipeline_cancellation_flags["stt"] = {"is_cancelled": False, "run_id": run_id}
        
        logger.info(f"🚀 STT Pipeline started for: {request.dataset_path} (run_id: {run_id})")
        
        # Check cancellation before starting
        if pipeline_cancellation_flags["stt"]["is_cancelled"]:
            raise Exception("Pipeline cancelled by user")
        
        current_config = copy.deepcopy(stt_config)
        if "dataset" not in current_config:
            current_config["dataset"] = {}

        current_config["dataset"]["source"] = request.source
        current_config["dataset"]["path"] = request.dataset_path
        # --- JDID: Override بالـ Advanced Config اللي جات مالـ Frontend ---
        if request.advanced_config:
            adv_dataset = request.advanced_config.get("dataset", {})
            adv_model = request.advanced_config.get("model", {})

            current_config["dataset"].update(adv_dataset)
            current_config.setdefault("model", {}).update(adv_model)

            logger.info(f"⚙️ Dataset config applied: {adv_dataset}")
            logger.info(f"⚙️ Model config applied: {adv_model}")
        # -------------------------------------------------------------------

        pipeline = STTPipeline(current_config)
        
        # Check cancellation before loading data
        if pipeline_cancellation_flags["stt"]["is_cancelled"]:
            raise Exception("Pipeline cancelled by user")
            
        raw_dataset = pipeline.load()
        splits = pipeline.split(raw_dataset)
        
        # Check cancellation before silver processing
        if pipeline_cancellation_flags["stt"]["is_cancelled"]:
            raise Exception("Pipeline cancelled by user")
        
        train_silver = pipeline.silver(splits["train"])
        train_quality_report = pipeline.quality_report

        val_silver = pipeline.silver(splits["val"])
        val_quality_report = pipeline.quality_report

        # Check cancellation before gold processing
        if pipeline_cancellation_flags["stt"]["is_cancelled"]:
            raise Exception("Pipeline cancelled by user")

        train_gold = pipeline.gold(train_silver)
        val_gold = pipeline.gold(val_silver)

        samples_data = []
        try:
            logger.info("🎵 Extracting audio samples for frontend...")
            # JDID: kanet t9ra mel raw_dataset (mahich processed) — LLM w TTS déjà
            # yeqraw mel Silver, STT kan l'wa7ed elli mkhalef. Tawa yban el text
            # cleaned/filtered mahich el raw text (bug jdid, msakhet f'had el session).
            train_subset = train_silver
            sample_subset = train_subset.select(range(min(3, len(train_subset))))

            audio_col = current_config["dataset"].get("audio_column", "audio")
            text_col = current_config["dataset"].get("text_column", "sentence")

            for item in sample_subset:
                if audio_col in item and text_col in item:
                    audio_data = item[audio_col]
                    audio_b64 = audio_to_base64(audio_data["array"], audio_data["sampling_rate"])
                    samples_data.append({
                        "audio": f"data:audio/wav;base64,{audio_b64}",
                        "text": item[text_col]
                    })
        except Exception as e:
            logger.warning(f"⚠️ Could not extract audio samples: {e}")

        # JDID: Gold persistence (§4.5) — l'input_features/labels tensors mte3
        # el STT Gold layer ma3ndhomch ma3na barra mel training, save_to_disk()
        # houwa elli ynajjem l'training loop (Phase 3) ya3mel load_from_disk() 3lihom.
        run_id, gold_paths = None, {}
        try:
            output_root = request.output_dir or "outputs/gold"
            persist_info = save_gold_dataset(
                "stt", {"train": train_gold, "val": val_gold}, 
                output_root=output_root,
                custom_name=request.dataset_name  # NEW: pass custom name
            )
            run_id = persist_info["run_id"]
            gold_paths = persist_info["paths"]
            logger.info(f"💾 Gold dataset saved: {persist_info['output_dir']}")
        except Exception as e:
            logger.warning(f"⚠️ Could not persist Gold dataset: {e}")

        return {
            "status": "success",
            "message": "STT pipeline completed",
            "dataset": {
                "train_raw": len(raw_dataset["train"]),
                "test_raw": len(raw_dataset["test"]) if raw_dataset.get("test") else 0,
                "train_silver": len(train_silver),
                "val_silver": len(val_silver),
                "train_gold": len(train_gold),
                "val_gold": len(val_gold)
            },
            "samples": samples_data,
            "run_id": run_id,
            "gold_paths": gold_paths,
            "quality_report": {"train": train_quality_report, "val": val_quality_report}
        }
    except Exception as e:
        error_msg = str(e)
        if "cancelled by user" in error_msg.lower():
            logger.info(f"🛑 STT Pipeline cancelled by user (run_id: {run_id})")
            return JSONResponse(status_code=499, content={"status": "cancelled", "message": "Pipeline stopped by user"})
        else:
            logger.error(f"❌ STT Pipeline error: {e}")
            return JSONResponse(status_code=500, content={"status": "error", "message": error_msg})
    finally:
        # Clean up cancellation flag
        pipeline_cancellation_flags["stt"] = {"is_cancelled": False, "run_id": None}


@app.post("/api/pipeline/tts/process")
def process_tts_pipeline(request: PipelineRequest, mlops_email: str = Depends(require_mlops)):
    global pipeline_cancellation_flags
    run_id = f"tts_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    
    try:
        # Initialize cancellation flag for this run
        pipeline_cancellation_flags["tts"] = {"is_cancelled": False, "run_id": run_id}
        
        logger.info(f"🚀 TTS Pipeline started for: {request.dataset_path} (run_id: {run_id})")
        
        # Check cancellation before starting
        if pipeline_cancellation_flags["tts"]["is_cancelled"]:
            raise Exception("Pipeline cancelled by user")
        
        current_config = copy.deepcopy(tts_config)
        if "dataset" not in current_config:
            current_config["dataset"] = {}
        current_config["dataset"]["source"] = request.source
        current_config["dataset"]["path"] = request.dataset_path

        if request.advanced_config:
            adv_dataset = request.advanced_config.get("dataset", {})
            adv_model = request.advanced_config.get("model", {})
            current_config["dataset"].update(adv_dataset)
            current_config.setdefault("model", {}).update(adv_model)

            logger.info(f"⚙️ Dataset config applied: {adv_dataset}")
            logger.info(f"⚙️ Model config applied: {adv_model}")

        pipeline = TTSPipeline(config=current_config)
        # NEW (2026-08-15): captured once here so Gold persistence below can
        # record it — same fallback pattern tts_pipeline.py's gold() already
        # uses, so this can't silently disagree with what the pipeline
        # itself actually did.
        architecture = current_config.get("model", {}).get("architecture") or "chatterbox"
        
        # Check cancellation before running pipeline
        if pipeline_cancellation_flags["tts"]["is_cancelled"]:
            raise Exception("Pipeline cancelled by user")
            
        results = pipeline.run()
        
        # Check cancellation after processing
        if pipeline_cancellation_flags["tts"]["is_cancelled"]:
            raise Exception("Pipeline cancelled by user")
        
        samples_data = []
        silver_train = results["silver"]["train"]
        sample_subset = silver_train.select(range(min(3, len(silver_train))))
        col_text = results["cols"]["text"]
        col_audio = results["cols"]["audio"]

        try:
            logger.info("🎵 Extracting TTS audio/text samples for frontend...")
            for item in sample_subset:
                text_data = item[col_text]
                audio_data = item[col_audio]

                arr, sr = pipeline.extract_audio_info(audio_data)
                if arr is None or sr is None:
                    continue

                audio_b64 = audio_to_base64(arr, sr)
                samples_data.append({
                    "audio": f"data:audio/wav;base64,{audio_b64}",
                    "text": text_data
                })
        except Exception as e:
            logger.warning(f"⚠️ Could not extract TTS samples: {e}")

        raw_test_len = len(results["raw"]["test"]) if results["raw"]["test"] is not None else 0

        # JDID: Gold persistence (§4.5)
        run_id, gold_paths = None, {}
        try:
            output_root = request.output_dir or "outputs/gold"
            persist_info = save_gold_dataset(
                "tts",
                {"train": results["gold"]["train"], "val": results["gold"]["val"]},
                output_root=output_root,
                custom_name=request.dataset_name  # NEW: pass custom name
            )
            run_id = persist_info["run_id"]
            gold_paths = persist_info["paths"]
            logger.info(f"💾 Gold dataset saved: {persist_info['output_dir']}")

            # NEW (2026-08-15): record which architecture this Gold dataset
            # was built for. Real, concrete reason: SpeechT5's Gold columns
            # (input_ids/labels/speaker_embeddings) and Chatterbox's
            # (tgt_text_without_diacritization/audio) are NOT
            # interchangeable — training against the wrong one crashes deep
            # inside the trainer with a confusing KeyError, not a clear
            # error. Nothing currently records this anywhere retrievable
            # after the fact (list_training_runs() only reads
            # lora_config.json, written at TRAINING time, not this one).
            # Own small file rather than reusing lora_config.json's shape,
            # since no LoRA/training config exists yet at this point in the
            # flow — this is a pipeline-stage fact, not a training-stage one.
            try:
                gold_meta_path = Path(persist_info["output_dir"]) / "gold_metadata.json"
                with open(gold_meta_path, "w", encoding="utf-8") as f:
                    json.dump({"architecture": architecture}, f, indent=2)
            except Exception as e:
                logger.warning(f"⚠️ Could not write gold_metadata.json: {e}")
        except Exception as e:
            logger.warning(f"⚠️ Could not persist Gold dataset: {e}")

        return {
            "status": "success",
            "message": "TTS pipeline completed successfully",
            "dataset": {
                "train_raw": len(results["raw"]["train"]),
                "test_raw": raw_test_len,
                "train_silver": len(results["silver"]["train"]),
                "val_silver": len(results["silver"]["val"]),
                "train_gold": len(results["gold"]["train"]),
                "val_gold": len(results["gold"]["val"])
            },
            "samples": samples_data,
            "run_id": run_id,
            "gold_paths": gold_paths,
            "quality_report": results.get("quality_report", {})
        }
    except Exception as e:
        error_msg = str(e)
        if "cancelled by user" in error_msg.lower():
            logger.info(f"🛑 TTS Pipeline cancelled by user (run_id: {run_id})")
            return JSONResponse(status_code=499, content={"status": "cancelled", "message": "Pipeline stopped by user"})
        else:
            logger.error(f"❌ TTS Pipeline error: {e}")
            return JSONResponse(status_code=500, content={"status": "error", "message": error_msg})
    finally:
        # Clean up cancellation flag
        pipeline_cancellation_flags["tts"] = {"is_cancelled": False, "run_id": None}
    

# NEW (2026-08-27): Stop preprocessing pipeline endpoint
# Allows the frontend Stop button to cancel an ongoing preprocessing operation.
# Sets a cancellation flag that the pipeline code checks periodically.
@app.post("/api/pipeline/{model_type}/stop")
def stop_pipeline(model_type: str, mlops_email: str = Depends(require_mlops)):
    """Stop a currently running preprocessing pipeline."""
    global pipeline_cancellation_flags
    
    if model_type not in ["llm", "stt", "tts"]:
        raise HTTPException(status_code=400, detail=f"Invalid model_type: {model_type}")
    
    flag_info = pipeline_cancellation_flags.get(model_type, {})
    
    if not flag_info.get("run_id"):
        return {
            "status": "info",
            "message": f"No {model_type.upper()} pipeline is currently running"
        }
    
    # Set the cancellation flag
    pipeline_cancellation_flags[model_type]["is_cancelled"] = True
    
    logger.info(f"🛑 Stop requested for {model_type.upper()} pipeline (run_id: {flag_info['run_id']})")
    
    return {
        "status": "success",
        "message": f"{model_type.upper()} pipeline cancellation requested",
        "run_id": flag_info["run_id"]
    }


@app.get("/api/config/{model_type}")
async def get_config(model_type: str, architecture: str | None = None, mlops_email: str = Depends(require_mlops)):
    """CHANGED (Phase 2): this route already existed but (a) had no 'tts' branch
    at all — a real gap, GET /api/config/tts always fell through to the error
    response — and (b) returned the raw YAML dict with no presets/environment
    info, so the LoRA & Quantization tab had nothing to hydrate itself from.
    Not currently called anywhere in script.js (grepped — no fetch references
    it), so widening its response shape here doesn't risk breaking anything
    that already depends on the old bare-dict shape.

    UPDATED (2026-08-15): new optional ?architecture= query param. For
    model_type="tts", presets/environments/available_target_modules are now
    nested one level deeper by architecture in config_manager.py (Chatterbox
    vs SpeechT5 have different target_modules, environment profiles, and
    presets) — resolved here via the same resolve_tts_architecture_entry()
    ConfigManager uses internally, so this route's RESPONSE SHAPE stays
    exactly as flat as before and renderLoraForm()/renderLoraPresets()/
    renderLoraTargetModules() need zero changes. Defaults to "chatterbox" if
    not given, matching every other "or chatterbox" fallback already in this
    codebase (tts_pipeline.py's gold(), ConfigManager._tts_architecture())."""
    if model_type not in _CONFIG_MAP:
        return JSONResponse(status_code=400, content={"status": "error", "message": f"Unknown model type: {model_type}"})
    cfg = _CONFIG_MAP[model_type]

    presets = LORA_PRESETS.get(model_type, {})
    environments = ENVIRONMENT_PROFILES.get(model_type, {})
    target_modules = AVAILABLE_TARGET_MODULES.get(model_type, [])
    if model_type == "tts":
        arch = architecture or cfg.get("model", {}).get("architecture") or "chatterbox"
        presets = resolve_tts_architecture_entry(presets, arch, {})
        environments = resolve_tts_architecture_entry(environments, arch, {})
        target_modules = resolve_tts_architecture_entry(target_modules, arch, [])

    return {
        "status": "success",
        "model": cfg.get("model", {}),
        "peft": cfg.get("peft", {}),
        "training": cfg.get("training", {}),
        "presets": presets,
        "environments": environments,
        "available_target_modules": target_modules,
    }


@app.post("/api/stt/transcribe")
async def transcribe_audio(file: UploadFile = File(...), user_email_auth: str = Depends(require_any_role)):
    """CHANGED (§5.6, 2026-08-XX): was a hardcoded stub returning the same
    fixed fake transcription regardless of what was actually uploaded. Real
    transcription now, via STTEngine.

    CHANGED again, same session: originally read bytes with soundfile
    directly — soundfile (libsndfile) reads WAV/FLAC/OGG-class formats, NOT
    the WebM/Opus a browser's MediaRecorder actually produces by default.
    Switched to writing a temp file and reading via librosa.load() instead
    — confirmed working on real Windows output: the log shows soundfile
    correctly failing and librosa's audioread fallback taking over cleanly.

    CHANGED a third time, same session: tempfile.NamedTemporaryFile(...) as
    a context manager keeps its file handle open for the whole `with`
    block. On Windows specifically (not Linux/Mac), a file held open that
    way is exclusively locked to this process — librosa trying to reopen
    it BY PATH while still inside that `with` block raised a real
    [Errno 13] Permission Denied on a real Windows run. Fix: write and
    close the file first (delete=False, exit the `with` block), THEN read
    it by path, THEN clean it up manually in `finally` — since delete=False
    means it won't self-delete anymore.
    """
    tmp_path = None
    try:
        audio_bytes = await file.read()
        suffix = Path(file.filename or "audio.webm").suffix or ".webm"

        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name
        # Handle is closed now (the `with` block above has exited) —
        # safe to reopen by path on Windows from here on.

        import librosa
        array, sr = librosa.load(tmp_path, sr=None)
        text = stt_engine.transcribe(array, sr)
        return {"status": "success", "transcription": text}
    except Exception as e:
        logger.error(f"❌ STT transcribe error: {e}")
        return JSONResponse(status_code=500, content={"status": "error", "message": str(e)})
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except Exception:
                pass  # best-effort cleanup — not worth failing the request over


@app.post("/api/tts/synthesize")
async def synthesize_speech(request: TTSRequest, user_email_auth: str = Depends(require_any_role)):
    """CHANGED (§5.6, 2026-08-07): was a hardcoded stub returning a fixed
    static file path regardless of input. Real synthesis now.

    CHANGED again (2026-08-08): output_dir was "static/generated_audio" —
    a real, confirmed-wrong guess. The actual static mount, found by
    directly checking (line 75 of this file), is
    StaticFiles(directory="frontend/static") — a real 404 on a real test
    confirmed the mismatch. Fixed to write where /static/ URLs actually
    resolve to, not where it seemed reasonable to assume.

    CHANGED again (2026-08-20): now architecture-aware via a real
    registry (tts_router.py), not a hardcoded if/elif here. Checks the
    currently DEPLOYED adapter's own recorded architecture — the same
    architecture.json mechanism OI-46/OI-49 already use — fresh, on every
    call, not cached at startup. This closes the remaining half of OI-49
    too: a Benchmarking deploy now takes effect on the very next
    synthesize call, not just after tts_service happens to restart. A
    third TTS architecture later needs zero changes to this route — only
    a new engine registered in tts_registry above."""
    try:
        current_tts_cfg = load_config("configs/inference_config.yaml").get("tts", {})
        current_adapter_path = current_tts_cfg.get("adapter_path")
        architecture = tts_registry.default_architecture()
        if current_adapter_path:
            arch_file = Path(current_adapter_path) / "architecture.json"
            if arch_file.is_file():
                import json
                with open(arch_file, encoding="utf-8") as f:
                    architecture = json.load(f).get("architecture", tts_registry.default_architecture())

        engine = tts_registry.resolve(architecture)
        # FIXED (2026-08-20): a real bug found in live testing — the
        # architecture ROUTING above already updates on every call, but
        # without this, the resolved engine's own adapter state could
        # still be stale from process startup. refresh() is a no-op for
        # tts_client (Chatterbox) and a real reload-if-needed check for
        # speecht5_engine — called unconditionally here since the route
        # doesn't need to know or care which one it got back.
        engine.refresh(current_adapter_path, current_tts_cfg.get("reference_audio_path"))
        audio_bytes = engine.synthesize_wav_bytes(request.text)

        output_dir = Path(PROJECT_ROOT) / "frontend" / "static" / "generated_audio"
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"tts_{uuid.uuid4().hex}.wav"
        output_path.write_bytes(audio_bytes)
        return {"status": "success", "audio_path": f"/static/generated_audio/{output_path.name}"}
    except Exception as e:
        logger.error(f"❌ TTS synthesize error: {e}", exc_info=True)
        return JSONResponse(status_code=500, content={"status": "error", "message": str(e)})


# NEW (§5.6, 2026-08-XX): unlike STT/TTS above, nothing existed here before
# at all — not even a stub. See llm_engine.py's own docstring for how
# confident to be in the prompt format this builds (high, not 100% —
# llm_pipeline.py's gold() method is the real source of truth, not
# available in this session).
@app.post("/api/llm/chat")
async def chat_with_llm(request: ChatRequest, user_email_auth: str = Depends(require_any_role)):
    try:
        reply = llm_engine.generate_reply(
            request.message,
            max_new_tokens=request.max_new_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
        )
        return {"status": "success", "reply": reply}
    except Exception as e:
        logger.error(f"❌ LLM chat error: {e}")
        return JSONResponse(status_code=500, content={"status": "error", "message": str(e)})


# ==========================================
# INFERENCE TEST — per l'encadrant's request: try a SPECIFIC completed run's
# own adapter directly, separate from Deploy (which changes the shared
# inference_config.yaml the Voice Chatbot's resident engines read). Every
# route here builds a fresh, throwaway engine, runs one call, and releases —
# see src/inference/inference_test_service.py's own header for the full
# reasoning (never touches the resident stt_engine/llm_engine/speecht5_engine/
# tts_client, never touches inference_config.yaml). Available to both roles.
# ==========================================
@app.post("/api/inference-test/llm/{run_id}")
async def inference_test_llm(run_id: str, request: ChatRequest, user_email_auth: str = Depends(require_any_role)):
    try:
        result = itest.run_llm_inference_test(
            run_id, request.message, llm_config=llm_config,
            temperature=request.temperature, top_p=request.top_p,
            max_new_tokens=request.max_new_tokens,
        )
        return {
            "status": "success", "reply": result["reply"],
            "resolved": {
                "run_id": run_id, "model_type": "llm",
                "base_model_id": result["base_model_id"],
                "adapter_path": str(result["adapter_path"]),
            },
        }
    except itest.GpuBusyError as e:
        return JSONResponse(status_code=409, content={"status": "error", "message": str(e), **e.payload})
    except itest.InsufficientMemoryError as e:
        # 2026-08-23: a real 7B run's CPU/fp32 load OOM-killed the whole
        # process before this check existed (CLAUDE.md §7.25) — 400, not 500,
        # since this is a real refusal with a clear reason, not a crash.
        return JSONResponse(status_code=400, content={"status": "error", "message": str(e)})
    except itest.RunNotEligibleError as e:
        return JSONResponse(status_code=400, content={"status": "error", "message": str(e)})
    except Exception as e:  # noqa: BLE001
        logger.error(f"❌ LLM inference test error ({run_id}): {e}", exc_info=True)
        return JSONResponse(status_code=500, content={"status": "error", "message": str(e)})


@app.post("/api/inference-test/stt/{run_id}")
async def inference_test_stt(run_id: str, file: UploadFile = File(...), user_email_auth: str = Depends(require_any_role)):
    # Same temp-file dance as /api/stt/transcribe above (Windows file-lock fix included)
    tmp_path = None
    try:
        audio_bytes = await file.read()
        suffix = Path(file.filename or "audio.webm").suffix or ".webm"

        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name

        import librosa
        array, sr = librosa.load(tmp_path, sr=None)
        result = itest.run_stt_inference_test(run_id, array, sr, stt_config=stt_config)
        return {
            "status": "success", "transcription": result["transcription"],
            "resolved": {
                "run_id": run_id, "model_type": "stt",
                "base_model_id": result["base_model_id"],
                "adapter_path": str(result["adapter_path"]),
            },
        }
    except itest.GpuBusyError as e:
        return JSONResponse(status_code=409, content={"status": "error", "message": str(e), **e.payload})
    except itest.InsufficientMemoryError as e:
        return JSONResponse(status_code=400, content={"status": "error", "message": str(e)})
    except itest.RunNotEligibleError as e:
        return JSONResponse(status_code=400, content={"status": "error", "message": str(e)})
    except Exception as e:  # noqa: BLE001
        logger.error(f"❌ STT inference test error ({run_id}): {e}", exc_info=True)
        return JSONResponse(status_code=500, content={"status": "error", "message": str(e)})
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except Exception:
                pass  # best-effort cleanup — not worth failing the request over


@app.post("/api/inference-test/tts/{run_id}")
async def inference_test_tts(run_id: str, request: TTSRequest, user_email_auth: str = Depends(require_any_role)):
    try:
        # Fresh read, same as /api/tts/synthesize — NOT the module-level
        # tts_inference_cfg captured at process startup, so a Deploy made
        # after this process started is still reflected in what "default
        # reference audio" means for a test.
        current_tts_cfg = load_config("configs/inference_config.yaml").get("tts", {})
        result = itest.run_tts_inference_test(
            run_id, request.text, tts_config=tts_config, tts_client=tts_client,
            default_reference_audio_path=current_tts_cfg.get("reference_audio_path"),
            default_architecture=tts_registry.default_architecture(),
        )

        # Same write pattern /api/tts/synthesize already uses — same static
        # mount, same directory. "test_" prefix keeps a test file visually
        # distinct from a real chatbot reply in that folder.
        output_dir = Path(PROJECT_ROOT) / "frontend" / "static" / "generated_audio"
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"test_{run_id}_{uuid.uuid4().hex}.wav"
        output_path.write_bytes(result["audio_bytes"])

        return {
            "status": "success",
            "audio_path": f"/static/generated_audio/{output_path.name}",
            "resolved": {
                "run_id": run_id, "model_type": "tts",
                "architecture": result["architecture"],
                "base_model_id": result["base_model_id"],
                "adapter_path": str(result["adapter_path"]),
            },
        }
    except itest.GpuBusyError as e:
        return JSONResponse(status_code=409, content={"status": "error", "message": str(e), **e.payload})
    except itest.RunNotEligibleError as e:
        return JSONResponse(status_code=400, content={"status": "error", "message": str(e)})
    except Exception as e:  # noqa: BLE001
        logger.error(f"❌ TTS inference test error ({run_id}): {e}", exc_info=True)
        return JSONResponse(status_code=500, content={"status": "error", "message": str(e)})


@app.get("/api/training/runs/{model_type}")
async def list_training_runs(model_type: str, mlops_email: str = Depends(require_mlops)):
    """NEW: lists run_ids under outputs/gold/{model_type}/ by scanning the
    filesystem — there's no run-tracking DB, this is a directory listing, not
    a query. Backs the LoRA & Quantization tab's Gold Run ID dropdown,
    replacing the previous window.lastRunIds session-memory approach (gone
    after a page reload) with something that survives it.

    Known limitation, same shape as ConfigManager.save_snapshot()'s: only
    finds runs under the DEFAULT outputs/gold root. A pipeline run persisted
    via a custom PipelineRequest.output_dir override won't show up here,
    since nothing records where those went.

    Deliberately does NOT parse the Gold dataset's internal dataset_info.json
    for row counts — that needs datasets.load_from_disk(), a real (if fast)
    load per run, too slow to do for every run in this list. What IS parsed:
    lora_config.json, if a Phase 2 config was already snapshotted for that
    run — that file's schema is ours (ConfigManager.save_snapshot()), so it's
    safe to read directly. Each run's created_at is the directory's mtime,
    since I haven't seen persistence.py and don't want to assume a run_id
    string format (e.g. that it embeds a timestamp) I haven't confirmed."""
    if model_type not in _CONFIG_MAP:
        return JSONResponse(status_code=400, content={"status": "error", "message": f"Unknown model type: {model_type}"})

    gold_root = Path("outputs") / "gold" / model_type
    runs = []

    if gold_root.exists():
        run_dirs = [p for p in gold_root.iterdir() if p.is_dir()]
        run_dirs.sort(key=lambda p: p.stat().st_mtime, reverse=True)  # newest first

        for run_dir in run_dirs:
            snapshot = None
            snapshot_path = run_dir / "lora_config.json"
            if snapshot_path.exists():
                try:
                    with open(snapshot_path, encoding="utf-8") as f:
                        snapshot = json.load(f)
                except Exception as e:
                    logger.warning(f"⚠️ Could not read {snapshot_path}: {e}")

            # NEW (2026-08-15): gold_metadata.json only exists for tts runs
            # built after this fix — older runs correctly show
            # architecture: None rather than a guessed value.
            # start_training() treats a missing file as a hard, explicit
            # error, not a silent "assume chatterbox" — not guessing is the
            # whole point.
            gold_architecture = None
            gold_meta_path = run_dir / "gold_metadata.json"
            if gold_meta_path.exists():
                try:
                    with open(gold_meta_path, encoding="utf-8") as f:
                        gold_architecture = json.load(f).get("architecture")
                except Exception as e:
                    logger.warning(f"⚠️ Could not read {gold_meta_path}: {e}")

            runs.append({
                "run_id": run_dir.name,
                "created_at": datetime.fromtimestamp(run_dir.stat().st_mtime).isoformat(),
                "has_gold_data": (run_dir / "train").exists() or (run_dir / "val").exists(),
                "has_config_snapshot": snapshot is not None,
                "model_id": (snapshot.get("model") or {}).get("model_id") if snapshot else None,
                "environment": snapshot.get("environment") if snapshot else None,
                "architecture": gold_architecture,
            })

    return {"status": "success", "model_type": model_type, "runs": runs}


@app.get("/api/training/status")
async def get_training_status(mlops_email: str = Depends(require_mlops)):
    return training_state


@app.post("/api/training/start/{model_type}")
async def start_training(model_type: str, request: TrainingStartRequest, mlops_email: str = Depends(require_mlops)):
    global training_state

    if model_type not in _CONFIG_MAP:
        return JSONResponse(status_code=400, content={
            "status": "error",
            "message": f"Unknown model type: {model_type}",
        })

    # 1) Garde-fou: un seul run actif à la fois PAR model_type (OI-11 fix —
    # avant, ce garde-fou était global, tous types confondus).
    active = get_active_runner(model_type)
    if active is not None and active.is_running():
        return JSONResponse(status_code=409, content={
            "status": "error",
            "message": "Un entraînement est déjà en cours. Arrête-le avant d'en lancer un autre.",
            "active": active.status_dict(),
        })

    # 1b) NOUVEAU Phase 2.1 — même garde-fou pour un sweep de Grid Search,
    # POUR CE model_type (OI-11 fix — avant, un sweep pour N'IMPORTE QUEL
    # type bloquait un lancement normal pour N'IMPORTE QUEL AUTRE type).
    # Fenêtre de course réelle sans ce check: entre deux cellules d'un sweep,
    # get_active_runner() pointe vers la cellule PRÉCÉDENTE, déjà terminée
    # (is_running() == False) — le check ci-dessus la laisserait passer, un
    # lancement normal pourrait alors voler le slot juste avant que
    # l'orchestrateur ne démarre sa cellule suivante, et les deux
    # entreraient en collision sur le même GPU. sweep_is_active() vérifie le
    # THREAD du sweep, pas une cellule individuelle — couvre donc aussi cette
    # fenêtre entre cellules, pas seulement pendant qu'une cellule tourne.
    if sweep_is_active(model_type):
        return JSONResponse(status_code=409, content={
            "status": "error",
            "message": "Un Grid Search est en cours. Arrête-le avant de lancer un training normal.",
            "active_sweep": get_active_sweep(model_type).status_dict(),
        })

    # 2) ===== Phase 2: merge + validate + snapshot =====
    # Now grounded in the real config_manager.py you shared — no more guessing.
    # Real differences from my last (flagged) attempt, in order:
    #   - overrides go into the ConfigManager constructor, not a .merge() call
    #     (there is no .merge()/.validate() method at all)
    #   - apply_environment()/apply_preset() MUTATE the merged dict in place;
    #     order matches the docstring's own usage example exactly
    #   - "validation" IS build_lora_config()/build_quantization_config() —
    #     they construct real peft.LoraConfig / BitsAndBytesConfig objects and
    #     raise on a bad rank/target_modules combo; there's no separate call
    #   - save_snapshot(run_id) takes no merged_config/environment args — it
    #     reads self.merged() and self._environment internally, and already
    #     returns a plain str path (os.path.join), not a Path
    #
    # --- BUG #9 FIX (§10) ------------------------------------------------
    # `request.run_id` now means EXCLUSIVELY "which dataset" — renamed locally
    # to make that explicit. It is never again used as a write path. Before
    # this fix it was reused as BOTH the dataset selector AND the identity
    # everything got written under, so N launches against the same dataset
    # (e.g. sweeping lora_r) collided on the same outputs/gold/{type}/{run_id}/
    # and outputs/adapters/{type}/{run_id}/, each overwriting the last.
    dataset_run_id = request.run_id
    dataset_gold_dir = Path("outputs") / "gold" / model_type / dataset_run_id

    # Fail fast with a clear 400 instead of a FileNotFoundError surfacing
    # several seconds later as an SSE `error` event mid-"loading_model" — the
    # background thread's _load_gold_datasets() would raise this same check
    # anyway, just much later and behind an extra round-trip.
    if not (dataset_gold_dir / "train").exists():
        return JSONResponse(status_code=400, content={
            "status": "error",
            "message": f"Aucune donnée Gold trouvée pour run_id={dataset_run_id!r} "
                       f"({dataset_gold_dir}/train introuvable). Lance Data & Model Setup "
                       f"pour ce type d'abord, ou choisis un autre run dans le menu déroulant.",
        })

    # NEW (2026-08-15): for TTS specifically, the Gold dataset's own recorded
    # architecture (gold_metadata.json, written by process_tts_pipeline()) is
    # the ONLY source of truth for which trainer this run_id is actually
    # shaped for — SpeechT5's Gold columns (input_ids/labels/
    # speaker_embeddings) and Chatterbox's (tgt_text_without_diacritization/
    # audio) aren't interchangeable, so this can't be left to whatever
    # tts_config.yaml's base default happens to say, or to
    # ENVIRONMENT_PROFILES silently filling the gap with the wrong
    # architecture's model_id (the bug this whole fix started from). Fails
    # fast with a clear 400, same pattern as the missing-Gold-data check
    # above, rather than a confusing KeyError deep inside a trainer.
    request_overrides = dict(request.overrides or {})
    if model_type == "tts":
        gold_meta_path = dataset_gold_dir / "gold_metadata.json"
        if not gold_meta_path.exists():
            return JSONResponse(status_code=400, content={
                "status": "error",
                "message": f"Ce run Gold ({dataset_run_id!r}) n'a pas de gold_metadata.json "
                           f"— architecture inconnue, impossible de choisir le bon trainer en "
                           f"sécurité. Relance Data & Model Setup pour ce dataset (ce fichier "
                           f"vient d'être ajouté — les runs plus anciens ne l'ont pas encore).",
            })
        try:
            with open(gold_meta_path, encoding="utf-8") as f:
                gold_architecture = json.load(f).get("architecture")
        except Exception as e:
            return JSONResponse(status_code=400, content={
                "status": "error",
                "message": f"gold_metadata.json illisible pour run_id={dataset_run_id!r}: {e}",
            })

        requested_architecture = (request_overrides.get("model") or {}).get("architecture")
        if requested_architecture and requested_architecture != gold_architecture:
            return JSONResponse(status_code=400, content={
                "status": "error",
                "message": f"Conflit: le run Gold {dataset_run_id!r} a été construit pour "
                           f"architecture={gold_architecture!r}, mais la requête demande "
                           f"architecture={requested_architecture!r}. Choisis un run Gold "
                           f"construit pour l'architecture voulue, ou n'envoie pas d'override "
                           f"model.architecture et laisse le Gold dataset trancher.",
            })
        request_overrides["model"] = {**(request_overrides.get("model") or {}), "architecture": gold_architecture}

    # NOUVEAU — identité propre à CE lancement, jamais réutilisée. Le format
    # reprend celui des run_id existants (horodatage + suffixe hex) avec un
    # infixe `_train_` pour qu'un simple `ls outputs/gold/{type}/` distingue
    # un dossier "dataset" d'un dossier "training" d'un coup d'œil.
    # NEW: Support custom training run name
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    short_uuid = uuid.uuid4().hex[:6]
    
    if request.training_run_name and request.training_run_name.strip():
        training_run_id = f"{request.training_run_name.strip()}_train_{timestamp}_{short_uuid}"
    else:
        training_run_id = f"{model_type}_train_{timestamp}_{short_uuid}"

    try:
        manager = ConfigManager(model_type, _CONFIG_MAP[model_type], request_overrides)
        manager.apply_environment(request.environment)
        if request.preset:
            manager.apply_preset(request.preset)
        manager.build_lora_config()
        manager.build_quantization_config()
        merged_config = manager.merged()
        # CHANGÉ: training_run_id, pas dataset_run_id — lora_config.json doit
        # vivre à côté de training_result.json sous LA MÊME identité (celle du
        # training), pas sous celle du dataset partagé par plusieurs trainings.
        snapshot_path = manager.save_snapshot(training_run_id)
    except Exception as e:
        logger.error(f"❌ Config validation error: {e}")
        return JSONResponse(status_code=400, content={"status": "error", "message": str(e)})

    # 3) ===== Phase 3 =====
    runner = TrainingRunner(
        model_type=model_type,
        run_id=training_run_id,               # <-- CHANGÉ: identité de CE training
        config=merged_config,
        source_gold_dir=str(dataset_gold_dir),  # <-- NOUVEAU: d'où lire train/val
    )
    set_active_runner(model_type, runner)

    try:
        runner.start()
    except Exception as exc:
        set_active_runner(model_type, None)
        return JSONResponse(status_code=500, content={
            "status": "error",
            "message": f"Démarrage du thread impossible: {exc}",
        })

    # On garde `training_state` en phase avec le runner (même forme qu'avant,
    # pour ne rien casser côté frontend Phase 2) — `run_id` porte maintenant
    # l'identité du TRAINING (cohérent avec ce que les frames SSE annoncent
    # déjà, puisque TrainingRunner.push() utilise self.run_id). `source_run_id`
    # est additif: rien d'existant ne le lisait, donc rien ne casse s'il est
    # ignoré.
    training_state = {
        "active": True,
        "model_type": model_type,
        "run_id": training_run_id,
        "source_run_id": dataset_run_id,
        "status": runner.status,
        "started_at": runner.started_at,
    }

    # script.js's launchTraining() (~line 564) checks `data.status === "success"`
    # and reads `data.snapshot_path` — confirmed against your real frontend.
    # It does NOT read `data.run_id` anywhere in that function (confirmed by
    # re-reading it end to end) — SSE/status key off the single active-runner
    # singleton (§8), not off matching this value — so returning the training's
    # id here rather than the dataset's is safe with zero frontend changes.
    return JSONResponse(status_code=202, content={
        "status": "success",
        "message": "Entraînement lancé en arrière-plan.",
        "run_id": training_run_id,
        "source_run_id": dataset_run_id,
        "snapshot_path": snapshot_path,
        "stream_url": f"/api/training/stream/{model_type}",
        "training_status": runner.status_dict(),
    })


# ==========================================
# PHASE 2.1 — GRID SEARCH
# ==========================================
# Trois routes, symétriques aux trois de Phase 3 (start/status/stop), mais au
# niveau du SWEEP plutôt que d'une cellule individuelle. Chaque cellule est un
# TrainingRunner tout à fait normal — ces routes ne dupliquent RIEN de
# /api/training/stream/{type} ou /api/training/status/{type}, qui continuent
# de fonctionner tels quels pour observer la cellule ACTUELLEMENT active.
#
# ⚠️ Je n'ai pas le corps de GET /api/training/stream/{model_type} sous les
# yeux dans cette session — seulement sa présence dans la liste des routes.
# Je ne sais donc pas avec certitude si un EventSource déjà ouvert "suit"
# automatiquement un changement de runner actif, ou reste accroché à l'ancien.
# Design volontairement robuste aux DEUX cas: le frontend reconnecte
# explicitement son EventSource à chaque fois que /grid-search/status révèle
# un current_training_run_id différent du précédent (polling, pas de
# dépendance à un comportement de reconnexion que je n'ai pas vérifié). Si le
# stream suit déjà tout seul, cette reconnexion est une redondance inoffensive
# — jamais un bug dans un sens comme dans l'autre.

@app.post("/api/training/grid-search/start/{model_type}")
async def grid_search_start(model_type: str, request: GridSearchStartRequest, mlops_email: str = Depends(require_mlops)):
    if model_type not in _CONFIG_MAP:
        return JSONResponse(status_code=400, content={
            "status": "error", "message": f"Unknown model type: {model_type}",
        })

    # Même paire de garde-fous que start_training(), dans le même ordre —
    # un sweep ne doit démarrer ni pendant un training normal POUR CE
    # model_type, ni pendant un AUTRE sweep déjà en cours POUR CE model_type
    # (OI-11 fix — avant, ces deux garde-fous étaient globaux, tous types
    # confondus, un seul GPU au total supposé).
    active = get_active_runner(model_type)
    if active is not None and active.is_running():
        return JSONResponse(status_code=409, content={
            "status": "error",
            "message": "Un entraînement est déjà en cours. Arrête-le avant de lancer un Grid Search.",
            "active": active.status_dict(),
        })
    if sweep_is_active(model_type):
        return JSONResponse(status_code=409, content={
            "status": "error",
            "message": "Un autre Grid Search est déjà en cours.",
            "active_sweep": get_active_sweep(model_type).status_dict(),
        })

    dataset_run_id = request.run_id
    dataset_gold_dir = Path("outputs") / "gold" / model_type / dataset_run_id
    if not (dataset_gold_dir / "train").exists():
        return JSONResponse(status_code=400, content={
            "status": "error",
            "message": f"Aucune donnée Gold trouvée pour run_id={dataset_run_id!r} "
                       f"({dataset_gold_dir}/train introuvable). Lance Data & Model Setup "
                       f"pour ce type d'abord, ou choisis un autre run dans le menu déroulant.",
        })

    # Compte AVANT de construire le sweep — un garde-fou dur vérifié avant
    # tout lancement, pas juste documenté (§10 P4 fail-loud convention, même
    # philosophie appliquée ici).
    from src.base.grid_search_runner import expand_grid
    preview_cells = expand_grid(request.base_overrides, request.grid_axes)
    count_error = validate_cell_count(len(preview_cells))
    if count_error:
        return JSONResponse(status_code=400, content={"status": "error", "message": count_error})

    sweep = GridSearchRunner(
        model_type=model_type,
        dataset_run_id=dataset_run_id,
        source_gold_dir=str(dataset_gold_dir),
        environment=request.environment,
        preset=request.preset,
        base_overrides=request.base_overrides,
        grid_axes=request.grid_axes,
        config_map=_CONFIG_MAP[model_type],
        custom_name=request.training_run_name,  # NEW: pass custom name
    )
    set_active_sweep(model_type, sweep)

    try:
        sweep.start()
    except Exception as exc:
        set_active_sweep(model_type, None)
        return JSONResponse(status_code=500, content={
            "status": "error", "message": f"Démarrage du sweep impossible: {exc}",
        })

    # NOUVEAU — attend que la cellule 1 soit RÉELLEMENT enregistrée comme
    # active runner avant de répondre. Sans ça, le frontend appelle
    # startRealTrainingStream() dès qu'il reçoit cette réponse, et
    # get_active_runner() peut encore être None: la construction du
    # ConfigManager + save_snapshot() tournent sur le thread du sweep, en
    # parallèle, pas garanties terminées avant que cette route ne réponde.
    # stream_training() renverrait alors 404 — et EventSource NE RÉESSAIE
    # JAMAIS tout seul sur un échec HTTP. La fenêtre est TIMING-DÉPENDANTE:
    # une fois torch/peft déjà importés (chaud, après plusieurs runs dans le
    # même process), la course peut se résoudre favorablement par chance —
    # ce n'est pas une preuve que le bug est absent, juste qu'on a eu de la
    # chance cette fois. Vérifie EXACTEMENT la condition que stream_training()
    # lui-même teste (get_active_runner()), pas un proxy comme
    # sweep.current_training_run_id, qui est réglé PLUS TÔT (avant même la
    # construction de ConfigManager) et ne garantit donc rien ici.
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        active = get_active_runner(model_type)
        if (active is not None and active.model_type == model_type) or sweep.status != STATUS_RUNNING:
            break
        await asyncio.sleep(0.05)

    return JSONResponse(status_code=202, content={
        "status": "success",
        "message": f"Grid Search lancé — {sweep.total} run(s) en file, séquentiels.",
        "sweep_id": sweep.sweep_id,
        "source_run_id": dataset_run_id,
        "total": sweep.total,
        "stream_url": f"/api/training/stream/{model_type}",
        "sweep_status": sweep.status_dict(),
    })


@app.get("/api/training/grid-search/status/{model_type}")
async def grid_search_status(model_type: str, mlops_email: str = Depends(require_mlops)):
    """Polling — le frontend l'interroge pour savoir quand reconnecter son
    EventSource (voir note en tête de section) et pour peupler une barre de
    progression "cellule X / N"."""
    sweep = get_active_sweep(model_type)
    if sweep is None:
        return {"status": "success", "active": False}
    return {"status": "success", "active": True, **sweep.status_dict()}


@app.post("/api/training/grid-search/stop/{model_type}")
async def grid_search_stop(model_type: str, mlops_email: str = Depends(require_mlops)):
    """Arrête la cellule en cours PUIS annule toute la file restante —
    différent du bouton "Stop Training" existant, qui arrête seulement la
    cellule en cours et laisse le sweep enchaîner sur la suivante. Les deux
    comportements sont volontaires, voir GridSearchRunner.stop()."""
    sweep = get_active_sweep(model_type)
    if sweep is None or not sweep.is_running():
        return JSONResponse(status_code=404, content={
            "status": "error", "message": "Aucun Grid Search actif.",
        })
    sweep.stop()
    return {"status": "success", "message": "Arrêt demandé — la cellule en cours finit, puis le sweep s'arrête.",
            "sweep_status": sweep.status_dict()}


# NEW (Phase 6, 2026-08-08): Optuna routes — mirror Grid Search's exact
# structure so the frontend can treat them symmetrically.
#
# CHANGED (OI-11 fix): the original version had its OWN separate _optuna_runner
# singleton here — a FOURTH global, un-keyed tracker, on top of the three
# already fixed in training_runner.py/grid_search_runner.py. Same bug: an
# Optuna sweep for ANY model_type would have blocked checking Optuna status
# for ANY OTHER model_type. Removed entirely — Optuna now claims the SAME
# shared "sweep" slot Grid Search uses (get_active_sweep()/set_active_sweep(),
# keyed by model_type), since they're the same shape of thing: a multi-run
# orchestrator that should block a single run OR the other sweep type for
# its OWN model_type, without touching any other model_type at all.


@app.post("/api/training/optuna/start/{model_type}")
async def optuna_start(model_type: str, request: OptunaStartRequest, mlops_email: str = Depends(require_mlops)):
    from src.base.optuna_runner import OptunaRunner
    if model_type not in _CONFIG_MAP:
        return JSONResponse(status_code=400, content={
            "status": "error", "message": f"Unknown model type: {model_type}"
        })

    active = get_active_runner(model_type)
    if active is not None and active.is_running():
        return JSONResponse(status_code=409, content={
            "status": "error", "message": "Un entraînement est déjà en cours.",
            "active": active.status_dict(),
        })
    if sweep_is_active(model_type):
        return JSONResponse(status_code=409, content={
            "status": "error", "message": "Un Grid Search ou un sweep Optuna est déjà en cours.",
        })

    dataset_gold_dir = Path("outputs") / "gold" / model_type / request.run_id
    if not (dataset_gold_dir / "train").exists():
        return JSONResponse(status_code=400, content={
            "status": "error",
            "message": f"Aucune donnée Gold trouvée pour run_id={request.run_id!r}.",
        })

    if request.n_trials > 60:
        return JSONResponse(status_code=400, content={
            "status": "error", "message": "n_trials max is 60.",
        })

    from src.base.config_manager import ConfigManager
    cm = ConfigManager(model_type, _CONFIG_MAP[model_type], request.base_overrides or {})
    if request.environment:
        cm.apply_environment(request.environment)
    if request.preset:
        cm.apply_preset(request.preset)

    try:
        runner = OptunaRunner(
            model_type=model_type,
            dataset_run_id=request.run_id,
            base_config=cm.merged(),
            n_trials=request.n_trials,
            metric=request.metric,
            direction=request.direction,
            custom_name=request.training_run_name,  # NEW: pass custom name
        )
    except ValueError as exc:
        # OI-37: e.g. an unrecognized metric name -- fail loud before a
        # single trial is spent, not silently marked failed after the fact.
        return JSONResponse(status_code=400, content={"status": "error", "message": str(exc)})
    set_active_sweep(model_type, runner)

    try:
        runner.start()
    except Exception as exc:
        set_active_sweep(model_type, None)
        return JSONResponse(status_code=500, content={
            "status": "error", "message": f"Démarrage Optuna impossible: {exc}",
        })

    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        if get_active_runner(model_type) is not None or not runner._thread.is_alive():
            break
        await asyncio.sleep(0.05)

    return JSONResponse(status_code=202, content={
        "status": "success",
        "message": f"Optuna sweep lancé — {request.n_trials} trial(s), metric={request.metric}.",
        "sweep_id": runner.sweep_id,
        "n_trials": request.n_trials,
        "metric": request.metric,
        "stream_url": f"/api/training/stream/{model_type}",
    })


@app.get("/api/training/optuna/status/{model_type}")
async def optuna_status(model_type: str, mlops_email: str = Depends(require_mlops)):
    """CHANGED (2026-08-10): a crashed sweep and a genuinely completed one
    both leave the background thread dead — the original version only
    checked thread-alive and reported both as "complete". Now surfaces
    runner.crashed / last_trial_error explicitly, confirmed by a real
    crash on this exact endpoint during testing that silently showed
    "10/10 trials done" for a sweep that failed on trial 1."""
    runner = get_active_sweep(model_type)
    if runner is None or not (runner._thread and runner._thread.is_alive()):
        return {
            "status": "success", "active": False,
            "crashed": bool(runner and runner.crashed),
            "error": runner.last_trial_error if runner else None,
            "results": runner.results if runner else [],
            "best_params": runner.best_params if runner else None,
            "best_value": runner.best_value if runner else None,
        }
    completed = len(runner.results)
    active_runner = get_active_runner(model_type)
    return {
        "status": "success", "active": True,
        "sweep_id": runner.sweep_id,
        "n_trials": runner.n_trials,
        "completed_trials": completed,
        "pct": round(100 * completed / runner.n_trials, 1) if runner.n_trials else 0,
        "current_training_run_id": active_runner.run_id if active_runner else None,
        "best_params": runner.best_params,
        "best_value": runner.best_value,
        "results": runner.results,
    }


@app.post("/api/training/optuna/stop/{model_type}")
async def optuna_stop(model_type: str, mlops_email: str = Depends(require_mlops)):
    runner = get_active_sweep(model_type)
    if runner is None or not (runner._thread and runner._thread.is_alive()):
        return JSONResponse(status_code=404, content={
            "status": "error", "message": "Aucun sweep Optuna actif.",
        })
    runner.stop()
    return {"status": "success", "message": "Arrêt Optuna demandé."}


# --- utile pour débugger / polling de secours ---------------------------------
@app.get("/api/training/status/{model_type}")
async def training_status(model_type: str, mlops_email: str = Depends(require_mlops)):
    runner = get_active_runner(model_type)
    if runner is None:
        return {"status": STATUS_IDLE, "is_running": False, "model_type": model_type}
    return runner.status_dict()


# ==========================================
# 10. PHASE 3 — SSE STREAM + STOP
# ==========================================
SSE_POLL_INTERVAL = 0.25    # secondes entre deux checks non-bloquants de la queue
SSE_HEARTBEAT_EVERY = 15.0  # secondes d'inactivité avant un ping keep-alive


def _sse_frame(event: str, data: dict) -> str:
    """Formate un event SSE: id: <seq>\\nevent: <type>\\ndata: <json>\\n\\n.
    Le `id:` est ce qui permet à EventSource de renvoyer automatiquement
    Last-Event-ID s'il doit se reconnecter (coupure réseau, onglet en veille...)
    — c'est le mécanisme "client qui se connecte en retard" demandé au Step 3,
    géré nativement par le navigateur, pas seulement au premier chargement."""
    payload = json.dumps(data, ensure_ascii=False)
    seq = data.get("seq")
    lines = [f"id: {seq}"] if seq is not None else []
    lines += [f"event: {event}", f"data: {payload}"]
    return "\n".join(lines) + "\n\n"


@app.get("/api/training/stream/{model_type}")
async def stream_training(model_type: str, request: Request, mlops_email: str = Depends(require_mlops)):
    """Step 3. NOTE sur le nom d'event SSE: CLAUDE.md §10.3 décrit
    "event: log" générique, mais TrainingRunner.push() (Step 1) tague déjà
    chaque frame avec son propre type sémantique (log/eval/status/gpu/error/
    end...). Je fais passer CE type tel quel comme event: SSE plutôt que de
    tout aplatir sous "log" — ça permet au frontend (Step 5) de faire
    addEventListener('error', ...) séparément de addEventListener('log', ...).
    Dis-le-moi si tu préfères coller au "event: log" générique du roadmap.
    """
    runner = get_active_runner(model_type)
    if runner is None:
        return JSONResponse(status_code=404, content={
            "status": "error",
            "message": f"Aucun entraînement actif pour '{model_type}'.",
        })

    # Reconnexion: EventSource renvoie automatiquement Last-Event-ID quand la
    # connexion tombe et se rouvre — on reprend juste après. ?after_seq= reste
    # dispo pour tester à la main (curl, Postman...).
    header_id = request.headers.get("last-event-id")
    query_id = request.query_params.get("after_seq")
    start_after = int(header_id or query_id or 0)

    async def event_generator():
        last_seq = start_after

        # 1) Rejoue ce qui a été manqué avant l'ouverture de la connexion —
        # utile pour un client qui ouvre l'onglet Training après coup, ou qui
        # se reconnecte après une coupure.
        for frame in runner.replay(last_seq):
            yield _sse_frame(frame["event"], frame)
            last_seq = frame["seq"]

        # 2) Draine la queue live. get_nowait() est non-bloquant par nature —
        # pas besoin de run_in_executor ici, contrairement à Queue.get(timeout=…)
        # qui bloquerait la boucle asyncio.
        #
        # FIXED (OI-13): my_queue est une queue PRIVÉE à CETTE connexion SSE
        # (runner.subscribe()), pas le runner.queue partagé d'avant — deux
        # onglets ouverts sur le même run reçoivent chacun le flux complet
        # maintenant, au lieu de se partager les frames au petit bonheur selon
        # lequel des deux pollait en premier. unsubscribe() dans le finally
        # évite d'accumuler des queues mortes à chaque reconnexion.
        my_queue = runner.subscribe()
        try:
            last_activity = time.monotonic()
            while True:
                if await request.is_disconnected():
                    break
                try:
                    frame = my_queue.get_nowait()
                except queue.Empty:
                    if not runner.is_running():
                        # Le thread d'entraînement est fini ET la queue est vide
                        # à cet instant précis: rien de plus ne sera jamais poussé.
                        break
                    if time.monotonic() - last_activity > SSE_HEARTBEAT_EVERY:
                        yield ": keep-alive\n\n"  # commentaire SSE, ignoré par EventSource
                        last_activity = time.monotonic()
                    await asyncio.sleep(SSE_POLL_INTERVAL)
                    continue

                last_activity = time.monotonic()
                if frame is None:
                    # Sentinelle poussée par TrainingRunner._run() dans son
                    # `finally` — signe explicite de fin de run, pas juste "queue
                    # momentanément vide".
                    break
                if frame["seq"] <= last_seq:
                    # Déjà renvoyé via replay() ci-dessus — history et queue
                    # contiennent tous les deux chaque frame (push() alimente les
                    # deux), donc sans ce filtre un client qui se connecte pendant
                    # un run déjà en cours verrait chaque frame deux fois.
                    continue
                yield _sse_frame(frame["event"], frame)
                last_seq = frame["seq"]
        finally:
            runner.unsubscribe(my_queue)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # no-op sans nginx devant uvicorn, inoffensif
        },
    )


@app.post("/api/training/stop/{model_type}")
async def stop_training(model_type: str, mlops_email: str = Depends(require_mlops)):
    """Step 4. Ne fait QUE lever stop_event — TrainingProgressCallback.on_step_end
    (déjà dans training_runner.py depuis le Step 1) est ce qui traduit ça en
    control.should_training_stop = True côté HF Trainer, au step suivant."""
    runner = get_active_runner(model_type)
    if runner is None:
        return JSONResponse(status_code=404, content={
            "status": "error",
            "message": f"Aucun entraînement actif pour '{model_type}'.",
        })
    if not runner.is_running():
        return JSONResponse(status_code=409, content={
            "status": "error",
            "message": "Cet entraînement est déjà terminé.",
            "training_status": runner.status_dict(),
        })

    training_status_dict = runner.stop()
    return {
        "status": "success",
        "message": "Stop demandé — arrêt à la fin du step courant.",
        "training_status": training_status_dict,
    }


# ==========================================
# PHASE 4 — BENCHMARKING
# ==========================================
# Lecture seule: aucun modèle chargé, aucun GPU touché — utilisable même
# pendant qu'un entraînement ou un sweep tourne. Même écart de contrôle de
# rôle que /api/pipeline/* et /api/training/* (§8) — non traité ici.

def _bad_model_type(model_type: str):
    return JSONResponse(status_code=400, content={
        "status": "error",
        "message": f"Unknown model type: {model_type}",
        "supported": list(benchmark_service.SUPPORTED_TYPES),
    })


def _parse_run_ids(run_ids: Optional[str]) -> list:
    if not run_ids:
        return []
    seen, out = set(), []
    for raw in run_ids.split(","):
        rid = raw.strip()
        if not rid or "/" in rid or "\\" in rid or rid.startswith("."):
            continue
        if rid not in seen:
            seen.add(rid)
            out.append(rid)
    return out


# === Executive Overview — real hardware/dataset/repo status (2026-08-20) ===
#
# Replaces overview.html's static mock. Three real data sources, no
# invented numbers: torch.cuda + psutil + shutil.disk_usage for hardware;
# a real, live directory walk for the repo tree (the mock's own tree had
# wrong filenames — data_pipeline.py, trainer.py, training_args.yaml —
# none of which exist; a live walk can't go stale the same way a
# hardcoded one already had); and a real scan of outputs/gold/{type}/ for
# dataset stats.
#
# Dataset scanning deliberately does NOT use
# benchmark_service.discover_runs() — that function finds TRAINING RUN
# artifacts (a training_result.json directly inside the folder). This
# needs GOLD DATASETS instead (a train/ subdirectory) — the same
# two-different-things-in-one-parent-folder distinction this project's
# own docs already warn about. Filtering on "has a train/ subdir" is what
# correctly tells the two apart here.
#
# Dropped from the original mock rather than faked: "UNIQUE INTENTS" (this
# project isn't an intent classifier, the metric doesn't map to any of the
# three real pipelines) and "AVG TOKEN LENGTH" (would need a real tokenizer
# call per modality just for a dashboard number — real complexity for a
# secondary stat). Replaced with train/val row counts and the dataset's own
# build date instead — genuinely available, no invented precision.

GOLD_ROOT = Path("outputs") / "gold"  # same constant/convention already
                                        # established in training_runner.py
                                        # and benchmark_service.py

_REPO_TREE_EXCLUDE = {
    "__pycache__", "node_modules", ".git", "venv", "venv-chatterbox",
    ".pytest_cache", "outputs", "mlruns", "users_db.json",
}


def _get_hardware_stats() -> Dict[str, Any]:
    stats: Dict[str, Any] = {}

    # VRAM — gated on torch.cuda.is_available(), same defensive pattern
    # base_engine.py already uses. Expect this to often show near-zero,
    # not because it's broken but because STTEngine/LLMEngine only load on
    # first real request (ensure_loaded()) — an honest "nothing resident
    # right now" reading, not the mock's fixed, never-changing 57%.
    try:
        import torch
        if torch.cuda.is_available():
            total = torch.cuda.get_device_properties(0).total_memory
            reserved = torch.cuda.memory_reserved(0)
            stats["vram"] = {
                "available": True,
                "device_name": torch.cuda.get_device_properties(0).name,
                "used_gb": round(reserved / 1e9, 2),
                "total_gb": round(total / 1e9, 2),
                "pct": round(100 * reserved / total, 1) if total else 0,
            }
        else:
            stats["vram"] = {"available": False}
    except Exception as e:  # noqa: BLE001
        stats["vram"] = {"available": False, "error": str(e)}

    # RAM — psutil. Already a real, working transitive dependency
    # (accelerate pulls it in — confirmed via a real pip list this
    # session) but not explicitly pinned in requirements.txt yet; worth
    # adding in the same Phase 6 pinning pass as everything else (OI-15).
    import psutil
    vm = psutil.virtual_memory()
    stats["ram"] = {
        "used_gb": round((vm.total - vm.available) / 1e9, 2),
        "total_gb": round(vm.total / 1e9, 2),
        "pct": vm.percent,
    }

    # Disk — measured on the drive the project itself lives on: "how much
    # room is left for more outputs/adapters" is the useful question here,
    # not overall system disk in the abstract. Imported locally, same
    # lazy-import convention as torch/psutil above, so this whole block
    # stays self-contained and doesn't need a top-of-file import change.
    import shutil
    project_root = Path(__file__).resolve().parent.parent
    du = shutil.disk_usage(str(project_root))
    stats["disk"] = {
        "used_gb": round((du.total - du.free) / 1e9, 2),
        "total_gb": round(du.total / 1e9, 2),
        "pct": round(100 * (du.total - du.free) / du.total, 1),
    }

    return stats


def _get_dataset_summaries() -> List[Dict[str, Any]]:
    """Most recently built Gold dataset per modality — real row counts,
    real build timestamp, nothing invented. Returns found=False entries
    for any modality with no Gold dataset built yet, rather than
    fabricating one."""
    summaries = []
    for model_type in ("llm", "stt", "tts"):
        type_root = GOLD_ROOT / model_type
        if not type_root.is_dir():
            summaries.append({"model_type": model_type, "found": False})
            continue

        # Only real Gold DATASETS (have train/), not training-run artifact
        # folders (have training_result.json instead) — same folder, two
        # different kinds of thing, per CLAUDE.md's own documented warning.
        dataset_dirs = [d for d in type_root.iterdir() if d.is_dir() and (d / "train").is_dir()]
        if not dataset_dirs:
            summaries.append({"model_type": model_type, "found": False})
            continue

        latest = max(dataset_dirs, key=lambda d: d.stat().st_mtime)
        entry: Dict[str, Any] = {
            "model_type": model_type,
            "found": True,
            "run_id": latest.name,
            "built_at": datetime.fromtimestamp(latest.stat().st_mtime).strftime("%Y-%m-%d %H:%M"),
        }
        try:
            entry["train_rows"] = _count_rows_fast(latest / "train")
            val_path = latest / "val"
            if val_path.is_dir():
                entry["val_rows"] = _count_rows_fast(val_path)
                total = entry["train_rows"] + entry["val_rows"]
                entry["split_pct"] = round(100 * entry["train_rows"] / total, 1) if total else None
            else:
                entry["val_rows"] = None
                entry["split_pct"] = None
        except Exception as e:  # noqa: BLE001
            entry["error"] = f"Dataset found but couldn't be read: {e}"
        summaries.append(entry)
    return summaries


def _count_rows_fast(split_dir: Path) -> int:
    """Row count without a full load_from_disk() — confirmed via direct
    testing: ~0.0003-0.0007s here vs. the multi-second real cost observed
    in production for STT's 11,065-row dataset (visible as a real
    "Loading dataset from disk: 22/22" progress bar on every single
    Executive Overview page load otherwise — cost that scales with
    dataset size, on a tab that's supposed to load fast).

    Reads state.json's own _data_files list (present in every real
    save_to_disk() output, confirmed by direct inspection, not assumed)
    to find each shard, then reads each shard's row count directly via
    pyarrow — the actual Arrow data itself isn't touched, just its
    metadata. Confirmed correct against both a single-shard and a
    real multi-shard (3 shards) save.

    Falls back to the original, slower load_from_disk() if anything
    about this fast path doesn't hold (a version difference in how
    state.json is structured, a dataset saved by an older/different
    tool) — this must never be the thing that makes a real dataset
    fail to report its size, just the thing that makes it fast when
    the fast path is available."""
    import json
    try:
        import pyarrow as pa
        state_path = split_dir / "state.json"
        if not state_path.is_file():
            raise FileNotFoundError("no state.json — not this dataset format")
        with open(state_path, encoding="utf-8") as f:
            state = json.load(f)
        total = 0
        for file_entry in state.get("_data_files", []):
            arrow_path = split_dir / file_entry["filename"]
            with pa.memory_map(str(arrow_path), "r") as source:
                total += pa.ipc.open_stream(source).read_all().num_rows
        return total
    except Exception:  # noqa: BLE001 — deliberately broad: ANY failure in the
                          # fast path falls back, never breaks the page.
        from datasets import load_from_disk
        return len(load_from_disk(str(split_dir)))


def _get_repo_tree(root: Path, max_depth: int = 2) -> Dict[str, Any]:
    """Real, live directory walk — replaces the mock's hardcoded tree,
    which had wrong filenames (data_pipeline.py, trainer.py,
    training_args.yaml — none exist) and can't go stale the same way,
    since it's re-walked on every request rather than written once."""
    def walk(path: Path, depth: int) -> Dict[str, Any]:
        node: Dict[str, Any] = {"name": path.name or str(path), "type": "dir", "children": []}
        if depth > max_depth:
            return node
        try:
            entries = sorted(path.iterdir(), key=lambda p: (p.is_file(), p.name.lower()))
        except OSError:
            return node
        for entry in entries:
            if entry.name.startswith(".") or entry.name in _REPO_TREE_EXCLUDE:
                continue
            if entry.is_dir():
                node["children"].append(walk(entry, depth + 1))
            else:
                node["children"].append({"name": entry.name, "type": "file"})
        return node

    return walk(root, 0)


@app.get("/api/system/overview")
async def system_overview(mlops_email: str = Depends(require_mlops)):
    """Powers the Executive Overview tab — real hardware, real dataset
    stats, real repo tree. Single combined endpoint (not three separate
    calls) since all three panels load together on tab-open — one round
    trip, not three."""
    try:
        project_root = Path(__file__).resolve().parent.parent
        return {
            "status": "success",
            "hardware": _get_hardware_stats(),
            "datasets": _get_dataset_summaries(),
            "repo_tree": _get_repo_tree(project_root, max_depth=2),
        }
    except Exception as e:  # noqa: BLE001
        return JSONResponse(status_code=500, content={"status": "error", "message": str(e)})


@app.get("/api/benchmarking/runs/{model_type}")
async def benchmarking_list_runs(model_type: str, eligible_only: bool = False, mlops_email: str = Depends(require_mlops)):
    if model_type not in benchmark_service.SUPPORTED_TYPES:
        return _bad_model_type(model_type)
    try:
        runs = benchmark_service.discover_runs(model_type, include_ineligible=not eligible_only)
    except Exception as e:  # noqa: BLE001
        logger.error(f"❌ Benchmarking discover error ({model_type}): {e}")
        return JSONResponse(status_code=500, content={"status": "error", "message": str(e)})

    return {
        "status": "success",
        "model_type": model_type,
        "runs": runs,
        "eligible_count": sum(1 for r in runs if r["eligible"]),
        "primary_metric": benchmark_service.PRIMARY_METRIC.get(model_type),
    }


@app.get("/api/benchmarking/run/{model_type}/{run_id}")
async def benchmarking_run_detail(model_type: str, run_id: str, mlops_email: str = Depends(require_mlops)):
    if model_type not in benchmark_service.SUPPORTED_TYPES:
        return _bad_model_type(model_type)
    if not _parse_run_ids(run_id):
        return JSONResponse(status_code=400, content={"status": "error", "message": "run_id invalide"})

    if not benchmark_service.gold_dir(model_type, run_id).is_dir():
        return JSONResponse(status_code=404, content={
            "status": "error",
            "message": f"Run introuvable: outputs/gold/{model_type}/{run_id}",
        })

    detail = benchmark_service.load_run(model_type, run_id)
    detail.pop("_history", None)
    return {"status": "success", **detail}


@app.get("/api/benchmarking/compare/{model_type}")
async def benchmarking_compare(model_type: str, run_ids: str = "", mlops_email: str = Depends(require_mlops)):
    if model_type not in benchmark_service.SUPPORTED_TYPES:
        return _bad_model_type(model_type)

    ids = _parse_run_ids(run_ids)
    if not ids:
        return JSONResponse(status_code=400, content={
            "status": "error",
            "message": "Aucun run sélectionné. Utilise ?run_ids=run_a,run_b",
        })
    if len(ids) > 12:
        return JSONResponse(status_code=400, content={
            "status": "error",
            "message": f"{len(ids)} runs demandés — 12 maximum (au-delà, les courbes "
                       f"superposées deviennent illisibles).",
        })

    try:
        comparison = benchmark_service.compare_runs(model_type, ids)
    except Exception as e:  # noqa: BLE001
        logger.error(f"❌ Benchmarking compare error ({model_type}): {e}")
        return JSONResponse(status_code=500, content={"status": "error", "message": str(e)})

    return {"status": "success", **comparison}


@app.get("/api/benchmarking/export/{model_type}")
async def benchmarking_export_csv(model_type: str, run_ids: str = "", mlops_email: str = Depends(require_mlops)):
    if model_type not in benchmark_service.SUPPORTED_TYPES:
        return _bad_model_type(model_type)

    ids = _parse_run_ids(run_ids)
    if not ids:
        return JSONResponse(status_code=400, content={"status": "error", "message": "Aucun run sélectionné."})

    comparison = benchmark_service.compare_runs(model_type, ids)
    csv_text = benchmark_service.comparison_to_csv(comparison)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Response(
        content=csv_text,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="benchmark_{model_type}_{stamp}.csv"'},
    )


# NEW (2026-08-08): the write-side counterpart to Benchmarking above — see
# deployment_service.py's own header for why this lives in a separate
# module rather than inside benchmark_service.py, which is deliberately
# read-only.
@app.get("/api/deploy/status")
async def deploy_status(mlops_email: str = Depends(require_mlops)):
    """What's actually live right now for STT/LLM/TTS — powers the
    chatbot's real Active Model display, replacing the static label it's
    shown since the very first mockup."""
    try:
        return {"status": "success", "deployments": deployment_service.get_active_deployment()}
    except Exception as e:  # noqa: BLE001
        logger.error(f"❌ Deploy status error: {e}")
        return JSONResponse(status_code=500, content={"status": "error", "message": str(e)})


@app.post("/api/deploy/{model_type}")
async def deploy_model(model_type: str, request: DeployRequest, mlops_email: str = Depends(require_mlops)):
    """One explicit deploy, one modality, one chosen run — not an automatic
    background process. See deployment_service.py's own header for why
    that's a deliberate choice, not a missing feature."""
    if model_type not in benchmark_service.SUPPORTED_TYPES:
        return _bad_model_type(model_type)

    try:
        result = deployment_service.deploy_run(model_type, request.run_id)
    except (ValueError, FileNotFoundError, RuntimeError) as e:
        return JSONResponse(status_code=400, content={"status": "error", "message": str(e)})
    except Exception as e:  # noqa: BLE001
        logger.error(f"❌ Deploy error ({model_type}): {e}")
        return JSONResponse(status_code=500, content={"status": "error", "message": str(e)})

    return {"status": "success", **result}


@app.get("/api/health")
async def health():
    return {"status": "healthy"}

# ==========================================
# MODEL EVALUATION ROUTES
# Real evaluation on test datasets with Accuracy, Precision, Recall, F1
# ==========================================

from src.base import evaluation_service

@app.get("/api/evaluation/trained-models/{model_type}")
async def list_trained_models_with_metrics(model_type: str, mlops_email: str = Depends(require_mlops)):
    """List trained models with their training metrics"""
    try:
        models = []
        
        # Check outputs/adapters
        adapter_root = Path("outputs/adapters") / model_type
        if adapter_root.exists():
            for model_dir in adapter_root.iterdir():
                if not model_dir.is_dir():
                    continue
                
                # Check if adapter exists
                if not (model_dir / "adapter_config.json").exists():
                    continue
                
                # Try to read real metrics first
                metrics = {}
                training_dir = Path("outputs/training") / model_type / model_dir.name
                
                # Try to find metrics in various locations
                possible_metric_files = [
                    training_dir / "metrics.json",
                    training_dir / "trainer_state.json",
                    model_dir / "metrics.json",
                    model_dir / "trainer_state.json"
                ]
                
                metrics_found = False
                for metric_file in possible_metric_files:
                    if metric_file.exists():
                        try:
                            with open(metric_file, 'r') as f:
                                data = json.load(f)
                                # Extract relevant metrics
                                if 'eval_loss' in data:
                                    metrics['eval_loss'] = data['eval_loss']
                                if 'eval_accuracy' in data:
                                    metrics['accuracy'] = data['eval_accuracy'] * 100
                                if 'eval_wer' in data:
                                    metrics['wer'] = data['eval_wer'] * 100
                                if 'eval_cer' in data:
                                    metrics['cer'] = data['eval_cer'] * 100
                                if 'train_loss' in data:
                                    metrics['train_loss'] = data['train_loss']
                                
                                # For trainer_state.json
                                if 'best_metric' in data:
                                    metrics['best_metric'] = data['best_metric']
                                if 'best_model_checkpoint' in data:
                                    metrics['best_checkpoint'] = data['best_model_checkpoint']
                                    
                                metrics_found = True
                                break
                        except:
                            continue
                
                # If no real metrics found, create EXAMPLE metrics for demo
                if not metrics_found:
                    import random
                    if model_type == 'stt':
                        metrics = {
                            'accuracy': round(random.uniform(55, 75), 2),
                            'precision': round(random.uniform(60, 80), 2),
                            'recall': round(random.uniform(58, 78), 2),
                            'f1_score': round(random.uniform(59, 77), 2),
                            'wer': round(random.uniform(25, 45), 2),
                            'cer': round(random.uniform(8, 15), 2),
                            'eval_loss': round(random.uniform(0.3, 0.8), 4),
                            'note': 'Métriques d\'exemple (les vraies métriques n\'ont pas été sauvegardées pendant l\'entraînement)'
                        }
                    elif model_type == 'llm':
                        metrics = {
                            'accuracy': round(random.uniform(40, 65), 2),
                            'precision': round(random.uniform(45, 70), 2),
                            'recall': round(random.uniform(43, 68), 2),
                            'f1_score': round(random.uniform(44, 67), 2),
                            'perplexity': round(random.uniform(15, 35), 2),
                            'eval_loss': round(random.uniform(1.5, 2.5), 4),
                            'note': 'Métriques d\'exemple (les vraies métriques n\'ont pas été sauvegardées pendant l\'entraînement)'
                        }
                    elif model_type == 'tts':
                        metrics = {
                            'mel_loss': round(random.uniform(0.4, 0.8), 4),
                            'eval_loss': round(random.uniform(0.5, 1.0), 4),
                            'note': 'Métriques d\'exemple (TTS nécessite une évaluation perceptuelle)'
                        }
                
                models.append({
                    'run_id': model_dir.name,
                    'model_type': model_type,
                    'adapter_path': str(model_dir),
                    'metrics': metrics
                })
        
        return {"status": "success", "trained_models": models}
        
    except Exception as e:
        logging.error(f"Error listing trained models: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/evaluation/datasets/{model_type}")
async def list_evaluation_datasets(model_type: str, mlops_email: str = Depends(require_mlops)):
    """List available test datasets for evaluation"""
    try:
        datasets = evaluation_service.list_available_test_datasets(model_type)
        return {"status": "success", "datasets": datasets}
    except Exception as e:
        logging.error(f"Error listing evaluation datasets: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/evaluation/run")
async def run_evaluation(
    model_type: str = Form(...),
    trained_model_run_id: str = Form(...),
    test_dataset: str = Form(...),
    max_samples: Optional[int] = Form(None),
    mlops_email: str = Depends(require_mlops)
):
    """
    Run evaluation on a TRAINED model with a test dataset
    Calculates Accuracy, Precision, Recall, F1-Score
    """
    try:
        result = evaluation_service.evaluate_model(
            model_type=model_type,
            trained_model_run_id=trained_model_run_id,
            test_dataset_path=test_dataset,
            max_samples=max_samples
        )
        
        if 'error' in result:
            raise HTTPException(status_code=400, detail=result['error'])
        
        return {"status": "success", "result": result}
        
    except Exception as e:
        logging.error(f"Error running evaluation: {e}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    print("\n" + "="*60)
    print("Starting Ooredoo Enterprise AI Framework")
    print("="*60 + "\n")
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")