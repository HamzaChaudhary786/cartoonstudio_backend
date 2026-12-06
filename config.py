import os
from pathlib import Path
from typing import Dict, Any, Optional
from dotenv import load_dotenv

# Base Directory & Environment
BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"
if ENV_PATH.exists():
    load_dotenv(ENV_PATH, override=False)

# Provider & API Keys
HF_TOKEN = os.getenv("HF_TOKEN", "").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
_raw_gemini_model = os.getenv("GEMINI_MODEL", "gemini-3-flash-preview").strip()
if _raw_gemini_model in ("gemini-2.5-flash", "gemini-2.0-flash", "gemini-1.5-flash", "gemini-1.0-pro", ""):
    GEMINI_MODEL = "gemini-3-flash-preview"
else:
    GEMINI_MODEL = _raw_gemini_model
POLLINATIONS_API_KEY = os.getenv("POLLINATIONS_API_KEY", "").strip()
CLOUDFLARE_ACCOUNT_ID = os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()
CLOUDFLARE_API_TOKEN = os.getenv("CLOUDFLARE_API_TOKEN", "").strip()
LEONARDO_API_KEY = os.getenv("LEONARDO_API_KEY", "").strip()
PREFERRED_PROVIDER = os.getenv("PREFERRED_PROVIDER", "pollinations").strip().lower()

# Video Render Defaults
DEFAULT_VIDEO_FPS = int(os.getenv("DEFAULT_VIDEO_FPS", "30"))
DEFAULT_VIDEO_QUALITY = os.getenv("DEFAULT_VIDEO_QUALITY", "1080p").strip()

# Server Settings
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8000"))
CORS_ORIGINS = [
    origin.strip().rstrip("/")
    for origin in os.getenv("CORS_ORIGINS", "https://cartoonstudio-frontend.vercel.app,http://127.0.0.1:3000").split(",")
    if origin.strip()
]
CORS_ORIGIN_REGEX = os.getenv("CORS_ORIGIN_REGEX", r"https://.*\.vercel\.app").strip()

# AI Models
IMAGE_MODEL = os.getenv("IMAGE_MODEL", "sana")
LLM_MODEL = os.getenv("LLM_MODEL", "mistralai/Mistral-7B-Instruct-v0.3")

# Storage Directories (supports relative 'storage' or absolute disk mount like '/app/storage')
_raw_storage_dir = Path(os.getenv("STORAGE_DIR", "storage").strip() or "storage")
STORAGE_DIR = _raw_storage_dir if _raw_storage_dir.is_absolute() else (BASE_DIR / _raw_storage_dir)
CHARACTERS_DIR = STORAGE_DIR / "characters"
AUDIO_DIR = STORAGE_DIR / "audio"
IMAGES_DIR = STORAGE_DIR / "images"
SUBTITLES_DIR = STORAGE_DIR / "subtitles"
RENDERS_DIR = STORAGE_DIR / "renders"
MUSIC_DIR = STORAGE_DIR / "music"
PROJECTS_DIR = STORAGE_DIR / "projects"
ASSETS_DIR = STORAGE_DIR / "assets"

# Ensure all storage directories exist
for path in [STORAGE_DIR, CHARACTERS_DIR, AUDIO_DIR, IMAGES_DIR, SUBTITLES_DIR, RENDERS_DIR, MUSIC_DIR, PROJECTS_DIR, ASSETS_DIR]:
    path.mkdir(parents=True, exist_ok=True)

def reload_env():
    """Reloads environment variables from active .env file."""
    if ENV_PATH.exists():
        load_dotenv(ENV_PATH, override=True)

def get_gemini_api_key() -> str:
    reload_env()
    return os.getenv("GEMINI_API_KEY", GEMINI_API_KEY).strip()

def get_gemini_model() -> str:
    reload_env()
    m = os.getenv("GEMINI_MODEL", GEMINI_MODEL).strip()
    if m in ("gemini-2.5-flash", "gemini-2.0-flash", "gemini-1.5-flash", "gemini-1.0-pro", ""):
        return "gemini-3-flash-preview"
    return m

def get_cloudflare_creds() -> tuple[str, str]:
    reload_env()
    return os.getenv("CLOUDFLARE_ACCOUNT_ID", CLOUDFLARE_ACCOUNT_ID).strip(), os.getenv("CLOUDFLARE_API_TOKEN", CLOUDFLARE_API_TOKEN).strip()

def get_leonardo_api_key() -> str:
    reload_env()
    return os.getenv("LEONARDO_API_KEY", LEONARDO_API_KEY).strip()

def get_pollinations_api_key() -> str:
    reload_env()
    return os.getenv("POLLINATIONS_API_KEY", POLLINATIONS_API_KEY).strip()

def get_hf_token() -> str:
    reload_env()
    return os.getenv("HF_TOKEN", HF_TOKEN).strip()

def get_preferred_provider() -> str:
    reload_env()
    return os.getenv("PREFERRED_PROVIDER", PREFERRED_PROVIDER).strip().lower() or "pollinations"

def update_studio_settings(settings: Dict[str, Any]) -> Dict[str, Any]:
    """Updates and persists studio provider keys and configs to .env."""
    current_lines = ENV_PATH.read_text(encoding="utf-8").splitlines() if ENV_PATH.exists() else []
    data_map = {}
    for line in current_lines:
        line_s = line.strip()
        if line_s and not line_s.startswith("#") and "=" in line_s:
            k, v = line_s.split("=", 1)
            data_map[k.strip()] = v.strip()

    # Mapping of incoming keys to env vars
    key_mapping = {
        "gemini_api_key": "GEMINI_API_KEY",
        "cloudflare_account_id": "CLOUDFLARE_ACCOUNT_ID",
        "cloudflare_api_token": "CLOUDFLARE_API_TOKEN",
        "leonardo_api_key": "LEONARDO_API_KEY",
        "pollinations_api_key": "POLLINATIONS_API_KEY",
        "hf_token": "HF_TOKEN",
        "preferred_provider": "PREFERRED_PROVIDER",
        "video_fps": "DEFAULT_VIDEO_FPS",
        "video_quality": "DEFAULT_VIDEO_QUALITY",
        "watermark_enabled": "WATERMARK_ENABLED",
        "watermark_channel_name": "WATERMARK_CHANNEL_NAME",
        "watermark_handle": "WATERMARK_HANDLE",
        "watermark_position": "WATERMARK_POSITION",
    }

    for prop, env_var in key_mapping.items():
        if prop in settings and settings[prop] is not None:
            val = str(settings[prop]).strip()
            data_map[env_var] = val
            os.environ[env_var] = val

    out_lines = [f"{k}={v}" for k, v in data_map.items()]
    wrote_env = False
    try:
        ENV_PATH.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
        wrote_env = True
    except OSError as exc:
        print(f"[Config] Skipping .env disk write in read-only/stateless container: {exc}")
    if wrote_env:
        reload_env()

    return {
        "preferred_provider": get_preferred_provider(),
        "has_gemini_key": bool(get_gemini_api_key()),
        "has_cloudflare": bool(get_cloudflare_creds()[0] and get_cloudflare_creds()[1]),
        "has_leonardo_key": bool(get_leonardo_api_key()),
        "has_pollinations_key": bool(get_pollinations_api_key()),
        "has_hf_token": bool(get_hf_token()),
        "video_fps": int(os.getenv("DEFAULT_VIDEO_FPS", "30")),
        "video_quality": os.getenv("DEFAULT_VIDEO_QUALITY", "1080p"),
        "watermark_enabled": os.getenv("WATERMARK_ENABLED", "true").lower() in ("true", "1", "yes"),
        "watermark_channel_name": os.getenv("WATERMARK_CHANNEL_NAME", "Zunivo Studio"),
        "watermark_handle": os.getenv("WATERMARK_HANDLE", "@TheZunivoStudio"),
        "watermark_position": os.getenv("WATERMARK_POSITION", "top_right"),
    }
