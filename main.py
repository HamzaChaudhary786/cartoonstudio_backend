import base64
import os
import shutil
import uuid
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Dict, Any, Optional, Literal
from fastapi import FastAPI, HTTPException, BackgroundTasks, Query, UploadFile, File, Form, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse, FileResponse
from pydantic import BaseModel

from config import (
    BASE_DIR,
    STORAGE_DIR,
    IMAGES_DIR,
    AUDIO_DIR,
    RENDERS_DIR,
    CHARACTERS_DIR,
    MUSIC_DIR,
    CORS_ORIGINS,
    CORS_ORIGIN_REGEX,
    HF_TOKEN,
    GEMINI_MODEL,
    IMAGE_MODEL,
    LLM_MODEL,
    get_gemini_api_key,
    get_cloudflare_creds,
    get_leonardo_api_key,
    get_pollinations_api_key,
    get_hf_token,
    get_preferred_provider,
    update_studio_settings,
)
from models.schemas import (
    Character,
    ScriptRequest,
    ScriptResponse,
    GenerateImageRequest,
    GenerateImageResponse,
    GenerateAudioRequest,
    GenerateAudioResponse,
    RenderVideoRequest,
    RenderJobStatus,
    StartFrameRenderRequest,
    UploadFrameChunkRequest,
    FinishFrameRenderRequest,
    FrameRenderSession,
    StudioSettingsRequest,
    TestProviderRequest,
    StoryAnalysisResult,
    BranchChoicesRequest,
    BranchChoicesResponse,
    TranslateDubRequest,
    TranslateDubResponse,
    Project,
    ProjectMetadata,
    ProjectBundle,
    AssetItem,
    AssetUploadResponse,
    AssetListResponse,
    AIDirectActionRequest,
    AIDirectActionResponse,
    QAValidateRequest,
    QAValidateResponse,
    QARepairResponse,
    ContinuityReport,
    Collaborator,
    SceneLock,
    ReviewComment,
    CollaborationMessage,
    CollaborationRoomState,
    WorkerPod,
    RenderFarmJob,
    DispatchRenderFarmRequest,
    CloudStorageConfig,
    StorageTestRequest,
    StorageTestResponse,
    ProjectSyncRequest,
    ProjectSyncResponse,
    ProductionPipelineRun,
    OrchestrateProductionRequest,
    VideoCodecProfile,
    VideoStreamVerification,
    ProjectSnapshot,
    AuditLogEntry,
    AnalyticsMetricSummary,
    SubtitleExportResponse,
)
from services.production_orchestrator import ProductionOrchestrator
from services.collaboration_service import collaboration_service
from services.character_service import CharacterService
from services.render_farm_service import RenderFarmService
from services.cloud_storage_service import CloudStorageSyncService
from services.llm_service import LLMService
from services.image_service import ImageService
from services.tts_service import TTSService
from services.whisper_service import WhisperService
from services.video_engine import VideoEngine
from services.project_service import ProjectService
from services.asset_service import AssetService
from services.ai_assistant_service import AIAssistantService
from services.qa_service import QAService
from services.security_service import SecurityService
from services.analytics_service import AnalyticsService

app = FastAPI(
    title="Advanced 3D AI Cartoon Video & Animation Studio API",
    description="Broadcast-quality 3D Disney/Pixar cartoon video generator with multi-provider AI engine",
    version="2.0.0"
)

# Enable CORS for Next.js / Vercel frontends (local dev + configured origins + Vercel preview regex)
_allow_wildcard = "*" in CORS_ORIGINS
app.add_middleware(
    CORSMiddleware,
    allow_origins=[] if _allow_wildcard else CORS_ORIGINS,
    allow_origin_regex=".*" if _allow_wildcard else (CORS_ORIGIN_REGEX or None),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount local storage directory for direct media asset serving
app.mount("/storage", StaticFiles(directory=str(STORAGE_DIR)), name="storage")

@app.get("/api/health")
async def health_check():
    """System diagnostic and status check."""
    ffmpeg_available = shutil.which("ffmpeg") is not None
    ffprobe_available = shutil.which("ffprobe") is not None
    cf_acc, cf_tok = get_cloudflare_creds()
    return {
        "status": "healthy",
        "service": "3D AI Cartoon Studio Engine v2.0",
        "preferred_provider": get_preferred_provider(),
        "providers": {
            "pollinations": {"available": True, "model": "sana", "mode": "Free Instant"},
            "cloudflare": {"configured": bool(cf_acc and cf_tok), "free_tier": "10,000 neurons/day"},
            "gemini": {"configured": bool(get_gemini_api_key()), "model": GEMINI_MODEL},
            "leonardo": {"configured": bool(get_leonardo_api_key())},
            "huggingface": {"configured": bool(get_hf_token())},
        },
        "system_tools": {
            "ffmpeg": ffmpeg_available,
            "ffprobe": ffprobe_available
        },
        "voices_count": len(TTSService.get_voices()),
        "archetypes_count": len(CharacterService.list_characters())
    }

# ----------------- STUDIO SETTINGS & PROVIDERS ENDPOINTS -----------------

def _mask_key(key: str) -> str:
    if not key or len(key) < 6:
        return ""
    return key[:4] + "..." + key[-4:]

@app.get("/api/settings/providers")
async def get_studio_provider_settings():
    """Returns current active provider and configured API keys (masked)."""
    cf_acc, cf_tok = get_cloudflare_creds()
    gem_key = get_gemini_api_key()
    leo_key = get_leonardo_api_key()
    pol_key = get_pollinations_api_key()
    hf_tok = get_hf_token()

    return {
        "preferred_provider": get_preferred_provider(),
        "pollinations": {
            "is_free": True,
            "model": "sana (3D Pixar)",
            "has_api_key": bool(pol_key),
            "masked_key": _mask_key(pol_key),
        },
        "cloudflare": {
            "has_credentials": bool(cf_acc and cf_tok),
            "account_id_masked": _mask_key(cf_acc),
            "token_masked": _mask_key(cf_tok),
            "free_tier": "10,000 neurons/day",
            "model": "@cf/bytedance/stable-diffusion-xl-lightning",
        },
        "gemini": {
            "has_key": bool(gem_key),
            "masked_key": _mask_key(gem_key),
            "free_tier": "~500 requests/day",
            "model": GEMINI_MODEL,
        },
        "leonardo": {
            "has_key": bool(leo_key),
            "masked_key": _mask_key(leo_key),
            "model": "3D Animation / Diffusion XL",
        },
        "huggingface": {
            "has_token": bool(hf_tok),
            "masked_token": _mask_key(hf_tok),
        },
        "video_fps": int(os.getenv("DEFAULT_VIDEO_FPS", "30")),
        "video_quality": os.getenv("DEFAULT_VIDEO_QUALITY", "1080p"),
        "watermark_enabled": os.getenv("WATERMARK_ENABLED", "true").lower() in ("true", "1", "yes"),
        "watermark_channel_name": os.getenv("WATERMARK_CHANNEL_NAME", "Zunivo Studio"),
        "watermark_handle": os.getenv("WATERMARK_HANDLE", "@TheZunivoStudio"),
        "watermark_position": os.getenv("WATERMARK_POSITION", "top_right"),
    }

@app.post("/api/settings/providers")
async def update_providers_settings(req: StudioSettingsRequest):
    """Updates provider keys and studio settings in runtime and .env."""
    updated = update_studio_settings(req.model_dump())
    return {
        "status": "success",
        "message": "Studio provider settings saved successfully",
        "settings": updated
    }

@app.post("/api/settings/test-provider")
async def test_provider(req: TestProviderRequest):
    """Diagnoses and tests connection to an AI visual provider."""
    result = await ImageService.test_provider_connection(
        provider=req.provider,
        api_key=req.api_key or "",
        account_id=req.account_id or "",
        api_token=req.api_token or ""
    )
    return result

# ----------------- CHARACTER STUDIO ENDPOINTS -----------------

@app.get("/api/characters", response_model=List[Character])
async def list_characters():
    """Returns library of pre-loaded 3D archetypes and custom saved characters."""
    return CharacterService.list_characters()

@app.get("/api/characters/{char_id}", response_model=Character)
async def get_character(char_id: str):
    char = CharacterService.get_character_by_id(char_id)
    if not char:
        raise HTTPException(status_code=404, detail="Character not found")
    return char

@app.post("/api/characters", response_model=Character)
async def save_character(character: Character):
    """Creates or updates a custom character or archetype with algorithmic consistency anchor tag."""
    saved = CharacterService.save_custom_character(character)
    return saved

@app.put("/api/characters/{char_id}", response_model=Character)
async def update_character(char_id: str, character: Character):
    """Explicitly updates an existing character by ID."""
    character.id = char_id
    saved = CharacterService.save_custom_character(character)
    return saved

@app.delete("/api/characters/{char_id}")
async def delete_character(char_id: str):
    success = CharacterService.delete_character(char_id)
    if not success:
        raise HTTPException(status_code=404, detail="Character not found or cannot be deleted")
    return {"success": True, "message": f"Character {char_id} removed"}

# ----------------- VOICES & TTS ENDPOINTS -----------------

@app.get("/api/voices")
async def get_voices():
    """Returns available Edge-TTS neural cartoon voices."""
    return TTSService.get_voices()

@app.post("/api/generate-scene-audio", response_model=GenerateAudioResponse)
async def generate_scene_audio(req: GenerateAudioRequest):
    """Synthesizes high-fidelity voiceover and extracts word timestamps for a single scene."""
    try:
        response = await TTSService.generate_speech(req)
        return response
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Audio generation failed: {str(e)}")

# ----------------- SCRIPTWRITER & DIRECTOR ENDPOINTS -----------------

@app.post("/api/generate-script", response_model=ScriptResponse)
async def generate_script(req: ScriptRequest):
    """Directs and breaks down a user prompt into a multi-scene 3D cartoon storyboard."""
    try:
        script = await LLMService.generate_script(req)
        return script
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Script generation failed: {str(e)}")

@app.post("/api/story/analyze", response_model=StoryAnalysisResult)
async def analyze_full_story(req: ScriptRequest):
    """Deep story-to-animation analyzer extracting full cast, relationships, and multi-character scenes."""
    try:
        result = await LLMService.analyze_full_story_pipeline(
            story_prompt=req.story_prompt,
            style_preset=req.style_preset,
            language=getattr(req, "language", "en") or "en",
            gemini_key=getattr(req, "gemini_api_key", None),
            aspect_ratio=req.aspect_ratio
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Story analysis failed: {str(e)}")

@app.post("/api/story/branch-choices", response_model=BranchChoicesResponse)
async def generate_branch_choices(req: BranchChoicesRequest):
    """Generates dramatic narrative branching choices at scene climaxes for interactive story mode."""
    try:
        return await LLMService.generate_branching_choices(req)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Branch choice generation failed: {str(e)}")

@app.post("/api/story/translate-dub", response_model=TranslateDubResponse)
async def translate_and_dub_story(req: TranslateDubRequest):
    """One-click screenplay translation, voice casting, and neural audio redubbing."""
    try:
        return await LLMService.translate_and_redub_story(req)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Multi-language dubbing failed: {str(e)}")

# ----------------- 3D VISUAL ENGINE ENDPOINTS -----------------

@app.post("/api/generate-scene-image", response_model=GenerateImageResponse)
async def generate_scene_image(req: GenerateImageRequest):
    """Generates or re-rolls a single 3D scene visual using character consistency anchors."""
    try:
        image_res = await ImageService.generate_scene_image(req)
        return image_res
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Image generation failed: {str(e)}")

# ----------------- VIDEO ASSEMBLY & EXPORT ENDPOINTS -----------------

@app.post("/api/render-video")
async def render_video(req: RenderVideoRequest):
    """Dispatches background 3D cartoon video rendering job."""
    if not req.scenes or len(req.scenes) == 0:
        raise HTTPException(status_code=400, detail="Cannot render video without scenes")

    job_id = VideoEngine.create_render_job(req)
    return {
        "job_id": job_id,
        "status": "queued",
        "message": "Render job dispatched to asynchronous background pipeline"
    }

@app.post("/api/render-frames/start", response_model=FrameRenderSession)
async def start_render_frames(req: StartFrameRenderRequest):
    """Initializes a frame-rendering session for WebGL 1080p canvas frame ingestion."""
    try:
        session = await VideoEngine.start_frame_render(req)
        return session
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to initialize HD frame render: {str(e)}")

@app.post("/api/render-frames/chunk")
async def upload_render_frames_chunk(req: UploadFrameChunkRequest):
    """Saves a batch of base64 JPEG frames uploaded from client WebGL stage."""
    try:
        res = VideoEngine.save_frame_chunk(req.job_id, req.start_index, req.frames)
        return res
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to upload rendered frame chunk: {str(e)}")

@app.post("/api/render-frames/finish", response_model=RenderJobStatus)
async def finish_render_frames(req: FinishFrameRenderRequest):
    """Assembles uploaded frames and synced dialogue/foley/score audio into selected export format."""
    try:
        job = await VideoEngine.finish_frame_render(
            req.job_id,
            req.background_music,
            export_profile=req.export_profile,
            audio_channel_gains=req.audio_channel_gains,
        )
        return job
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to assemble HD video: {str(e)}")

@app.get("/api/render-status/{job_id}", response_model=RenderJobStatus)
async def get_render_status(job_id: str):
    """Polls real-time rendering stage and percentage progress."""
    job = VideoEngine.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job

@app.get("/api/gallery", response_model=List[RenderJobStatus])
async def get_render_gallery():
    """Lists all completed and past rendered videos."""
    return VideoEngine.list_jobs()

@app.delete("/api/gallery/{job_id}")
async def delete_gallery_video(job_id: str):
    """Deletes a completed render job and its associated files from disk."""
    success = VideoEngine.delete_job(job_id)
    if not success:
        raise HTTPException(status_code=404, detail="Render job not found")
    return {"success": True, "message": f"Render job {job_id} deleted"}

@app.get("/api/download/video")
async def download_video_endpoint(
    url: Optional[str] = Query(None, description="Direct video storage path or URL"),
    job_id: Optional[str] = Query(None, description="Render job ID"),
    filename: Optional[str] = Query(None, description="Custom download filename")
):
    """
    Directly streams the requested video MP4 file with Content-Disposition: attachment header.
    Forces browsers to download the exact requested video file to disk with the correct filename,
    eliminating cross-origin download issues and browser caching bugs.
    """
    target_path: Optional[Path] = None

    if job_id:
        clean_id = job_id.strip()
        for ext in (".mp4", ".webm", ".mov"):
            candidate = RENDERS_DIR / f"{clean_id}{ext}"
            if candidate.exists():
                target_path = candidate
                break
        if not target_path:
            job = VideoEngine.get_job(clean_id)
            if job and job.video_url:
                rel = job.video_url.replace("/storage/", "").lstrip("/")
                c2 = STORAGE_DIR / rel
                if c2.exists():
                    target_path = c2

    if not target_path and url:
        clean_url = url.strip()
        if "/storage/" in clean_url:
            rel = clean_url.split("/storage/")[-1].lstrip("/")
            c3 = STORAGE_DIR / rel
            if c3.exists():
                target_path = c3
        elif clean_url.startswith("render_"):
            for ext in (".mp4", ".webm", ".mov"):
                c4 = RENDERS_DIR / f"{clean_url}{ext}"
                if c4.exists():
                    target_path = c4
                    break
        else:
            c5 = RENDERS_DIR / Path(clean_url).name
            if c5.exists():
                target_path = c5

    if not target_path or not target_path.exists():
        raise HTTPException(status_code=404, detail="Requested cartoon video file was not found on disk")

    suffix = target_path.suffix.lower()
    if suffix not in (".mp4", ".webm", ".mov"):
        suffix = ".mp4"
    dl_name = filename.strip() if filename else target_path.name
    if not any(dl_name.lower().endswith(e) for e in (".mp4", ".webm", ".mov")):
        dl_name += suffix

    media_map = {".mp4": "video/mp4", ".webm": "video/webm", ".mov": "video/quicktime"}
    return FileResponse(
        path=str(target_path.resolve()),
        filename=dl_name,
        media_type=media_map.get(suffix, "video/mp4"),
        content_disposition_type="attachment"
    )

# =========================================================================
# PROJECT MANAGEMENT & LIFECYCLE ENDPOINTS
# =========================================================================

@app.get("/api/projects", response_model=List[ProjectMetadata])
async def list_projects():
    """Lists metadata for all saved 3D movie studio projects."""
    return ProjectService.list_projects()

@app.post("/api/projects", response_model=Project)
async def create_or_save_project(project: Project):
    """Creates a new project or updates an existing project."""
    return ProjectService.save_project(project)

@app.get("/api/projects/{project_id}", response_model=Project)
async def get_project(project_id: str):
    """Retrieves full project details including screenplay, cast, and sequenced scenes."""
    proj = ProjectService.get_project(project_id)
    if not proj:
        raise HTTPException(status_code=404, detail=f"Project '{project_id}' not found.")
    return proj

@app.put("/api/projects/{project_id}", response_model=Project)
async def update_project(project_id: str, project: Project):
    """Updates a project by ID."""
    project.project_id = project_id
    return ProjectService.save_project(project)

@app.delete("/api/projects/{project_id}")
async def delete_project(project_id: str):
    """Permanently deletes a saved project file."""
    deleted = ProjectService.delete_project(project_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Project '{project_id}' not found.")
    return {"success": True, "message": f"Project '{project_id}' deleted successfully."}

@app.post("/api/projects/{project_id}/export", response_model=ProjectBundle)
async def export_project(project_id: str):
    """Exports a self-contained portable ProjectBundle for backup, sharing, or archiving."""
    bundle = ProjectService.export_project_bundle(project_id)
    if not bundle:
        raise HTTPException(status_code=404, detail=f"Project '{project_id}' not found.")
    return bundle

@app.post("/api/projects/import", response_model=Project)
async def import_project(bundle: Dict[str, Any]):
    """Imports an external ProjectBundle JSON into the local studio projects directory."""
    try:
        return ProjectService.import_project_bundle(bundle)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to import project bundle: {str(e)}")

# =========================================================================
# Module 35: Project Snapshots & Version History Endpoints
# =========================================================================

class CreateSnapshotRequest(BaseModel):
    tag: str
    description: str = ""

@app.post("/api/projects/{project_id}/snapshots", response_model=ProjectSnapshot)
async def create_project_snapshot(project_id: str, req: CreateSnapshotRequest):
    """Creates a tagged version recovery snapshot of a project."""
    snap = ProjectService.create_snapshot(project_id, req.tag, req.description)
    if not snap:
        raise HTTPException(status_code=404, detail=f"Project '{project_id}' not found.")
    SecurityService.log_audit("user_local", "Owner", "snapshot_created", "project", project_id)
    return snap

@app.get("/api/projects/{project_id}/snapshots", response_model=List[ProjectSnapshot])
async def list_project_snapshots(project_id: str):
    """Lists all historical snapshots for a project."""
    return ProjectService.list_snapshots(project_id)

@app.post("/api/projects/{project_id}/snapshots/{snapshot_id}/restore", response_model=Project)
async def restore_project_snapshot(project_id: str, snapshot_id: str):
    """Restores project state from a previous snapshot."""
    restored = ProjectService.restore_snapshot(project_id, snapshot_id)
    if not restored:
        raise HTTPException(status_code=404, detail=f"Snapshot '{snapshot_id}' not found.")
    SecurityService.log_audit("user_local", "Owner", "snapshot_restored", "project", project_id)
    return restored

@app.get("/api/security/audit-logs", response_model=List[AuditLogEntry])
async def get_audit_logs():
    """Module 38: Returns immutable system audit logs."""
    return SecurityService.get_audit_logs()


# =========================================================================
# CENTRALIZED ASSET MANAGER ENDPOINTS
# =========================================================================

@app.get("/api/assets", response_model=AssetListResponse)
async def list_assets(
    category: Optional[str] = Query(None, description="Category filter: character, prop, environment, audio, texture"),
    search: Optional[str] = Query(None, description="Search keyword in asset name or tags")
):
    """Lists registered studio assets with optional category filtering and search."""
    items = AssetService.list_assets(category=category, search=search)
    return AssetListResponse(assets=items, total=len(items))

@app.post("/api/assets/register", response_model=AssetItem)
async def register_asset(asset: AssetItem):
    """Registers an asset in the central catalog."""
    return AssetService.register_asset(asset)

@app.post("/api/assets/upload", response_model=AssetUploadResponse)
async def upload_asset(
    file: UploadFile = File(...),
    category: str = Form("character"),
    name: Optional[str] = Form(None),
    tags: Optional[str] = Form("")
):
    """Uploads a 3D model (.glb, .gltf, .vrm), texture, or audio asset into the studio library."""
    try:
        content = await file.read()
        tags_list = [t.strip() for t in tags.split(",") if t.strip()] if tags else []
        asset = AssetService.upload_asset_file(
            filename=file.filename or "uploaded_asset",
            category=category,  # type: ignore
            content=content,
            name=name,
            tags=tags_list
        )
        return AssetUploadResponse(success=True, asset=asset, message="Asset uploaded and indexed.")
    except Exception as e:
        return AssetUploadResponse(success=False, asset=None, message=f"Upload failed: {str(e)}")

@app.delete("/api/assets/{asset_id}")
async def delete_asset(
    asset_id: str,
    force: bool = Query(False, description="Force delete even if referenced")
):
    """Deletes an asset from the library with safe dependency checking."""
    success, msg = AssetService.delete_asset(asset_id, force=force)
    if not success:
        raise HTTPException(status_code=400, detail=msg)
    return {"success": True, "message": msg}

@app.get("/api/assets/{asset_id}/dependencies")
async def get_asset_dependencies(asset_id: str):
    """Checks which scenes or characters in the studio currently depend on this asset."""
    asset = AssetService.get_asset(asset_id)
    if not asset:
        raise HTTPException(status_code=404, detail=f"Asset '{asset_id}' not found.")
    return {
        "asset_id": asset_id,
        "name": asset.name,
        "dependencies": asset.dependencies,
        "is_safe_to_delete": len(asset.dependencies) == 0 and not asset.metadata.get("is_builtin")
    }

# =========================================================================
# AI PRODUCTION ASSISTANT & QA VALIDATION ENDPOINTS
# =========================================================================

@app.post("/api/ai/direct-action", response_model=AIDirectActionResponse)
async def ai_direct_action(req: AIDirectActionRequest):
    """Interprets natural language directing instructions and returns modified scenes with confidence score."""
    return AIAssistantService.process_direct_action(
        prompt=req.prompt,
        scenes=req.scenes,
        characters=req.characters,
        gemini_api_key=req.gemini_api_key
    )

@app.post("/api/qa/validate-project", response_model=QAValidateResponse)
async def qa_validate_project(req: QAValidateRequest):
    """Audits story continuity, rig health, audio sync, and camera bounds for broadcast quality."""
    return QAService.validate_project(scenes=req.scenes, characters=req.characters)

@app.post("/api/qa/repair-project", response_model=QARepairResponse)
async def qa_repair_project(req: QAValidateRequest):
    """Applies safe automated 1-click repairs to project storyboard scenes."""
    return QAService.auto_repair_project(scenes=req.scenes)

@app.post("/api/qa/continuity", response_model=ContinuityReport)
async def qa_validate_continuity(req: QAValidateRequest):
    """Audits scene-to-scene visual consistency, character appearance, and prop continuity (Module 34)."""
    return QAService.validate_continuity(scenes=req.scenes, characters=req.characters)

# =========================================================================
# AUTOMATED PRODUCTION PIPELINE & SCENE ORCHESTRATOR (MODULE 33)
# =========================================================================

@app.post("/api/production/orchestrate", response_model=ProductionPipelineRun)
async def orchestrate_production(req: OrchestrateProductionRequest):
    """Initiates an autonomous 8-stage story-to-render production pipeline."""
    return ProductionOrchestrator.start_pipeline(req)

@app.get("/api/production/status/{pipeline_id}", response_model=ProductionPipelineRun)
async def get_pipeline_status(pipeline_id: str):
    """Returns execution progress, active stage, and generated asset metrics."""
    res = ProductionOrchestrator.get_pipeline_status(pipeline_id)
    if not res:
        raise HTTPException(status_code=404, detail="Pipeline run not found")
    return res

@app.post("/api/production/retry/{pipeline_id}/{stage_id}", response_model=ProductionPipelineRun)
async def retry_pipeline_stage(pipeline_id: str, stage_id: str):
    """Retries a failed or paused production stage with state machine recovery."""
    return ProductionOrchestrator.retry_stage(pipeline_id, stage_id)

@app.get("/api/production/history", response_model=List[ProductionPipelineRun])
async def get_pipeline_history():
    """Returns historical autonomous production runs and execution logs."""
    return ProductionOrchestrator.get_pipeline_history()

# =========================================================================
# REAL-TIME MULTI-USER COLLABORATION & PRESENCE WEBSOCKETS (PHASE 1)
# =========================================================================

@app.get("/api/collaboration/rooms/{project_id}", response_model=CollaborationRoomState)
async def get_collaboration_room_state(project_id: str):
    """Returns active room presence, scene locks, and review comments for a project."""
    return collaboration_service.get_room_state(project_id)

@app.websocket("/ws/collaborate/{project_id}")
async def websocket_collaboration_endpoint(websocket: WebSocket, project_id: str):
    await websocket.accept()
    user_id = str(uuid.uuid4())[:8]
    collab = Collaborator(user_id=user_id, name="Creator", role="animator")

    try:
        # Await initial hello / join message from client
        initial_raw = await websocket.receive_text()
        initial_data = json.loads(initial_raw)
        if initial_data.get("type") == "join":
            payload = initial_data.get("payload", {})
            user_id = payload.get("user_id") or user_id
            collab.user_id = user_id
            collab.name = payload.get("name") or "Creator"
            collab.avatar_color = payload.get("avatar_color") or "#4F46E5"
            collab.role = payload.get("role") or "animator"

        # Register connection and send current room state to newly joined client
        room_state = await collaboration_service.register_connection(
            project_id=project_id,
            user_id=user_id,
            collaborator=collab,
            websocket=websocket
        )
        await websocket.send_text(json.dumps({
            "type": "room_state",
            "payload": room_state.dict(),
            "timestamp": datetime.now(timezone.utc).isoformat()
        }))

        # Message processing loop
        while True:
            data_raw = await websocket.receive_text()
            msg = json.loads(data_raw)
            msg_type = msg.get("type")
            payload = msg.get("payload", {})

            if msg_type == "claim_lock":
                scene_idx = payload.get("scene_index")
                if scene_idx is not None:
                    await collaboration_service.claim_scene_lock(
                        project_id=project_id,
                        user_id=user_id,
                        scene_index=int(scene_idx)
                    )
            elif msg_type == "release_lock":
                scene_idx = payload.get("scene_index")
                if scene_idx is not None:
                    await collaboration_service.release_scene_lock(
                        project_id=project_id,
                        user_id=user_id,
                        scene_index=int(scene_idx)
                    )
            elif msg_type == "add_comment":
                rev = ReviewComment(**payload)
                await collaboration_service.add_review_comment(project_id=project_id, comment=rev)
            elif msg_type == "heartbeat":
                await websocket.send_text(json.dumps({
                    "type": "heartbeat_ack",
                    "timestamp": datetime.now(timezone.utc).isoformat()
                }))
    except WebSocketDisconnect:
        await collaboration_service.unregister_connection(project_id=project_id, user_id=user_id)
    except Exception:
        await collaboration_service.unregister_connection(project_id=project_id, user_id=user_id)

# =========================================================================
# PHASE 4: DISTRIBUTED CLOUD RENDER FARM & CLOUD STORAGE ENDPOINTS
# =========================================================================

@app.get("/api/render-farm/workers", response_model=List[WorkerPod])
async def list_render_farm_workers():
    """Lists all registered distributed render worker pods and their real-time telemetry."""
    return RenderFarmService.list_workers()

@app.get("/api/render-farm/queue", response_model=List[RenderFarmJob])
async def list_render_farm_queue():
    """Lists active, rendering, and queued distributed render farm jobs."""
    return RenderFarmService.list_jobs()

@app.post("/api/render-farm/dispatch", response_model=RenderFarmJob)
async def dispatch_render_farm_job(req: DispatchRenderFarmRequest):
    """Dispatches a 3D animation production job to the distributed cloud render cluster."""
    return RenderFarmService.dispatch_job(req)

@app.post("/api/render-farm/cancel/{job_id}")
async def cancel_render_farm_job(job_id: str):
    """Cancels a queued or active distributed render job."""
    success = RenderFarmService.cancel_job(job_id)
    if not success:
        raise HTTPException(status_code=404, detail=f"Render farm job '{job_id}' not found.")
    return {"success": True, "message": f"Job {job_id} cancelled successfully."}

@app.get("/api/render-farm/stats")
async def get_render_farm_stats():
    """Returns aggregated cluster throughput, active workers, and queue metrics."""
    return RenderFarmService.get_cluster_stats()

@app.get("/api/storage/config", response_model=CloudStorageConfig)
async def get_storage_config():
    """Returns the active cloud object storage provider configuration."""
    return CloudStorageSyncService.get_config()

@app.post("/api/storage/config", response_model=CloudStorageConfig)
async def update_storage_config(cfg: CloudStorageConfig):
    """Updates cloud object storage configuration (AWS S3, Cloudflare R2, MinIO, or Local)."""
    return CloudStorageSyncService.update_config(cfg)

@app.post("/api/storage/test-connection", response_model=StorageTestResponse)
async def test_storage_connection(req: StorageTestRequest):
    """Tests read/write connectivity and measures network latency to the cloud storage bucket."""
    return await CloudStorageSyncService.test_connection(req)

@app.post("/api/storage/sync-project", response_model=ProjectSyncResponse)
async def sync_project_to_storage(req: ProjectSyncRequest):
    """Synchronizes a project bundle, 4K MP4 renders, and audio stems to the cloud bucket."""
    return await CloudStorageSyncService.sync_project(req)

# =========================================================================
# Module 32: Advanced Video Export & Multi-Codec Management Endpoints
# =========================================================================

class VerifyVideoRequest(BaseModel):
    video_path: str

@app.post("/api/video/verify-stream", response_model=VideoStreamVerification)
async def verify_video_stream_endpoint(req: VerifyVideoRequest):
    """Verifies frame integrity, container streams, duration, and SHA-256 checksum."""
    vpath = Path(req.video_path)
    if not vpath.is_absolute():
        vpath = RENDERS_DIR / req.video_path
    return VideoEngine.verify_video_stream(vpath)

@app.post("/api/video/export-profile")
async def get_export_profile_args(profile: VideoCodecProfile):
    """Returns production FFmpeg arguments configured for the requested codec/resolution preset."""
    dummy_path = RENDERS_DIR / f"export_preview.{profile.container}"
    args = VideoEngine.build_ffmpeg_export_args(profile, dummy_path)
    return {"ffmpeg_args": args, "container": profile.container, "codec": profile.codec}


# =========================================================================
# Module 42: Production Analytics & Cost Management Endpoints
# =========================================================================

class RecordUsageRequest(BaseModel):
    render_seconds: float = 0.0
    is_gpu: bool = True
    tokens_used: int = 0
    scene_index: Optional[int] = None

@app.get("/api/analytics/{project_id}", response_model=AnalyticsMetricSummary)
async def get_project_analytics(project_id: str, budget_limit: float = 50.0):
    """Returns compute hours, token expenditures, cost projections, and budget alerts."""
    return AnalyticsService.get_project_analytics(project_id, budget_limit_usd=budget_limit)

@app.post("/api/analytics/{project_id}/record-usage")
async def record_project_usage(project_id: str, req: RecordUsageRequest):
    """Records compute seconds and AI token consumption for analytics tracking."""
    AnalyticsService.record_usage(
        project_id=project_id,
        render_seconds=req.render_seconds,
        is_gpu=req.is_gpu,
        tokens_used=req.tokens_used,
        scene_index=req.scene_index
    )
    return {"status": "recorded", "project_id": project_id}


# =========================================================================
# Module 41: Subtitle & Accessibility Export Endpoints
# =========================================================================

@app.get("/api/projects/{project_id}/subtitles/export", response_model=SubtitleExportResponse)
async def export_project_subtitles(
    project_id: str,
    format: Literal["srt", "vtt"] = "srt",
    language: str = "en"
):
    """Generates broadcast SubRip (.srt) or WebVTT (.vtt) timed subtitle file."""
    project = ProjectService.get_project(project_id)
    scenes = project.scenes if project and project.scenes else []

    if format == "vtt":
        content = VideoEngine.export_vtt(scenes, language=language)
    else:
        content = VideoEngine.export_srt(scenes, language=language)

    track_count = sum(len(getattr(s, "dialogue_lines", []) or []) or 1 for s in scenes)
    return SubtitleExportResponse(
        format=format,
        content=content,
        track_count=track_count,
        language=language
    )


if __name__ == "__main__":
    import uvicorn
    from config import HOST, PORT
    reload_enabled = os.getenv("UVICORN_RELOAD", "false").strip().lower() in ("1", "true", "yes")
    uvicorn.run("main:app", host=HOST, port=PORT, reload=reload_enabled)
