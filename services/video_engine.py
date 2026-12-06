import os
import re
import math
import wave
import base64
import shutil
import uuid
import json
import time
import asyncio
import subprocess
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

from config import (
    BASE_DIR,
    STORAGE_DIR,
    IMAGES_DIR,
    AUDIO_DIR,
    RENDERS_DIR,
    MUSIC_DIR
)
from models.schemas import (
    RenderVideoRequest,
    RenderJobStatus,
    Scene,
    SubtitleWord,
    GenerateImageRequest,
    GenerateAudioRequest,
    FrameTimelineLine,
    FrameTimelineScene,
    FrameRenderSession,
    StartFrameRenderRequest,
    UploadFrameChunkRequest,
    FinishFrameRenderRequest,
    VideoCodecProfile,
    VideoStreamVerification,
)
from services.image_service import ImageService
from services.tts_service import TTSService
from services.whisper_service import WhisperService
from services.foley_service import FoleyService

# Cached FFmpeg encoder probe results
_ENCODER_CAPS_CACHE: Optional[Dict[str, bool]] = None
_HW_VERIFIED_CACHE: Dict[str, bool] = {}

# Job storage dictionary
_jobs_db: Dict[str, RenderJobStatus] = {}
JOBS_FILE = STORAGE_DIR / "jobs.json"

def _load_jobs():
    global _jobs_db
    if JOBS_FILE.exists():
        try:
            with open(JOBS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                for k, v in data.items():
                    _jobs_db[k] = RenderJobStatus(**v)
        except Exception as e:
            print(f"[VideoEngine] Error loading jobs: {e}")

def _persist_jobs():
    try:
        with open(JOBS_FILE, "w", encoding="utf-8") as f:
            json.dump({k: v.model_dump() for k, v in _jobs_db.items()}, f, indent=2)
    except Exception as e:
        print(f"[VideoEngine] Error persisting jobs: {e}")

_load_jobs()

def _smooth_step(t: float) -> float:
    """Smooth cubic Hermite ease-in-out curve for cinematic camera motion."""
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)

class VideoEngine:
    @staticmethod
    def _is_visual_text_leak(text: Optional[str], scene: Scene) -> bool:
        """Return True when candidate narration duplicates the scene's visual cue/prompt."""
        clean = re.sub(r"\s+", " ", (text or "")).strip().lower()
        if not clean or len(clean) <= 15:
            return False
        vis_norm = re.sub(
            r"\s+", " ", f"{getattr(scene, 'visual_cue', None) or ''} {getattr(scene, 'visual_prompt', None) or ''}"
        ).strip().lower()
        return bool(vis_norm and clean in vis_norm)

    @staticmethod
    def _write_silent_wav(path: Path, duration_seconds: float = 3.8, sample_rate: int = 16000) -> Path:
        """Create a silent mono 16-bit PCM WAV track for pure visual scenes without spoken audio."""
        num_frames = max(int(max(1.0, duration_seconds) * sample_rate), sample_rate)
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(b"\x00\x00" * num_frames)
        return path

    @classmethod
    def get_job(cls, job_id: str) -> Optional[RenderJobStatus]:
        return _jobs_db.get(job_id)

    @classmethod
    def list_jobs(cls) -> List[RenderJobStatus]:
        return sorted(list(_jobs_db.values()), key=lambda j: j.created_at, reverse=True)

    @classmethod
    def delete_job(cls, job_id: str) -> bool:
        """Deletes a rendered job from the database, deletes the MP4 file, thumbnail, and frame directories."""
        deleted = False
        if job_id in _jobs_db:
            del _jobs_db[job_id]
            _persist_jobs()
            deleted = True

        mp4_file = RENDERS_DIR / f"{job_id}.mp4"
        thumb_file = RENDERS_DIR / f"{job_id}_thumb.jpg"
        job_dir = RENDERS_DIR / job_id

        if mp4_file.exists():
            try:
                mp4_file.unlink()
                deleted = True
            except Exception as e:
                print(f"[VideoEngine] Error deleting {mp4_file}: {e}")

        if thumb_file.exists():
            try:
                thumb_file.unlink()
            except Exception:
                pass

        if job_dir.exists() and job_dir.is_dir():
            try:
                shutil.rmtree(job_dir, ignore_errors=True)
            except Exception:
                pass

        return deleted

    @classmethod
    async def start_frame_render(cls, req: StartFrameRenderRequest) -> FrameRenderSession:
        """Initializes a frame-rendering session for WebGL 1080p canvas frame ingestion."""
        if not req.render_config.character:
            from services.character_service import CharacterService
            chars = CharacterService.list_characters()
            req.render_config.character = chars[0] if chars else Character(name="Hero")

        job_id = f"render_{uuid.uuid4().hex[:10]}"
        job_dir = RENDERS_DIR / job_id
        frames_dir = job_dir / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)

        fps = req.fps or (req.export_profile.fps if req.export_profile else None) or 24
        intro_frames = max(12, int(req.intro_seconds * fps))
        outro_frames = max(12, int(req.outro_seconds * fps))

        scenes_timeline: List[FrameTimelineScene] = []
        current_frame = intro_frames

        for s_idx, sc in enumerate(req.render_config.scenes):
            scene_start_frame = current_frame
            line_timelines: List[FrameTimelineLine] = []

            vis_norm = re.sub(
                r"\s+", " ", f"{getattr(sc, 'visual_cue', None) or ''} {getattr(sc, 'visual_prompt', None) or ''}"
            ).strip().lower()
            if sc.dialogue_lines and len(sc.dialogue_lines) > 0:
                for l_idx, line in enumerate(sc.dialogue_lines):
                    spk_raw = (getattr(line, "speaker", None) or "hero").strip().lower()
                    spk_id_raw = (getattr(line, "speaker_id", None) or "").strip().lower()
                    spk_name_raw = (getattr(line, "speaker_name", None) or "").strip().lower()
                    is_narr_line = (
                        spk_raw == "narrator"
                        or spk_id_raw == "narrator"
                        or any(k in spk_name_raw for k in ("narrator", "storyteller", "voiceover"))
                    )
                    if not line.audio_url and line.text:
                        try:
                            speaker_voice = (
                                (getattr(req.render_config, "narrator_voice_id", None) or "en-US-ChristopherNeural")
                                if is_narr_line
                                else (req.render_config.companion_voice_id if line.speaker == "companion" else req.render_config.voice_id)
                            )
                            aud_req = GenerateAudioRequest(
                                text=line.text,
                                voice_id=line.voice_id or speaker_voice or "en-US-GuyNeural",
                                speed=1.0,
                                emotion=line.emotion or "cheerful"
                            )
                            aud_resp = await TTSService.generate_speech(aud_req)
                            line.audio_url = aud_resp.audio_url
                            line.duration_seconds = aud_resp.duration_seconds
                            line.subtitle_words = aud_resp.subtitle_words
                        except Exception as e:
                            print(f"[FrameRender] Voice gen fallback for line {l_idx}: {e}")

                    raw_char_id = getattr(line, "character_id", None)
                    if not raw_char_id and not is_narr_line:
                        cand_sid = getattr(line, "speaker_id", None)
                        if cand_sid and cand_sid not in ("narrator", "all_characters"):
                            raw_char_id = cand_sid
                    line_char_id = None if is_narr_line else raw_char_id
                    line_lip_id = None if is_narr_line else getattr(line, "lip_sync_target_id", None)

                    dur = line.duration_seconds or max(2.0, len(line.text.split()) * 0.35)
                    frames = max(12, int(dur * fps))
                    line_timelines.append(FrameTimelineLine(
                        dialogue_id=getattr(line, "dialogue_id", None) or f"dlg_{s_idx}_{l_idx+1}",
                        line_index=l_idx,
                        speaker="narrator" if is_narr_line else line.speaker,
                        speaker_id="narrator" if is_narr_line else getattr(line, "speaker_id", None),
                        speaker_name=getattr(line, "speaker_name", "") or "",
                        character_id=line_char_id,
                        lip_sync_target_id=line_lip_id,
                        text=line.text,
                        audio_url=line.audio_url,
                        subtitle_words=line.subtitle_words or [],
                        start_frame=current_frame,
                        frames=frames
                    ))
                    current_frame += frames

                scene_frames = current_frame - scene_start_frame
                scene_dur = scene_frames / fps
            else:
                nar_clean = (sc.narration_text or "").strip()
                is_visual_leak = bool(nar_clean and len(nar_clean) > 15 and nar_clean.lower() in vis_norm)
                nar_spoken = "" if is_visual_leak else nar_clean
                if not sc.audio_url and nar_spoken:
                    try:
                        aud_req = GenerateAudioRequest(
                            text=nar_spoken,
                            voice_id=getattr(req.render_config, "narrator_voice_id", None) or "en-US-ChristopherNeural",
                            speed=1.0
                        )
                        aud_resp = await TTSService.generate_speech(aud_req)
                        sc.audio_url = aud_resp.audio_url
                        sc.duration_seconds = aud_resp.duration_seconds
                        sc.subtitle_words = aud_resp.subtitle_words
                    except Exception as e:
                        print(f"[FrameRender] Narration gen fallback: {e}")

                sc_dur = sc.duration_seconds or (max(3.0, nar_spoken.count(" ") * 0.35 + 2.0) if nar_spoken else 3.8)
                sc_frames = max(24, int(sc_dur * fps))
                line_timelines.append(FrameTimelineLine(
                    dialogue_id=f"dlg_{s_idx}_narr",
                    line_index=0,
                    speaker="narrator",
                    speaker_id="narrator",
                    speaker_name="Narrator" if nar_spoken else "",
                    character_id=None,
                    lip_sync_target_id=None,
                    text=nar_spoken,
                    audio_url=sc.audio_url if nar_spoken else None,
                    subtitle_words=(sc.subtitle_words or []) if nar_spoken else [],
                    start_frame=current_frame,
                    frames=sc_frames
                ))
                current_frame += sc_frames
                scene_frames = sc_frames
                scene_dur = sc_dur

            scenes_timeline.append(FrameTimelineScene(
                scene_index=s_idx,
                start_frame=scene_start_frame,
                total_frames=scene_frames,
                duration_seconds=round(scene_dur, 2),
                lines=line_timelines
            ))

        total_frames = current_frame + outro_frames

        session = FrameRenderSession(
            job_id=job_id,
            fps=fps,
            intro_frames=intro_frames,
            outro_frames=outro_frames,
            total_frames=total_frames,
            scenes_timeline=scenes_timeline
        )

        session_file = job_dir / "session.json"
        with open(session_file, "w", encoding="utf-8") as f:
            json.dump({
                "session": session.model_dump(),
                "render_config": req.render_config.model_dump(),
                "export_profile": req.export_profile.model_dump() if req.export_profile else None,
            }, f, indent=2)

        job = RenderJobStatus(
            job_id=job_id,
            status="processing",
            progress=15,
            current_stage="Receiving 1080p frames from 3D stage...",
            created_at=datetime.utcnow().isoformat(),
            scenes_count=len(req.render_config.scenes),
            duration_seconds=round(total_frames / fps, 1)
        )
        _jobs_db[job_id] = job
        _persist_jobs()

        return session

    @classmethod
    def save_frame_chunk(cls, job_id: str, start_index: int, frames: List[str]) -> Dict[str, Any]:
        """Saves a batch of base64 JPEG frames uploaded from client WebGL stage."""
        job_dir = RENDERS_DIR / job_id
        frames_dir = job_dir / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)

        for i, frame_str in enumerate(frames):
            frame_idx = start_index + i
            out_file = frames_dir / f"frame_{frame_idx:06d}.jpg"
            if "," in frame_str:
                frame_str = frame_str.split(",", 1)[1]
            try:
                img_data = base64.b64decode(frame_str)
                with open(out_file, "wb") as f:
                    f.write(img_data)
            except Exception as e:
                print(f"[FrameRender] Error saving frame {frame_idx}: {e}")

        saved_count = len(list(frames_dir.glob("frame_*.jpg")))
        if job_id in _jobs_db:
            job = _jobs_db[job_id]
            session_file = job_dir / "session.json"
            total = 100
            if session_file.exists():
                try:
                    with open(session_file, "r", encoding="utf-8") as f:
                        meta = json.load(f)
                        total = meta.get("session", {}).get("total_frames", 100)
                except Exception:
                    pass
            job.progress = min(88, 15 + int((saved_count / max(1, total)) * 70))
            job.current_stage = f"Received {saved_count}/{total} frames from 3D stage..."

        return {"job_id": job_id, "saved_total": saved_count}

    @classmethod
    async def finish_frame_render(
        cls,
        job_id: str,
        background_music: Optional[str] = None,
        export_profile: Optional[VideoCodecProfile] = None,
        audio_channel_gains: Optional[Dict[str, float]] = None,
    ) -> RenderJobStatus:
        """Assembles uploaded frames, dialogue voices, surface-aware Foley stems, and ducked score into final studio video."""
        job_dir = RENDERS_DIR / job_id
        frames_dir = job_dir / "frames"
        session_file = job_dir / "session.json"

        if not session_file.exists() or not frames_dir.exists():
            raise ValueError(f"Session data not found for job {job_id}")

        with open(session_file, "r", encoding="utf-8") as f:
            meta = json.load(f)
        session_data = meta["session"]
        render_config = meta.get("render_config", {})

        fps = session_data.get("fps", 24)
        total_frames = session_data.get("total_frames", len(list(frames_dir.glob("frame_*.jpg"))))
        total_duration = total_frames / fps

        profile_raw = export_profile.model_dump() if export_profile else meta.get("export_profile")
        if profile_raw:
            profile = VideoCodecProfile(**profile_raw)
        else:
            profile = VideoCodecProfile(
                codec="h264",
                container="mp4",
                resolution="1080p",
                fps=fps,
                bitrate_mode="vbr",
                crf=18,
                audio_codec="aac",
                audio_bitrate_kbps=192,
                hardware_accel=False,
            )

        if profile.codec == "prores422":
            ext = "mov"
        elif profile.container == "webm":
            ext = "webm"
        elif profile.container == "mov":
            ext = "mov"
        else:
            ext = "mp4"

        if ext == "webm" and profile.audio_codec != "opus":
            profile.audio_codec = "opus"
        elif ext == "mov" and profile.codec == "prores422" and profile.audio_codec == "opus":
            profile.audio_codec = "pcm"

        job = _jobs_db.get(job_id)
        if not job:
            job = RenderJobStatus(
                job_id=job_id,
                status="processing",
                created_at=datetime.utcnow().isoformat()
            )
            _jobs_db[job_id] = job

        job.progress = 90
        job.current_stage = f"Mastering {profile.resolution.upper()} {profile.codec.upper()} ({ext.upper()}) with Foley & audio score..."
        _persist_jobs()

        final_out = RENDERS_DIR / f"{job_id}.{ext}"
        thumb_path = RENDERS_DIR / f"{job_id}_thumb.jpg"

        # 1. Construct Synced Dialogue Timeline
        audio_clips: List[Tuple[float, Path]] = []
        scenes_timeline = session_data.get("scenes_timeline", [])
        for sc in scenes_timeline:
            for ln in sc.get("lines", []):
                aud_url = ln.get("audio_url")
                if aud_url:
                    rel_path = aud_url.replace("/storage/", "")
                    full_p = STORAGE_DIR / rel_path
                    if full_p.exists():
                        start_sec = ln["start_frame"] / fps
                        audio_clips.append((start_sec, full_p))

        merged_dialogue_wav: Optional[Path] = job_dir / "dialogue_track.wav"
        if audio_clips:
            filter_parts = []
            mix_inputs = []
            cmd_audio = ["ffmpeg", "-y"]
            for idx, (st_sec, p) in enumerate(audio_clips):
                cmd_audio.extend(["-i", str(p)])
                delay_ms = int(st_sec * 1000)
                filter_parts.append(f"[{idx}:a]adelay={delay_ms}|{delay_ms}[a{idx}]")
                mix_inputs.append(f"[a{idx}]")

            all_inputs = "".join(mix_inputs)
            filter_str = ";".join(filter_parts) + f";{all_inputs}amix=inputs={len(audio_clips)}:dropout_transition=0:normalize=0[aout]"
            cmd_audio.extend(["-filter_complex", filter_str, "-map", "[aout]", "-ac", "2", "-ar", "44100", str(merged_dialogue_wav)])
            try:
                subprocess.run(cmd_audio, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
            except Exception as e:
                print(f"[FrameRender] Audio mix error: {e}")
                merged_dialogue_wav = None
        else:
            merged_dialogue_wav = None

        # 2. Synthesize Surface-Aware Procedural Foley Stems per Scene
        cfg_scenes = render_config.get("scenes", [])
        foley_clips: List[Tuple[float, Path]] = []
        for s_idx, sc_tl in enumerate(scenes_timeline):
            sc_meta = cfg_scenes[s_idx] if s_idx < len(cfg_scenes) else {}
            sc_env = sc_meta.get("environment") or "sunny_park"
            sc_act = sc_meta.get("action") or "walk"
            sc_cue = sc_meta.get("visual_cue") or ""
            sc_dur = max(1.0, float(sc_tl.get("duration_seconds") or sc_meta.get("duration_seconds") or 4.0))
            foley_path = await asyncio.to_thread(
                FoleyService.generate_procedural_foley_track,
                s_idx,
                sc_env,
                sc_act,
                sc_dur,
                sc_cue,
            )
            if foley_path and foley_path.exists():
                st_sec = float(sc_tl.get("start_frame", 0)) / max(1, fps)
                foley_clips.append((st_sec, foley_path))

        merged_foley_wav: Optional[Path] = job_dir / "foley_track.wav"
        if foley_clips:
            f_parts = []
            f_inputs = []
            cmd_foley = ["ffmpeg", "-y"]
            for idx, (st_sec, fp) in enumerate(foley_clips):
                cmd_foley.extend(["-i", str(fp)])
                delay_ms = int(st_sec * 1000)
                f_parts.append(f"[{idx}:a]adelay={delay_ms}|{delay_ms}[f{idx}]")
                f_inputs.append(f"[f{idx}]")
            f_filter = ";".join(f_parts) + f";{''.join(f_inputs)}amix=inputs={len(foley_clips)}:dropout_transition=0:normalize=0[fout]"
            cmd_foley.extend(["-filter_complex", f_filter, "-map", "[fout]", "-ac", "2", "-ar", "44100", "-t", str(total_duration), str(merged_foley_wav)])
            try:
                subprocess.run(cmd_foley, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
            except Exception as e:
                print(f"[FrameRender] Foley mix notice: {e}")
                merged_foley_wav = None
        else:
            merged_foley_wav = None

        music_name = background_music or render_config.get("background_music") or "pixar_wonder"
        music_file = None
        for cand in [MUSIC_DIR / f"{music_name}.mp3", MUSIC_DIR / f"{music_name}.wav", MUSIC_DIR / "pixar_wonder.mp3", MUSIC_DIR / "playful_adventure.wav"]:
            if cand.exists():
                music_file = cand
                break

        has_dialogue = bool(merged_dialogue_wav and merged_dialogue_wav.exists())
        has_bgm = bool(music_file and music_file.exists())
        has_foley = bool(merged_foley_wav and merged_foley_wav.exists())

        mixed_master_wav: Optional[Path] = job_dir / "master_audio.wav"
        if has_dialogue or has_bgm or has_foley:
            # Broadcast-quality sidechaincompress dialogue-over-BGM ducking + procedural Foley bus via FoleyService
            _, master_filter = FoleyService.build_master_audio_filtergraph(
                has_dialogue=has_dialogue,
                has_bgm=has_bgm,
                has_foley=has_foley,
                gains=audio_channel_gains,
            )
            cmd_mix = ["ffmpeg", "-y"]
            if has_dialogue:
                cmd_mix.extend(["-i", str(merged_dialogue_wav)])
            if has_bgm:
                cmd_mix.extend(["-stream_loop", "-1", "-i", str(music_file)])
            if has_foley:
                cmd_mix.extend(["-i", str(merged_foley_wav)])
            cmd_mix.extend([
                "-filter_complex", master_filter,
                "-map", "[aout]", "-ac", "2", "-ar", "44100", "-t", str(total_duration),
                str(mixed_master_wav),
            ])
            try:
                subprocess.run(cmd_mix, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
            except Exception as e:
                print(f"[VideoEngine] Master audio mix fallback (keeping dialogue): {e}")
                if has_dialogue:
                    mixed_master_wav = merged_dialogue_wav
                elif has_foley:
                    mixed_master_wav = merged_foley_wav
                else:
                    mixed_master_wav = None
        else:
            mixed_master_wav = None

        frame_pattern = str(frames_dir / "frame_%06d.jpg")
        is_portrait = render_config.get("aspect_ratio") == "9:16"

        def _build_full_encode_cmd(enc_profile: VideoCodecProfile) -> List[str]:
            cmd_enc = [
                "ffmpeg", "-y",
                "-framerate", str(fps),
                "-i", frame_pattern,
            ]
            if mixed_master_wav and mixed_master_wav.exists():
                cmd_enc.extend(["-i", str(mixed_master_wav)])
            else:
                cmd_enc.extend(["-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=44100"])
            cmd_enc.extend(
                cls.build_ffmpeg_export_args(
                    enc_profile,
                    final_out,
                    is_portrait=is_portrait,
                    duration_seconds=total_duration,
                )
            )
            return cmd_enc

        cmd_final = _build_full_encode_cmd(profile)
        try:
            subprocess.run(cmd_final, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        except Exception as e:
            if getattr(profile, "hardware_accel", False):
                print(f"[FrameRender] Hardware encode failed ({e}); retrying with software encoder...")
                sw_profile = profile.model_copy(update={"hardware_accel": False})
                try:
                    subprocess.run(_build_full_encode_cmd(sw_profile), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
                except Exception as sw_err:
                    print(f"[FrameRender] Software encode error: {sw_err}")
                    job.status = "failed"
                    job.error_message = f"FFmpeg video assembly failed: {str(sw_err)}"
                    _persist_jobs()
                    return job
            else:
                print(f"[FrameRender] Video assembly error: {e}")
                job.status = "failed"
                job.error_message = f"FFmpeg video assembly failed: {str(e)}"
                _persist_jobs()
                return job

        try:
            subprocess.run([
                "ffmpeg", "-y",
                "-ss", "00:00:01",
                "-i", str(final_out),
                "-vframes", "1",
                "-q:v", "2",
                str(thumb_path)
            ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        except Exception:
            pass

        job.status = "completed"
        job.progress = 100
        job.current_stage = "Masterpiece Ready!"
        job.video_url = f"/storage/renders/{job_id}.{ext}"
        job.thumbnail_url = f"/storage/renders/{job_id}_thumb.jpg" if thumb_path.exists() else None
        job.duration_seconds = round(total_duration, 1)
        _persist_jobs()

        return job

    @classmethod
    def create_render_job(cls, req: RenderVideoRequest) -> str:
        job_id = f"render_{uuid.uuid4().hex[:10]}"
        job = RenderJobStatus(
            job_id=job_id,
            status="queued",
            progress=0,
            current_stage="Job queued for processing...",
            created_at=datetime.utcnow().isoformat(),
            scenes_count=len(req.scenes)
        )
        _jobs_db[job_id] = job
        _persist_jobs()

        asyncio.create_task(cls._execute_render_pipeline(job_id, req))
        return job_id

    @classmethod
    async def _execute_render_pipeline(cls, job_id: str, req: RenderVideoRequest):
        """Asynchronous multi-stage cinematic 3D video render pipeline."""
        job = _jobs_db[job_id]
        temp_dir = RENDERS_DIR / f"temp_{job_id}"
        temp_dir.mkdir(parents=True, exist_ok=True)

        try:
            job.status = "processing"
            job.progress = 5
            job.current_stage = "Stage 1/5: Synthesizing expressive neural character voices..."
            _persist_jobs()

            width, height = (1920, 1080) if req.quality == "1080p" else (1280, 720)
            if req.aspect_ratio == "9:16":
                width, height = (1080, 1920) if req.quality == "1080p" else (720, 1280)
            fps = getattr(req, "fps", 30) or 30
            scene_clips: List[Path] = []
            total_duration = 0.0

            # Step 1: Synthesize Audio & Speech for all scenes
            for idx, scene in enumerate(req.scenes):
                job.current_stage = f"Synthesizing voiceover for Scene {idx + 1} of {len(req.scenes)}..."
                job.progress = 5 + int((idx / len(req.scenes)) * 25)
                _persist_jobs()

                audio_file = None
                if getattr(scene, "dialogue_lines", None) and len(scene.dialogue_lines) > 0:
                    line_files: List[Path] = []
                    merged_words: List[SubtitleWord] = []
                    cursor_t = 0.0
                    for l_idx, line in enumerate(scene.dialogue_lines):
                        l_file = None
                        if line.audio_url and line.audio_url.startswith("/storage/audio/"):
                            cand = STORAGE_DIR / line.audio_url.replace("/storage/", "")
                            if cand.exists():
                                l_file = cand
                        if not l_file:
                            v_id = line.voice_id or (
                                req.companion_voice_id if line.speaker == "companion"
                                else (req.narrator_voice_id if line.speaker == "narrator" else req.voice_id)
                            ) or req.voice_id
                            l_res = await TTSService.generate_speech(GenerateAudioRequest(
                                scene_index=idx * 10 + l_idx,
                                text=line.text,
                                voice_id=v_id
                            ))
                            line.audio_url = l_res.audio_url
                            line.duration_seconds = l_res.duration_seconds
                            line.subtitle_words = l_res.subtitle_words
                            l_file = STORAGE_DIR / l_res.audio_url.replace("/storage/", "")
                        line_files.append(l_file)
                        for w in (line.subtitle_words or []):
                            merged_words.append(SubtitleWord(
                                word=w.word,
                                start=w.start + cursor_t,
                                end=w.end + cursor_t,
                                score=w.score
                            ))
                        cursor_t += float(line.duration_seconds or 3.0)

                    if len(line_files) == 1:
                        audio_file = line_files[0]
                    elif len(line_files) > 1:
                        concat_txt = temp_dir / f"scene_{idx}_audlist.txt"
                        with open(concat_txt, "w", encoding="utf-8") as cf:
                            for lf in line_files:
                                cf.write(f"file '{str(lf.resolve()).replace(chr(92), '/')}'\n")
                        merged_scene_aud = temp_dir / f"scene_{idx}_merged.m4a"
                        subprocess.run([
                            "ffmpeg", "-y", "-f", "concat", "-safe", "0",
                            "-i", str(concat_txt), "-c:a", "aac", "-b:a", "192k", str(merged_scene_aud)
                        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
                        audio_file = merged_scene_aud

                    scene.duration_seconds = max(3.0, round(cursor_t, 1))
                    scene.subtitle_words = merged_words
                else:
                    nar_clean = (scene.narration_text or "").strip()
                    nar_spoken = "" if cls._is_visual_text_leak(nar_clean, scene) else nar_clean
                    if nar_spoken and scene.audio_url and scene.audio_url.startswith("/storage/audio/"):
                        audio_candidate = STORAGE_DIR / scene.audio_url.replace("/storage/", "")
                        if audio_candidate.exists():
                            audio_file = audio_candidate

                    if not audio_file and nar_spoken:
                        nar_voice = getattr(req, "narrator_voice_id", None) or "en-US-ChristopherNeural"
                        audio_res = await TTSService.generate_speech(GenerateAudioRequest(
                            scene_index=idx,
                            text=nar_spoken,
                            voice_id=nar_voice
                        ))
                        scene.audio_url = audio_res.audio_url
                        scene.duration_seconds = audio_res.duration_seconds
                        scene.subtitle_words = audio_res.subtitle_words
                        audio_file = STORAGE_DIR / audio_res.audio_url.replace("/storage/", "")
                    elif not audio_file:
                        dur_sec = float(scene.duration_seconds or 3.8)
                        scene.duration_seconds = dur_sec
                        scene.subtitle_words = []
                        audio_file = cls._write_silent_wav(temp_dir / f"scene_{idx}_silence.wav", dur_sec)

                scene._resolved_audio_path = str(audio_file)
                total_duration += float(scene.duration_seconds or 4.0)

            # Step 2: Ensure 3D Pixar Images exist for all scenes
            job.progress = 35
            job.current_stage = "Stage 2/5: Rendering 3D Pixar visuals with cinematic environments..."
            _persist_jobs()

            for idx, scene in enumerate(req.scenes):
                job.current_stage = f"Rendering 3D visual for Scene {idx + 1} of {len(req.scenes)}..."
                job.progress = 35 + int((idx / len(req.scenes)) * 25)
                _persist_jobs()

                image_file = None
                if scene.image_url and scene.image_url.startswith("/storage/images/"):
                    img_candidate = STORAGE_DIR / scene.image_url.replace("/storage/", "")
                    if img_candidate.exists():
                        image_file = img_candidate

                if not image_file:
                    story_pool = getattr(req, "story_characters", []) or ([req.character, req.companion_character] if req.character else [])
                    pool_map = {c.id: c for c in story_pool if getattr(c, "id", None)}
                    for c in story_pool:
                        if getattr(c, "name", None):
                            pool_map[c.name.lower()] = c

                    sc_hero = pool_map.get(scene.character_id) or req.character
                    sc_comp = pool_map.get(scene.companion_character_id) or req.companion_character

                    scene_char_list = [sc_hero] if sc_hero else []
                    if sc_comp and (not sc_hero or sc_comp.id != sc_hero.id):
                        scene_char_list.append(sc_comp)
                    cue_lower = (scene.visual_cue or scene.visual_prompt or "").lower()
                    for c in story_pool:
                        if c and getattr(c, "name", None):
                            c_first = c.name.lower().split()[0]
                            if c_first in cue_lower and c not in scene_char_list:
                                scene_char_list.append(c)

                    img_res = await ImageService.generate_scene_image(GenerateImageRequest(
                        scene_index=idx,
                        visual_prompt=scene.visual_prompt,
                        character_anchor=getattr(sc_hero, "anchor_prompt", None) or (req.character.anchor_prompt if req.character else None),
                        character=sc_hero,
                        companion_character=sc_comp,
                        story_characters=story_pool,
                        scene_characters=scene_char_list,
                        action=getattr(scene, "action", "walk"),
                        environment=getattr(scene, "environment", "sunny_park"),
                        visual_cue=getattr(scene, "visual_cue", None),
                        beat_tag=getattr(scene, "beat_tag", None),
                        time_of_day=getattr(scene, "time_of_day", None),
                        weather=getattr(scene, "weather", None),
                        aspect_ratio=req.aspect_ratio,
                        style_preset=getattr(req, "style_preset", "3d_pixar")
                    ))
                    scene.image_url = img_res.image_url
                    image_file = STORAGE_DIR / img_res.image_url.replace("/storage/", "")

            # Step 3: Cinematic Camera Motion, Volumetric God Rays, Particles & Subtitle Overlay
            job.progress = 60
            job.current_stage = "Stage 3/5: Animating smooth 3D camera moves, particles & lighting..."
            _persist_jobs()

            for idx, scene in enumerate(req.scenes):
                job.current_stage = f"Rendering cinematic motion for Scene {idx + 1} of {len(req.scenes)}..."
                job.progress = 60 + int((idx / len(req.scenes)) * 25)
                _persist_jobs()

                resolved_aud = getattr(scene, "_resolved_audio_path", None)
                audio_file = Path(resolved_aud) if resolved_aud else (STORAGE_DIR / scene.audio_url.replace("/storage/", ""))
                image_file = STORAGE_DIR / scene.image_url.replace("/storage/", "")

                scene_clip_path = temp_dir / f"scene_{idx:02d}.mp4"
                await asyncio.to_thread(
                    cls._render_scene_clip,
                    image_path=image_file,
                    audio_path=audio_file,
                    output_path=scene_clip_path,
                    duration=scene.duration_seconds,
                    movement=scene.camera_movement,
                    subtitle_words=scene.subtitle_words or [],
                    subtitle_style=req.subtitle_style,
                    include_subtitles=req.include_subtitles,
                    width=width,
                    height=height,
                    fps=fps,
                    scene_index=idx,
                    watermark_enabled=getattr(req, "watermark_enabled", True),
                    watermark_channel_name=getattr(req, "watermark_channel_name", "Zunivo Studio") or "Zunivo Studio",
                    watermark_handle=getattr(req, "watermark_handle", "@TheZunivoStudio") or "@TheZunivoStudio",
                    watermark_position=getattr(req, "watermark_position", "top_right") or "top_right",
                )
                scene_clips.append(scene_clip_path)

            # Step 4: Stitch Scene Clips with High-Quality FFmpeg Assembly
            job.progress = 85
            job.current_stage = "Stage 4/5: Stitching cinema timeline with smooth cross-transitions..."
            _persist_jobs()

            concat_list = temp_dir / "concat_list.txt"
            with open(concat_list, "w", encoding="utf-8") as f:
                for clip in scene_clips:
                    clip_escaped = str(clip.resolve()).replace("\\", "/")
                    f.write(f"file '{clip_escaped}'\n")

            stitched_video = temp_dir / "stitched_raw.mp4"
            cmd_concat = [
                "ffmpeg", "-y",
                "-f", "concat",
                "-safe", "0",
                "-i", str(concat_list),
                "-c:v", "libx264",
                "-preset", "fast",
                "-crf", "18",
                "-pix_fmt", "yuv420p",
                "-c:a", "aac",
                "-b:a", "192k",
                str(stitched_video)
            ]
            await asyncio.to_thread(subprocess.run, cmd_concat, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

            # Step 5: Mix Background Soundtrack with Dynamic Ducking & Master Export
            job.progress = 92
            job.current_stage = "Stage 5/5: Mastering orchestral soundtrack & final cinema export..."
            _persist_jobs()

            final_output_filename = f"{job_id}.mp4"
            final_output_path = RENDERS_DIR / final_output_filename
            thumb_filename = f"{job_id}_thumb.jpg"
            thumb_path = RENDERS_DIR / thumb_filename

            music_file = None
            if req.background_music and req.background_music != "none":
                m_candidate = MUSIC_DIR / f"{req.background_music}.wav"
                if m_candidate.exists():
                    music_file = m_candidate

            if music_file:
                # Loop background music, duck volume to 0.12 under voiceover, mix smoothly
                cmd_final = [
                    "ffmpeg", "-y",
                    "-i", str(stitched_video),
                    "-stream_loop", "-1",
                    "-i", str(music_file),
                    "-filter_complex",
                    "[1:a]volume=0.12[bgm];[0:a][bgm]amix=inputs=2:duration=first:dropout_transition=2[aout]",
                    "-map", "0:v",
                    "-map", "[aout]",
                    "-c:v", "copy",
                    "-c:a", "aac",
                    "-b:a", "192k",
                    "-movflags", "+faststart",
                    str(final_output_path)
                ]
            else:
                cmd_final = [
                    "ffmpeg", "-y",
                    "-i", str(stitched_video),
                    "-c:v", "copy",
                    "-c:a", "aac",
                    "-b:a", "192k",
                    "-movflags", "+faststart",
                    str(final_output_path)
                ]

            await asyncio.to_thread(subprocess.run, cmd_final, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

            # Generate preview thumbnail at 1.0 second
            cmd_thumb = [
                "ffmpeg", "-y",
                "-ss", "00:00:01",
                "-i", str(final_output_path),
                "-vframes", "1",
                "-q:v", "2",
                str(thumb_path)
            ]
            subprocess.run(cmd_thumb, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

            # Finalize Job
            job.status = "completed"
            job.progress = 100
            job.current_stage = "3D Animated Cartoon Masterpiece rendered successfully!"
            job.video_url = f"/storage/renders/{final_output_filename}"
            job.thumbnail_url = f"/storage/renders/{thumb_filename}"
            job.duration_seconds = round(total_duration, 1)
            _persist_jobs()

        except Exception as e:
            print(f"[VideoEngine] Error rendering job {job_id}: {e}")
            job.status = "failed"
            job.error_message = str(e)
            job.current_stage = f"Rendering error: {e}"
            _persist_jobs()

        finally:
            try:
                for p in temp_dir.glob("*"):
                    p.unlink()
                temp_dir.rmdir()
            except Exception:
                pass

    @classmethod
    def _render_scene_clip(
        cls,
        image_path: Path,
        audio_path: Path,
        output_path: Path,
        duration: float,
        movement: str,
        subtitle_words: List[SubtitleWord],
        subtitle_style: str,
        width: int,
        height: int,
        fps: int = 30,
        include_subtitles: bool = True,
        scene_index: int = 0,
        watermark_enabled: bool = True,
        watermark_channel_name: str = "Zunivo Studio",
        watermark_handle: str = "@TheZunivoStudio",
        watermark_position: str = "top_right",
    ):
        """Renders an animated scene clip with smooth ease-in-out camera dynamics, volumetric light, particles & karaoke subtitles."""
        # Load high-resolution 3D Pixar image
        raw_img = Image.open(image_path).convert("RGB")
        iw, ih = raw_img.size

        # Fit image to target aspect ratio canvas with highest quality filter
        target_ratio = width / height
        curr_ratio = iw / max(1, ih)
        if abs(curr_ratio - target_ratio) > 0.02:
            if curr_ratio > target_ratio:
                crop_w = int(ih * target_ratio)
                x0 = (iw - crop_w) // 2
                raw_img = raw_img.crop((x0, 0, x0 + crop_w, ih))
            else:
                crop_h = int(iw / target_ratio)
                y0 = (ih - crop_h) // 2
                raw_img = raw_img.crop((0, y0, iw, y0 + crop_h))

        # Base high-res image numpy buffer
        base_w, base_h = int(width * 1.25), int(height * 1.25)
        highres_img = raw_img.resize((base_w, base_h), Image.Resampling.LANCZOS)
        img_np = np.array(highres_img)

        total_frames = max(24, int(duration * fps))
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        temp_video_silent = output_path.parent / f"silent_{output_path.name}"
        out = cv2.VideoWriter(str(temp_video_silent), fourcc, float(fps), (width, height))

        # Deterministic 3D depth-layered sparkle particles
        rng = np.random.default_rng(42 + scene_index)
        num_particles = 26
        p_x = rng.uniform(0, width, num_particles)
        p_y = rng.uniform(0, height * 0.9, num_particles)
        p_r = rng.uniform(2.5, 6.5, num_particles)
        p_vy = rng.uniform(16.0, 38.0, num_particles)
        p_depth = rng.uniform(0.3, 1.0, num_particles)  # Depth sorting factor

        fade_frames = min(12, total_frames // 6)

        for frame_idx in range(total_frames):
            t_curr = frame_idx / fps
            raw_p = frame_idx / (total_frames - 1) if total_frames > 1 else 0.0
            e = _smooth_step(raw_p)

            # 1. Smooth Ease-In-Out 2.5D Camera Motion (operating on high-res buffer)
            if movement == "zoom_in":
                # Smooth slow cinematic push into character
                scale = 1.02 + 0.14 * e
                cx = base_w * 0.5
                cy = base_h * 0.46
            elif movement == "zoom_out":
                # Grand environmental reveal
                scale = 1.16 - 0.14 * e
                cx = base_w * 0.5
                cy = base_h * 0.48
            elif movement == "pan_left":
                # Smooth horizontal pan showing the breathtaking world
                scale = 1.12
                max_dx = (scale - 1.0) * base_w * 0.4
                cx = base_w * 0.5 + max_dx * (1.0 - 2.0 * e)
                cy = base_h * 0.5
            elif movement == "pan_right":
                scale = 1.12
                max_dx = (scale - 1.0) * base_w * 0.4
                cx = base_w * 0.5 - max_dx * (1.0 - 2.0 * e)
                cy = base_h * 0.5
            elif movement == "crane_up":
                scale = 1.04 + 0.06 * e
                cx = base_w * 0.5
                cy = base_h * (0.54 - 0.10 * e)
            elif movement == "push_in":
                scale = 1.03 + 0.10 * e
                cx = base_w * 0.5
                cy = base_h * 0.5 + np.sin(e * np.pi) * 6.0
            else:
                # Organic hero drift (gentle breathing camera)
                scale = 1.03 + 0.03 * np.sin(raw_p * np.pi)
                cx = base_w * 0.5 + np.sin(raw_p * 2.0 * np.pi) * 8.0
                cy = base_h * 0.5

            # Calculate crop rect from high-res buffer
            crop_w = int(width / scale)
            crop_h = int(height / scale)
            x1 = max(0, min(base_w - crop_w, int(cx - crop_w / 2)))
            y1 = max(0, min(base_h - crop_h, int(cy - crop_h / 2)))

            cropped = img_np[y1:y1 + crop_h, x1:x1 + crop_w]
            frame_rgb = cv2.resize(cropped, (width, height), interpolation=cv2.INTER_LANCZOS4)

            # 2. Cinematic Volumetric God Rays (soft diagonal shimmering light beams)
            ray_pulsate = 0.5 + 0.5 * np.sin(t_curr * 1.8 + scene_index)
            ray_alpha = 0.05 + 0.03 * ray_pulsate
            ray_overlay = np.zeros_like(frame_rgb, dtype=np.float32)
            cv2.line(
                ray_overlay,
                (int(width * 0.9), 0),
                (int(width * 0.1), height),
                (255, 235, 175),
                int(width * 0.18)
            )
            frame_rgb = np.clip(
                frame_rgb.astype(np.float32) + ray_overlay * ray_alpha, 0, 255
            ).astype(np.uint8)

            # 3. Depth-Sorted Magical Floating Particles / Sparkles
            for pi in range(num_particles):
                p_depth_factor = p_depth[pi]
                curr_py = int((p_y[pi] - p_vy[pi] * p_depth_factor * t_curr) % (height * 0.92))
                curr_px = int((p_x[pi] + np.sin(t_curr * 1.4 + pi) * (14.0 * p_depth_factor)) % width)
                pr = max(2, int(p_r[pi] * p_depth_factor))
                part_alpha = int(180 * p_depth_factor)
                cv2.circle(frame_rgb, (curr_px, curr_py), pr, (255, 250, 215), -1, lineType=cv2.LINE_AA)
                if pr > 3:
                    # Tiny sparkle core
                    cv2.circle(frame_rgb, (curr_px, curr_py), max(1, pr // 2), (255, 255, 255), -1, lineType=cv2.LINE_AA)

            # 4. Cinematic Vignette & Color Vibrance Tone Curve
            if frame_idx < fade_frames:
                alpha = (frame_idx + 1) / fade_frames
                frame_rgb = (frame_rgb * alpha).astype(np.uint8)
            elif frame_idx >= total_frames - fade_frames:
                alpha = (total_frames - frame_idx) / fade_frames
                frame_rgb = (frame_rgb * alpha).astype(np.uint8)

            # 5. Animated Cartoon Karaoke Subtitles
            if include_subtitles and subtitle_words:
                frame_rgb = cls._draw_pop_up_subtitles(
                    frame_rgb,
                    subtitle_words,
                    t_curr,
                    width,
                    height,
                    subtitle_style
                )

            # 6. Anti-Theft Channel Watermark Branding Overlay
            if watermark_enabled:
                frame_rgb = cls._draw_channel_watermark(
                    frame_rgb,
                    width,
                    height,
                    channel_name=watermark_channel_name or "Zunivo Studio",
                    handle=watermark_handle or "@TheZunivoStudio",
                    position=watermark_position or "top_right",
                    is_portrait=(height > width)
                )

            bgr_frame = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
            out.write(bgr_frame)

        out.release()

        # Mux silent video with narration audio using FFmpeg
        cmd_mux = [
            "ffmpeg", "-y",
            "-i", str(temp_video_silent),
            "-i", str(audio_path),
            "-c:v", "libx264",
            "-preset", "fast",
            "-crf", "18",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-b:a", "192k",
            str(output_path)
        ]
        subprocess.run(cmd_mux, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        try:
            temp_video_silent.unlink()
        except Exception:
            pass

    @classmethod
    def _draw_pop_up_subtitles(
        cls,
        frame_rgb: np.ndarray,
        words: List[SubtitleWord],
        t_curr: float,
        width: int,
        height: int,
        style: str
    ) -> np.ndarray:
        """Overlays dynamic pop-up styled cartoon subtitles with word-by-word highlighted typography."""
        active_idx = -1
        for idx, w in enumerate(words):
            if w.start <= t_curr <= w.end:
                active_idx = idx
                break

        if active_idx == -1:
            for idx, w in enumerate(words):
                if t_curr < w.start:
                    if idx > 0 and (t_curr - words[idx - 1].end) < 0.8:
                        active_idx = idx - 1
                    break

        if active_idx == -1 and words and t_curr <= words[-1].end + 0.5:
            active_idx = len(words) - 1

        if active_idx == -1:
            return frame_rgb

        # Group words into 3 to 5 word readable punchy phrase window
        phrase_len = 4
        phrase_start = (active_idx // phrase_len) * phrase_len
        phrase_end = min(len(words), phrase_start + phrase_len)
        phrase_words = words[phrase_start:phrase_end]

        pil_img = Image.fromarray(frame_rgb)
        draw = ImageDraw.Draw(pil_img, "RGBA")

        font_size = int(height * 0.048) if height > width else int(height * 0.055)
        try:
            font = ImageFont.truetype("arialbd.ttf", font_size)
        except Exception:
            font = ImageFont.load_default()

        tokens = []
        for i, w in enumerate(phrase_words):
            is_active = (phrase_start + i) == active_idx
            tokens.append((w.word.upper(), is_active))

        full_phrase_str = " ".join([t[0] for t in tokens])
        bbox = draw.textbbox((0, 0), full_phrase_str, font=font)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]

        pos_y = int(height * 0.88 - text_h)
        pos_x = int(width * 0.5 - text_w / 2)

        # Draw rounded dark cartoon pill badge behind phrase
        pad_x, pad_y = 26, 14
        pill_rect = [
            pos_x - pad_x,
            pos_y - pad_y,
            pos_x + text_w + pad_x,
            pos_y + text_h + pad_y
        ]
        draw.rounded_rectangle(
            pill_rect,
            radius=20,
            fill=(15, 23, 42, 215),
            outline=(245, 158, 11, 230),
            width=3
        )

        curr_x = pos_x
        for word_str, is_active in tokens:
            w_bbox = draw.textbbox((0, 0), word_str + " ", font=font)
            w_width = w_bbox[2] - w_bbox[0]

            if is_active:
                fill_color = (34, 211, 238, 255) # Bright Cyan Glow
                stroke_color = (0, 0, 0, 255)
                stroke_w = 4
            else:
                fill_color = (250, 204, 21, 245) # Vivid Cartoon Gold
                stroke_color = (0, 0, 0, 240)
                stroke_w = 3

            # Drop shadow
            draw.text((curr_x + 3, pos_y + 3), word_str, font=font, fill=(0, 0, 0, 200))

            # Main outlined cartoon text
            draw.text(
                (curr_x, pos_y),
                word_str,
                font=font,
                fill=fill_color,
                stroke_width=stroke_w,
                stroke_fill=stroke_color
            )

            curr_x += w_width

        return np.array(pil_img)

    @classmethod
    def _draw_channel_watermark(
        cls,
        frame_rgb: np.ndarray,
        width: int,
        height: int,
        channel_name: str = "Zunivo Studio",
        handle: str = "@TheZunivoStudio",
        position: str = "top_right",
        is_portrait: bool = False
    ) -> np.ndarray:
        """Overlays subtle anti-theft channel watermark badge with 40-60% opacity and safe margins."""
        pil_img = Image.fromarray(frame_rgb)
        draw = ImageDraw.Draw(pil_img, "RGBA")

        scale = width / (1080.0 if is_portrait else 1920.0)
        s = max(0.5, min(1.0, scale))

        title_size = int(14 * s)
        handle_size = int(10 * s)
        icon_size = int(18 * s)

        try:
            font_title = ImageFont.truetype("arialbd.ttf", title_size)
            font_handle = ImageFont.truetype("arial.ttf", handle_size)
        except Exception:
            font_title = ImageFont.load_default()
            font_handle = ImageFont.load_default()

        bbox_title = draw.textbbox((0, 0), channel_name, font=font_title)
        bbox_handle = draw.textbbox((0, 0), handle, font=font_handle)

        w_title = bbox_title[2] - bbox_title[0]
        w_handle = bbox_handle[2] - bbox_handle[0]
        text_w = max(w_title, w_handle)

        pad_x = int(10 * s)
        pad_y = int(6 * s)
        badge_w = pad_x * 2 + icon_size + int(8 * s) + text_w
        badge_h = pad_y * 2 + title_size + handle_size + int(3 * s)

        margin_x = int((28 if is_portrait else 32) * s)
        margin_y = int((42 if is_portrait else 24) * s)

        if position == "top_left":
            bx = margin_x
        else:
            bx = width - badge_w - margin_x
        by = margin_y

        # Subtle semi-transparent pill background (40-50% opacity)
        draw.rounded_rectangle(
            [bx, by, bx + badge_w, by + badge_h],
            radius=int(10 * s),
            fill=(10, 15, 30, 115),
            outline=(56, 189, 248, 70),
            width=max(1, int(1.5 * s))
        )

        # Compact studio icon
        ix = bx + pad_x
        iy = by + (badge_h - icon_size) // 2
        draw.rounded_rectangle(
            [ix, iy, ix + icon_size, iy + icon_size],
            radius=int(5 * s),
            fill=(239, 68, 68, 140),
            outline=(244, 114, 182, 90),
            width=1
        )
        # Play triangle inside icon
        tp = int(5 * s)
        draw.polygon(
            [
                (ix + tp + 1, iy + tp),
                (ix + icon_size - tp + 2, iy + icon_size // 2),
                (ix + tp + 1, iy + icon_size - tp)
            ],
            fill=(255, 255, 255, 180)
        )

        # Text labels with subtle opacity
        tx = ix + icon_size + int(8 * s)
        ty1 = by + pad_y - 1
        ty2 = ty1 + title_size + int(2 * s)

        # Channel Name (white at ~55% opacity)
        draw.text((tx + 1, ty1 + 1), channel_name, font=font_title, fill=(0, 0, 0, 90))
        draw.text((tx, ty1), channel_name, font=font_title, fill=(255, 255, 255, 140))

        # Handle (cyan at ~50% opacity)
        draw.text((tx + 1, ty2 + 1), handle, font=font_handle, fill=(0, 0, 0, 70))
        draw.text((tx, ty2), handle, font=font_handle, fill=(56, 189, 248, 130))

        return np.array(pil_img)

    # -------------------------------------------------------------
    # Module 32: Advanced Video Export & Multi-Codec Engine
    # -------------------------------------------------------------

    @classmethod
    def probe_ffmpeg_encoders(cls, verify_hw: bool = False) -> Dict[str, bool]:
        """Probes installed FFmpeg video encoders once cleanly, optionally testing GPU NVENC hardware."""
        global _ENCODER_CAPS_CACHE
        if _ENCODER_CAPS_CACHE is None:
            caps = {
                "libx264": False,
                "libx265": False,
                "libvpx-vp9": False,
                "libsvtav1": False,
                "libaom-av1": False,
                "prores_ks": False,
                "h264_nvenc": False,
                "hevc_nvenc": False,
                "av1_nvenc": False,
            }
            try:
                res = subprocess.run(
                    ["ffmpeg", "-hide_banner", "-encoders"],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                txt = res.stdout or ""
                for key in list(caps.keys()):
                    caps[key] = key in txt
            except Exception:
                caps["libx264"] = True
            _ENCODER_CAPS_CACHE = caps

        out = dict(_ENCODER_CAPS_CACHE)
        if verify_hw:
            for hw_enc in ("h264_nvenc", "hevc_nvenc", "av1_nvenc"):
                if hw_enc in _HW_VERIFIED_CACHE:
                    out[hw_enc] = _HW_VERIFIED_CACHE[hw_enc]
                elif out.get(hw_enc):
                    try:
                        probe = subprocess.run(
                            [
                                "ffmpeg", "-hide_banner", "-v", "error",
                                "-f", "lavfi", "-i", "color=black:s=64x64:d=0.04",
                                "-frames:v", "1", "-c:v", hw_enc, "-f", "null", "-",
                            ],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            timeout=4,
                        )
                        ok = probe.returncode == 0
                    except Exception:
                        ok = False
                    _HW_VERIFIED_CACHE[hw_enc] = ok
                    out[hw_enc] = ok
        return out

    @classmethod
    def build_ffmpeg_export_args(
        cls,
        profile: VideoCodecProfile,
        out_path: Path,
        is_portrait: bool = False,
        duration_seconds: Optional[float] = None,
    ) -> List[str]:
        """
        Builds production-grade FFmpeg encoding parameters for MP4 (H.264/H.265/AV1),
        WebM (VP9/AV1), and Apple ProRes 422 with optional GPU NVENC verification & software fallback.
        """
        args: List[str] = []
        caps = cls.probe_ffmpeg_encoders(verify_hw=bool(getattr(profile, "hardware_accel", False)))
        use_hw = bool(getattr(profile, "hardware_accel", False))

        # Resolution scaling (swap width/height cleanly in 9:16 portrait mode)
        res_map_land = {
            "720p": "1280:720",
            "1080p": "1920:1080",
            "1440p": "2560:1440",
            "4k": "3840:2160",
        }
        res_map_port = {
            "720p": "720:1280",
            "1080p": "1080:1920",
            "1440p": "1440:2560",
            "4k": "2160:3840",
        }
        target_res = (res_map_port if is_portrait else res_map_land).get(profile.resolution, "1920:1080")
        scale_filter = f"scale={target_res}:force_original_aspect_ratio=decrease,pad={target_res}:(ow-iw)/2:(oh-ih)/2"
        args.extend(["-vf", scale_filter])

        # Video Codec
        if profile.codec == "h264":
            if use_hw and caps.get("h264_nvenc"):
                args.extend(["-c:v", "h264_nvenc", "-preset", "p4", "-pix_fmt", "yuv420p"])
                if profile.bitrate_mode == "cbr":
                    br = f"{int(profile.video_bitrate_mbps * 1000)}k"
                    args.extend(["-b:v", br, "-maxrate", br, "-bufsize", f"{int(profile.video_bitrate_mbps * 2000)}k"])
                else:
                    args.extend(["-cq", str(profile.crf)])
            else:
                args.extend(["-c:v", "libx264", "-preset", "medium", "-pix_fmt", "yuv420p"])
                if profile.bitrate_mode == "cbr":
                    br = f"{int(profile.video_bitrate_mbps * 1000)}k"
                    args.extend(["-b:v", br, "-maxrate", br, "-bufsize", f"{int(profile.video_bitrate_mbps * 2000)}k"])
                else:
                    args.extend(["-crf", str(profile.crf)])
            if profile.container != "webm":
                args.extend(["-movflags", "+faststart"])

        elif profile.codec == "hevc":
            if use_hw and caps.get("hevc_nvenc"):
                args.extend(["-c:v", "hevc_nvenc", "-preset", "p4", "-pix_fmt", "yuv420p"])
                if profile.bitrate_mode == "cbr":
                    br = f"{int(profile.video_bitrate_mbps * 1000)}k"
                    args.extend(["-b:v", br, "-maxrate", br, "-bufsize", f"{int(profile.video_bitrate_mbps * 2000)}k"])
                else:
                    args.extend(["-cq", str(max(18, profile.crf + 4))])
            else:
                args.extend(["-c:v", "libx265", "-preset", "medium", "-pix_fmt", "yuv420p10le"])
                if profile.bitrate_mode == "cbr":
                    br = f"{int(profile.video_bitrate_mbps * 1000)}k"
                    args.extend(["-b:v", br, "-maxrate", br, "-bufsize", f"{int(profile.video_bitrate_mbps * 2000)}k"])
                else:
                    args.extend(["-crf", str(max(18, profile.crf + 4))])
            args.extend(["-tag:v", "hvc1", "-movflags", "+faststart"])

        elif profile.codec == "vp9":
            args.extend(["-c:v", "libvpx-vp9", "-pix_fmt", "yuv420p"])
            if profile.bitrate_mode == "cbr":
                br = f"{int(profile.video_bitrate_mbps * 1000)}k"
                args.extend(["-b:v", br, "-minrate", br, "-maxrate", br])
            else:
                args.extend(["-b:v", "0", "-crf", str(max(20, profile.crf + 8))])

        elif profile.codec == "av1":
            if use_hw and caps.get("av1_nvenc"):
                args.extend(["-c:v", "av1_nvenc", "-preset", "p4", "-pix_fmt", "yuv420p", "-cq", str(max(20, profile.crf + 6))])
            elif caps.get("libsvtav1", True):
                args.extend(["-c:v", "libsvtav1", "-preset", "6", "-pix_fmt", "yuv420p10le", "-crf", str(max(20, profile.crf + 6))])
            else:
                args.extend(["-c:v", "libaom-av1", "-cpu-used", "6", "-pix_fmt", "yuv420p", "-crf", str(max(22, profile.crf + 8)), "-b:v", "0"])
            if profile.container != "webm":
                args.extend(["-movflags", "+faststart"])

        elif profile.codec == "prores422":
            args.extend(["-c:v", "prores_ks", "-profile:v", "2", "-vendor", "apl0", "-pix_fmt", "yuv422p10le"])

        # Audio Codec
        if profile.audio_codec == "aac":
            args.extend(["-c:a", "aac", "-b:a", f"{profile.audio_bitrate_kbps}k"])
        elif profile.audio_codec == "opus":
            args.extend(["-c:a", "libopus", "-b:a", f"{profile.audio_bitrate_kbps}k"])
        elif profile.audio_codec == "pcm":
            args.extend(["-c:a", "pcm_s16le"])

        args.extend(["-r", str(profile.fps)])
        if duration_seconds is not None and duration_seconds > 0:
            args.extend(["-t", f"{duration_seconds:.3f}"])
        args.append(str(out_path))
        return args

    @staticmethod
    def compute_file_sha256(path: Path) -> str:
        """Module 32: Generates SHA-256 checksum for video file verification."""
        import hashlib
        h = hashlib.sha256()
        with open(path, "rb") as f:
            while chunk := f.read(65536):
                h.update(chunk)
        return h.hexdigest()

    @classmethod
    def verify_video_stream(cls, video_path: Path) -> VideoStreamVerification:
        """
        Module 32: Frame-by-frame and stream integrity validation via ffprobe.
        """
        if not video_path.exists() or video_path.stat().st_size < 1024:
            return VideoStreamVerification(
                is_valid=False,
                format_name="",
                codec_name="",
                width=0,
                height=0,
                duration_seconds=0.0,
                frame_count=0,
                sha256_checksum="",
                error_message="Video file is missing or empty"
            )

        checksum = cls.compute_file_sha256(video_path)
        try:
            cmd = [
                "ffprobe", "-v", "error",
                "-select_streams", "v:0",
                "-show_entries", "stream=width,height,codec_name,nb_frames,duration",
                "-show_entries", "format=format_name,duration",
                "-of", "json",
                str(video_path)
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, check=True)
            data = json.loads(res.stdout)
            streams = data.get("streams", [])
            fmt = data.get("format", {})

            if not streams:
                return VideoStreamVerification(
                    is_valid=False,
                    format_name=fmt.get("format_name", ""),
                    codec_name="",
                    width=0,
                    height=0,
                    duration_seconds=0.0,
                    frame_count=0,
                    sha256_checksum=checksum,
                    error_message="No video stream detected"
                )

            s0 = streams[0]
            width = int(s0.get("width", 0))
            height = int(s0.get("height", 0))
            codec = str(s0.get("codec_name", ""))
            dur = float(s0.get("duration") or fmt.get("duration") or 0.0)
            nb_frames = int(s0.get("nb_frames") or 0)

            return VideoStreamVerification(
                is_valid=True,
                format_name=fmt.get("format_name", ""),
                codec_name=codec,
                width=width,
                height=height,
                duration_seconds=dur,
                frame_count=nb_frames,
                sha256_checksum=checksum
            )
        except Exception as e:
            return VideoStreamVerification(
                is_valid=False,
                format_name="",
                codec_name="",
                width=0,
                height=0,
                duration_seconds=0.0,
                frame_count=0,
                sha256_checksum=checksum,
                error_message=str(e)
            )

    @staticmethod
    def verify_frame_sequence(frames_dir: Path, expected_count: int) -> Tuple[bool, List[int]]:
        """
        Module 32: Detects missing frame gaps for checkpointed render recovery.
        """
        missing: List[int] = []
        for i in range(expected_count):
            fpath = frames_dir / f"frame_{i:06d}.jpg"
            if not fpath.exists() or fpath.stat().st_size < 100:
                missing.append(i)
        return (len(missing) == 0, missing)

    # =========================================================================
    # Module 41: Multi-Track Subtitle Exporter (SubRip .srt and WebVTT .vtt)
    # =========================================================================

    @staticmethod
    def _format_srt_timestamp(seconds: float) -> str:
        ms = int(round((seconds - int(seconds)) * 1000))
        total_sec = int(seconds)
        s = total_sec % 60
        m = (total_sec // 60) % 60
        h = total_sec // 3600
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

    @staticmethod
    def _format_vtt_timestamp(seconds: float) -> str:
        ms = int(round((seconds - int(seconds)) * 1000))
        total_sec = int(seconds)
        s = total_sec % 60
        m = (total_sec // 60) % 60
        h = total_sec // 3600
        return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"

    @classmethod
    def export_srt(cls, scenes: List[Scene], language: str = "en") -> str:
        """
        Module 41: Generates compliant SubRip (.srt) subtitle track with precise timing.
        """
        lines: List[str] = []
        track_idx = 1
        current_time = 0.0

        for scene in scenes:
            dur = getattr(scene, "duration_seconds", 5.0) or 5.0
            dialogues = getattr(scene, "dialogue_lines", []) or []

            if dialogues:
                step_dur = dur / len(dialogues)
                for d in dialogues:
                    start_s = current_time
                    end_s = current_time + step_dur
                    speaker_label = f"[{d.speaker}]: " if getattr(d, "speaker", None) else ""
                    lines.append(f"{track_idx}")
                    lines.append(f"{cls._format_srt_timestamp(start_s)} --> {cls._format_srt_timestamp(end_s)}")
                    lines.append(f"{speaker_label}{d.text}")
                    lines.append("")
                    track_idx += 1
                    current_time += step_dur
            else:
                text = (scene.narration_text or "").strip()
                vis_norm = f"{getattr(scene, 'visual_cue', None) or ''} {getattr(scene, 'visual_prompt', None) or ''}".lower()
                if text and not (len(text) > 15 and text.lower() in vis_norm):
                    start_s = current_time
                    end_s = current_time + dur
                    lines.append(f"{track_idx}")
                    lines.append(f"{cls._format_srt_timestamp(start_s)} --> {cls._format_srt_timestamp(end_s)}")
                    lines.append(text)
                    lines.append("")
                    track_idx += 1
                current_time += dur

        return "\n".join(lines)

    @classmethod
    def export_vtt(cls, scenes: List[Scene], language: str = "en") -> str:
        """
        Module 41: Generates compliant WebVTT (.vtt) subtitle track with speaker voice cues.
        """
        lines: List[str] = ["WEBVTT", ""]
        current_time = 0.0

        for scene in scenes:
            dur = getattr(scene, "duration_seconds", 5.0) or 5.0
            dialogues = getattr(scene, "dialogue_lines", []) or []

            if dialogues:
                step_dur = dur / len(dialogues)
                for d in dialogues:
                    start_s = current_time
                    end_s = current_time + step_dur
                    voice_cue = f"<v {d.speaker}>" if getattr(d, "speaker", None) else ""
                    lines.append(f"{cls._format_vtt_timestamp(start_s)} --> {cls._format_vtt_timestamp(end_s)}")
                    lines.append(f"{voice_cue}{d.text}")
                    lines.append("")
                    current_time += step_dur
            else:
                text = (scene.narration_text or "").strip()
                vis_norm = f"{getattr(scene, 'visual_cue', None) or ''} {getattr(scene, 'visual_prompt', None) or ''}".lower()
                if text and not (len(text) > 15 and text.lower() in vis_norm):
                    start_s = current_time
                    end_s = current_time + dur
                    lines.append(f"{cls._format_vtt_timestamp(start_s)} --> {cls._format_vtt_timestamp(end_s)}")
                    lines.append(text)
                    lines.append("")
                current_time += dur

        return "\n".join(lines)

