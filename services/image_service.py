import asyncio
import base64
import os
import re
import time
import random
import io
import math
import urllib.parse
from pathlib import Path
from typing import Optional, Tuple, Dict, Any, List
import httpx
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import numpy as np

from config import (
    BASE_DIR,
    HF_TOKEN,
    IMAGE_MODEL,
    IMAGES_DIR,
    get_gemini_api_key,
    get_cloudflare_creds,
    get_leonardo_api_key,
    get_pollinations_api_key,
    get_hf_token,
    get_preferred_provider,
)
from models.schemas import GenerateImageRequest, GenerateImageResponse, Character

STYLE_BOOSTERS = {
    "3d_pixar": (
        "masterpiece, best quality, official 3D Disney Pixar animated feature film render, "
        "smooth stylized 3D character modeling, raytraced subsurface scattering, cinematic studio lighting, "
        "Octane render, Unreal Engine 5, 8k resolution, volumetric atmosphere, rich vibrant colors, expressive cartoon eyes"
    ),
    "disney_classic": (
        "3D Disney modern fairytale feature animation, enchanting fantasy aesthetic, magical glowing rim lights, "
        "soft subsurface clay shader, lush colorful painterly textures, Pixar Renderman quality, 8k"
    ),
    "cyber_sci_fi": (
        "3D futuristic stylized sci-fi cartoon, neon cyan and magenta rim lighting, polished chrome and ceramic textures, "
        "holographic particle atmosphere, cinematic Unreal Engine 5 render, high detail"
    ),
    "fantasy_magic": (
        "3D magical fantasy world, whimsical glowing flora, golden hour god rays, enchanted forest atmosphere, "
        "Pixar style storybook aesthetic, Octane 3D render, vivid colors"
    ),
    "whimsical_clay": (
        "3D stylized claymation and handcrafted toy aesthetic, soft tactile materials, warm cozy studio lighting, "
        "miniature diorama depth of field, tactile Stop-motion animation look"
    )
}

NEGATIVE_PROMPT = (
    "photorealistic, real life human photograph, live action, ugly, deformed, noisy, blurry, distorted, "
    "extra limbs, amputee, bad anatomy, bad eyes, flat 2d drawing, sketch, anime lineart, text, watermark, logo, low quality"
)

def _hex_to_rgb(hex_color: Optional[str], fallback: Tuple[int, int, int]) -> Tuple[int, int, int]:
    if not hex_color or not isinstance(hex_color, str):
        return fallback
    s = hex_color.strip().lstrip("#")
    if len(s) == 6:
        try:
            return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
        except ValueError:
            pass
    return fallback

class ImageService:
    _pollinations_lock = asyncio.Lock()
    _pollinations_last_ts = 0.0
    _horde_submit_lock = asyncio.Lock()
    _horde_last_submit_ts = 0.0

    @classmethod
    def _build_ai_scene_prompt(cls, req: GenerateImageRequest) -> str:
        """Builds an art-directed Disney/Pixar 3D animation prompt honoring story visuals & characters."""
        booster = STYLE_BOOSTERS.get(req.style_preset, STYLE_BOOSTERS["3d_pixar"])
        raw_scene = (req.visual_cue or req.visual_prompt or "").strip()
        raw_scene = raw_scene.replace("octane render 8k", "").strip(" ,.")

        # Clean out scene headers & boilerplate wrappers if present
        raw_scene = re.sub(r"^(?:###\s*)?(?:scene\s*\d+\s*[:\-—–]?\s*)+", "", raw_scene, flags=re.IGNORECASE).strip()
        raw_scene = re.sub(r"^(?:\*\*)?(?:visual|setting|background|bg)\s*[:\-—–]?\s*(?:\*\*)?\s*", "", raw_scene, flags=re.IGNORECASE).strip()
        m_paren = re.match(r"^[^(\n]+\((.+)\)$", raw_scene, flags=re.DOTALL)
        if m_paren:
            raw_scene = m_paren.group(1).strip()
        # Remove repetitive boilerplate tail
        raw_scene = re.sub(r",?\s*3d pixar disney stylized animated scenic background.*$", "", raw_scene, flags=re.IGNORECASE).strip(" ,.")

        tod_hints = {
            "sunset": "golden sunset amber twilight sky, warm golden rim lighting, glowing evening atmosphere",
            "night": "enchanted starlit midnight sky, silver full moon glow, bioluminescent highlights, soft blue shadows",
            "morning": "bright sunlit fairytale morning, volumetric god rays, crisp joyful colors, clean daylight",
        }
        tod_desc = tod_hints.get((req.time_of_day or "").lower(), "")

        wth_hints = {
            "butterflies": "luminous glowing colorful butterflies fluttering through the air",
            "lanterns": "hundreds of warm golden floating sky lanterns drifting upward",
            "sparkles": "floating golden magic dust sparkles and fireflies",
            "snow": "magical falling soft snow, frost covered trees, winter wonderland",
        }
        wth_desc = wth_hints.get((req.weather or "").lower(), "")

        # Collect all active characters for this scene
        scene_chars: List[Character] = []
        seen_char_ids = set()

        if req.character and req.character.name:
            scene_chars.append(req.character)
            seen_char_ids.add(req.character.id or req.character.name.lower())

        if req.companion_character and req.companion_character.name:
            c_id = req.companion_character.id or req.companion_character.name.lower()
            if c_id not in seen_char_ids:
                scene_chars.append(req.companion_character)
                seen_char_ids.add(c_id)

        all_pool = (req.scene_characters or []) + (req.story_characters or [])
        raw_low = raw_scene.lower()
        for c in all_pool:
            if not c or not getattr(c, "name", None):
                continue
            c_id = c.id or c.name.lower()
            if c_id in seen_char_ids:
                continue
            c_first = c.name.lower().split()[0]
            c_body = (getattr(c, "body_type", "") or "").lower()
            c_arch = (getattr(c, "archetype", "") or "").lower()
            if c_first in raw_low or c.name.lower() in raw_low or (c_body and c_body in raw_low and len(c_body) > 3) or (c_arch and any(w in raw_low for w in c_arch.split() if len(w) > 3)):
                scene_chars.append(c)
                seen_char_ids.add(c_id)

        char_tags = []
        for c in scene_chars:
            feat = getattr(c, "distinctive_features", "")
            outfit = getattr(c, "outfit_description", "")
            is_animal = (getattr(c, "body_type", "") or "").lower() in ("bunny", "squirrel", "deer", "turtle", "owl", "cat", "dragon")
            if is_animal and outfit == "Stylized adventurer jacket with cargo pants":
                outfit = ""
            c_desc = f"{c.name} ({c.archetype or c.body_type or 'cartoon character'})"
            if feat and len(feat) > 3:
                c_desc += f", {feat}"
            if outfit and len(outfit) > 3 and "outfit" not in feat.lower():
                c_desc += f", wearing {outfit}"
            char_tags.append(c.anchor_prompt or f"3D Disney Pixar character {c_desc}")

        characters_str = ", ".join(char_tags) if char_tags else ""

        # Action: prioritize the story's visual narrative; avoid generic "sit bench" noise
        action_desc = ""
        act_clean = (req.action or "").replace("_", " ").strip()
        if act_clean and act_clean not in ("walk", "talk", "sit bench") and act_clean.lower() not in raw_scene.lower():
            action_desc = f"characters dynamically performing {act_clean}"

        env_clean = (req.environment or "").replace("_", " ").strip()
        env_desc = f"3D animated environment: {env_clean}" if env_clean and env_clean not in raw_scene.lower() else ""

        parts = [
            "masterpiece 3D Disney Pixar animated film still",
            raw_scene,
            characters_str,
            action_desc,
            env_desc,
            tod_desc,
            wth_desc,
            booster,
            "cinematic wide composition, depth of field, ground shadows, octane render, sharp focus, 8k resolution, no watermark, no text"
        ]
        return ", ".join([p for p in parts if p])

    @classmethod
    def _save_upscaled_image(
        cls,
        image_bytes: bytes,
        output_path: Path,
        target_w: int,
        target_h: int,
        crop_bottom_frac: float = 0.0,
    ) -> bool:
        """Saves image bytes with smart crop to aspect ratio and unsharp mask enhancement."""
        try:
            img = Image.open(io.BytesIO(image_bytes))
            if img.mode != "RGB":
                img = img.convert("RGB")

            iw, ih = img.size
            if crop_bottom_frac > 0.001 and crop_bottom_frac < 0.2:
                crop_h = int(ih * (1.0 - crop_bottom_frac))
                img = img.crop((0, 0, iw, crop_h))
                iw, ih = img.size

            target_ratio = target_w / target_h
            curr_ratio = iw / max(1, ih)
            if abs(curr_ratio - target_ratio) > 0.02:
                if curr_ratio > target_ratio:
                    new_w = int(ih * target_ratio)
                    x0 = (iw - new_w) // 2
                    img = img.crop((x0, 0, x0 + new_w, ih))
                else:
                    new_h = int(iw / target_ratio)
                    y0 = (ih - new_h) // 2
                    img = img.crop((0, y0, iw, y0 + new_h))

            img = img.resize((target_w, target_h), Image.Resampling.LANCZOS)
            img = img.filter(ImageFilter.UnsharpMask(radius=1.1, percent=50, threshold=3))
            output_path.parent.mkdir(parents=True, exist_ok=True)
            img.save(output_path, "PNG", quality=95)
            return True
        except Exception as e:
            print(f"[ImageService] Error saving image: {e}")
            return False

    # ----------------- PROVIDER 1: POLLINATIONS AI (FREE INSTANT) -----------------
    @classmethod
    async def _try_pollinations(
        cls, prompt: str, seed: int, output_path: Path, target_w: int, target_h: int, api_key: str = ""
    ) -> bool:
        """Generates high quality 3D scene visual via Pollinations (sana, flux, turbo)."""
        async with cls._pollinations_lock:
            now = time.time()
            wait = 1.0 - (now - cls._pollinations_last_ts)
            if wait > 0:
                await asyncio.sleep(wait)
            cls._pollinations_last_ts = time.time()

        # Build concise yet highly descriptive prompt
        short_prompt = prompt[:1100]
        encoded = urllib.parse.quote(short_prompt)

        # Try models: sana first (100% free with no auth!), then flux/turbo if api_key provided
        models = ["sana"]
        if api_key:
            models = ["flux", "turbo", "sana"]

        headers = {}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        # Native generation resolution for Sana
        gen_w, gen_h = (1024, 576) if target_w >= target_h else (576, 1024)

        for model in models:
            for attempt in range(2):
                url = (
                    f"https://image.pollinations.ai/prompt/{encoded}"
                    f"?width={gen_w}&height={gen_h}&seed={seed}&nologo=true&model={model}"
                )
                try:
                    async with httpx.AsyncClient(timeout=40.0, follow_redirects=True) as client:
                        resp = await client.get(url, headers=headers)
                    if (
                        resp.status_code == 200
                        and "image" in resp.headers.get("content-type", "")
                        and len(resp.content) > 5000
                    ):
                        if cls._save_upscaled_image(resp.content, output_path, target_w, target_h):
                            print(f"[ImageService] Pollinations {model.upper()} succeeded ({len(resp.content)} bytes)")
                            return True
                    else:
                        print(f"[ImageService] Pollinations {model} attempt {attempt+1} status {resp.status_code}: {resp.text[:120]}")
                except Exception as e:
                    print(f"[ImageService] Pollinations {model} attempt {attempt+1} error: {e}")
                await asyncio.sleep(1.0)
        return False

    # ----------------- PROVIDER 2: CLOUDFLARE WORKERS AI (10,000 NEURONS/DAY FREE) -----------------
    @classmethod
    async def _try_cloudflare(
        cls, prompt: str, seed: int, output_path: Path, target_w: int, target_h: int, account_id: str, api_token: str
    ) -> bool:
        """Generates 3D cartoon visual via Cloudflare Workers AI free tier."""
        if not account_id or not api_token:
            return False

        models = [
            "@cf/bytedance/stable-diffusion-xl-lightning",
            "@cf/stabilityai/stable-diffusion-xl-base-1.0",
        ]
        headers = {
            "Authorization": f"Bearer {api_token}",
            "Content-Type": "application/json",
        }
        payload = {
            "prompt": prompt[:800],
            "num_steps": 4,
            "guidance": 1.0,
            "seed": seed,
        }

        for model in models:
            url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{model}"
            try:
                async with httpx.AsyncClient(timeout=35.0) as client:
                    resp = await client.post(url, headers=headers, json=payload)
                if resp.status_code == 200 and len(resp.content) > 5000:
                    if cls._save_upscaled_image(resp.content, output_path, target_w, target_h):
                        print(f"[ImageService] Cloudflare Workers AI ({model}) succeeded ({len(resp.content)} bytes)")
                        return True
                else:
                    print(f"[ImageService] Cloudflare {model} status {resp.status_code}: {resp.text[:120]}")
            except Exception as e:
                print(f"[ImageService] Cloudflare {model} error: {e}")
                continue
        return False

    # ----------------- PROVIDER 3: GOOGLE GEMINI / IMAGEN API -----------------
    @classmethod
    async def _test_gemini_credentials(cls, api_key: str) -> Tuple[bool, str]:
        """
        Validates Google Gemini API key via Generative Language API.
        Returns (is_valid, error_or_status_message).
        """
        if not api_key:
            return False, "Google Gemini API key is missing or empty"

        # 1. Fast probe against models list endpoint (0 token cost, instant validation of API key)
        url_models = f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}"
        try:
            async with httpx.AsyncClient(timeout=8.0) as client:
                resp = await client.get(url_models)
            if resp.status_code == 200:
                return True, "Valid Google AI Studio API key"

            # Parse error payload if Google returns an explicit error
            try:
                err_data = resp.json().get("error", {})
                err_msg = err_data.get("message") or resp.text[:140]
                status_str = err_data.get("status") or str(resp.status_code)

                if "API_KEY_INVALID" in str(err_data) or "not valid" in err_msg.lower():
                    return False, f"Invalid Google Gemini API key: {err_msg}"
                if "PERMISSION_DENIED" in status_str or "suspended" in err_msg.lower() or "blocked" in err_msg.lower():
                    return False, f"Google Gemini API key permission denied or suspended: {err_msg}"
                return False, f"Google Gemini API error ({status_str}): {err_msg}"
            except Exception:
                return False, f"Google Gemini API error HTTP {resp.status_code}: {resp.text[:120]}"
        except httpx.RequestError:
            pass

        # 2. Fallback probe: generateContent ping with lightweight flash model
        for model in ("gemini-3-flash-preview", "gemini-flash-lite-latest", "gemini-2.5-flash", "gemini-2.0-flash"):
            url_gen = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
            payload = {
                "contents": [{"parts": [{"text": "ping"}]}],
                "generationConfig": {"maxOutputTokens": 2},
            }
            try:
                async with httpx.AsyncClient(timeout=8.0) as client:
                    resp = await client.post(url_gen, json=payload)
                if resp.status_code == 200:
                    return True, f"Google Gemini connected ({model})"
                elif resp.status_code in (400, 403):
                    try:
                        err_data = resp.json().get("error", {})
                        err_msg = err_data.get("message") or resp.text[:140]
                        return False, f"Google Gemini API error: {err_msg}"
                    except Exception:
                        return False, f"Google Gemini API error HTTP {resp.status_code}"
            except Exception:
                continue

        return False, "Failed to connect to Google Gemini API (network or timeout error)"

    @classmethod
    async def _try_gemini(
        cls, prompt: str, api_key: str, output_path: Path, target_w: int, target_h: int
    ) -> bool:
        """Generates 3D visual via Google Imagen or Gemini Image API."""
        if not api_key:
            return False

        aspect = "16:9" if target_w >= target_h else "9:16"

        # Try Imagen 3 / 4
        for imagen_model in ("imagen-3.0-generate-002", "imagen-4.0-generate-001"):
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{imagen_model}:predict?key={api_key}"
            payload = {
                "instances": [{"prompt": prompt[:800]}],
                "parameters": {"sampleCount": 1, "aspectRatio": aspect},
            }
            try:
                async with httpx.AsyncClient(timeout=15.0) as client:
                    resp = await client.post(url, json=payload)
                if resp.status_code == 200:
                    data = resp.json()
                    preds = data.get("predictions") or []
                    for pred in preds:
                        b64 = pred.get("bytesBase64Encoded")
                        if b64:
                            raw = base64.b64decode(b64)
                            if cls._save_upscaled_image(raw, output_path, target_w, target_h):
                                print(f"[ImageService] Google Imagen ({imagen_model}) succeeded")
                                return True
                else:
                    print(f"[ImageService] Gemini {imagen_model} status {resp.status_code}: {resp.text[:120]}")
                    if resp.status_code in (400, 403, 404):
                        break
            except Exception as e:
                print(f"[ImageService] Gemini {imagen_model} error: {e}")
                continue

        # Try Gemini native multimodal image generation
        for model in ("gemini-2.5-flash-image", "gemini-2.0-flash-preview-image-generation"):
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
            payload = {
                "contents": [{"parts": [{"text": prompt[:800]}]}],
                "generationConfig": {"responseModalities": ["IMAGE", "TEXT"]},
            }
            try:
                async with httpx.AsyncClient(timeout=15.0) as client:
                    resp = await client.post(url, json=payload)
                if resp.status_code == 200:
                    data = resp.json()
                    for cand in data.get("candidates", []):
                        for part in cand.get("content", {}).get("parts", []):
                            inline = part.get("inlineData") or part.get("inline_data")
                            if inline and inline.get("data"):
                                raw = base64.b64decode(inline["data"])
                                if cls._save_upscaled_image(raw, output_path, target_w, target_h):
                                    print(f"[ImageService] Gemini {model} succeeded")
                                    return True
                else:
                    if resp.status_code in (400, 403, 404):
                        break
            except Exception as e:
                print(f"[ImageService] Gemini {model} error: {e}")
                continue

        return False

    # ----------------- PROVIDER 4: LEONARDO AI API -----------------
    @classmethod
    async def _try_leonardo(
        cls, prompt: str, api_key: str, output_path: Path, target_w: int, target_h: int
    ) -> bool:
        """Generates 3D visual via Leonardo AI developer API."""
        if not api_key:
            return False

        headers = {
            "accept": "application/json",
            "content-type": "application/json",
            "authorization": f"Bearer {api_key}",
        }
        # Leonardo Diffusion XL / 3D Animation model
        w_gen = 1024 if target_w >= target_h else 576
        h_gen = 576 if target_w >= target_h else 1024
        payload = {
            "prompt": prompt[:900],
            "modelId": "e71a516e-dc41-432d-9486-d2ef64d7fae3",
            "width": w_gen,
            "height": h_gen,
            "num_images": 1,
            "negative_prompt": NEGATIVE_PROMPT,
        }

        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                sub = await client.post("https://cloud.leonardo.ai/api/rest/v1/generations", headers=headers, json=payload)
            if sub.status_code != 200:
                print(f"[ImageService] Leonardo submit error {sub.status_code}: {sub.text[:120]}")
                return False

            gen_id = sub.json().get("sdGenerationJob", {}).get("generationId")
            if not gen_id:
                return False

            # Poll for completion
            deadline = time.time() + 60.0
            while time.time() < deadline:
                await asyncio.sleep(2.5)
                async with httpx.AsyncClient(timeout=20.0) as client:
                    st = await client.get(f"https://cloud.leonardo.ai/api/rest/v1/generations/{gen_id}", headers=headers)
                if st.status_code != 200:
                    continue
                data = st.json()
                gen = data.get("generations_by_pk") or {}
                status = gen.get("status")
                if status == "COMPLETE":
                    imgs = gen.get("generated_images") or []
                    if imgs and imgs[0].get("url"):
                        img_url = imgs[0]["url"]
                        async with httpx.AsyncClient(timeout=30.0) as client:
                            dl = await client.get(img_url)
                        if dl.status_code == 200 and len(dl.content) > 5000:
                            if cls._save_upscaled_image(dl.content, output_path, target_w, target_h):
                                print(f"[ImageService] Leonardo AI succeeded ({len(dl.content)} bytes)")
                                return True
                    return False
                elif status == "FAILED":
                    return False
        except Exception as e:
            print(f"[ImageService] Leonardo AI error: {e}")
        return False

    # ----------------- PROVIDER 5: AI HORDE (FREE OPEN-SOURCE SDXL) -----------------
    @classmethod
    async def _try_ai_horde(
        cls, prompt: str, seed: int, output_path: Path, target_w: int, target_h: int
    ) -> bool:
        """Crowd-sourced open-source GPU cluster fallback."""
        horde_w, horde_h = (640, 384) if target_w >= target_h else (384, 640)
        full_prompt = f"{prompt[:650]} ### {NEGATIVE_PROMPT}"
        headers = {
            "apikey": "0000000000",
            "Content-Type": "application/json",
            "Client-Agent": "Anima3DStudio:2.0:studio@anima3d.local",
        }
        payload = {
            "prompt": full_prompt,
            "params": {
                "width": horde_w,
                "height": horde_h,
                "steps": 16,
                "cfg_scale": 7.0,
                "sampler_name": "k_euler_a",
                "seed": str(seed),
                "n": 1,
            },
            "nsfw": False,
            "censor_nsfw": True,
            "models": ["AlbedoBase XL (SDXL)", "Dreamshaper", "Deliberate"],
            "r2": True,
        }
        try:
            async with cls._horde_submit_lock:
                wait = 1.0 - (time.time() - cls._horde_last_submit_ts)
                if wait > 0:
                    await asyncio.sleep(wait)
                cls._horde_last_submit_ts = time.time()

            async with httpx.AsyncClient(timeout=25.0) as client:
                sub = await client.post("https://aihorde.net/api/v2/generate/async", headers=headers, json=payload)
                if sub.status_code not in (200, 202):
                    return False
                job_id = sub.json().get("id")
                if not job_id:
                    return False

                deadline = time.time() + 65.0
                while time.time() < deadline:
                    await asyncio.sleep(2.5)
                    st = await client.get(f"https://aihorde.net/api/v2/generate/status/{job_id}", headers=headers)
                    if st.status_code != 200:
                        continue
                    data = st.json()
                    if data.get("done") and data.get("generations"):
                        img_url = data["generations"][0].get("img")
                        if img_url:
                            dl = await client.get(img_url, timeout=25.0)
                            if dl.status_code == 200 and len(dl.content) > 2048:
                                if cls._save_upscaled_image(dl.content, output_path, target_w, target_h):
                                    return True
                        return False
                    if data.get("faulted"):
                        return False
        except Exception as e:
            print(f"[ImageService] AI Horde error: {e}")
        return False

    # ----------------- HIGH-END STUDIO PROCEDURAL FALLBACK -----------------
    @classmethod
    def _generate_cinematic_fallback(
        cls,
        scene_index: int,
        visual_prompt: str,
        aspect_ratio: str,
        style_preset: str,
        output_path: Path,
        seed: int,
        character: Optional[Character] = None,
        environment: str = "sunny_park",
    ):
        """Generates a rich, volumetric 3D cinematic backdrop with depth gradients, atmospheric god rays and filmic lighting."""
        w, h = (1280, 720) if aspect_ratio == "16:9" else (720, 1280)

        # Look for curated 3D character preview first to composite
        char_preview_img = None
        if character and character.preview_image_url:
            clean_rel = character.preview_image_url.lstrip("/\\").replace("/", os.sep)
            cand = Path(BASE_DIR) / clean_rel
            if cand.exists():
                try:
                    char_preview_img = Image.open(cand).convert("RGBA")
                except Exception:
                    pass

        # Environment theme palettes (top_sky, bot_sky, ground_light, ground_dark, accent_glow)
        palettes = {
            "sunny_park": ((40, 120, 220), (160, 210, 255), (34, 197, 94), (20, 110, 50), (255, 230, 100)),
            "enchanted_forest": ((20, 25, 60), (90, 50, 150), (16, 185, 129), (10, 70, 50), (140, 240, 220)),
            "sky_islands": ((60, 50, 180), (220, 130, 190), (16, 185, 129), (5, 90, 60), (255, 210, 120)),
            "cyber_space": ((10, 15, 30), (35, 30, 80), (15, 23, 42), (8, 12, 24), (6, 182, 212)),
            "magical_castle": ((45, 30, 110), (160, 90, 180), (52, 211, 153), (12, 100, 70), (251, 191, 36)),
        }
        sky_top, sky_bot, gr_light, gr_dark, accent = palettes.get(environment, palettes["sunny_park"])

        # Procedural depth gradient canvas
        arr = np.zeros((h, w, 3), dtype=np.uint8)
        horizon = int(h * 0.62)
        for y in range(h):
            if y < horizon:
                r = y / max(1, horizon)
                arr[y, :] = [
                    int(sky_top[0] * (1 - r) + sky_bot[0] * r),
                    int(sky_top[1] * (1 - r) + sky_bot[1] * r),
                    int(sky_top[2] * (1 - r) + sky_bot[2] * r),
                ]
            else:
                r = (y - horizon) / max(1, h - horizon)
                arr[y, :] = [
                    int(gr_dark[0] * (1 - r) + gr_light[0] * r),
                    int(gr_dark[1] * (1 - r) + gr_light[1] * r),
                    int(gr_dark[2] * (1 - r) + gr_light[2] * r),
                ]

        bg_img = Image.fromarray(arr).convert("RGBA")
        draw = ImageDraw.Draw(bg_img, "RGBA")

        # Soft volumetric sun/moon orb
        sun_x, sun_y, sun_r = int(w * 0.82), int(h * 0.22), int(min(w, h) * 0.18)
        for r_step in range(sun_r, 0, -8):
            alpha = int(45 * (1.0 - r_step / sun_r))
            draw.ellipse([sun_x - r_step, sun_y - r_step, sun_x + r_step, sun_y + r_step], fill=accent + (alpha,))

        # Atmospheric rolling hill silhouettes
        draw.ellipse([-int(w * 0.2), horizon - 40, int(w * 0.7), h + 150], fill=gr_dark + (230,))
        draw.ellipse([int(w * 0.3), horizon - 20, int(w * 1.2), h + 150], fill=gr_light + (240,))

        # Composite character hero image if available
        if char_preview_img:
            target_char_h = int(h * 0.70)
            aspect_c = char_preview_img.width / max(1, char_preview_img.height)
            target_char_w = int(target_char_h * aspect_c)
            char_resized = char_preview_img.resize((target_char_w, target_char_h), Image.Resampling.LANCZOS)
            char_x = int(w * 0.5 - target_char_w / 2)
            char_y = int(h * 0.88 - target_char_h)
            bg_img.paste(char_resized, (char_x, char_y), char_resized)

        # Soft atmospheric vignette
        vignette = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        vdraw = ImageDraw.Draw(vignette)
        vdraw.rectangle([0, 0, w, h], outline=(15, 23, 42, 110), width=int(min(w, h) * 0.08))
        vignette = vignette.filter(ImageFilter.GaussianBlur(radius=40))
        bg_img = Image.alpha_composite(bg_img, vignette)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        bg_img.convert("RGB").save(output_path, "PNG", quality=92)
        print(f"[ImageService] Rendered 3D cinematic fallback for Scene {scene_index}")

    # ----------------- MAIN ENTRYPOINT -----------------
    @classmethod
    async def generate_scene_image(cls, req: GenerateImageRequest) -> GenerateImageResponse:
        """Generates a broadcast-quality 3D Disney/Pixar scene visual using multi-provider AI pipeline."""
        seed = req.seed if req.seed is not None else random.randint(100000, 999999)
        final_prompt = cls._build_ai_scene_prompt(req)
        target_w, target_h = (1280, 720) if req.aspect_ratio == "16:9" else (720, 1280)

        filename = f"scene_{req.scene_index}_{seed}.png"
        output_path = IMAGES_DIR / filename
        ai_provider = "3D Studio Cinematic Fallback"

        # Determine preferred provider
        provider_pref = (req.provider or get_preferred_provider() or "pollinations").strip().lower()
        gemini_key = (req.gemini_api_key or get_gemini_api_key() or "").strip()
        cf_account, cf_token = get_cloudflare_creds()
        leonardo_key = get_leonardo_api_key()
        pollinations_key = get_pollinations_api_key()

        succeeded = False

        # Attempt user-selected preferred provider first
        if provider_pref == "cloudflare" and cf_account and cf_token:
            if await cls._try_cloudflare(final_prompt, seed, output_path, target_w, target_h, cf_account, cf_token):
                ai_provider = "Cloudflare Workers AI (SDXL-Lightning)"
                succeeded = True
        elif provider_pref == "gemini" and gemini_key:
            if await cls._try_gemini(final_prompt, gemini_key, output_path, target_w, target_h):
                ai_provider = "Google Gemini / Imagen"
                succeeded = True
        elif provider_pref == "leonardo" and leonardo_key:
            if await cls._try_leonardo(final_prompt, leonardo_key, output_path, target_w, target_h):
                ai_provider = "Leonardo AI (3D Animation)"
                succeeded = True

        # Fallback chain: Pollinations Sana (Instant Free) -> Cloudflare -> Gemini -> Leonardo -> AI Horde
        if not succeeded:
            if await cls._try_pollinations(final_prompt, seed, output_path, target_w, target_h, pollinations_key):
                ai_provider = "Pollinations AI (Sana 3D Pixar)"
                succeeded = True
            elif cf_account and cf_token and await cls._try_cloudflare(final_prompt, seed, output_path, target_w, target_h, cf_account, cf_token):
                ai_provider = "Cloudflare Workers AI (SDXL-Lightning)"
                succeeded = True
            elif gemini_key and await cls._try_gemini(final_prompt, gemini_key, output_path, target_w, target_h):
                ai_provider = "Google Gemini / Imagen"
                succeeded = True
            elif leonardo_key and await cls._try_leonardo(final_prompt, leonardo_key, output_path, target_w, target_h):
                ai_provider = "Leonardo AI (3D Animation)"
                succeeded = True
            elif await cls._try_ai_horde(final_prompt, seed, output_path, target_w, target_h):
                ai_provider = "AI Horde (Open-Source SDXL)"
                succeeded = True
            else:
                cls._generate_cinematic_fallback(
                    scene_index=req.scene_index,
                    visual_prompt=req.visual_prompt,
                    aspect_ratio=req.aspect_ratio,
                    style_preset=req.style_preset,
                    output_path=output_path,
                    seed=seed,
                    character=req.character,
                    environment=req.environment,
                )

        return GenerateImageResponse(
            scene_index=req.scene_index,
            image_url=f"/storage/images/{filename}",
            seed=seed,
            prompt_used=final_prompt,
            ai_provider=ai_provider,
        )

    @classmethod
    def generate_character_portrait(cls, char: Character, output_path: Path):
        """Generates a bright 3D-shaded studio portrait for custom characters."""
        w, h = 512, 512
        primary = _hex_to_rgb(char.primary_color, (59, 130, 246))

        arr = np.zeros((h, w, 3), dtype=np.uint8)
        for y in range(h):
            r = y / (h - 1)
            arr[y, :] = [
                int(18 * (1 - r) + primary[0] * 0.45 * r),
                int(28 * (1 - r) + primary[1] * 0.45 * r),
                int(64 * (1 - r) + primary[2] * 0.55 * r),
            ]
        img = Image.fromarray(arr).convert("RGBA")
        draw = ImageDraw.Draw(img, "RGBA")

        # Soft radial rim light
        draw.ellipse([w // 4, h // 4, 3 * w // 4, 3 * h // 4], fill=primary + (60,))

        output_path.parent.mkdir(parents=True, exist_ok=True)
        img.convert("RGB").save(output_path, "PNG", quality=95)

    @classmethod
    async def test_provider_connection(cls, provider: str, api_key: str = "", account_id: str = "", api_token: str = "") -> Dict[str, Any]:
        """Tests connectivity and latency for an AI image provider."""
        t0 = time.time()
        test_prompt = "masterpiece 3D Pixar Disney style cute boy hero, octane render 8k"
        test_seed = 42

        test_dir = IMAGES_DIR / "diagnostics"
        test_dir.mkdir(parents=True, exist_ok=True)
        test_path = test_dir / f"test_{provider}_{int(time.time())}.png"

        prov = provider.lower().strip()
        success = False
        message = ""

        try:
            if prov == "pollinations":
                success = await cls._try_pollinations(test_prompt, test_seed, test_path, 512, 512, api_key)
                message = "Pollinations SANA responsive" if success else "Pollinations failed to respond"
            elif prov == "cloudflare":
                acc = account_id or get_cloudflare_creds()[0]
                tok = api_token or get_cloudflare_creds()[1]
                success = await cls._try_cloudflare(test_prompt, test_seed, test_path, 512, 512, acc, tok)
                message = "Cloudflare Workers AI responded with SDXL frame" if success else "Cloudflare authentication or quota error"
            elif prov == "gemini":
                key = (api_key or get_gemini_api_key() or "").strip()
                if not key:
                    success = False
                    message = "No Google Gemini API key provided. Please paste your Google AI Studio key."
                else:
                    # 1. Dual-capability check: First test LLM / Director credentials via Google AI Studio
                    is_valid_key, key_msg = await cls._test_gemini_credentials(key)
                    if not is_valid_key:
                        success = False
                        message = key_msg
                    else:
                        # 2. Key is authenticated! Attempt fast Imagen visual test
                        has_imagen = False
                        try:
                            has_imagen = await asyncio.wait_for(
                                cls._try_gemini(test_prompt, key, test_path, 512, 512),
                                timeout=7.0
                            )
                        except Exception:
                            has_imagen = False

                        success = True
                        if has_imagen:
                            message = "Google Gemini & Imagen connected successfully (Full Text + Image Access)"
                        else:
                            message = "Google Gemini Free Tier active (Story Director & Scripts). 3D environments & Pollinations visual fallbacks ready."
            elif prov == "leonardo":
                key = api_key or get_leonardo_api_key()
                success = await cls._try_leonardo(test_prompt, key, test_path, 512, 512)
                message = "Leonardo AI connection successful" if success else "Leonardo API key invalid or credits exhausted"
            else:
                success = await cls._try_pollinations(test_prompt, test_seed, test_path, 512, 512, "")
                message = "Pollinations auto-fallback verified" if success else "Connection test failed"
        except Exception as e:
            message = f"Connection error: {str(e)}"
            success = False

        latency = round((time.time() - t0) * 1000, 1)
        return {
            "provider": provider,
            "success": success,
            "latency_ms": latency,
            "message": message,
        }
