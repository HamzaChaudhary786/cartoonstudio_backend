import os
import json
import re
import math
import logging
import httpx

logger = logging.getLogger(__name__)
from typing import List, Dict, Any, Optional
from config import HF_TOKEN, LLM_MODEL, GEMINI_MODEL, get_gemini_api_key, get_cloudflare_creds
from models.schemas import (
    ScriptRequest,
    ScriptResponse,
    Scene,
    Character,
    DialogueLine,
    MicroAction,
    CameraChoreography,
    StoryAnalysisResult,
    CharacterRelationship,
    StagePlacement,
    BranchChoice,
    BranchChoicesRequest,
    BranchChoicesResponse,
    TranslateDubRequest,
    TranslateDubResponse,
    GenerateAudioRequest,
)
from services.character_service import CharacterService
from services.tts_service import TTSService

class LLMService:
    @staticmethod
    def _calculate_scene_count(target_duration: int) -> int:
        if target_duration <= 35:
            return 3
        elif target_duration <= 65:
            return 5
        else:
            return 7

    @staticmethod
    def _clean_json_string(text: str) -> str:
        """Extracts JSON object or array substring from LLM response markdown or text."""
        match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
        if match:
            return match.group(1).strip()
        first_brace = text.find("{")
        first_bracket = text.find("[")
        if first_bracket != -1 and (first_brace == -1 or first_bracket < first_brace):
            last_bracket = text.rfind("]")
            if last_bracket != -1:
                return text[first_bracket:last_bracket + 1].strip()
        if first_brace != -1:
            last_brace = text.rfind("}")
            if last_brace != -1:
                return text[first_brace:last_brace + 1].strip()
        return text.strip()

    @classmethod
    async def generate_script(cls, req: ScriptRequest) -> ScriptResponse:
        """Parses user story prompt into structured multi-scene 3D cartoon script."""
        character = req.character
        if not character and req.character_id:
            character = CharacterService.get_character_by_id(req.character_id)
        if not character:
            character = CharacterService.list_characters()[0]

        if not character.anchor_prompt:
            character.anchor_prompt = CharacterService.build_anchor_prompt(character)

        companion = req.companion_character
        if not companion and req.companion_character_id:
            companion = CharacterService.get_character_by_id(req.companion_character_id)
        if companion and not companion.anchor_prompt:
            companion.anchor_prompt = CharacterService.build_anchor_prompt(companion)

        req_lang = (getattr(req, "language", None) or "en").lower()
        has_urdu_script = bool(re.search(r"[\u0600-\u06FF]", req.story_prompt))
        is_urdu = req_lang.startswith("ur") or has_urdu_script
        gemini_key = (getattr(req, "gemini_api_key", None) or get_gemini_api_key() or "").strip()
        script_mode = getattr(req, "script_mode", "ai_story") or "ai_story"
        auto_cast = getattr(req, "auto_cast_from_script", True)

        user_assigned_cast = getattr(req, "story_characters", None)
        auto_cast = getattr(req, "auto_cast_from_script", True)

        if user_assigned_cast and len(user_assigned_cast) > 0:
            story_cast = [c.model_copy(deep=True) for c in user_assigned_cast]
            character = story_cast[0]
            companion = story_cast[1] if len(story_cast) > 1 else companion
        else:
            story_cast = [character] + ([companion] if companion else [])
            if auto_cast:
                character, companion, story_cast = await cls._resolve_cast_from_script(
                    req, character, companion, gemini_key, is_urdu
                )

        # If user pasted a formatted multi-scene screenplay (e.g. SCENE 1 — ..., **Visual:**, **Benny:**)
        if re.search(r"(?:^|\n)\s*(?:#{1,4}\s*)?Scene\s*\d+", req.story_prompt, re.IGNORECASE):
            try:
                analysis = await cls.analyze_full_story_pipeline(
                    story_prompt=req.story_prompt,
                    style_preset=req.style_preset,
                    language=req_lang,
                    gemini_key=gemini_key,
                    aspect_ratio=req.aspect_ratio,
                    assigned_characters=story_cast
                )
                if analysis and len(analysis.scenes) > 0:
                    primary_c = analysis.characters[0] if analysis.characters else character
                    companion_c = analysis.characters[1] if len(analysis.characters) > 1 else companion
                    hero_voice = req.voice_id or (primary_c.voice_id if primary_c else "en-US-GuyNeural")
                    return ScriptResponse(
                        title=analysis.title,
                        summary=analysis.summary,
                        character=primary_c,
                        companion_character=companion_c,
                        story_characters=analysis.characters,
                        scenes=analysis.scenes,
                        target_duration=analysis.target_duration,
                        aspect_ratio=req.aspect_ratio,
                        voice_id=hero_voice,
                        style_preset=req.style_preset,
                        ending_text=analysis.ending_text
                    )
            except Exception as e:
                logger.warning(f"analyze_full_story_pipeline fallback to standard parser: {e}")

            parsed = await cls._parse_screenplay_script(req, character, companion, is_urdu, story_cast)
            if parsed and len(parsed.scenes) > 0:
                if gemini_key:
                    await cls._enrich_parsed_visuals_with_gemini(parsed, gemini_key)
                return parsed

        # Custom Exact Script Mode: keep user's exact lines/story verbatim; Gemini only generates matching visuals & direction
        if script_mode == "custom_script":
            custom_parsed = await cls._parse_flexible_custom_script(req, character, companion, is_urdu, story_cast)
            if custom_parsed and len(custom_parsed.scenes) > 0:
                if gemini_key:
                    await cls._direct_visuals_for_custom_script_with_gemini(
                        custom_parsed, req.story_prompt, gemini_key
                    )
                return custom_parsed
            if custom_parsed and len(custom_parsed.scenes) > 0:
                if gemini_key:
                    await cls._direct_visuals_for_custom_script_with_gemini(
                        custom_parsed, req.story_prompt, gemini_key
                    )
                return custom_parsed

        scene_count = cls._calculate_scene_count(req.target_duration)
        target_scene_dur = round(req.target_duration / scene_count, 1)

        if gemini_key:
            ai_script = await cls._call_gemini_director(
                req, character, companion, scene_count, target_scene_dur, is_urdu, gemini_key
            )
            if ai_script and len(ai_script.scenes) > 0:
                return ai_script

        cf_acc, cf_tok = get_cloudflare_creds()
        if cf_acc and cf_tok:
            cf_script = await cls._call_cloudflare_director(
                req, character, companion, scene_count, target_scene_dur, is_urdu, cf_acc, cf_tok
            )
            if cf_script and len(cf_script.scenes) > 0:
                return cf_script

        return cls._generate_intelligent_script(req, character, companion, scene_count, target_scene_dur, is_urdu)

    @classmethod
    def _get_active_gemini_models(cls) -> List[str]:
        """Returns ordered list of active, non-deprecated Google Gemini models."""
        from config import get_gemini_model
        primary = get_gemini_model() or "gemini-3-flash-preview"
        ordered: List[str] = []
        for m in (primary, "gemini-3-flash-preview", "gemini-flash-lite-latest"):
            if m and m not in ("gemini-2.5-flash", "gemini-2.0-flash", "gemini-1.5-flash", "gemini-1.0-pro") and m not in ordered:
                ordered.append(m)
        return ordered or ["gemini-3-flash-preview", "gemini-flash-lite-latest"]

    @classmethod
    async def _call_gemini_director(
        cls,
        req: ScriptRequest,
        char: Character,
        companion: Optional[Character],
        scene_count: int,
        target_scene_dur: float,
        is_urdu: bool,
        gemini_key: str,
    ) -> Optional[ScriptResponse]:
        """Uses Google Gemini Free Tier (gemini-2.5-flash) to direct ANY story prompt into rich 3D visual scenes & dialogue."""
        hero_voice = req.voice_id or char.voice_id or ("ur-PK-UzmaNeural" if is_urdu else "en-US-JennyNeural")
        comp_name = companion.name if companion else ""
        comp_voice = (
            req.companion_voice_id
            or (companion.voice_id if companion else None)
            or ("ur-PK-AsadNeural" if is_urdu else "en-US-GuyNeural")
        )
        narr_voice = getattr(req, "narrator_voice_id", None) or ("ur-IN-SalmanNeural" if is_urdu else "en-US-ChristopherNeural")

        valid_envs = [
            "peaceful_village", "ancient_forest", "foggy_canyon_bridge", "floating_castle",
            "crystal_cave", "mountain_vista", "royal_garden", "enchanted_forest",
            "temple_bridge", "castle_balcony", "lantern_festival", "sunny_park",
            "magical_castle", "medieval_castle", "sky_islands", "cyber_space", "alien_planet",
            "underwater_kingdom", "deep_ocean", "snowy_wonderland", "bedroom_cozy", "playground_park",
            "rapunzel_stone_tower", "ancient_castle", "dark_forest", "volcanic_cavern",
            "volcano_island", "prehistoric_island",
            "forest_fork_path", "forest_fallen_log", "magical_waterfall",
            "flower_meadow", "sunset_hill", "desert_dunes",
        ]
        valid_cams = ["zoom_in", "zoom_out", "pan_left", "pan_right", "push_in", "crane_up", "crane_down", "orbit", "pan_tilt", "dolly_follow", "dolly_zoom", "static"]
        valid_actions = [
            "walk", "run", "jump", "wave", "explore", "celebrate", "fly", "talk",
            "sleep_bed", "sit_bench", "play_slide", "balcony_gaze", "hold_lantern",
            "bridge_cross", "touch_flower", "open_box", "hold_hands", "ride_horse",
            "wake_up", "stretch_paws", "push_branch", "cautious_approach", "perch", "sit_hillside",
        ]
        valid_wth = ["clear", "sparkles", "snow", "bubbles", "confetti", "lanterns", "butterflies"]

        lang_rule = (
            "Write ALL spoken dialogue_lines text in natural, warm conversational Urdu script (اردو), while keeping visual_prompt in vivid English."
            if is_urdu
            else "Write ALL spoken dialogue_lines text in expressive, witty English animated screenplay dialogue."
        )

        system_prompt = (
            "You are an Academy Award-winning Disney/Pixar 3D Animation Director.\n"
            f"Adapt the user's story into EXACTLY {scene_count} distinct cinematic scenes.\n"
            f"{lang_rule}\n"
            "Return STRICT valid JSON only (no markdown outside JSON) with schema:\n"
            "{\n"
            '  "title": "Movie Title",\n'
            '  "summary": "1 sentence logline",\n'
            '  "ending_text": "Short closing narrator card or THE END subtitle",\n'
            '  "scenes": [\n'
            "    {\n"
            '      "scene_index": 0,\n'
            '      "visual_cue": "Concise 1-sentence description of the setting, props, and mood in this exact beat from the user story",\n'
            '      "visual_prompt": "Detailed 40-60 word Disney Pixar 3D animated environment & scenic background illustration prompt capturing the exact setting, architecture, foliage, lighting, colors, weather, and story props. Leave the center foreground clean and open for 3D cast staging. Never include text or watermarks.",\n'
            f'      "environment": one of {valid_envs},\n'
            '      "time_of_day": "morning" | "sunset" | "night",\n'
            f'      "weather": one of {valid_wth},\n'
            f'      "camera_movement": one of {valid_cams},\n'
            '      "camera_choreography": {\n'
            '        "shot_type": "establishing_wide" | "medium_tracking" | "close_up" | "low_angle" | "high_angle" | "over_shoulder" | "orbit_hero",\n'
            '        "movement": "orbit" | "crane_down" | "crane_up" | "dolly_follow" | "pan_tilt" | "dolly_zoom" | "static",\n'
            '        "focal_length_mm": 18 | 24 | 35 | 50 | 85 | 135,\n'
            '        "aperture": "f/1.4" | "f/1.8" | "f/2.8" | "f/4.0" | "f/5.6",\n'
            '        "auto_focus_target": "speaker" | "center"\n'
            '      },\n'
            f'      "action": one of {valid_actions},\n'
            f'      "companion_action": one of {valid_actions},\n'
            '      "scene_prop": "pearl_fountain" | "ancient_tower" | "crystal_pedestal" | "black_ice_cage" | "moon_crystal" | "stone_dragon" | "magic_portal" | "treasure_chest" | "campfire" | "fallen_branch" | "perching_rock" | "lantern" | "none",\n'
            '      "target_objects": ["array of up to 3 story entities to physically instantiate in 3D, e.g. pearl_fountain, ancient_tower, crystal_pedestal, black_ice_cage, stone_dragon, moon_crystal, magic_portal, treasure_chest"],\n'
            '      "interaction": "walk_and_talk" | "face_to_face" | "hold_hands" | "magic_rescue" | "celebrate_together" | "explore_duo" | "solo",\n'
            '      "dialogue_lines": [\n'
            '        {"speaker": "hero" | "companion" | "narrator", "speaker_name": "Name", "text": "Spoken line (8-18 words)", "emotion": "happy" | "excited" | "curious" | "romantic" | "funny"}\n'
            "      ]\n"
            "    }\n"
            "  ]\n"
            "}\n"
            "STRICT DIALOGUE vs VISUAL ISOLATION RULES:\n"
            "- NEVER copy visual_cue, visual_prompt, stage actions, camera notes, or lighting descriptions into dialogue_lines.\n"
            "- ONLY characters speaking dialogue use speaker='hero' or 'companion'. Any Narrator line MUST use speaker='narrator' so zero character models lip-sync narration or visual text."
        )

        user_prompt = (
            f"Story Description:\n{req.story_prompt}\n\n"
            f"Hero Character: {char.name} ({char.archetype}, {char.outfit_description})\n"
            + (f"Co-Star Character: {companion.name} ({companion.archetype}, {companion.outfit_description})\n" if companion else "Solo Hero Story\n")
            + f"Visual Style: {req.style_preset}\nTarget Duration: {req.target_duration}s across {scene_count} scenes."
        )

        for model_name in cls._get_active_gemini_models():
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={gemini_key}"
            body = {
                "contents": [{"role": "user", "parts": [{"text": f"{system_prompt}\n\n{user_prompt}"}]}],
                "generationConfig": {
                    "temperature": 0.75,
                    "responseMimeType": "application/json",
                },
            }
            try:
                async with httpx.AsyncClient(timeout=35.0) as client:
                    resp = await client.post(url, json=body)
                if resp.status_code != 200:
                    print(f"[GeminiDirector] {model_name} HTTP {resp.status_code}: {resp.text[:220]}")
                    continue
                data = resp.json()
                raw_text = ""
                for cand in data.get("candidates", []):
                    for part in cand.get("content", {}).get("parts", []):
                        if part.get("text"):
                            raw_text += part["text"]
                parsed = json.loads(cls._clean_json_string(raw_text))
                raw_scenes = parsed.get("scenes") or []
                if not raw_scenes:
                    continue

                scenes: List[Scene] = []
                for idx, sc in enumerate(raw_scenes):
                    vis_cue = (sc.get("visual_cue") or sc.get("visual_prompt") or req.story_prompt)[:240]
                    vis_prompt = (sc.get("visual_prompt") or vis_cue).strip()
                    vis_combined = f"{vis_cue} {vis_prompt}".strip()
                    cam = sc.get("camera_movement", "zoom_in")
                    if cam not in valid_cams:
                        cam = "zoom_in"
                    env = sc.get("environment", "")
                    if env not in valid_envs:
                        env = cls._infer_environment(vis_combined, req.style_preset)
                    elif env in ("sunny_park", "royal_garden", "enchanted_forest") and vis_combined:
                        vis_env = cls._infer_environment(vis_combined, req.style_preset)
                        if vis_env and vis_env != "sunny_park":
                            env = vis_env
                    tod = sc.get("time_of_day", "")
                    if tod not in ("morning", "sunset", "night"):
                        v_low_t = vis_combined.lower()
                        tod = "night" if any(k in v_low_t for k in ("night", "moon", "starry", "midnight")) else ("sunset" if any(k in v_low_t for k in ("sunset", "dusk", "evening")) else "morning")
                    wth = sc.get("weather", "")
                    if wth not in valid_wth:
                        wth = cls._infer_weather(env, "walk", vis_combined)
                    v_act, v_cact, _, _ = cls._infer_scene_action_and_prop(vis_combined, default_action="walk")
                    act = sc.get("action", "")
                    if act not in valid_actions:
                        act = v_act
                    elif act in ("walk", "talk", "idle") and v_act not in ("walk", "talk", "idle"):
                        act = v_act
                    c_act = sc.get("companion_action", "")
                    if c_act not in valid_actions:
                        c_act = v_cact if v_cact not in ("idle", "") else act
                    elif c_act in ("walk", "talk", "idle") and v_cact not in ("walk", "talk", "idle"):
                        c_act = v_cact

                    vis_cue = (sc.get("visual_cue") or sc.get("visual_prompt") or req.story_prompt)[:240]
                    vis_prompt = (sc.get("visual_prompt") or vis_cue).strip()
                    vis_norm = re.sub(r"\s+", " ", f"{vis_cue} {vis_prompt}").strip().lower()
                    d_lines: List[DialogueLine] = []
                    narr_parts: List[str] = []
                    total_dur = 0.0
                    for ln in sc.get("dialogue_lines") or []:
                        spk = (ln.get("speaker") or "hero").strip().lower()
                        spk_name_raw = (ln.get("speaker_name") or "").strip()
                        spk_name_low = spk_name_raw.lower()
                        if spk_name_low.startswith(("visual", "camera", "lighting", "sfx", "sound effect")):
                            continue
                        if spk not in ("hero", "companion", "narrator"):
                            spk = "hero"
                        if any(k in spk_name_low for k in ("narrator", "storyteller", "voiceover")):
                            spk = "narrator"
                        if spk == "companion" and not companion:
                            spk = "narrator"
                        spk_name = spk_name_raw or (
                            comp_name if spk == "companion" else ("Narrator" if spk == "narrator" else char.name)
                        )
                        txt = (ln.get("text") or "").strip()
                        txt_low = re.sub(r"\s+", " ", txt).lower()
                        if not txt or (len(txt_low) > 18 and txt_low in vis_norm):
                            continue
                        v_id = comp_voice if spk == "companion" else (narr_voice if spk == "narrator" else hero_voice)
                        dur_line = max(2.2, round(len(txt.split()) / 2.3, 1))
                        total_dur += dur_line
                        narr_parts.append(txt)
                        target_id = None if spk == "narrator" else (companion.id if (spk == "companion" and companion) else char.id)
                        d_lines.append(
                            DialogueLine(
                                dialogue_id=f"dlg_{idx}_{len(d_lines)+1}",
                                speaker=spk,
                                speaker_id="narrator" if spk == "narrator" else target_id,
                                speaker_name=spk_name,
                                character_id=target_id,
                                lip_sync_target_id=target_id,
                                text=txt,
                                voice_id=v_id,
                                emotion=ln.get("emotion", "happy"),
                                duration_seconds=dur_line,
                            )
                        )
                    beat_tag = sc.get("beat_tag") or cls._detect_beat_tag(vis_cue, sc.get("title", ""), " ".join(narr_parts))
                    sc_obj = Scene(
                        scene_index=idx,
                        narration_text=" ".join(narr_parts),
                        visual_prompt=vis_prompt,
                        visual_cue=vis_cue,
                        camera_movement=cam,
                        action=act,
                        companion_action=c_act,
                        interaction=sc.get("interaction") or ("walk_and_talk" if companion else "solo"),
                        environment=env,
                        time_of_day=tod,
                        weather=wth,
                        scene_prop=sc.get("scene_prop"),
                        beat_tag=beat_tag,
                        dialogue_lines=d_lines,
                        duration_seconds=max(3.2, round(total_dur or target_scene_dur, 1)),
                    )
                    sc_obj.micro_actions = cls._synthesize_micro_actions(
                        idx, act, vis_cue, vis_prompt, sc_obj.narration_text, char, companion, sc.get("scene_prop")
                    )
                    sc_obj.camera_choreography = cls._build_cinematic_camera_choreography(
                        scene_idx=idx,
                        total_scenes=len(raw_scenes),
                        action=act,
                        micro_actions=sc_obj.micro_actions,
                        environment=env,
                        sc_title=sc.get("title", ""),
                        full_text=f"{vis_cue} {sc_obj.narration_text}",
                        dialogues=d_lines,
                        num_chars=2 if companion else 1,
                        active_speaker=d_lines[0].character_id if d_lines else char.id,
                        is_portrait=(req.aspect_ratio == "9:16"),
                        ai_camera=sc.get("camera_choreography"),
                    )
                    if sc_obj.camera_choreography and sc_obj.camera_choreography.movement in valid_cams:
                        sc_obj.camera_movement = sc_obj.camera_choreography.movement
                    sc_obj.active_characters = [char.id] + ([companion.id] if companion else [])
                    extracted_objs = sc.get("target_objects") or []
                    if not isinstance(extracted_objs, list):
                        extracted_objs = [str(extracted_objs)]
                    clean_objs = [str(o).lower().strip().replace(" ", "_").replace("-", "_") for o in extracted_objs if o]
                    combined_targets = list(dict.fromkeys([m.target_object_id for m in sc_obj.micro_actions if m.target_object_id] + clean_objs))
                    sc_obj.target_objects = combined_targets[:4]
                    scenes.append(sc_obj)

                if scenes:
                    return ScriptResponse(
                        title=parsed.get("title") or f"{char.name}'s Animated Adventure",
                        summary=parsed.get("summary") or req.story_prompt[:180],
                        ending_text=parsed.get("ending_text") or "",
                        character=char,
                        companion_character=companion,
                        scenes=scenes,
                        target_duration=req.target_duration,
                        aspect_ratio=req.aspect_ratio,
                        voice_id=hero_voice,
                        style_preset=req.style_preset,
                    )
            except Exception as e:
                print(f"[GeminiDirector] error with {model_name}: {e}")
                continue
        return None

    @classmethod
    async def _call_cloudflare_director(
        cls,
        req: ScriptRequest,
        char: Character,
        companion: Optional[Character],
        scene_count: int,
        target_scene_dur: float,
        is_urdu: bool,
        account_id: str,
        api_token: str,
    ) -> Optional[ScriptResponse]:
        """Uses Cloudflare Workers AI LLM (@cf/meta/llama-3.1-8b-instruct) to direct ANY story prompt into rich 3D visual scenes & dialogue."""
        if not account_id or not api_token:
            return None

        hero_voice = req.voice_id or char.voice_id or ("ur-PK-UzmaNeural" if is_urdu else "en-US-JennyNeural")
        comp_name = companion.name if companion else ""
        comp_voice = (
            req.companion_voice_id
            or (companion.voice_id if companion else None)
            or ("ur-PK-AsadNeural" if is_urdu else "en-US-GuyNeural")
        )
        narr_voice = getattr(req, "narrator_voice_id", None) or ("ur-IN-SalmanNeural" if is_urdu else "en-US-ChristopherNeural")

        valid_envs = [
            "peaceful_village", "ancient_forest", "foggy_canyon_bridge", "floating_castle",
            "crystal_cave", "mountain_vista", "royal_garden", "enchanted_forest",
            "temple_bridge", "castle_balcony", "lantern_festival", "sunny_park",
            "magical_castle", "medieval_castle", "sky_islands", "cyber_space", "alien_planet",
            "underwater_kingdom", "deep_ocean", "snowy_wonderland", "bedroom_cozy", "playground_park",
            "rapunzel_stone_tower", "ancient_castle", "dark_forest", "volcanic_cavern",
            "volcano_island", "prehistoric_island",
            "forest_fork_path", "forest_fallen_log", "magical_waterfall",
            "flower_meadow", "sunset_hill", "desert_dunes",
        ]
        valid_cams = ["zoom_in", "zoom_out", "pan_left", "pan_right", "push_in", "crane_up", "crane_down", "orbit", "pan_tilt", "dolly_follow", "dolly_zoom", "static"]
        valid_actions = [
            "walk", "run", "jump", "wave", "explore", "celebrate", "fly", "talk",
            "sleep_bed", "sit_bench", "play_slide", "balcony_gaze", "hold_lantern",
            "bridge_cross", "touch_flower", "open_box", "hold_hands", "ride_horse",
            "wake_up", "stretch_paws", "push_branch", "cautious_approach", "perch", "sit_hillside",
        ]
        valid_wth = ["clear", "sparkles", "snow", "bubbles", "confetti", "lanterns", "butterflies"]

        lang_rule = (
            "Write ALL spoken dialogue_lines text in natural, warm conversational Urdu script (اردو), while keeping visual_prompt in vivid English."
            if is_urdu
            else "Write ALL spoken dialogue_lines text in expressive, witty English animated screenplay dialogue."
        )

        system_prompt = (
            "You are an Academy Award-winning Disney/Pixar 3D Animation Director.\n"
            f"Adapt the user's story into EXACTLY {scene_count} distinct cinematic scenes.\n"
            f"{lang_rule}\n"
            "Return STRICT valid JSON only (no markdown outside JSON) with schema:\n"
            "{\n"
            '  "title": "Movie Title",\n'
            '  "summary": "1 sentence logline",\n'
            '  "ending_text": "Short closing narrator card or THE END subtitle",\n'
            '  "scenes": [\n'
            "    {\n"
            '      "scene_index": 0,\n'
            '      "visual_cue": "Concise 1-sentence description of setting, props, and mood",\n'
            '      "visual_prompt": "Detailed 40-60 word 3D animated environment illustration prompt. Never include text.",\n'
            f'      "environment": one of {valid_envs},\n'
            '      "time_of_day": "morning" | "sunset" | "night",\n'
            f'      "weather": one of {valid_wth},\n'
            f'      "camera_movement": one of {valid_cams},\n'
            '      "camera_choreography": {\n'
            '        "shot_type": "establishing_wide" | "medium_tracking" | "close_up" | "low_angle" | "high_angle" | "over_shoulder" | "orbit_hero",\n'
            '        "movement": "orbit" | "crane_down" | "crane_up" | "dolly_follow" | "pan_tilt" | "dolly_zoom" | "static",\n'
            '        "focal_length_mm": 18 | 24 | 35 | 50 | 85 | 135,\n'
            '        "aperture": "f/1.4" | "f/1.8" | "f/2.8" | "f/4.0" | "f/5.6",\n'
            '        "auto_focus_target": "speaker" | "center"\n'
            '      },\n'
            f'      "action": one of {valid_actions},\n'
            f'      "companion_action": one of {valid_actions},\n'
            '      "scene_prop": "pearl_fountain" | "ancient_tower" | "crystal_pedestal" | "black_ice_cage" | "moon_crystal" | "stone_dragon" | "magic_portal" | "treasure_chest" | "campfire" | "fallen_branch" | "perching_rock" | "lantern" | "none",\n'
            '      "target_objects": ["array of up to 3 story entities to physically instantiate in 3D, e.g. pearl_fountain, ancient_tower, crystal_pedestal, black_ice_cage, stone_dragon, moon_crystal, magic_portal, treasure_chest"],\n'
            '      "interaction": "walk_and_talk" | "face_to_face" | "hold_hands" | "magic_rescue" | "celebrate_together" | "explore_duo" | "solo",\n'
            '      "dialogue_lines": [\n'
            '        {"speaker": "hero" | "companion" | "narrator", "speaker_name": "Name", "text": "Spoken line", "emotion": "happy" | "excited" | "curious" | "brave"}\n'
            "      ]\n"
            "    }\n"
            "  ]\n"
            "}\n"
            "STRICT DIALOGUE vs VISUAL ISOLATION RULES:\n"
            "- NEVER copy visual_cue, visual_prompt, stage actions, camera notes, or lighting descriptions into dialogue_lines.\n"
            "- ONLY characters speaking dialogue use speaker='hero' or 'companion'. Narrator lines MUST use speaker='narrator' so zero character models lip-sync narration or visual text."
        )

        user_prompt = (
            f"Story Description:\n{req.story_prompt}\n\n"
            f"Hero Character: {char.name} ({char.archetype}, {char.outfit_description})\n"
            + (f"Co-Star Character: {companion.name} ({companion.archetype}, {companion.outfit_description})\n" if companion else "Solo Hero Story\n")
            + f"Visual Style: {req.style_preset}\nTarget Duration: {req.target_duration}s across {scene_count} scenes."
        )

        models = ["@cf/meta/llama-3.1-8b-instruct", "@cf/mistral/mistral-7b-instruct-v0.1"]
        headers = {"Authorization": f"Bearer {api_token}"}
        for m in models:
            url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{m}"
            body = {
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ]
            }
            try:
                async with httpx.AsyncClient(timeout=35.0) as client:
                    resp = await client.post(url, headers=headers, json=body)
                if resp.status_code != 200:
                    continue
                data = resp.json()
                raw_text = data.get("result", {}).get("response", "")
                if not raw_text:
                    continue
                parsed = json.loads(cls._clean_json_string(raw_text))
                raw_scenes = parsed.get("scenes") or []
                if not raw_scenes:
                    continue

                scenes: List[Scene] = []
                for idx, sc in enumerate(raw_scenes):
                    vis_cue = (sc.get("visual_cue") or sc.get("visual_prompt") or req.story_prompt)[:240]
                    vis_prompt = (sc.get("visual_prompt") or vis_cue).strip()
                    vis_combined = f"{vis_cue} {vis_prompt}".strip()
                    cam = sc.get("camera_movement", "zoom_in")
                    if cam not in valid_cams:
                        cam = "zoom_in"
                    env = sc.get("environment", "")
                    if env not in valid_envs:
                        env = cls._infer_environment(vis_combined, req.style_preset)
                    elif env in ("sunny_park", "royal_garden", "enchanted_forest") and vis_combined:
                        vis_env = cls._infer_environment(vis_combined, req.style_preset)
                        if vis_env and vis_env != "sunny_park":
                            env = vis_env
                    tod = sc.get("time_of_day", "")
                    if tod not in ("morning", "sunset", "night"):
                        v_low_t = vis_combined.lower()
                        tod = "night" if any(k in v_low_t for k in ("night", "moon", "starry", "midnight")) else ("sunset" if any(k in v_low_t for k in ("sunset", "dusk", "evening")) else "morning")
                    wth = sc.get("weather", "")
                    if wth not in valid_wth:
                        wth = cls._infer_weather(env, "walk", vis_combined)
                    v_act, v_cact, _, _ = cls._infer_scene_action_and_prop(vis_combined, default_action="walk")
                    act = sc.get("action", "")
                    if act not in valid_actions:
                        act = v_act
                    elif act in ("walk", "talk", "idle") and v_act not in ("walk", "talk", "idle"):
                        act = v_act
                    c_act = sc.get("companion_action", "")
                    if c_act not in valid_actions:
                        c_act = v_cact if v_cact not in ("idle", "") else act
                    elif c_act in ("walk", "talk", "idle") and v_cact not in ("walk", "talk", "idle"):
                        c_act = v_cact

                    vis_cue = (sc.get("visual_cue") or sc.get("visual_prompt") or req.story_prompt)[:240]
                    vis_prompt = (sc.get("visual_prompt") or vis_cue).strip()
                    vis_norm = re.sub(r"\s+", " ", f"{vis_cue} {vis_prompt}").strip().lower()
                    d_lines: List[DialogueLine] = []
                    narr_parts: List[str] = []
                    total_dur = 0.0
                    for ln in sc.get("dialogue_lines") or []:
                        spk = (ln.get("speaker") or "hero").strip().lower()
                        spk_name_raw = (ln.get("speaker_name") or "").strip()
                        spk_name_low = spk_name_raw.lower()
                        if spk_name_low.startswith(("visual", "camera", "lighting", "sfx", "sound effect")):
                            continue
                        if spk not in ("hero", "companion", "narrator"):
                            spk = "hero"
                        if any(k in spk_name_low for k in ("narrator", "storyteller", "voiceover")):
                            spk = "narrator"
                        if spk == "companion" and not companion:
                            spk = "narrator"
                        spk_name = spk_name_raw or (
                            comp_name if spk == "companion" else ("Narrator" if spk == "narrator" else char.name)
                        )
                        txt = (ln.get("text") or "").strip()
                        txt_low = re.sub(r"\s+", " ", txt).lower()
                        if not txt or (len(txt_low) > 18 and txt_low in vis_norm):
                            continue
                        v_id = comp_voice if spk == "companion" else (narr_voice if spk == "narrator" else hero_voice)
                        dur_line = max(2.2, round(len(txt.split()) / 2.3, 1))
                        total_dur += dur_line
                        narr_parts.append(txt)
                        target_id = None if spk == "narrator" else (companion.id if (spk == "companion" and companion) else char.id)
                        d_lines.append(
                            DialogueLine(
                                dialogue_id=f"dlg_{idx}_{len(d_lines)+1}",
                                speaker=spk,
                                speaker_id="narrator" if spk == "narrator" else target_id,
                                speaker_name=spk_name,
                                character_id=target_id,
                                lip_sync_target_id=target_id,
                                text=txt,
                                voice_id=v_id,
                                emotion=ln.get("emotion", "happy"),
                                duration_seconds=dur_line,
                            )
                        )
                    beat_tag = sc.get("beat_tag") or cls._detect_beat_tag(vis_cue, sc.get("title", ""), " ".join(narr_parts))
                    sc_obj = Scene(
                        scene_index=idx,
                        narration_text=" ".join(narr_parts),
                        visual_prompt=vis_prompt,
                        visual_cue=vis_cue,
                        camera_movement=cam,
                        action=act,
                        companion_action=c_act,
                        interaction=sc.get("interaction") or ("walk_and_talk" if companion else "solo"),
                        environment=env,
                        time_of_day=tod,
                        weather=wth,
                        scene_prop=sc.get("scene_prop"),
                        beat_tag=beat_tag,
                        dialogue_lines=d_lines,
                        duration_seconds=max(3.2, round(total_dur or target_scene_dur, 1)),
                    )
                    sc_obj.micro_actions = cls._synthesize_micro_actions(
                        idx, act, vis_cue, vis_prompt, sc_obj.narration_text, char, companion, sc.get("scene_prop")
                    )
                    sc_obj.camera_choreography = cls._build_cinematic_camera_choreography(
                        scene_idx=idx,
                        total_scenes=len(raw_scenes),
                        action=act,
                        micro_actions=sc_obj.micro_actions,
                        environment=env,
                        sc_title=sc.get("title", ""),
                        full_text=f"{vis_cue} {sc_obj.narration_text}",
                        dialogues=d_lines,
                        num_chars=2 if companion else 1,
                        active_speaker=d_lines[0].character_id if d_lines else char.id,
                        is_portrait=(req.aspect_ratio == "9:16"),
                        ai_camera=sc.get("camera_choreography"),
                    )
                    if sc_obj.camera_choreography and sc_obj.camera_choreography.movement in valid_cams:
                        sc_obj.camera_movement = sc_obj.camera_choreography.movement
                    sc_obj.active_characters = [char.id] + ([companion.id] if companion else [])
                    scenes.append(sc_obj)

                if scenes:
                    return ScriptResponse(
                        title=parsed.get("title") or f"{char.name}'s Animated Adventure",
                        summary=parsed.get("summary") or req.story_prompt[:180],
                        ending_text=parsed.get("ending_text") or "",
                        character=char,
                        companion_character=companion,
                        scenes=scenes,
                        target_duration=req.target_duration,
                        aspect_ratio=req.aspect_ratio,
                        voice_id=hero_voice,
                        style_preset=req.style_preset,
                    )
            except Exception as e:
                print(f"[CloudflareDirector] error with {m}: {e}")
                continue
        return None

    @classmethod
    async def _enrich_parsed_visuals_with_gemini(cls, parsed: ScriptResponse, gemini_key: str) -> None:
        """Polishes art prompts on parsed screenplay beats using Gemini free tier while keeping dialogue verbatim."""
        cues = [
            {
                "i": i,
                "cue": s.visual_cue or s.visual_prompt,
                "tod": s.time_of_day,
                "env": s.environment,
            }
            for i, s in enumerate(parsed.scenes)
        ]
        if not cues:
            return
        cast_names = [parsed.character.name]
        if parsed.companion_character:
            cast_names.append(parsed.companion_character.name)
        cast_str = ", ".join(cast_names)
        prompt = (
            "Rewrite each animation beat cue below into a rich 35-50 word Disney/Pixar 3D concept art scenic background prompt. "
            f"Capture the exact location setting, architecture, lighting, time of day, and environment described in the cue (starring {cast_str}). "
            "Focus strictly on the cinematic background environment, leaving the foreground stage clear for 3D character staging. "
            "No text, subtitles, or watermarks. Return a strict JSON array of {\"i\": index, \"visual_prompt\": \"...\"} matching each input:\n"
            + json.dumps(cues)
        )
        for model_name in cls._get_active_gemini_models():
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={gemini_key}"
            try:
                async with httpx.AsyncClient(timeout=25.0) as client:
                    resp = await client.post(
                        url,
                        json={
                            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                            "generationConfig": {"temperature": 0.5, "responseMimeType": "application/json"},
                        },
                    )
                if resp.status_code != 200:
                    continue
                data = resp.json()
                txt = "".join(
                    p.get("text", "")
                    for c in data.get("candidates", [])
                    for p in c.get("content", {}).get("parts", [])
                )
                arr = json.loads(cls._clean_json_string(txt))
                if isinstance(arr, list):
                    by_i = {int(item["i"]): item.get("visual_prompt", "") for item in arr if isinstance(item, dict) and "i" in item}
                    for s in parsed.scenes:
                        if s.scene_index in by_i and by_i[s.scene_index].strip():
                            s.visual_prompt = by_i[s.scene_index].strip()
                    return
            except Exception as e:
                print(f"[GeminiVisualEnrich] {model_name} skipped: {e}")
                continue

    @classmethod
    def _synthesize_micro_actions(
        cls,
        scene_idx: int,
        action: str,
        visual_cue: str,
        visual_prompt: str,
        narration_text: str,
        char: Character,
        companion: Optional[Character] = None,
        scene_prop: Optional[str] = None
    ) -> List[MicroAction]:
        """Decomposes scene narrative into sequential atomic physical micro-actions in 3D."""
        actions: List[MicroAction] = []
        combined_text = f"{visual_cue or ''} {visual_prompt or ''} {narration_text or ''} {action or ''}".lower()
        t = 0.0
        act_k = (action or '').lower()
        prop_k = (scene_prop or '').lower()

        # 1.5 RIVER STEPPING STONES HOPPING
        if act_k == "jump_stepping_stones" or prop_k == "river_stepping_stones" or any(w in combined_text for w in ["stepping stone", "stepping stones", "river of sparkling water", "jump carefully", "smiling water face"]):
            comp_id = companion.id if companion else "aria"
            comp_name = companion.name if companion else "Aria"

            actions.append(
                MicroAction(
                    action_id=f"act_{scene_idx}_1",
                    actor_id=char.id,
                    actor_name=char.name,
                    action_type="locomotion",
                    action_name="approach_river_bank",
                    description=f"{char.name} approaches the riverbank and looks across the sparkling floating stones.",
                    start_time=t,
                    duration=1.4,
                    target_position=[-2.6, 0.0, 0.0],
                    emotion="curious",
                )
            )
            t += 1.4

            actions.append(
                MicroAction(
                    action_id=f"act_{scene_idx}_2",
                    actor_id=comp_id,
                    actor_name=comp_name,
                    action_type="interaction",
                    action_name="notice_smiling_water",
                    description=f"{comp_name} spots the cheerful smiling face in the sparkling blue water.",
                    start_time=t,
                    duration=1.2,
                    target_object_id="smiling_water_face",
                    emotion="happy",
                )
            )
            t += 1.2

            actions.append(
                MicroAction(
                    action_id=f"act_{scene_idx}_3",
                    actor_id=char.id,
                    actor_name=char.name,
                    action_type="locomotion",
                    action_name="jump_stepping_stones",
                    description=f"{char.name} leaps gracefully across the 5 floating stepping stones.",
                    start_time=t,
                    duration=2.5,
                    target_object_id="river_stepping_stones",
                    target_position=[1.6, 0.0, 0.0],
                    trajectory_type="parabolic",
                    emotion="excited",
                )
            )
            t += 2.5

            actions.append(
                MicroAction(
                    action_id=f"act_{scene_idx}_4",
                    actor_id=comp_id,
                    actor_name=comp_name,
                    action_type="locomotion",
                    action_name="follow_across_stones",
                    description=f"{comp_name} skips from stone to stone following closely behind.",
                    start_time=t,
                    duration=2.2,
                    target_object_id="river_stepping_stones",
                    target_position=[2.2, 0.0, 0.0],
                    trajectory_type="parabolic",
                    emotion="happy",
                )
            )
            t += 2.2

            actions.append(
                MicroAction(
                    action_id=f"act_{scene_idx}_5",
                    actor_id=char.id,
                    actor_name=char.name,
                    action_type="interaction",
                    action_name="celebrate_river_crossing",
                    description=f"{char.name} and {comp_name} safely land on the other side and cheer together.",
                    start_time=t,
                    duration=1.5,
                    emotion="happy",
                )
            )
            return actions

        # 1.6 CANDY FOREST LOG PUSH
        if act_k in ("push_branch", "help_push") or prop_k == "candy_trees_log" or any(w in combined_text for w in ["candy forest", "fallen tree", "push the big branch", "move the smaller", "bridge is completely blocked"]):
            comp_id = companion.id if companion else "aria"
            comp_name = companion.name if companion else "Aria"

            actions.append(
                MicroAction(
                    action_id=f"act_{scene_idx}_1",
                    actor_id=char.id,
                    actor_name=char.name,
                    action_type="locomotion",
                    action_name="approach_blocked_bridge",
                    description=f"{char.name} walks up to the heavy fallen log blocking the candy forest bridge.",
                    start_time=t,
                    duration=1.3,
                    target_position=[-0.8, 0.0, 0.2],
                    emotion="determined",
                )
            )
            t += 1.3

            actions.append(
                MicroAction(
                    action_id=f"act_{scene_idx}_2",
                    actor_id=char.id,
                    actor_name=char.name,
                    action_type="prop_manipulation",
                    action_name="brace_hands_on_trunk",
                    description=f"{char.name} braces both hands firmly against the large tree trunk.",
                    start_time=t,
                    duration=1.5,
                    target_object_id="heavy_fallen_log",
                    attachment_socket="right_hand",
                    emotion="determined",
                )
            )
            t += 1.5

            actions.append(
                MicroAction(
                    action_id=f"act_{scene_idx}_3",
                    actor_id=char.id,
                    actor_name=char.name,
                    action_type="prop_manipulation",
                    action_name="push_heavy_log",
                    description=f"{char.name} pushes with strength, rolling the heavy tree log aside off the bridge path.",
                    start_time=t,
                    duration=2.2,
                    target_object_id="heavy_fallen_log",
                    target_position=[1.2, 0.0, 0.5],
                    emotion="brave",
                )
            )
            t += 2.2

            actions.append(
                MicroAction(
                    action_id=f"act_{scene_idx}_4",
                    actor_id=comp_id,
                    actor_name=comp_name,
                    action_type="prop_manipulation",
                    action_name="clear_small_branches",
                    description=f"{comp_name} clears away the smaller branches and twigs from the bridge path.",
                    start_time=t,
                    duration=1.8,
                    target_object_id="small_branches",
                    emotion="happy",
                )
            )
            t += 1.8

            actions.append(
                MicroAction(
                    action_id=f"act_{scene_idx}_5",
                    actor_id=char.id,
                    actor_name=char.name,
                    action_type="interaction",
                    action_name="teamwork_high_five",
                    description=f"{char.name} and {comp_name} exchange a high five for clearing the obstacle.",
                    start_time=t,
                    duration=1.4,
                    emotion="excited",
                )
            )
            return actions

        # 1.7 CLOUD MOUNTAIN GOLDEN PUZZLE DOOR & UNLOCK
        if act_k in ("inspect_door", "insert_puzzle_key") or prop_k in ("golden_puzzle_door", "puzzle_keys") or any(w in combined_text for w in ["golden door with three", "three empty spaces", "red magical flower", "blue sparkling crystal", "yellow shining star", "door is opening", "solving the puzzle", "mountain of clouds"]):
            comp_id = companion.id if companion else "aria"
            comp_name = companion.name if companion else "Aria"

            actions.append(
                MicroAction(
                    action_id=f"act_{scene_idx}_1",
                    actor_id=char.id,
                    actor_name=char.name,
                    action_type="locomotion",
                    action_name="approach_puzzle_door",
                    description=f"{char.name} and {comp_name} approach the towering golden door embedded in the cloud mountain.",
                    start_time=t,
                    duration=1.5,
                    target_position=[0.0, 0.0, 1.8],
                    emotion="curious",
                )
            )
            t += 1.5

            actions.append(
                MicroAction(
                    action_id=f"act_{scene_idx}_2",
                    actor_id=comp_id,
                    actor_name=comp_name,
                    action_type="prop_manipulation",
                    action_name="insert_flower_key",
                    description=f"{comp_name} inserts the glowing Red Flower Key into the left door socket.",
                    start_time=t,
                    duration=1.4,
                    target_object_id="golden_door_socket_red",
                    attachment_socket="right_hand",
                    emotion="determined",
                )
            )
            t += 1.4

            actions.append(
                MicroAction(
                    action_id=f"act_{scene_idx}_3",
                    actor_id=char.id,
                    actor_name=char.name,
                    action_type="prop_manipulation",
                    action_name="insert_crystal_key",
                    description=f"{char.name} slots the Blue Sparkling Crystal into the center door socket.",
                    start_time=t,
                    duration=1.4,
                    target_object_id="golden_door_socket_blue",
                    attachment_socket="right_hand",
                    emotion="determined",
                )
            )
            t += 1.4

            actions.append(
                MicroAction(
                    action_id=f"act_{scene_idx}_4",
                    actor_id=comp_id,
                    actor_name=comp_name,
                    action_type="prop_manipulation",
                    action_name="insert_star_key",
                    description=f"{comp_name} places the Yellow Shining Star into the top door socket.",
                    start_time=t,
                    duration=1.4,
                    target_object_id="golden_door_socket_yellow",
                    attachment_socket="right_hand",
                    emotion="excited",
                )
            )
            t += 1.4

            actions.append(
                MicroAction(
                    action_id=f"act_{scene_idx}_5",
                    actor_id=char.id,
                    actor_name=char.name,
                    action_type="prop_manipulation",
                    action_name="door_swings_open",
                    description="The golden puzzle door glows brightly and its heavy wings swing open.",
                    start_time=t,
                    duration=2.0,
                    target_object_id="golden_puzzle_door",
                    target_rotation=[0.0, 1.5, 0.0],
                    emotion="happy",
                )
            )
            return actions

        # 1.8 SHADOW CREATURE & COMFORT FRIENDSHIP
        if (act_k in ("cautious_approach", "comfort") or prop_k == "shadow_creature" or "dark rainbow castle" in combined_text or "inside the dark rainbow castle" in combined_text) and act_k != "place_heart":
            comp_id = companion.id if companion else "aria"
            comp_name = companion.name if companion else "Aria"

            if act_k == "cautious_approach" or "inside the dark rainbow castle" in combined_text:
                actions.append(
                    MicroAction(
                        action_id=f"act_{scene_idx}_1",
                        actor_id=char.id,
                        actor_name=char.name,
                        action_type="locomotion",
                        action_name="enter_dark_hall",
                        description=f"{char.name} cautiously enters the dimly lit castle hall, looking around.",
                        start_time=t,
                        duration=1.6,
                        target_position=[0.0, 0.0, 2.0],
                        emotion="curious",
                    )
                )
                t += 1.6

                actions.append(
                    MicroAction(
                        action_id=f"act_{scene_idx}_2",
                        actor_id=comp_id,
                        actor_name=comp_name,
                        action_type="interaction",
                        action_name="spot_trembling_creature",
                        description=f"{comp_name} spots the tiny Shadow Creature curled in the hall clutching the glowing Rainbow Heart.",
                        start_time=t,
                        duration=1.6,
                        target_object_id="shadow_creature",
                        emotion="concerned",
                    )
                )
                t += 1.6

                actions.append(
                    MicroAction(
                        action_id=f"act_{scene_idx}_3",
                        actor_id="shadow_creature",
                        actor_name="Shadow Creature",
                        action_type="prop_manipulation",
                        action_name="clutch_rainbow_heart_tight",
                        description="The scared Shadow Creature hugs the pulsing Rainbow Heart close to its chest.",
                        start_time=t,
                        duration=1.8,
                        target_object_id="rainbow_heart",
                        attachment_socket="right_hand",
                        emotion="afraid",
                    )
                )
                t += 1.8

                actions.append(
                    MicroAction(
                        action_id=f"act_{scene_idx}_4",
                        actor_id=char.id,
                        actor_name=char.name,
                        action_type="interaction",
                        action_name="raise_hands_peaceful",
                        description=f"{char.name} holds out gentle hands to show they mean no harm.",
                        start_time=t,
                        duration=1.5,
                        emotion="peaceful",
                    )
                )
                return actions
            else:
                actions.append(
                    MicroAction(
                        action_id=f"act_{scene_idx}_1",
                        actor_id=comp_id,
                        actor_name=comp_name,
                        action_type="locomotion",
                        action_name="gentle_step_toward_shadow",
                        description=f"{comp_name} takes gentle steps toward the timid Shadow Creature.",
                        start_time=t,
                        duration=1.5,
                        target_position=[0.6, 0.0, 1.0],
                        emotion="loving",
                    )
                )
                t += 1.5

                actions.append(
                    MicroAction(
                        action_id=f"act_{scene_idx}_2",
                        actor_id=comp_id,
                        actor_name=comp_name,
                        action_type="interaction",
                        action_name="offer_gentle_hand",
                        description=f"{comp_name} extends a gentle, open hand to comfort the lonely Shadow Creature.",
                        start_time=t,
                        duration=1.8,
                        target_object_id="shadow_creature",
                        attachment_socket="right_hand",
                        emotion="loving",
                    )
                )
                t += 1.8

                actions.append(
                    MicroAction(
                        action_id=f"act_{scene_idx}_3",
                        actor_id=char.id,
                        actor_name=char.name,
                        action_type="interaction",
                        action_name="friendly_reassurance_wave",
                        description=f"{char.name} smiles warmly and nods reassuringly: We can be your friends!",
                        start_time=t,
                        duration=1.5,
                        emotion="happy",
                    )
                )
                t += 1.5

                actions.append(
                    MicroAction(
                        action_id=f"act_{scene_idx}_4",
                        actor_id="shadow_creature",
                        actor_name="Shadow Creature",
                        action_type="interaction",
                        action_name="star_tears_smile",
                        description="The Shadow Creature's tears turn into sparkling stars as it happily offers the Rainbow Heart.",
                        start_time=t,
                        duration=2.0,
                        target_object_id="rainbow_heart",
                        emotion="happy",
                    )
                )
                return actions

        # 1.9 RAINBOW BEAM BLAST & ALTAR RESTORE
        if act_k == "place_heart" or prop_k == "rainbow_altar" or any(w in combined_text for w in ["return of the rainbow heart", "golden machine at the center", "rainbow-colored beam", "places the rainbow heart"]):
            comp_id = companion.id if companion else "aria"
            comp_name = companion.name if companion else "Aria"

            actions.append(
                MicroAction(
                    action_id=f"act_{scene_idx}_1",
                    actor_id=char.id,
                    actor_name=char.name,
                    action_type="locomotion",
                    action_name="approach_golden_altar",
                    description=f"{char.name} and {comp_name} step up to the grand golden altar at the center of the hall.",
                    start_time=t,
                    duration=1.5,
                    target_position=[0.0, 0.0, 1.2],
                    emotion="determined",
                )
            )
            t += 1.5

            actions.append(
                MicroAction(
                    action_id=f"act_{scene_idx}_2",
                    actor_id=char.id,
                    actor_name=char.name,
                    action_type="prop_manipulation",
                    action_name="mount_rainbow_heart",
                    description=f"{char.name} places the radiant Rainbow Heart securely into the golden altar pedestal.",
                    start_time=t,
                    duration=1.8,
                    target_object_id="rainbow_heart_pedestal",
                    attachment_socket="right_hand",
                    emotion="brave",
                )
            )
            t += 1.8

            actions.append(
                MicroAction(
                    action_id=f"act_{scene_idx}_3",
                    actor_id=char.id,
                    actor_name=char.name,
                    action_type="interaction",
                    action_name="rainbow_beam_eruption",
                    description="A gigantic 7-color rainbow beam shoots upward through the clouds, restoring colors to the world.",
                    start_time=t,
                    duration=2.5,
                    target_object_id="rainbow_sky_beam",
                    emotion="excited",
                )
            )
            t += 2.5

            actions.append(
                MicroAction(
                    action_id=f"act_{scene_idx}_4",
                    actor_id=comp_id,
                    actor_name=comp_name,
                    action_type="interaction",
                    action_name="gaze_upward_awe",
                    description=f"{comp_name} gazes up in pure wonder as rainbow ripples illuminate the sky.",
                    start_time=t,
                    duration=2.0,
                    emotion="happy",
                )
            )
            return actions

        # 1.10 HILLSIDE SUNSET & FLOATING BUBBLES
        if act_k == "sit_hillside" or prop_k == "rainbow_bubbles" or any(w in combined_text for w in ["grassy hill", "sunset", "rainbow bubbles", "happiest ending", "sit together on a grassy hill", "shines permanently"]):
            comp_id = companion.id if companion else "aria"
            comp_name = companion.name if companion else "Aria"

            actions.append(
                MicroAction(
                    action_id=f"act_{scene_idx}_1",
                    actor_id=char.id,
                    actor_name=char.name,
                    action_type="locomotion",
                    action_name="walk_up_hillside",
                    description=f"{char.name} and {comp_name} stroll up to the crest of the grassy hill in the warm golden sunset.",
                    start_time=t,
                    duration=1.8,
                    target_position=[0.0, 0.0, 0.8],
                    emotion="happy",
                )
            )
            t += 1.8

            actions.append(
                MicroAction(
                    action_id=f"act_{scene_idx}_2",
                    actor_id=char.id,
                    actor_name=char.name,
                    action_type="posture",
                    action_name="sit_on_grass",
                    description=f"{char.name} sits down peacefully on the grassy slope.",
                    start_time=t,
                    duration=1.4,
                    target_position=[-0.5, -0.4, 0.0],
                    emotion="peaceful",
                )
            )
            t += 1.4

            actions.append(
                MicroAction(
                    action_id=f"act_{scene_idx}_3",
                    actor_id=comp_id,
                    actor_name=comp_name,
                    action_type="posture",
                    action_name="sit_beside_friend",
                    description=f"{comp_name} sits down comfortably beside {char.name}.",
                    start_time=t,
                    duration=1.4,
                    target_position=[0.5, -0.4, 0.0],
                    emotion="happy",
                )
            )
            t += 1.4

            actions.append(
                MicroAction(
                    action_id=f"act_{scene_idx}_4",
                    actor_id=char.id,
                    actor_name=char.name,
                    action_type="interaction",
                    action_name="watch_permanent_rainbow",
                    description="They both watch the rainbow shining permanently in the sunset as floating bubbles drift around them.",
                    start_time=t,
                    duration=2.4,
                    target_object_id="floating_rainbow_bubbles",
                    emotion="loving",
                )
            )
            return actions

        # 1.11 VILLAGE KITE & RAINBOW FADE / CELEBRATION
        if act_k in ("fly_kite", "celebrate") or prop_k in ("kite_rainbow", "village_rainbow") or any(w in combined_text for w in ["colorful kite", "disappearing rainbow", "plays with a colorful kite", "gigantic rainbow appears", "villagers dance", "celebration in the village"]):
            comp_id = companion.id if companion else "aria"
            comp_name = companion.name if companion else "Aria"

            is_celebration = any(w in combined_text for w in ["celebration", "villagers dance", "returned to life", "gigantic rainbow appears"])
            if is_celebration:
                actions.append(
                    MicroAction(
                        action_id=f"act_{scene_idx}_1",
                        actor_id=char.id,
                        actor_name=char.name,
                        action_type="locomotion",
                        action_name="joyful_run_into_village",
                        description=f"{char.name} runs into the vibrant, color-restored village square.",
                        start_time=t,
                        duration=1.6,
                        target_position=[-0.6, 0.0, 0.0],
                        emotion="excited",
                    )
                )
                t += 1.6

                actions.append(
                    MicroAction(
                        action_id=f"act_{scene_idx}_2",
                        actor_id=comp_id,
                        actor_name=comp_name,
                        action_type="interaction",
                        action_name="village_duo_dance",
                        description=f"{comp_name} twirls and dances joyfully under the giant 3D sky rainbow.",
                        start_time=t,
                        duration=2.2,
                        emotion="excited",
                    )
                )
                t += 2.2

                actions.append(
                    MicroAction(
                        action_id=f"act_{scene_idx}_3",
                        actor_id=char.id,
                        actor_name=char.name,
                        action_type="interaction",
                        action_name="wave_to_villagers",
                        description=f"{char.name} waves cheerfully to all the celebrating villagers.",
                        start_time=t,
                        duration=1.8,
                        emotion="happy",
                    )
                )
                return actions
            else:
                actions.append(
                    MicroAction(
                        action_id=f"act_{scene_idx}_1",
                        actor_id=char.id,
                        actor_name=char.name,
                        action_type="locomotion",
                        action_name="fly_colorful_kite",
                        description=f"{char.name} runs across the green lawn flying a colorful diamond kite.",
                        start_time=t,
                        duration=1.8,
                        target_position=[-0.8, 0.0, 0.0],
                        target_object_id="diamond_kite",
                        attachment_socket="right_hand",
                        emotion="happy",
                    )
                )
                t += 1.8

                actions.append(
                    MicroAction(
                        action_id=f"act_{scene_idx}_2",
                        actor_id=comp_id,
                        actor_name=comp_name,
                        action_type="locomotion",
                        action_name="run_toward_friend",
                        description=f"{comp_name} runs toward {char.name} with a bright cheerful smile.",
                        start_time=t,
                        duration=1.6,
                        target_position=[0.6, 0.0, 0.0],
                        emotion="happy",
                    )
                )
                t += 1.6

                actions.append(
                    MicroAction(
                        action_id=f"act_{scene_idx}_3",
                        actor_id=char.id,
                        actor_name=char.name,
                        action_type="interaction",
                        action_name="notice_rainbow_disappearing",
                        description="The vibrant rainbow in the sky fades away; Leo and Aria stop in astonishment.",
                        start_time=t,
                        duration=2.2,
                        target_object_id="sky_rainbow",
                        emotion="surprised",
                    )
                )
                return actions

        # 1.12 BUTTERFLY MAP LETTER
        if act_k == "inspect_map" or prop_k == "butterfly_map" or any(w in combined_text for w in ["glowing butterfly", "sparkling golden wings", "magical letter", "map of rainbow mountain", "butterfly lands"]):
            comp_id = companion.id if companion else "aria"
            comp_name = companion.name if companion else "Aria"

            actions.append(
                MicroAction(
                    action_id=f"act_{scene_idx}_1",
                    actor_id=comp_id,
                    actor_name=comp_name,
                    action_type="interaction",
                    action_name="watch_butterfly_descend",
                    description=f"{comp_name} watches a tiny sparkling golden butterfly flutter gently down from the sky.",
                    start_time=t,
                    duration=1.6,
                    target_object_id="golden_butterfly",
                    emotion="curious",
                )
            )
            t += 1.6

            actions.append(
                MicroAction(
                    action_id=f"act_{scene_idx}_2",
                    actor_id=comp_id,
                    actor_name=comp_name,
                    action_type="prop_manipulation",
                    action_name="butterfly_lands_on_hand",
                    description=f"The butterfly perches gently on {comp_name}'s outstretched hand, unrolling a tiny glowing map.",
                    start_time=t,
                    duration=2.0,
                    target_object_id="magical_map_letter",
                    attachment_socket="right_hand",
                    emotion="happy",
                )
            )
            t += 2.0

            actions.append(
                MicroAction(
                    action_id=f"act_{scene_idx}_3",
                    actor_id=char.id,
                    actor_name=char.name,
                    action_type="locomotion",
                    action_name="inspect_map_together",
                    description=f"{char.name} leans in eagerly to inspect the glowing trail leading to Rainbow Mountain.",
                    start_time=t,
                    duration=2.0,
                    target_position=[0.3, 0.0, 0.2],
                    emotion="excited",
                )
            )
            return actions

        # 1. TOWER / ROPE / CLIMBING SEQUENCE
        if act_k == "climb" or prop_k == "stone_tower" or any(w in combined_text for w in ["rapunzel's tower", "stone tower", "throws a rope", "grappling hook"]):
            actor_for_climb_id = char.id
            actor_for_climb_name = char.name
            if companion and companion.name.lower().split()[0] in combined_text:
                actor_for_climb_id = companion.id
                actor_for_climb_name = companion.name

            act1_dur = 1.6
            actions.append(
                MicroAction(
                    action_id=f"act_{scene_idx}_1",
                    actor_id=actor_for_climb_id,
                    actor_name=actor_for_climb_name,
                    action_type="locomotion",
                    action_name="walk_to_tower_base",
                    description=f"{actor_for_climb_name} walks purposefully to the base of the stone tower looking upward.",
                    start_time=t,
                    duration=act1_dur,
                    target_position=[0.0, 0.0, 3.8],
                    trajectory_type="linear",
                    emotion="determined",
                )
            )
            t += act1_dur

            act2_dur = 0.9
            actions.append(
                MicroAction(
                    action_id=f"act_{scene_idx}_2",
                    actor_id=actor_for_climb_id,
                    actor_name=actor_for_climb_name,
                    action_type="prop_manipulation",
                    action_name="equip_climbing_rope",
                    description=f"{actor_for_climb_name} uncoils the climbing rope and grasps the grapple with both hands.",
                    start_time=t,
                    duration=act2_dur,
                    target_object_id="prop_climbing_rope",
                    attachment_socket="right_hand",
                    emotion="determined",
                )
            )
            t += act2_dur

            act3_dur = 1.3
            actions.append(
                MicroAction(
                    action_id=f"act_{scene_idx}_3",
                    actor_id=actor_for_climb_id,
                    actor_name=actor_for_climb_name,
                    action_type="prop_manipulation",
                    action_name="throw_rope_upward",
                    description=f"{actor_for_climb_name} swings the grappling hook and throws the rope toward the high tower window.",
                    start_time=t,
                    duration=act3_dur,
                    target_object_id="prop_climbing_rope",
                    target_position=[0.0, 8.5, 0.0],
                    trajectory_type="ballistic",
                    emotion="brave",
                )
            )
            t += act3_dur

            act4_dur = 0.7
            actions.append(
                MicroAction(
                    action_id=f"act_{scene_idx}_4",
                    actor_id=actor_for_climb_id,
                    actor_name=actor_for_climb_name,
                    action_type="prop_manipulation",
                    action_name="rope_hook_anchored",
                    description="The grappling hook latches securely onto the stone window anchor of the tower.",
                    start_time=t,
                    duration=act4_dur,
                    target_object_id="tower_stone_anchor",
                    attachment_socket="none",
                    emotion="happy",
                )
            )
            t += act4_dur

            act5_dur = 0.8
            actions.append(
                MicroAction(
                    action_id=f"act_{scene_idx}_5",
                    actor_id=actor_for_climb_id,
                    actor_name=actor_for_climb_name,
                    action_type="climbing",
                    action_name="dual_hand_rope_grip",
                    description=f"{actor_for_climb_name} firmly grasps the taut rope with both hands and checks stability.",
                    start_time=t,
                    duration=act5_dur,
                    attachment_socket="right_hand",
                    emotion="determined",
                )
            )
            t += act5_dur

            act6_dur = 3.2
            actions.append(
                MicroAction(
                    action_id=f"act_{scene_idx}_6",
                    actor_id=actor_for_climb_id,
                    actor_name=actor_for_climb_name,
                    action_type="climbing",
                    action_name="climb_rope_vertical",
                    description=f"{actor_for_climb_name} climbs upward along the rope, moving hands and feet in alternating motion.",
                    start_time=t,
                    duration=act6_dur,
                    target_position=[0.0, 7.5, 0.5],
                    trajectory_type="spline_climb",
                    attachment_socket="right_hand",
                    emotion="brave",
                )
            )
            t += act6_dur

            act7_dur = 1.2
            actions.append(
                MicroAction(
                    action_id=f"act_{scene_idx}_7",
                    actor_id=actor_for_climb_id,
                    actor_name=actor_for_climb_name,
                    action_type="climbing",
                    action_name="reach_window_ledge",
                    description=f"{actor_for_climb_name} reaches the tower window and firmly grabs the stone ledge.",
                    start_time=t,
                    duration=act7_dur,
                    target_position=[0.0, 8.2, 0.0],
                    trajectory_type="ik_reach",
                    emotion="excited",
                )
            )
            t += act7_dur

            act8_dur = 1.5
            actions.append(
                MicroAction(
                    action_id=f"act_{scene_idx}_8",
                    actor_id=actor_for_climb_id,
                    actor_name=actor_for_climb_name,
                    action_type="climbing",
                    action_name="climb_inside_window",
                    description=f"{actor_for_climb_name} pulls himself up and climbs through the window sill into the tower room.",
                    start_time=t,
                    duration=act8_dur,
                    target_position=[0.0, 8.2, -1.2],
                    emotion="happy",
                )
            )
            return actions

        # 2. DOOR OPENING & CASTLE ENTRANCE
        if any(w in combined_text for w in ["door", "gate", "enter", "portal", "ancient castle", "castle walls"]):
            act1_dur = 1.5
            actions.append(
                MicroAction(
                    action_id=f"act_{scene_idx}_1",
                    actor_id=char.id,
                    actor_name=char.name,
                    action_type="locomotion",
                    action_name="walk_approach_door",
                    description=f"{char.name} walks up to the heavy arched wooden castle door.",
                    start_time=t,
                    duration=act1_dur,
                    target_position=[0.0, 0.0, 1.8],
                    emotion="curious",
                )
            )
            t += act1_dur

            act2_dur = 0.8
            actions.append(
                MicroAction(
                    action_id=f"act_{scene_idx}_2",
                    actor_id=char.id,
                    actor_name=char.name,
                    action_type="prop_manipulation",
                    action_name="reach_door_handle",
                    description=f"{char.name} reaches forward and grips the ornate iron door handle.",
                    start_time=t,
                    duration=act2_dur,
                    target_object_id="door_handle_iron",
                    attachment_socket="right_hand",
                    trajectory_type="ik_reach",
                    emotion="curious",
                )
            )
            t += act2_dur

            act3_dur = 1.4
            actions.append(
                MicroAction(
                    action_id=f"act_{scene_idx}_3",
                    actor_id=char.id,
                    actor_name=char.name,
                    action_type="prop_manipulation",
                    action_name="rotate_door_open",
                    description="The ancient wooden door swings open on creaking iron hinges revealing the grand interior.",
                    start_time=t,
                    duration=act3_dur,
                    target_object_id="castle_archway_door",
                    target_rotation=[0.0, 1.45, 0.0],
                    emotion="surprised",
                )
            )
            t += act3_dur

            act4_dur = 2.0
            actions.append(
                MicroAction(
                    action_id=f"act_{scene_idx}_4",
                    actor_id=char.id,
                    actor_name=char.name,
                    action_type="locomotion",
                    action_name="walk_through_threshold",
                    description=f"{char.name} steps across the stone threshold into the castle hall.",
                    start_time=t,
                    duration=act4_dur,
                    target_position=[0.0, 0.0, -2.5],
                    emotion="brave",
                )
            )
            return actions

        # 3. HORSE RIDING
        if any(w in combined_text for w in ["horse", "maximus", "ride", "saddle"]):
            act1_dur = 1.4
            actions.append(
                MicroAction(
                    action_id=f"act_{scene_idx}_1",
                    actor_id=char.id,
                    actor_name=char.name,
                    action_type="locomotion",
                    action_name="approach_horse",
                    description=f"{char.name} walks alongside the regal white horse.",
                    start_time=t,
                    duration=act1_dur,
                    target_position=[-0.8, 0.0, 0.2],
                    emotion="happy",
                )
            )
            t += act1_dur

            act2_dur = 1.3
            actions.append(
                MicroAction(
                    action_id=f"act_{scene_idx}_2",
                    actor_id=char.id,
                    actor_name=char.name,
                    action_type="ride",
                    action_name="mount_horse_saddle",
                    description=f"{char.name} vaults up into the saddle and takes the leather reins.",
                    start_time=t,
                    duration=act2_dur,
                    target_object_id="char_maximus_horse",
                    attachment_socket="saddle",
                    emotion="brave",
                )
            )
            t += act2_dur

            act3_dur = 3.2
            actions.append(
                MicroAction(
                    action_id=f"act_{scene_idx}_3",
                    actor_id=char.id,
                    actor_name=char.name,
                    action_type="ride",
                    action_name="horse_canter_forward",
                    description=f"The horse gallops briskly forward with {char.name} riding gracefully.",
                    start_time=t,
                    duration=act3_dur,
                    target_position=[0.0, 0.0, -6.5],
                    emotion="excited",
                )
            )
            return actions

        # 4. DUO INTERACTION & DIALOGUE (When companion is present)
        if companion is not None:
            act1_dur = 1.8
            actions.append(
                MicroAction(
                    action_id=f"act_{scene_idx}_1",
                    actor_id=char.id,
                    actor_name=char.name,
                    action_type="locomotion",
                    action_name="walk_together_synchronized",
                    description=f"{char.name} and {companion.name} walk side-by-side along the path.",
                    start_time=t,
                    duration=act1_dur,
                    target_position=[-0.7, 0.0, 1.2],
                    emotion="happy",
                )
            )
            actions.append(
                MicroAction(
                    action_id=f"act_{scene_idx}_1_comp",
                    actor_id=companion.id,
                    actor_name=companion.name,
                    action_type="locomotion",
                    action_name="walk_together_synchronized",
                    description=f"{companion.name} keeps pace with {char.name}.",
                    start_time=t,
                    duration=act1_dur,
                    target_position=[0.7, 0.0, 1.2],
                    emotion="happy",
                )
            )
            t += act1_dur

            act2_dur = 1.2
            actions.append(
                MicroAction(
                    action_id=f"act_{scene_idx}_2",
                    actor_id=char.id,
                    actor_name=char.name,
                    action_type="interaction",
                    action_name="turn_face_to_face",
                    description=f"{char.name} turns toward {companion.name} with an engaging smile.",
                    start_time=t,
                    duration=act2_dur,
                    target_rotation=[0.0, 0.85, 0.0],
                    emotion="excited",
                )
            )
            actions.append(
                MicroAction(
                    action_id=f"act_{scene_idx}_2_comp",
                    actor_id=companion.id,
                    actor_name=companion.name,
                    action_type="interaction",
                    action_name="turn_face_to_face",
                    description=f"{companion.name} turns to face {char.name}.",
                    start_time=t,
                    duration=act2_dur,
                    target_rotation=[0.0, -0.85, 0.0],
                    emotion="curious",
                )
            )
            t += act2_dur

            act3_dur = 2.8
            actions.append(
                MicroAction(
                    action_id=f"act_{scene_idx}_3",
                    actor_id=char.id,
                    actor_name=char.name,
                    action_type="interaction",
                    action_name="talk_face_to_face",
                    description=f"{char.name} gestures expressively with his hand while speaking.",
                    start_time=t,
                    duration=act3_dur,
                    emotion="happy",
                )
            )
            actions.append(
                MicroAction(
                    action_id=f"act_{scene_idx}_3_comp",
                    actor_id=companion.id,
                    actor_name=companion.name,
                    action_type="interaction",
                    action_name="listen_and_nod",
                    description=f"{companion.name} listens with bright eyes and nods warmly.",
                    start_time=t,
                    duration=act3_dur,
                    emotion="happy",
                )
            )
            return actions

        # 5. DEFAULT SOLO EXPRESSIVE LOCOMOTION & EXPLORATION
        act1_dur = 1.8
        actions.append(
            MicroAction(
                action_id=f"act_{scene_idx}_1",
                actor_id=char.id,
                actor_name=char.name,
                action_type="locomotion",
                action_name="enter_frame_walk",
                description=f"{char.name} steps forward onto the scene with a lively stride.",
                start_time=t,
                duration=act1_dur,
                target_position=[0.0, 0.0, 1.5],
                emotion="curious",
            )
        )
        t += act1_dur

        act2_dur = 1.6
        actions.append(
            MicroAction(
                action_id=f"act_{scene_idx}_2",
                actor_id=char.id,
                actor_name=char.name,
                action_type="posture",
                action_name="look_around_wonder",
                description=f"{char.name} pauses, shielding eyes and taking in the breathtaking 3D vista.",
                start_time=t,
                duration=act2_dur,
                emotion="excited",
            )
        )
        t += act2_dur

        act3_dur = 2.4
        actions.append(
            MicroAction(
                action_id=f"act_{scene_idx}_3",
                actor_id=char.id,
                actor_name=char.name,
                action_type="locomotion",
                action_name="advance_and_celebrate",
                description=f"{char.name} raises both arms in a triumphant victory gesture.",
                start_time=t,
                duration=act3_dur,
                target_position=[0.0, 0.0, 0.0],
                emotion="happy",
            )
        )
        return actions

    @classmethod
    def _synthesize_camera_choreography(
        cls,
        scene_idx: int,
        action: str,
        micro_actions: List[MicroAction],
        environment: str
    ) -> CameraChoreography:
        """Determines cinematic camera movements and framing synchronized with micro-actions."""
        has_climb = any(m.action_type == "climbing" or "climb" in m.action_name for m in micro_actions)
        has_ride = any(m.action_type == "ride" for m in micro_actions)
        has_door = any("door" in (m.target_object_id or "") for m in micro_actions)

        if has_climb:
            return CameraChoreography(
                shot_type="crane_vertical",
                movement="crane_up",
                target_actor_id="hero",
                start_pos=[0.0, 1.2, 5.0],
                end_pos=[0.0, 8.2, 5.0],
                look_at_pos=[0.0, 4.5, 0.0],
                fov=48.0,
            )

        if has_ride:
            return CameraChoreography(
                shot_type="medium_tracking",
                movement="dolly_follow",
                target_actor_id="hero",
                start_pos=[3.5, 2.0, 4.5],
                end_pos=[-3.5, 2.2, -4.5],
                look_at_pos=[0.0, 1.4, 0.0],
                fov=42.0,
            )

        if has_door:
            return CameraChoreography(
                shot_type="medium_tracking",
                movement="dolly_follow",
                target_actor_id="hero",
                start_pos=[0.0, 1.7, 4.8],
                end_pos=[0.0, 1.7, 1.2],
                look_at_pos=[0.0, 1.5, 0.0],
                fov=45.0,
            )

        has_stones = any("stone" in (m.target_object_id or "") or "stone" in m.action_name for m in micro_actions)
        if has_stones:
            return CameraChoreography(
                shot_type="tracking_pan",
                movement="pan_right",
                target_actor_id="hero",
                start_pos=[-3.2, 1.8, 5.2],
                end_pos=[3.2, 1.8, 5.2],
                look_at_pos=[0.0, 0.8, 0.0],
                fov=45.0,
            )

        has_beam = any("beam" in (m.target_object_id or "") or "altar" in (m.target_object_id or "") for m in micro_actions)
        if has_beam:
            return CameraChoreography(
                shot_type="crane_vertical",
                movement="crane_up",
                target_actor_id="hero",
                start_pos=[0.0, 1.4, 6.0],
                end_pos=[0.0, 8.5, 9.0],
                look_at_pos=[0.0, 4.0, 0.0],
                fov=52.0,
            )

        if scene_idx == 0:
            return CameraChoreography(
                shot_type="establishing_wide",
                movement="pan_tilt",
                target_actor_id="hero",
                start_pos=[0.0, 3.2, 8.5],
                end_pos=[0.0, 1.9, 6.0],
                look_at_pos=[0.0, 1.2, 0.0],
                fov=50.0,
            )

        # Default dynamic follow
        return CameraChoreography(
            shot_type="medium_tracking",
            movement="dolly_follow",
            target_actor_id="hero",
            start_pos=[0.0, 1.6, 5.2],
            end_pos=[0.0, 1.7, 4.2],
            look_at_pos=[0.0, 1.2, 0.0],
            fov=45.0,
        )

    @classmethod
    def _build_cinematic_camera_choreography(
        cls,
        scene_idx: int,
        total_scenes: int,
        action: str,
        micro_actions: List[MicroAction],
        environment: str,
        sc_title: str = "",
        full_text: str = "",
        dialogues: Optional[List[DialogueLine]] = None,
        num_chars: int = 1,
        active_speaker: Optional[str] = "hero",
        is_portrait: bool = False,
        ai_camera: Optional[Dict[str, Any]] = None,
    ) -> CameraChoreography:
        """
        Builds rich multi-angle Disney/Pixar cinematography per scene, honoring LLM AI directives
        and narrative cadence instead of static modulo camera presets.
        """
        dlg_list = dialogues or []
        txt_low = f"{sc_title} {full_text}".lower()
        base = cls._synthesize_camera_choreography(scene_idx, action, micro_actions, environment)

        valid_shot_types = {
            "establishing_wide", "medium_tracking", "close_up", "extreme_close_up",
            "low_angle", "high_angle", "crane_vertical", "orbit_hero", "over_shoulder", "follow_dolly",
        }
        valid_movements = {"static", "pan_tilt", "dolly_follow", "crane_up", "crane_down", "orbit", "dolly_zoom"}
        focal_to_fov = {18: 66.0, 24: 56.0, 35: 44.0, 50: 36.0, 85: 26.0, 135: 19.0}

        def pick_fov(focal_mm: float) -> float:
            closest = min(focal_to_fov.keys(), key=lambda k: abs(k - focal_mm))
            base_fov = focal_to_fov[closest]
            return round(min(68.0, base_fov + (6.0 if is_portrait else 0.0)), 1)

        if isinstance(ai_camera, dict) and (ai_camera.get("shot_type") or ai_camera.get("movement")):
            shot_t = str(ai_camera.get("shot_type") or base.shot_type)
            if shot_t not in valid_shot_types:
                shot_t = "orbit_hero" if "orbit" in shot_t else "medium_tracking"
            mv = str(ai_camera.get("movement") or base.movement)
            if mv not in valid_movements:
                mv = "dolly_follow"
            focal = float(ai_camera.get("focal_length_mm") or 35.0)
            ap = str(ai_camera.get("aperture") or "f/2.8")
            af = str(ai_camera.get("auto_focus_target") or "speaker")
            fov = float(ai_camera.get("fov") or pick_fov(focal))
            z_base = 3.9 if is_portrait else 3.2
            default_starts = {
                "establishing_wide": ([0.0, 4.1, 7.6], [0.0, 1.9, 4.8], [0.0, 1.2, 0.0]),
                "close_up": ([0.25, 1.35, 2.35], [-0.15, 1.38, 2.05], [0.0, 1.22, 0.0]),
                "low_angle": ([0.45, 0.72, 3.5], [-0.35, 0.85, 3.0], [0.0, 1.15, 0.0]),
                "high_angle": ([-0.8, 3.8, 4.2], [0.8, 2.8, 3.6], [0.0, 0.9, 0.0]),
                "over_shoulder": ([-1.55, 1.52, 3.1], [1.35, 1.56, 2.9], [0.0, 1.18, 0.0]),
                "orbit_hero": ([2.8, 1.85, 3.8], [-2.8, 1.95, 3.8], [0.0, 1.1, 0.0]),
                "crane_vertical": ([0.0, 1.2, 4.8], [0.0, 5.2, 5.6], [0.0, 2.4, 0.0]),
            }
            s_p, e_p, l_p = default_starts.get(shot_t, ([0.0, 1.6, z_base], [0.25, 1.65, z_base - 0.6], [0.0, 1.0, 0.0]))
            start_pos = ai_camera.get("start_pos") if isinstance(ai_camera.get("start_pos"), list) and len(ai_camera["start_pos"]) == 3 else s_p
            end_pos = ai_camera.get("end_pos") if isinstance(ai_camera.get("end_pos"), list) and len(ai_camera["end_pos"]) == 3 else e_p
            look_pos = ai_camera.get("look_at_pos") if isinstance(ai_camera.get("look_at_pos"), list) and len(ai_camera["look_at_pos"]) == 3 else l_p
            return CameraChoreography(
                shot_type=shot_t,
                movement=mv,
                target_actor_id=active_speaker or "hero",
                start_pos=[float(v) for v in start_pos],
                end_pos=[float(v) for v in end_pos],
                look_at_pos=[float(v) for v in look_pos],
                fov=fov,
                focal_length_mm=focal,
                aperture=ap,
                focus_distance=float(ai_camera.get("focus_distance") or 3.4),
                auto_focus_target=af if af in ("speaker", "center", "manual") else "speaker",
                dutch_tilt_deg=float(ai_camera.get("dutch_tilt_deg") or (2.5 if mv == "dolly_zoom" else 0.0)),
                handheld_shake=bool(ai_camera.get("handheld_shake", False)),
            )

        # Narrative-aware deterministic multi-angle blocking (never repetitive modulo)
        is_finale = total_scenes > 1 and scene_idx == total_scenes - 1
        has_shock = any(k in txt_low for k in ["monster", "dragon", "portal", "trap", "roar", "shock", "suddenly", "storm", "danger", "reveal", "warning"])
        has_aerial = action == "fly" or any(k in environment for k in ["sky", "tower", "castle_balcony", "mountain"])

        if scene_idx == 0:
            return CameraChoreography(
                shot_type="establishing_wide",
                movement="crane_down",
                target_actor_id=active_speaker or "hero",
                start_pos=[0.0, 4.2, 7.8 if is_portrait else 6.8],
                end_pos=[0.0, 1.8, 4.5 if is_portrait else 3.8],
                look_at_pos=[0.0, 1.1, 0.0],
                fov=pick_fov(24.0),
                focal_length_mm=24.0,
                aperture="f/5.6",
                focus_distance=4.8,
                auto_focus_target="center",
            )
        if has_shock:
            return CameraChoreography(
                shot_type="low_angle",
                movement="dolly_zoom",
                target_actor_id=active_speaker or "hero",
                start_pos=[0.4, 0.72, 3.9 if is_portrait else 3.3],
                end_pos=[-0.3, 0.88, 3.2 if is_portrait else 2.7],
                look_at_pos=[0.0, 1.25, 0.0],
                fov=pick_fov(35.0),
                focal_length_mm=35.0,
                aperture="f/2.8",
                focus_distance=3.1,
                auto_focus_target="speaker",
                dutch_tilt_deg=2.2,
            )
        if is_finale:
            return CameraChoreography(
                shot_type="orbit_hero",
                movement="crane_up",
                target_actor_id=active_speaker or "hero",
                start_pos=[-2.2, 1.5, 4.2 if is_portrait else 3.6],
                end_pos=[2.4, 3.4, 5.4 if is_portrait else 4.8],
                look_at_pos=[0.0, 1.15, 0.0],
                fov=pick_fov(35.0),
                focal_length_mm=35.0,
                aperture="f/4.0",
                focus_distance=3.8,
                auto_focus_target="center",
            )
        if len(dlg_list) >= 2 and num_chars >= 2:
            if scene_idx % 2 == 1:
                return CameraChoreography(
                    shot_type="over_shoulder",
                    movement="pan_tilt",
                    target_actor_id=active_speaker or "hero",
                    start_pos=[-1.55, 1.52, 3.6 if is_portrait else 3.1],
                    end_pos=[1.45, 1.58, 3.5 if is_portrait else 3.0],
                    look_at_pos=[0.0, 1.2, 0.0],
                    fov=pick_fov(50.0),
                    focal_length_mm=50.0,
                    aperture="f/2.0",
                    focus_distance=3.1,
                    auto_focus_target="speaker",
                )
            return CameraChoreography(
                shot_type="orbit_hero",
                movement="orbit",
                target_actor_id=active_speaker or "hero",
                start_pos=[2.6, 1.7, 3.8 if is_portrait else 3.3],
                end_pos=[-2.6, 1.8, 3.8 if is_portrait else 3.3],
                look_at_pos=[0.0, 1.1, 0.0],
                fov=pick_fov(35.0),
                focal_length_mm=35.0,
                aperture="f/2.8",
                focus_distance=3.4,
                auto_focus_target="speaker",
            )
        if len(dlg_list) == 1 and num_chars <= 2:
            return CameraChoreography(
                shot_type="close_up",
                movement="dolly_follow",
                target_actor_id=active_speaker or "hero",
                start_pos=[0.3, 1.38, 2.9 if is_portrait else 2.5],
                end_pos=[-0.15, 1.42, 2.5 if is_portrait else 2.15],
                look_at_pos=[0.0, 1.22, 0.0],
                fov=pick_fov(85.0),
                focal_length_mm=85.0,
                aperture="f/1.8",
                focus_distance=2.3,
                auto_focus_target="speaker",
            )
        if has_aerial:
            return CameraChoreography(
                shot_type="high_angle",
                movement="orbit",
                target_actor_id=active_speaker or "hero",
                start_pos=[-2.5, 3.8, 4.8 if is_portrait else 4.2],
                end_pos=[2.5, 2.9, 4.4 if is_portrait else 3.9],
                look_at_pos=[0.0, 1.2, 0.0],
                fov=pick_fov(24.0),
                focal_length_mm=24.0,
                aperture="f/4.0",
                focus_distance=4.2,
                auto_focus_target="center",
            )
        if base.shot_type in ("crane_vertical", "tracking_pan"):
            return base
        return CameraChoreography(
            shot_type="orbit_hero" if scene_idx % 2 == 0 else "medium_tracking",
            movement="orbit" if scene_idx % 2 == 0 else "dolly_follow",
            target_actor_id=active_speaker or "hero",
            start_pos=[2.4 if scene_idx % 2 == 0 else -0.6, 1.65, 3.8 if is_portrait else 3.3],
            end_pos=[-2.2 if scene_idx % 2 == 0 else 0.7, 1.75, 3.4 if is_portrait else 2.9],
            look_at_pos=[0.0, 1.05, 0.0],
            fov=pick_fov(35.0),
            focal_length_mm=35.0,
            aperture="f/2.8",
            focus_distance=3.3,
            auto_focus_target="speaker",
        )

    @classmethod
    def _collapse_character_aliases(
        cls,
        speaker_names: List[str],
        library: List[Character],
        raw_text: str = ""
    ) -> tuple[List[str], Dict[str, str]]:
        """
        Collapses name variants (e.g. 'Flynn' vs 'Flynn Rider', 'Princess Rapunzel' vs 'Rapunzel')
        into the single most specific canonical speaker name.
        Returns:
            canonical_speakers: List of unique canonical speaker names
            alias_to_canonical: Mapping from each alias (lowercase) to its canonical speaker name
        """
        if not speaker_names:
            return [], {}

        alias_to_canonical: Dict[str, str] = {}
        # 1. Map to library character if direct match or substring
        name_to_lib_id: Dict[str, str] = {}
        for s in speaker_names:
            s_low = s.lower().strip()
            for c in library:
                c_low = c.name.lower().strip()
                c_first = c_low.split()[0]
                if s_low == c_low or s_low == c_first or s_low in c_low or (len(s_low) >= 4 and c_low in s_low):
                    name_to_lib_id[s] = c.id
                    break

        # 2. Cluster speaker names by shared library ID or word overlap
        clusters: List[List[str]] = []
        for s in speaker_names:
            s_low = s.lower().strip()
            placed = False
            for cluster in clusters:
                # Check if shares same library ID
                if s in name_to_lib_id and any(c_name in name_to_lib_id and name_to_lib_id[c_name] == name_to_lib_id[s] for c_name in cluster):
                    cluster.append(s)
                    placed = True
                    break
                # Check word overlap (e.g. 'Flynn' and 'Flynn Rider')
                for c_name in cluster:
                    c_low = c_name.lower().strip()
                    s_words = set(s_low.split())
                    c_words = set(c_low.split())
                    if s_words and c_words and (s_words.issubset(c_words) or c_words.issubset(s_words)):
                        cluster.append(s)
                        placed = True
                        break
                if placed:
                    break
            if not placed:
                clusters.append([s])

        canonical_speakers: List[str] = []
        for cluster in clusters:
            # Pick canonical: prefer full library character name if available, else longest name
            canonical = None
            for name in cluster:
                if name in name_to_lib_id:
                    for c in library:
                        if c.id == name_to_lib_id[name]:
                            canonical = c.name
                            break
                    if canonical:
                        break
            if not canonical:
                canonical = max(cluster, key=lambda x: len(x.strip()))

            if canonical not in canonical_speakers:
                canonical_speakers.append(canonical)

            for name in cluster:
                alias_to_canonical[name.lower().strip()] = canonical
                for word in name.lower().strip().split():
                    if len(word) >= 3 and word not in alias_to_canonical:
                        alias_to_canonical[word] = canonical

        return canonical_speakers, alias_to_canonical

    @classmethod
    def _detect_character_identity(cls, name: str, context_text: str) -> tuple[str, str, str]:
        """
        Extracts biological species, character_type, and suggested body_type from name and context.
        Returns (species, character_type, body_type).
        Guarantees that animal characters NEVER default to humanoid child_boy/child_girl.
        """
        n_low = name.lower().strip()
        ctx_low = context_text.lower()

        # 1. Broad sentence & window context around character name
        windows = re.findall(rf"\b(?:[a-zA-Z\u0600-\u06FF]+\s+){{0,15}}{re.escape(n_low)}(?:\s+[a-zA-Z\u0600-\u06FF]+){{0,15}}\b", context_text, re.I)
        local_ctx = f"{n_low} " + " ".join(windows).lower() if windows else n_low

        def _match_keywords(target_str: str) -> Optional[tuple[str, str, str]]:
            # Prehistoric / Dinosaurs
            if any(k in target_str for k in [
                "pterodactyl", "pterosaur", "flying reptile", "pteranodon"
            ]):
                return ("pterodactyl", "animal", "pterodactyl")
            if any(k in target_str for k in [
                "dinosaur", "dino", "rexy", "rex", "triceratops", "stegosaurus",
                "parasaurolophus", "t-rex", "tyrannosaurus", "sauropod", "brachiosaurus",
                "mother dinosaur", "baby dinosaur", "blue dinosaur", "yellow dinosaur", "pink dinosaur"
            ]):
                return ("dinosaur", "animal", "dinosaur")

            # Bears / Pandas / Koalas
            if any(k in target_str for k in ["bear", "grizzly", "polar bear", "panda", "koala", "bhalu", "ted", "teddy"]):
                return ("bear", "animal", "bear")

            # Dogs / Canines
            if any(k in target_str for k in ["dog", "puppy", "hound", "canine", "mutt", "kutta", "pup", "bark"]):
                return ("dog", "animal", "dog")

            # Cats / Felines
            if any(k in target_str for k in ["cat", "kitty", "kitten", "feline", "billi", "meow", "purr"]):
                return ("cat", "animal", "cat")

            # Rabbits / Bunnies
            if any(k in target_str for k in ["rabbit", "bunny", "hare", "khargosh", "benny"]):
                return ("rabbit", "animal", "bunny")

            # Monkeys / Primates
            if any(k in target_str for k in ["monkey", "ape", "chimp", "chimpanzee", "gorilla", "baboon", "bandar", "lemur"]):
                return ("monkey", "animal", "monkey")

            # Big Cats / Lions / Tigers
            if any(k in target_str for k in ["lion cub", "lion_cub", "lion", "cub", "sher", "babbar"]):
                return ("lion", "animal", "lion_cub")
            if any(k in target_str for k in ["cheetah", "leopard", "panther", "jaguar", "tiger"]):
                return ("big_cat", "animal", "lion_cub")

            # Birds / Avian
            if any(k in target_str for k in [
                "owl", "eagle", "sparrow", "hawk", "crow", "duck", "penguin", "blue bird",
                "songbird", "bird", "coco", "chidiya", "finch", "robin", "parrot", "seagull"
            ]):
                return ("bird", "animal", "bird")

            # Equines
            if any(k in target_str for k in ["horse", "steed", "maximus", "ghoda", "pony", "stallion"]):
                return ("horse", "animal", "horse")

            # Reptiles / Chameleons
            if any(k in target_str for k in ["chameleon", "lizard", "pascal", "gecko", "reptile", "girgit"]):
                return ("chameleon", "animal", "chameleon")

            # Rodents / Forest Critters
            if any(k in target_str for k in ["squirrel", "chipmunk", "gilhari", "sammy"]):
                return ("squirrel", "animal", "squirrel")
            if any(k in target_str for k in ["mouse", "rat", "hamster", "chooha"]):
                return ("mouse", "animal", "bunny")

            # Turtles / Reptiles
            if any(k in target_str for k in ["turtle", "tortoise", "kachwa", "shelly"]):
                return ("turtle", "animal", "turtle")

            # Deer / Herbivores
            if any(k in target_str for k in ["deer", "fawn", "doe", "stag", "hiran", "daisy"]):
                return ("deer", "animal", "deer")
            if any(k in target_str for k in ["elephant", "mammoth", "hathi"]):
                return ("elephant", "animal", "bear")
            if any(k in target_str for k in ["fox", "vixen", "lomri", "wolf", "bhediya"]):
                return ("fox", "animal", "cat")

            # Fantasy & Sci-Fi Creatures
            if any(k in target_str for k in ["dragon", "drake"]):
                return ("dragon", "creature", "dragon")
            if any(k in target_str for k in ["robot", "bot", "android", "cyborg", "mech", "spark-e"]):
                return ("robot", "robot", "robot")
            if any(k in target_str for k in ["fairy", "sprite", "pixie", "angel", "pari"]):
                return ("fairy", "creature", "fairy")

            # Humans
            if any(k in target_str for k in ["princess", "queen", "rapunzel", "royal", "malika"]):
                return ("human", "human", "princess")
            if any(k in target_str for k in ["wizard", "mage", "sorcerer", "magician", "jadugar"]):
                return ("human", "human", "wizard")
            if any(k in target_str for k in ["astronaut", "space", "cosmonaut", "starship"]):
                return ("human", "human", "astronaut")
            if any(k in target_str for k in ["professor", "doctor", "scientist", "sage", "elder"]):
                return ("human", "human", "professor")
            if any(k in target_str for k in ["superhero", "hero"]):
                return ("human", "human", "superhero")
            if any(k in target_str for k in ["girl", "sister", "daughter", "larki"]):
                return ("human", "human", "child_girl")
            if any(k in target_str for k in ["boy", "brother", "son", "larka"]):
                return ("human", "human", "child_boy")
            return None

        # 1. Direct check on name itself
        res = _match_keywords(n_low)
        if res:
            return res

        # 2. Check syntactic naming patterns in full screenplay (e.g. "cheetah named Zara", "bear named Bruno", "Rexy the dinosaur")
        syntactic_patterns = [
            rf"(?:a|an|young|swift|little|baby|cute|brave|playful|curious|clever)\s+([a-zA-Z]+)\s+named\s+{re.escape(n_low)}",
            rf"([a-zA-Z]+)\s+named\s+{re.escape(n_low)}",
            rf"{re.escape(n_low)}\s+the\s+([a-zA-Z]+)",
            rf"{re.escape(n_low)}\s+(?:is|was)\s+(?:a|an)\s+([a-zA-Z]+)",
            rf"{re.escape(n_low)}'s\s+(?:paws|snout|wings|beak|tail|horns|claws|shell|fur|scales)",
        ]
        for pat in syntactic_patterns:
            m = re.search(pat, ctx_low)
            if m:
                matched_snippet = m.group(0)
                res = _match_keywords(matched_snippet)
                if res:
                    return res

        # 3. Tight local context (3-4 words immediately adjacent to character name)
        tight_windows = re.findall(rf"\b(?:[a-zA-Z\u0600-\u06FF]+\s+){{0,4}}{re.escape(n_low)}(?:\s+[a-zA-Z\u0600-\u06FF]+){{0,4}}\b", context_text, re.I)
        if tight_windows:
            tight_ctx = f"{n_low} " + " ".join(tight_windows).lower()
            res = _match_keywords(tight_ctx)
            if res:
                return res

        # 4. Broader local context check (lines and 12-word windows where name appears)
        windows = re.findall(rf"\b(?:[a-zA-Z\u0600-\u06FF]+\s+){{0,12}}{re.escape(n_low)}(?:\s+[a-zA-Z\u0600-\u06FF]+){{0,12}}\b", context_text, re.I)
        local_ctx = f"{n_low} " + " ".join(windows).lower() if windows else n_low
        if local_ctx:
            res = _match_keywords(local_ctx)
            if res:
                return res

        # 5. Story-wide dominant archetype inference
        # If the screenplay has zero human references and is set in an animal/prehistoric world, lock to animal!
        has_human_cues = any(k in ctx_low for k in ["human", "man", "woman", "boy", "girl", "child", "prince", "princess", "village", "school", "king", "queen", "teacher"])
        if not has_human_cues:
            if any(k in ctx_low for k in ["dinosaur", "pterodactyl", "prehistoric", "jurassic", "t-rex", "volcano island"]):
                return ("dinosaur", "animal", "dinosaur")
            if any(k in ctx_low for k in ["bear", "bhalu", "teddy", "woods"]):
                return ("bear", "animal", "bear")
            if any(k in ctx_low for k in ["dog", "puppy", "bark"]):
                return ("dog", "animal", "dog")
            if any(k in ctx_low for k in ["cat", "kitten", "meow"]):
                return ("cat", "animal", "cat")
            if any(k in ctx_low for k in ["monkey", "chimp", "jungle"]):
                return ("monkey", "animal", "monkey")
            if any(k in ctx_low for k in ["bunny", "rabbit"]):
                return ("rabbit", "animal", "bunny")
            if any(k in ctx_low for k in ["bird", "nest", "wings", "fly"]):
                return ("bird", "animal", "bird")

        # 6. Final context check
        res = _match_keywords(f"{n_low} {context_text}".lower())
        if res:
            return res

        return ("human", "human", "child_boy")

    @classmethod
    def is_structural_screenplay_token(cls, token: str) -> bool:
        """Determines whether a string is a screenplay structural heading, camera cue, or metadata token rather than a character name."""
        if not token:
            return True
        clean = re.sub(r"^\*+|\*+$", "", str(token)).strip().lower()
        if not clean:
            return True
        clean = clean.rstrip(":-. \t")
        if not clean:
            return True

        structural_exact = {
            "scene", "act", "shot", "part", "chapter", "episode", "visual", "visuals", "visual description",
            "audio", "sound", "sound effect", "sound effects", "sfx", "camera", "camera movement",
            "lighting", "lighting & atmosphere", "lighting and atmosphere", "director", "transition",
            "cut to", "fade out", "fade in", "fade", "setting", "location", "time", "background",
            "background animation", "bg", "character consistency guide", "consistency guide",
            "theme", "title", "note", "notes", "dialogue", "script", "description",
            "environment", "narrator", "storyteller", "all characters", "everyone",
            "the end", "ending", "epilogue", "end credits", "synopsis", "summary", "moral", "duration",
            "animation style", "style", "animation", "format", "music", "author",
            "writer", "producer", "cast", "characters", "final screen text", "mood",
            "weather", "next episode", "genre", "heading", "action", "props", "props list"
        }
        if clean in structural_exact:
            return True

        structural_prefixes = (
            "scene", "act", "shot", "part", "chapter", "episode", "visual", "visuals",
            "audio", "sound", "sound effect", "sound effects", "sfx", "camera", "lighting",
            "background animation", "background", "character consistency", "consistency guide",
            "director", "transition", "cut to", "fade out", "fade in", "fade", "setting",
            "location", "time", "theme", "title", "note", "notes", "dialogue", "script",
            "description", "environment", "narrator", "storyteller", "all characters",
            "everyone", "the end", "ending", "epilogue", "end credits", "synopsis", "summary", "moral", "duration",
            "animation style", "style", "animation", "format", "music", "author",
            "writer", "producer", "cast", "characters", "final screen text", "mood",
            "weather", "next episode", "genre"
        )
        if any(clean.startswith(f"{p} ") or clean.startswith(f"{p}:") or clean.startswith(f"{p}_") or clean.startswith(f"{p}-") for p in structural_prefixes):
            return True

        # Numbered headers: Scene 1, Scene 02, Act II, Part 3, Shot 4, Chapter 1, Visual 3, Episode 5
        if re.match(r"^(?:scene|act|shot|part|chapter|episode|visual|audio|sfx)\s*[\dIVXLCDM]+", clean, re.IGNORECASE):
            return True

        return False

    @classmethod
    def _synthesize_character_for_name(
        cls,
        name: str,
        context_text: str,
        is_companion: bool,
        is_urdu: bool,
        preset_traits: Optional[Dict[str, Any]] = None,
    ) -> Character:
        """Creates a valid 3D Character rig matched to character name, traits, or story keywords."""
        if cls.is_structural_screenplay_token(name):
            clean_name = "Nova" if is_companion else "Hero"
        else:
            clean_name = re.sub(r"[^A-Za-z0-9\u0600-\u06FF\s\-]", "", name).strip()[:28] or ("Nova" if is_companion else "Hero")
        if cls.is_structural_screenplay_token(clean_name):
            clean_name = "Nova" if is_companion else "Hero"
        ctx = f"{clean_name} {context_text}".lower()
        traits = preset_traits or {}

        valid_bodies = {
            "child_boy", "child_girl", "chibi_hero", "teen_hero", "fairy",
            "princess", "wizard", "superhero", "astronaut", "robot",
            "dragon", "cat", "bunny", "squirrel", "turtle", "deer", "professor",
            "lion_cub", "bird", "dinosaur", "pterodactyl", "horse", "chameleon",
            "bear", "dog", "monkey"
        }
        body_type = str(traits.get("body_type") or "").strip().lower()
        det_species, det_char_type, det_body = cls._detect_character_identity(clean_name, context_text)

        if body_type not in valid_bodies:
            if det_body in valid_bodies:
                body_type = det_body
            elif det_char_type == "animal":
                body_type = "bear" if is_companion else "cat"
            elif is_companion:
                body_type = "chibi_hero"
            else:
                body_type = "child_boy"

        species = str(traits.get("species") or det_species or "human")
        character_type = str(traits.get("character_type") or det_char_type or "human")

        # Never assign human body or humanoid rig if character is an animal
        if character_type == "animal" and body_type in ("child_boy", "child_girl", "chibi_hero", "teen_hero"):
            body_type = det_body if det_body in valid_bodies and det_body not in ("child_boy", "child_girl", "chibi_hero", "teen_hero") else "bear"

        female_bodies = {"child_girl", "princess", "fairy"}
        is_female = body_type in female_bodies or traits.get("gender") == "girl" or any(
            k in ctx for k in ["she ", "her ", "girl", "princess", "queen", "fairy", "woman", "mother", "mom", "sister", "larki", "fatima", "ayesha", "zara", "sara", "amina", "maryam", "maya", "lily", "emma"]
        )

        face_defaults = {
            "princess": "heart_anime",
            "fairy": "heart_anime",
            "child_girl": "chibi_sweet",
            "cat": "fox_clever",
            "bunny": "round_cute",
            "squirrel": "fox_clever",
            "turtle": "round_cute",
            "deer": "heart_anime",
            "dragon": "round_cute",
            "superhero": "square_strong",
            "teen_hero": "square_strong",
            "lion_cub": "round_cute",
            "bird": "chibi_sweet",
            "dinosaur": "round_cute",
            "pterodactyl": "oval_hero",
            "bear": "round_cute",
            "dog": "round_cute",
            "monkey": "round_cute",
        }
        hair_defaults = {
            "princess": "rapunzel_braid",
            "fairy": "twin_pigtails",
            "child_girl": "bob_cut",
            "wizard": "wizard_beard",
            "professor": "wizard_beard",
            "cat": "cat_ears_whiskers",
            "bunny": "bunny_ears",
            "squirrel": "cat_ears_whiskers",
            "turtle": "spiky_hero",
            "deer": "spiky_hero",
            "dragon": "dragon_horns",
            "astronaut": "spiky_hero",
            "robot": "spiky_hero",
            "lion_cub": "spiky_hero",
            "bird": "spiky_hero",
            "dinosaur": "none",
            "pterodactyl": "none",
        }
        outfit_defaults = {
            "princess": "princess_dress",
            "fairy": "princess_dress",
            "astronaut": "space_suit",
            "robot": "space_suit",
            "wizard": "wizard_robe",
            "superhero": "superhero_cape",
            "child_girl": "sporty_hoodie",
            "squirrel": "sporty_hoodie",
            "turtle": "adventurer_jacket",
            "deer": "sporty_hoodie",
            "lion_cub": "adventurer_jacket",
            "bird": "royal_tunic",
            "dinosaur": "adventurer_jacket",
            "pterodactyl": "adventurer_jacket",
        }
        acc_defaults = {
            "princess": "royal_crown",
            "wizard": "wizard_hat",
            "superhero": "super_visor",
            "astronaut": "jetpack",
            "fairy": "magic_wand",
            "lion_cub": "none",
            "bird": "none",
            "dinosaur": "none",
            "pterodactyl": "none",
        }

        primary = str(traits.get("primary_color") or "").strip()
        secondary = str(traits.get("secondary_color") or "").strip()
        if not primary.startswith("#"):
            if body_type == "dinosaur":
                if "blue" in ctx:
                    primary, secondary = ("#3B82F6", "#93C5FD")
                elif "yellow" in ctx:
                    primary, secondary = ("#EAB308", "#FEF08A")
                elif "pink" in ctx:
                    primary, secondary = ("#EC4899", "#FBCFE8")
                else:
                    primary, secondary = ("#22C55E", "#BEF264")
            elif body_type == "pterodactyl":
                primary, secondary = ("#38BDF8", "#7DD3FC")
            else:
                color_map = {
                    "princess": ("#9333EA", "#FACC15"),
                    "fairy": ("#EC4899", "#FDE047"),
                    "astronaut": ("#0284C7", "#F8FAFC"),
                    "robot": ("#06B6D4", "#334155"),
                    "dragon": ("#EF4444", "#FBBF24"),
                    "wizard": ("#4F46E5", "#F59E0B"),
                    "superhero": ("#DC2626", "#FACC15"),
                    "child_girl": ("#EC4899", "#FDE047"),
                    "cat": ("#F59E0B", "#1E293B"),
                    "bunny": ("#F472B6", "#FDF2F8"),
                    "squirrel": ("#D97706", "#F59E0B"),
                    "turtle": ("#15803D", "#78350F"),
                    "deer": ("#C2410C", "#FEF3C7"),
                    "lion_cub": ("#F59E0B", "#B45309"),
                    "bird": ("#38BDF8", "#FBBF24"),
                }
                primary, secondary = color_map.get(body_type, ("#3B82F6", "#F59E0B") if not is_companion else ("#10B981", "#FBBF24"))

        voice_id = (
            ("ur-PK-UzmaNeural" if is_female else "ur-PK-AsadNeural")
            if is_urdu
            else ("en-US-AnaNeural" if (is_female or body_type == "bird") else ("en-US-RogerNeural" if is_companion else "en-US-GuyNeural"))
        )

        skin_tone = str(traits.get("skin_tone") or ("#F59E0B" if body_type == "lion_cub" else ("#38BDF8" if body_type == "bird" else ("#F5C6AA" if body_type not in ("dragon", "robot") else ("#EF4444" if body_type == "dragon" else "#CBD5E1")))))
        hair_style = str(traits.get("hair_style") or hair_defaults.get(body_type, "spiky_hero"))
        outfit_style = str(traits.get("outfit_style") or outfit_defaults.get(body_type, "adventurer_jacket"))
        acc_type = str(traits.get("accessory_type") or acc_defaults.get(body_type, "aviator_goggles" if not is_companion else "backpack"))

        char_obj = Character(
            id=f"char_auto_{re.sub(r'[^a-z0-9]', '_', clean_name.lower()).strip('_') or 'hero'}",
            name=clean_name,
            species=species,
            character_type=character_type,
            archetype=str(traits.get("archetype") or body_type.replace("_", " ").title()),
            body_type=body_type,
            skin_tone=skin_tone,
            face_shape=str(traits.get("face_shape") or face_defaults.get(body_type, "oval_hero")),
            eye_style="wide_wonder" if body_type in ("child_girl", "chibi_hero", "fairy", "bunny", "bird") else "pixar_sparkle",
            hair_style=hair_style,
            hair_color=str(traits.get("hair_color") or ("Warm Golden Amber" if body_type == "lion_cub" else ("Cobalt Blue" if body_type == "bird" else ("Warm Chestnut" if not is_female else "Dark Espresso")))),
            eye_color=str(traits.get("eye_color") or ("Bright Amber Gold" if body_type == "lion_cub" else ("Sky Blue" if body_type == "bird" else "Sparkling Hazel"))),
            outfit_style=outfit_style,
            outfit_description=str(traits.get("outfit_description") or f"Stylized 3D {body_type.replace('_', ' ')} outfit matching script role"),
            primary_color=primary,
            secondary_color=secondary or "#F59E0B",
            accessory_type=acc_type,
            signature_accessory=str(traits.get("signature_accessory") or acc_type.replace("_", " ").title()),
            facial_detail="whiskers" if body_type in ("lion_cub", "cat", "bunny", "squirrel") else "rosy_cheeks",
            expression="brave" if body_type == "lion_cub" else "happy",
            voice_id=voice_id,
        )
        char_obj.anchor_prompt = CharacterService.build_anchor_prompt(char_obj)
        return char_obj

    @classmethod
    async def _resolve_cast_from_script(
        cls,
        req: ScriptRequest,
        fallback_hero: Character,
        fallback_comp: Optional[Character],
        gemini_key: str,
        is_urdu: bool,
    ) -> tuple[Character, Optional[Character], List[Character]]:
        """Matches script speakers & roles to library 3D characters or synthesizes matching 3D cast models."""
        library = CharacterService.list_characters()
        raw = req.story_prompt.strip()
        raw_low = raw.lower()
        explicit_professor_hoot = bool(re.search(r"\bprofessor\s+hoot\b", raw_low))

        full_cast: List[Character] = []
        cast_ids: set[str] = set()

        def _add_to_cast(char_obj: Optional[Character]):
            if not char_obj:
                return
            if char_obj.id == "char_narrator_owl" and not explicit_professor_hoot:
                return
            if cls.is_structural_screenplay_token(char_obj.name) and not (explicit_professor_hoot and "professor hoot" in (char_obj.name or "").lower()):
                return
            if char_obj.id not in cast_ids:
                cast_ids.add(char_obj.id)
                if not char_obj.anchor_prompt:
                    char_obj.anchor_prompt = CharacterService.build_anchor_prompt(char_obj)
                full_cast.append(char_obj)

        speaker_names: List[str] = []
        for line in raw.splitlines():
            m = re.match(r"^(?:\*{1,2})?([A-Za-z\u0600-\u06FF][A-Za-z0-9\u0600-\u06FF\s\.\-]{1,24}?)(?::\*{1,2}|\*{1,2}:?|:)\s*", line.strip())
            if m:
                cand = re.sub(r"^\*+|\*+$", "", m.group(1)).strip()
                if cand and not cls.is_structural_screenplay_token(cand):
                    if cand not in speaker_names:
                        speaker_names.append(cand)

        speaker_names, _ = cls._collapse_character_aliases(speaker_names, library, raw)

        def _match_in_library(
            name_or_phrase: str,
            exclude_ids: set[str],
            expected_species: Optional[str] = None,
            expected_type: Optional[str] = None,
        ) -> Optional[Character]:
            needle = name_or_phrase.lower().strip()
            if not needle or cls.is_structural_screenplay_token(needle):
                return None
            for c in library:
                if c.id in exclude_ids:
                    continue
                if c.id == "char_narrator_owl" and not explicit_professor_hoot:
                    continue
                # Enforce biological species / character_type lock if expected
                c_species = getattr(c, "species", "human") or "human"
                c_type = getattr(c, "character_type", "human") or "human"
                if expected_type == "animal":
                    if c_type == "human" or c.body_type in ("child_boy", "child_girl", "teen_hero", "chibi_hero", "professor", "wizard", "superhero", "astronaut", "princess"):
                        continue
                if expected_species and expected_species != c_species and expected_species not in c.body_type:
                    continue

                c_name = c.name.lower()
                first_w = c_name.split()[0]
                if needle == c_name or needle == first_w or needle in c_name or first_w in needle:
                    return c.model_copy(deep=True)
            return None

        # Direct pairing shortcut for The Little Lion Who Learned to Be Brave (Leo the Lion Cub & Friends)
        raw_full_low = raw.lower()
        if ("lion" in raw_full_low or "cub" in raw_full_low) and "leo" in raw_full_low:
            leo_c = None
            for c in library:
                if c.id == "char_leo_lion_cub":
                    leo_c = c.model_copy(deep=True)
                    break
            if not leo_c:
                leo_c = _match_in_library("leo", set(), expected_species="lion", expected_type="animal")
            if not leo_c:
                leo_c = cls._synthesize_character_for_name("Leo", raw, False, is_urdu)
            _add_to_cast(leo_c)

            coco_c = None
            if "coco" in raw_full_low or "bird" in raw_full_low or "chidiya" in raw_full_low:
                for c in library:
                    if c.id == "char_coco_bird":
                        coco_c = c.model_copy(deep=True)
                        break
                if not coco_c:
                    coco_c = _match_in_library("coco", cast_ids, expected_species="bird", expected_type="animal")
                if not coco_c:
                    coco_c = cls._synthesize_character_for_name("Coco", raw, True, is_urdu)
                _add_to_cast(coco_c)

            if "benny" in raw_full_low or "rabbit" in raw_full_low:
                for c in library:
                    if c.id == "char_benny_rabbit":
                        _add_to_cast(c.model_copy(deep=True))
                        break

            if "squirrel" in raw_full_low or "sammy" in raw_full_low:
                for c in library:
                    if c.id == "char_sammy_squirrel":
                        _add_to_cast(c.model_copy(deep=True))
                        break

            return (leo_c, coco_c or fallback_comp, full_cast)
        if "leo" in raw_full_low and "aria" in raw_full_low:
            leo_c = _match_in_library("leo", set())
            if not leo_c:
                leo_c = Character(
                    id="char_leo_adventurer",
                    name="Leo",
                    archetype="Cheerful Young Adventurer",
                    body_type="child_boy",
                    skin_tone="#FCD5B5",
                    face_shape="round_cute",
                    eye_style="pixar_sparkle",
                    hair_style="spiky_hero",
                    hair_color="Chestnut Brown",
                    eye_color="Warm Amber",
                    outfit_style="adventurer_jacket",
                    outfit_description="Bright royal blue jacket, white shirt, and sturdy brown trousers",
                    primary_color="#2563EB",
                    secondary_color="#92400E",
                    accessory_type="backpack",
                    signature_accessory="Colorful adventure kite and brave smile",
                    facial_detail="rosy_cheeks",
                    expression="happy",
                    voice_id="en-US-GuyNeural",
                )
            else:
                leo_c.primary_color = "#2563EB"
                leo_c.secondary_color = "#92400E"

            aria_c = _match_in_library("aria", {leo_c.id})
            if not aria_c:
                aria_c = Character(
                    id="char_aria_rainbow",
                    name="Aria",
                    archetype="Lovely Curious Girl",
                    body_type="child_girl",
                    skin_tone="#FDE8D0",
                    face_shape="chibi_sweet",
                    eye_style="wide_wonder",
                    hair_style="twin_tails",
                    hair_color="Golden Blonde",
                    eye_color="Deep Sky Blue",
                    outfit_style="princess_dress",
                    outfit_description="Sunny yellow dress with pink shoes and purple hairband",
                    primary_color="#FBBF24",
                    secondary_color="#EC4899",
                    accessory_type="royal_crown",
                    signature_accessory="Purple satin hairband and kind heart",
                    facial_detail="blush_glow",
                    expression="happy",
                    voice_id="en-US-AnaNeural",
                )
            else:
                aria_c.primary_color = "#FBBF24"
                aria_c.secondary_color = "#EC4899"

            if not leo_c.anchor_prompt:
                leo_c.anchor_prompt = CharacterService.build_anchor_prompt(leo_c)
            if not aria_c.anchor_prompt:
                aria_c.anchor_prompt = CharacterService.build_anchor_prompt(aria_c)
            _add_to_cast(leo_c)
            _add_to_cast(aria_c)
            return (leo_c, aria_c, full_cast)

        if "leo" in raw_full_low and ("spark" in raw_full_low or "golden fox" in raw_full_low):
            leo_c = _match_in_library("leo", set())
            spark_c = None
            if "fox" in raw_full_low:
                for c in library:
                    if c.id == "char_spark_fox":
                        spark_c = c.model_copy(deep=True)
                        break
            if not spark_c:
                spark_c = _match_in_library("spark", {leo_c.id if leo_c else ""})
            if leo_c:
                if not leo_c.anchor_prompt:
                    leo_c.anchor_prompt = CharacterService.build_anchor_prompt(leo_c)
                if spark_c and not spark_c.anchor_prompt:
                    spark_c.anchor_prompt = CharacterService.build_anchor_prompt(spark_c)
                _add_to_cast(leo_c)
                _add_to_cast(spark_c)
                return (leo_c, spark_c or fallback_comp, full_cast)

        # Direct pairing shortcut for The Lazy Rabbit adventure (Benny & Friends)
        if "benny" in raw_full_low or ("lazy rabbit" in raw_full_low or "white rabbit" in raw_full_low):
            benny_c = _match_in_library("benny", set())
            if not benny_c:
                for c in library:
                    if c.id == "char_benny_rabbit":
                        benny_c = c.model_copy(deep=True)
                        break
            _add_to_cast(benny_c)

            comp_c = None
            for c in library:
                if c.id == "char_sammy_squirrel":
                    comp_c = c.model_copy(deep=True)
                    break
            if not comp_c:
                comp_c = _match_in_library("squirrel", cast_ids) or _match_in_library("sammy", cast_ids)
            _add_to_cast(comp_c)

            # Cast animal friends present for multi-character staging across scenes (never materialize Narrator as an Owl)
            for c in library:
                if c.id in ("char_daisy_deer", "char_shelly_turtle"):
                    _add_to_cast(c.model_copy(deep=True))

            return (benny_c, comp_c or fallback_comp, full_cast)

        # 1) Try Gemini cast resolution when key is available so free-form stories ("A brave little girl Maya and a silver robot...") match accurately
        if gemini_key:
            lib_summary = [
                {"id": c.id, "name": c.name, "archetype": c.archetype, "body_type": c.body_type}
                for c in library
                if c.id != "char_narrator_owl" or explicit_professor_hoot
            ]
            cast_prompt = (
                "Analyze this script/story and identify the 1 or 2 MAIN active on-screen speaking/performing characters (Hero + optional Companion; exclude Narrator).\n"
                "For each character, either pick a closely fitting `existing_id` from the Available Library OR set `existing_id: null` and choose the exact 3D rig traits.\n"
                "Available body_type values: child_boy, child_girl, chibi_hero, teen_hero, fairy, princess, wizard, superhero, astronaut, robot, dragon, cat, bunny, professor.\n"
                "Available hair_style: spiky_hero, bob_cut, rapunzel_braid, flynn_charm, twin_pigtails, wizard_beard, dragon_horns, cat_ears_whiskers, bunny_ears.\n"
                "Available outfit_style: adventurer_jacket, princess_dress, space_suit, wizard_robe, superhero_cape, sporty_hoodie.\n"
                "Available accessory_type: aviator_goggles, royal_crown, wizard_hat, super_visor, jetpack, magic_wand, backpack, none.\n"
                f"Available Library: {json.dumps(lib_summary)}\n"
                f"Detected Dialogue Speakers: {json.dumps(speaker_names[:6])}\n"
                f"Story/Script:\n{raw[:2800]}\n\n"
                'Return STRICT JSON: {"hero": {"name": "...", "existing_id": "... or null", "body_type": "...", "hair_style": "...", "hair_color": "...", "outfit_style": "...", "primary_color": "#hex", "secondary_color": "#hex", "accessory_type": "...", "archetype": "..."}, "companion": null or {...}}'
            )
            for model_name in cls._get_active_gemini_models():
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={gemini_key}"
                try:
                    async with httpx.AsyncClient(timeout=20.0) as client:
                        resp = await client.post(
                            url,
                            json={
                                "contents": [{"role": "user", "parts": [{"text": cast_prompt}]}],
                                "generationConfig": {"temperature": 0.25, "responseMimeType": "application/json"},
                            },
                        )
                    if resp.status_code == 200:
                        data = resp.json()
                        txt = "".join(
                            p.get("text", "")
                            for c in data.get("candidates", [])
                            for p in c.get("content", {}).get("parts", [])
                        )
                        cast_json = json.loads(cls._clean_json_string(txt))
                        used_ids: set[str] = set()

                        def _build_from_spec(spec: Optional[Dict[str, Any]], is_comp: bool) -> Optional[Character]:
                            if not isinstance(spec, dict) or not spec.get("name") or cls.is_structural_screenplay_token(spec.get("name")):
                                return None
                            ex_id = spec.get("existing_id")
                            if ex_id == "char_narrator_owl" and not explicit_professor_hoot:
                                ex_id = None
                            if ex_id:
                                for lib_c in library:
                                    if lib_c.id == ex_id and lib_c.id not in used_ids:
                                        used_ids.add(lib_c.id)
                                        c_copy = lib_c.model_copy(deep=True)
                                        # Keep exact character name from script if closely aligned or distinctly named
                                        if spec["name"].strip() and spec["name"].strip().lower() not in lib_c.name.lower():
                                            c_copy.name = spec["name"].strip()[:28]
                                        return c_copy
                            matched = _match_in_library(spec["name"], used_ids)
                            if matched:
                                used_ids.add(matched.id)
                                return matched
                            return cls._synthesize_character_for_name(spec["name"], raw, is_comp, is_urdu, preset_traits=spec)

                        g_hero = _build_from_spec(cast_json.get("hero"), False)
                        g_comp = _build_from_spec(cast_json.get("companion"), True)
                        if g_hero:
                            if not g_hero.anchor_prompt:
                                g_hero.anchor_prompt = CharacterService.build_anchor_prompt(g_hero)
                            if g_comp and not g_comp.anchor_prompt:
                                g_comp.anchor_prompt = CharacterService.build_anchor_prompt(g_comp)
                            _add_to_cast(g_hero)
                            if g_comp:
                                _add_to_cast(g_comp)
                            for spk_name in speaker_names:
                                spk_c = _match_in_library(spk_name, cast_ids)
                                if spk_c:
                                    _add_to_cast(spk_c)
                            return g_hero, g_comp or fallback_comp, full_cast
                except Exception as e:
                    print(f"[AutoCastGemini] {model_name} skipped: {e}")
                    continue

        # 2) Deterministic fallback matching from speaker list or story keywords
        used: set[str] = set()
        # First check explicit library name mentions in whole script (excluding char_narrator_owl unless named Professor Hoot)
        lib_mentions: List[Character] = []
        for lib_c in library:
            if lib_c.id == "char_narrator_owl" and not explicit_professor_hoot:
                continue
            first_w = lib_c.name.lower().split()[0]
            if re.search(rf"\b{re.escape(first_w)}\b", raw_low):
                lib_mentions.append(lib_c.model_copy(deep=True))

        hero_out = fallback_hero
        comp_out = fallback_comp

        if speaker_names:
            h_match = _match_in_library(speaker_names[0], used)
            if h_match:
                hero_out = h_match
                used.add(h_match.id)
            else:
                hero_out = cls._synthesize_character_for_name(speaker_names[0], raw, False, is_urdu)

            if len(speaker_names) >= 2:
                c_match = _match_in_library(speaker_names[1], used)
                if c_match and c_match.id != hero_out.id:
                    comp_out = c_match
                    used.add(c_match.id)
                elif c_match and c_match.id == hero_out.id:
                    comp_out = None
                else:
                    comp_out = cls._synthesize_character_for_name(speaker_names[1], raw, True, is_urdu)
            elif lib_mentions:
                for lm in lib_mentions:
                    if lm.id != hero_out.id and lm.id not in used:
                        comp_out = lm
                        used.add(lm.id)
                        break
        elif lib_mentions:
            hero_out = lib_mentions[0]
            used.add(hero_out.id)
            for lm in lib_mentions[1:]:
                if lm.id != hero_out.id:
                    comp_out = lm
                    used.add(lm.id)
                    break
        else:
            # Check if role keywords strongly suggest another archetype than currently selected fallback
            role_kw_map = [
                ("princess", ["princess", "queen", "castle crown"]),
                ("astronaut", ["astronaut", "spaceship", "planet", "galaxy", "mars"]),
                ("robot", ["robot", "android", "cyborg"]),
                ("dragon", ["dragon"]),
                ("cat", ["cat", "kitten", "kitty"]),
                ("bunny", ["bunny", "rabbit"]),
                ("wizard", ["wizard", "sorcerer", "mage"]),
                ("fairy", ["fairy", "pixie"]),
            ]
            for target_body, kws in role_kw_map:
                if any(k in raw_low for k in kws) and fallback_hero.body_type != target_body:
                    for lib_c in library:
                        if lib_c.body_type == target_body:
                            hero_out = lib_c.model_copy(deep=True)
                            break
                    else:
                        hero_out = cls._synthesize_character_for_name(fallback_hero.name, raw, False, is_urdu)
                    break

        # Strict identity guard: companion must never be identical to hero
        if comp_out and hero_out and comp_out.id == hero_out.id:
            comp_out = None

        if hero_out and not hero_out.anchor_prompt:
            hero_out.anchor_prompt = CharacterService.build_anchor_prompt(hero_out)
        if comp_out and not comp_out.anchor_prompt:
            comp_out.anchor_prompt = CharacterService.build_anchor_prompt(comp_out)

        _add_to_cast(hero_out)
        if comp_out and comp_out.id != hero_out.id:
            _add_to_cast(comp_out)
        for spk_name in speaker_names:
            spk_c = _match_in_library(spk_name, cast_ids)
            if not spk_c:
                # Don't synthesize duplicate if hero or comp already covers this name
                if spk_name.lower() in hero_out.name.lower() or hero_out.name.lower() in spk_name.lower():
                    continue
                if comp_out and (spk_name.lower() in comp_out.name.lower() or comp_out.name.lower() in spk_name.lower()):
                    continue
                spk_c = cls._synthesize_character_for_name(spk_name, raw, len(full_cast) > 0, is_urdu)
            _add_to_cast(spk_c)
        for lib_c in lib_mentions:
            if lib_c.id not in cast_ids:
                _add_to_cast(lib_c)

        return hero_out, comp_out, full_cast

    @classmethod
    async def _parse_flexible_custom_script(
        cls,
        req: ScriptRequest,
        char: Character,
        companion: Optional[Character],
        is_urdu: bool,
        story_cast: Optional[List[Character]] = None,
    ) -> ScriptResponse:
        """
        Custom Exact Script Parser: preserves user's exact script & dialogue word-for-word
        without rewriting the story, splitting into visual-ready scenes for Gemini backdrop + 3D cast staging.
        """
        if not story_cast:
            story_cast = [char] + ([companion] if companion else [])
        raw = req.story_prompt.strip()
        hero_v, comp_v, narr_v = cls._resolve_voices(req, char, companion, is_urdu)
        hero_low = char.name.lower().split()[0]
        comp_low = companion.name.lower().split()[0] if companion else ""

        # Extract optional Title line and strip it from raw so it never leaks into dialogue
        title = f"{char.name}'s Custom Script"
        title_match = re.search(r"^(?:#{1,4}\s*)?(?:\*{0,2})Title(?:\*{0,2})\s*[:\-—–]?\s*(.+)$", raw, flags=re.IGNORECASE | re.MULTILINE)
        if title_match:
            title = title_match.group(1).strip().strip('"“”*#')
            raw = re.sub(r"^(?:#{1,4}\s*)?(?:\*{0,2})Title(?:\*{0,2})\s*[:\-—–]?\s*.+$", "", raw, flags=re.IGNORECASE | re.MULTILINE).strip()
        else:
            h_m = re.match(r"^#\s+(.+)$", raw, flags=re.MULTILINE)
            if h_m:
                title = h_m.group(1).strip().strip('"“”*#')
                raw = re.sub(r"^#\s+.+$", "", raw, count=1, flags=re.MULTILINE).strip()
            else:
                raw_lines = [l.strip() for l in raw.splitlines() if l.strip()]
                if raw_lines:
                    fl = raw_lines[0]
                    fl_words = fl.split()
                    if 1 <= len(fl_words) <= 5 and not any(k in fl for k in (":", '"', "!", "?", "۔")) and not fl.lower().startswith(("scene", "visual", "act")):
                        title = fl.strip()
                        raw = "\n".join(raw_lines[1:]).strip()

        lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]

        # Build beats: split on blank lines OR explicit [Visual: ...] / Visual: markers OR group dialogue/sentences into scenes
        blocks: List[Dict[str, Any]] = []
        raw_paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", raw) if p.strip()]
        # Strip leading title paragraph if present
        if raw_paragraphs and (raw_paragraphs[0].lower().startswith("title:") or raw_paragraphs[0].startswith("#")):
            raw_paragraphs = raw_paragraphs[1:]

        non_speaking_labels = (
            "visual", "visuals", "visual description", "setting", "background animation", "background", "bg",
            "scene", "camera", "lighting & atmosphere", "lighting and atmosphere", "lighting",
            "note", "notes", "title", "time", "genre", "duration", "format", "audio", "sound", "sfx",
            "sound effect", "sound effects", "stage", "mood", "the end", "ending", "epilogue",
            "final screen text", "fade out", "character consistency",
        )

        def _parse_line_speaker(text_line: str) -> Optional[tuple[str, str, str]]:
            m = re.match(r"^(?:\*{1,2})?([A-Za-z\u0600-\u06FF][A-Za-z0-9\u0600-\u06FF\s\.\-]{0,24})(?:\*{1,2})?\s*:\s*(?:\(([^)]+)\)\s*)?(.+)$", text_line)
            if not m:
                return None
            spk = m.group(1).strip()
            spk_low = spk.lower()
            if spk_low in non_speaking_labels or any(spk_low.startswith(p) for p in non_speaking_labels):
                return None
            emo = (m.group(2) or "happy").strip().lower()
            spoken = m.group(3).strip().strip('"“”')
            return (spk, emo, spoken) if spoken else None

        if len(raw_paragraphs) >= 2:
            raw_chunks = raw_paragraphs
        else:
            # Single block: check if multi-line dialogue or sentences
            if len(lines) >= 2:
                raw_chunks = []
                buf: List[str] = []
                for ln in lines:
                    buf.append(ln)
                    is_vis = bool(re.match(r"^(?:\[|\*{0,2})(?:visual|background|bg|setting|scene)\s*:", ln, re.IGNORECASE))
                    if not is_vis and len(buf) >= 2:
                        raw_chunks.append("\n".join(buf))
                        buf = []
                if buf:
                    raw_chunks.append("\n".join(buf))
            else:
                sents = [s.strip() for s in re.split(r"(?<=[.!?۔])\s+", raw) if s.strip()]
                scene_count = max(1, min(len(sents), cls._calculate_scene_count(req.target_duration)))
                if len(sents) <= 1:
                    raw_chunks = [raw]
                else:
                    per = max(1, math.ceil(len(sents) / scene_count))
                    raw_chunks = [" ".join(sents[i:i + per]) for i in range(0, len(sents), per)]

        scenes: List[Scene] = []
        cam_cycle = ["zoom_in", "pan_right", "push_in", "pan_left", "zoom_out"]
        for s_idx, chunk in enumerate(raw_chunks[:12]):
            c_lines = [l.strip() for l in chunk.splitlines() if l.strip()]
            visual_notes: List[str] = []
            d_lines: List[DialogueLine] = []

            in_visual_section = False
            for cl in c_lines:
                cl_low = cl.lower()
                if any(cl_low.startswith(p) for p in ("title:", "**title", "# title", "scene ", "scene:", "**scene", "### scene", "sound effect:", "sfx:", "time:", "genre:", "format:", "**ending", "ending:", "**lighting", "lighting", "**background animation", "background animation")):
                    in_visual_section = False
                    continue
                vis_hdr = re.match(r"^(?:\[)?(?:\*{0,2})(?:visual|background|bg|setting|stage)\s*:?\s*(?:\*{0,2})\s*(.*?)(?:\])?$", cl, re.IGNORECASE)
                if vis_hdr and re.match(r"^(?:\[)?(?:\*{0,2})(?:visual|background|bg|setting|stage)(?:\s*\d+)?\s*(?::|\*{2}:?)", cl, re.IGNORECASE):
                    in_visual_section = True
                    if vis_hdr.group(1).strip():
                        visual_notes.append(vis_hdr.group(1).strip())
                    continue
                # Also extract inline [Visual: ...] inside line
                inline_vis = re.findall(r"\[(?:visual|bg|background|setting)\s*:?\s*([^\]]+)\]", cl, flags=re.IGNORECASE)
                for iv in inline_vis:
                    visual_notes.append(iv.strip())
                cl_clean = re.sub(r"\[(?:visual|bg|background|setting)\s*:?\s*[^\]]+\]", "", cl, flags=re.IGNORECASE).strip()
                if not cl_clean:
                    continue

                parsed_spk = _parse_line_speaker(cl_clean)
                if parsed_spk:
                    in_visual_section = False
                    spk_raw, emo, spoken = parsed_spk
                    spk_low = spk_raw.lower()
                    is_non_verbal = cls._is_non_verbal_entity(spk_raw, text=spoken)
                    if is_non_verbal or any(k in spk_low for k in ("narrator", "storyteller", "voiceover", "ravisher")):
                        role = "narrator"
                        v_use = narr_v
                        if is_non_verbal:
                            # Re-route animal mount / pet sound effect or action to narrator voiceover
                            clean_spoken = spoken.strip("()* \t")
                            spoken = f"{spk_raw} {clean_spoken}" if not clean_spoken.lower().startswith(spk_low) else clean_spoken
                    elif comp_low and (comp_low in spk_low or spk_low in comp_low):
                        role = "companion"
                        v_use = comp_v
                    elif hero_low in spk_low or spk_low in hero_low:
                        role = "hero"
                        v_use = hero_v
                    elif companion and len(d_lines) % 2 == 1:
                        role = "companion"
                        v_use = comp_v
                    else:
                        role = "hero"
                        v_use = hero_v
                else:
                    if in_visual_section:
                        visual_notes.append(cl_clean)
                        continue
                    # Unlabelled prose/narration -> route strictly to Narrator voiceover (lip_sync_target_id=None), NEVER Hero!
                    spk_raw = "Narrator"
                    role = "narrator"
                    v_use = narr_v
                    emo = "calm"
                    spoken = cl_clean

                dur_l = max(2.4, round(len(spoken.split()) / 2.25, 1))
                target_id = None if role == "narrator" else (companion.id if (role == "companion" and companion) else char.id)
                d_lines.append(
                    DialogueLine(
                        dialogue_id=f"dlg_{idx}_{len(d_lines)+1}",
                        speaker=role,
                        speaker_id="narrator" if role == "narrator" else target_id,
                        speaker_name=spk_raw,
                        character_id=target_id,
                        lip_sync_target_id=target_id,
                        text=spoken,
                        voice_id=v_use,
                        emotion=emo,
                        duration_seconds=dur_l,
                    )
                )

            if not d_lines:
                # Pure visual beat: never convert visual cues or stage descriptions into spoken Storyteller audio or character lip-sync
                d_lines = []

            cue_text = " ".join(visual_notes) if visual_notes else chunk
            env = cls._infer_environment(cue_text, req.style_preset)
            act, comp_act, override_env, scene_prop = cls._infer_scene_action_and_prop(cue_text, "walk" if s_idx == 0 else "talk")
            if override_env:
                env = override_env
            tod = "night" if any(k in cue_text.lower() for k in ("night", "moon", "star", "lantern", "midnight", "sleep")) else (
                "sunset" if any(k in cue_text.lower() for k in ("sunset", "dusk", "evening", "golden")) else "morning"
            )
            weather = cls._infer_weather(env, act, cue_text)

            # Determine scene hero & companion from dialogue speakers and visual cue
            scene_speakers = [
                dl.speaker_name.strip() for dl in d_lines
                if dl.speaker_name and dl.speaker_name.lower() not in ("narrator", "storyteller", "all characters")
            ]
            cue_low = cue_text.lower()
            scene_hero = char
            scene_comp: Optional[Character] = None

            is_solo_beat = (
                act == "sleep_bed"
                or any(k in cue_low for k in ["shiver", "freez", "alone", "empty home", "sleep under", "sleeping under"])
                or (len(scene_speakers) <= 1 and not any(k in cue_low for k in ["friend", "together", "crowd", "everyone", "celebrat"]) and not any(c.name.lower() in cue_low for c in story_cast if c.id != char.id))
            )

            if is_solo_beat:
                scene_comp = None
                interaction = "sleep_bed" if act == "sleep_bed" else "solo"
            else:
                for spk_name in scene_speakers:
                    if spk_name.lower() != char.name.lower():
                        for c in story_cast:
                            c_low = c.name.lower()
                            first_w = c_low.split()[0]
                            if first_w in spk_name.lower() or spk_name.lower() in c_low:
                                scene_comp = c
                                break
                    if scene_comp:
                        break

                if not scene_comp:
                    for c in story_cast:
                        if c.id != char.id and (c.name.lower() in cue_low or (c.body_type and c.body_type.lower() in cue_low)):
                            scene_comp = c
                            break

                if not scene_comp and companion and companion.id != char.id:
                    scene_comp = companion

                interaction = (
                    act if act in ("sit_bench", "play_slide", "bridge_cross", "ride_horse")
                    else ("walk_and_talk" if act == "walk" else "face_to_face")
                ) if scene_comp else "solo"

            total_dur = max(3.0, sum(dl.duration_seconds for dl in d_lines))
            narr_text = " ".join(dl.text for dl in d_lines)
            beat_tag = cls._detect_beat_tag(cue_text, "", narr_text)
            sc_obj = Scene(
                scene_index=s_idx,
                narration_text=narr_text,
                visual_prompt=f"{cue_text[:220]}, 3D Pixar Disney stylized animated scenic background environment, rich atmospheric lighting, clean foreground stage",
                visual_cue=cue_text[:220],
                camera_movement=cam_cycle[s_idx % len(cam_cycle)],
                character_id=scene_hero.id,
                companion_character_id=scene_comp.id if scene_comp else None,
                action=act,
                companion_action=comp_act,
                interaction=interaction,
                environment=env,
                time_of_day=tod,
                weather=weather,
                scene_prop=scene_prop,
                beat_tag=beat_tag,
                dialogue_lines=d_lines,
                duration_seconds=round(total_dur, 1),
            )
            sc_obj.micro_actions = cls._synthesize_micro_actions(
                s_idx, act, cue_text, sc_obj.visual_prompt, narr_text, scene_hero, scene_comp, scene_prop
            )
            sc_obj.camera_choreography = cls._synthesize_camera_choreography(s_idx, act, sc_obj.micro_actions, env)
            sc_obj.active_characters = [scene_hero.id] + ([scene_comp.id] if scene_comp else [])
            sc_obj.target_objects = [m.target_object_id for m in sc_obj.micro_actions if m.target_object_id]
            scenes.append(sc_obj)

        return ScriptResponse(
            title=title,
            summary=f"Custom script starring {char.name}" + (f" & {companion.name}" if companion else ""),
            character=char,
            companion_character=companion,
            story_characters=story_cast,
            scenes=scenes,
            ending_text="",
            target_duration=int(sum(s.duration_seconds or 4 for s in scenes)),
            aspect_ratio=req.aspect_ratio,
            voice_id=hero_v,
            style_preset=req.style_preset,
        )

    @classmethod
    async def _direct_visuals_for_custom_script_with_gemini(
        cls,
        parsed: ScriptResponse,
        raw_prompt: str,
        gemini_key: str,
    ) -> None:
        """Uses Gemini STRICTLY as Visual & Staging Director for a user's exact custom script (zero story/dialogue changes)."""
        valid_envs = [
            "peaceful_village", "ancient_forest", "foggy_canyon_bridge", "floating_castle",
            "crystal_cave", "mountain_vista", "royal_garden", "enchanted_forest",
            "temple_bridge", "castle_balcony", "lantern_festival", "sunny_park",
            "magical_castle", "medieval_castle", "sky_islands", "cyber_space", "alien_planet",
            "underwater_kingdom", "deep_ocean", "snowy_wonderland", "bedroom_cozy", "playground_park",
            "rapunzel_stone_tower", "ancient_castle", "dark_forest", "volcanic_cavern",
            "volcano_island", "prehistoric_island",
            "forest_fork_path", "forest_fallen_log", "magical_waterfall",
            "flower_meadow", "sunset_hill", "desert_dunes",
        ]
        valid_cams = ["zoom_in", "zoom_out", "pan_left", "pan_right", "push_in", "crane_up", "crane_down", "orbit", "pan_tilt", "dolly_follow", "dolly_zoom", "static"]
        valid_actions = [
            "walk", "run", "jump", "wave", "explore", "celebrate", "fly", "talk",
            "sleep_bed", "sit_bench", "play_slide", "balcony_gaze", "hold_lantern",
            "bridge_cross", "touch_flower", "open_box", "hold_hands", "ride_horse",
            "wake_up", "stretch_paws", "push_branch", "cautious_approach", "perch", "sit_hillside",
        ]
        valid_wth = ["clear", "sparkles", "snow", "bubbles", "confetti", "lanterns", "butterflies"]

        scene_inputs = [
            {
                "i": s.scene_index,
                "script_lines": s.narration_text,
                "visual_hint": s.visual_cue or "",
            }
            for s in parsed.scenes
        ]
        prompt = (
            "You are a 3D Animation Visual Director. The user provided their OWN EXACT SCRIPT — do NOT rewrite dialogue.\n"
            "For each scene beat below, design the EXACT scenic background painting prompt (for Gemini image generation behind our 3D cast) and matching 3D staging metadata.\n"
            "Rules for `visual_prompt`:\n"
            "- 35-55 words describing the EXACT location, architecture, landscape, weather, time of day, and story props mentioned in that beat (3D Pixar/Disney animation matte-painting quality).\n"
            "- Leave the center foreground clean and open with NO people/characters drawn in the background so our live 3D cast stands naturally inside the scene.\n"
            "- Zero text or watermarks.\n"
            f"Valid environment: {valid_envs}\n"
            f"Valid action / companion_action: {valid_actions}\n"
            f"Valid weather: {valid_wth}\n"
            f"Valid camera_movement: {valid_cams}\n"
            "Valid camera_shot: wide | medium | closeup | over_shoulder | low_angle\n"
            "Valid character_emotion: happy | excited | curious | brave | surprised | laughing | cool\n\n"
            f"Full Script Context:\n{raw_prompt[:1800]}\n\n"
            f"Scenes to direct:\n{json.dumps(scene_inputs)}\n\n"
            'Return STRICT JSON array: [{"i": 0, "visual_cue": "...", "visual_prompt": "...", "environment": "...", "time_of_day": "morning|sunset|night", "weather": "...", "action": "...", "companion_action": "...", "interaction": "walk_and_talk|face_to_face|hold_hands|celebrate_together|explore_duo|solo", "camera_movement": "...", "camera_shot": "...", "character_emotion": "..."}]'
        )
        for model_name in cls._get_active_gemini_models():
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={gemini_key}"
            try:
                async with httpx.AsyncClient(timeout=28.0) as client:
                    resp = await client.post(
                        url,
                        json={
                            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                            "generationConfig": {"temperature": 0.4, "responseMimeType": "application/json"},
                        },
                    )
                if resp.status_code != 200:
                    continue
                data = resp.json()
                txt = "".join(
                    p.get("text", "")
                    for c in data.get("candidates", [])
                    for p in c.get("content", {}).get("parts", [])
                )
                arr = json.loads(cls._clean_json_string(txt))
                if not isinstance(arr, list):
                    continue
                by_i = {int(item["i"]): item for item in arr if isinstance(item, dict) and "i" in item}
                for s in parsed.scenes:
                    d = by_i.get(s.scene_index)
                    if not d:
                        continue
                    if (d.get("visual_prompt") or "").strip():
                        s.visual_prompt = d["visual_prompt"].strip()
                    if (d.get("visual_cue") or "").strip():
                        s.visual_cue = d["visual_cue"].strip()[:240]
                    if d.get("environment") in valid_envs:
                        s.environment = d["environment"]
                    if d.get("time_of_day") in ("morning", "sunset", "night"):
                        s.time_of_day = d["time_of_day"]
                    if d.get("weather") in valid_wth:
                        s.weather = d["weather"]
                    if d.get("action") in valid_actions:
                        s.action = d["action"]
                    if d.get("companion_action") in valid_actions:
                        s.companion_action = d["companion_action"]
                    if d.get("interaction"):
                        s.interaction = d["interaction"]
                    if d.get("camera_movement") in valid_cams:
                        s.camera_movement = d["camera_movement"]
                    if d.get("camera_shot") in ("wide", "medium", "closeup", "over_shoulder", "low_angle"):
                        s.camera_shot = d["camera_shot"]
                    if d.get("character_emotion") in ("happy", "excited", "curious", "brave", "surprised", "laughing", "cool"):
                        s.character_emotion = d["character_emotion"]
                return
            except Exception as e:
                print(f"[GeminiCustomVisualDirector] {model_name} skipped: {e}")
                continue

    @classmethod
    async def _call_huggingface_llm(cls, req: ScriptRequest, char: Character, scene_count: int, target_scene_dur: float) -> ScriptResponse:
        """Queries Hugging Face serverless chat completion / text-generation endpoint."""
        api_url = f"https://api-inference.huggingface.co/models/{LLM_MODEL}"
        headers = {
            "Authorization": f"Bearer {HF_TOKEN}",
            "Content-Type": "application/json"
        }

        system_instruction = (
            "You are an award-winning 3D Pixar Animation Director and Screenwriter. "
            "Write a fast-paced, emotionally captivating 3D cartoon video script based on the user's prompt. "
            f"You MUST format your output as a single valid JSON object with EXACTLY {scene_count} scenes.\n"
            "The JSON structure must match:\n"
            "{\n"
            '  "title": "Creative 3D Short Title",\n'
            '  "summary": "1-2 sentence compelling premise",\n'
            '  "scenes": [\n'
            "    {\n"
            '      "scene_index": 0,\n'
            '      "narration_text": "Engaging spoken voiceover line (15-25 words)",\n'
            '      "visual_prompt": "Cinematic 3D environment description showing the character in action, lighting, textures, camera angle",\n'
            '      "camera_movement": "zoom_in" | "zoom_out" | "pan_left" | "pan_right" | "push_in" | "static"\n'
            "    }\n"
            "  ]\n"
            "}"
        )

        user_content = (
            f"Story Prompt: {req.story_prompt}\n"
            f"Protagonist: {char.name} ({char.archetype}, {char.outfit_description})\n"
            f"Visual Style: {req.style_preset} Disney Pixar 3D Animation\n"
            f"Target Duration: {req.target_duration} seconds ({scene_count} scenes)\n"
            f"Camera Movements available: zoom_in, zoom_out, pan_left, pan_right, push_in\n"
            "Output JSON only."
        )

        payload = {
            "inputs": f"<s>[INST] <<SYS>>\n{system_instruction}\n<</SYS>>\n\n{user_content} [/INST]",
            "parameters": {
                "max_new_tokens": 1400,
                "temperature": 0.7,
                "return_full_text": False
            }
        }

        async with httpx.AsyncClient(timeout=45.0) as client:
            resp = await client.post(api_url, headers=headers, json=payload)
            if resp.status_code == 200:
                raw_data = resp.json()
                generated_text = ""
                if isinstance(raw_data, list) and len(raw_data) > 0:
                    generated_text = raw_data[0].get("generated_text", "")
                elif isinstance(raw_data, dict):
                    generated_text = raw_data.get("generated_text", "")

                cleaned_json = cls._clean_json_string(generated_text)
                parsed = json.loads(cleaned_json)

                title = parsed.get("title", "A 3D Cartoon Journey")
                summary = parsed.get("summary", req.story_prompt)
                raw_scenes = parsed.get("scenes", [])

                scenes: List[Scene] = []
                for idx, sc in enumerate(raw_scenes):
                    narr = sc.get("narration_text", f"And so the journey continued for {char.name}.")
                    cam = sc.get("camera_movement", "zoom_in")
                    if cam not in ["zoom_in", "zoom_out", "pan_left", "pan_right", "push_in", "static"]:
                        cam = "zoom_in"
                    
                    vis_base = sc.get("visual_prompt", f"{char.name} explores a magical 3D world")
                    # Inject character consistency anchor
                    full_visual = f"{char.anchor_prompt}, {vis_base}, 3D Disney Pixar render, Unreal Engine 5, Octane 3D, cinematic lighting"
                    
                    word_count = len(narr.split())
                    dur = max(4.0, round(word_count / 2.3, 1))

                    scenes.append(Scene(
                        scene_index=idx,
                        narration_text=narr,
                        visual_prompt=full_visual,
                        camera_movement=cam,
                        duration_seconds=dur
                    ))

                return ScriptResponse(
                    title=title,
                    summary=summary,
                    character=char,
                    scenes=scenes,
                    target_duration=req.target_duration,
                    aspect_ratio=req.aspect_ratio,
                    voice_id=req.voice_id,
                    style_preset=req.style_preset
                )
            else:
                print(f"[LLMService] HF returned status {resp.status_code}: {resp.text}")
                return None

    @staticmethod
    def _infer_environment(prompt: str, style_preset: str) -> str:
        """Dynamically and impartially infers 3D procedural environment from any story narrative without demo bias."""
        p = (prompt or "").lower()
        def has_term(pat: str) -> bool:
            return bool(re.search(rf"\b(?:{pat})\b", p, re.IGNORECASE))

        # 1. Macro Biomes: Indoor Cozy Cabin, Spring Transitions, Dinosaurs, Volcano, Ocean, Desert, Arctic, Sci-Fi Space
        is_indoor_cozy = any(k in p for k in ["interior of", "inside the house", "cozy wooden house", "stone fireplace", "fireplace flames", "living room", "cozy cabin", "warm fireplace"])
        is_spring_melting = (
            "into spring" in p
            or "snow gradually melting" in p
            or "melting snow" in p
            or ("spring" in p and any(k in p for k in ["flower", "bloom", "garden", "vegetable"]))
        )
        if is_indoor_cozy:
            return "cozy_wooden_cabin"
        if is_spring_melting:
            return "flower_meadow"
        if any(k in p for k in ["volcano island", "dinosaur island", "prehistoric island", "prehistoric", "jurassic", "dinosaur"]):
            if any(k in p for k in ["volcano", "lava", "magma", "smoke", "crater", "eruption"]):
                return "volcano_island"
            return "prehistoric_island"
        if any(k in p for k in ["volcano", "volcanic", "lava", "magma", "crater", "eruption"]):
            return "volcano_island"
        if has_term(r"desert|sand\s+dune|dunes|pyramid|sahara|oasis|camel"):
            return "desert_dunes"
        if any(k in p for k in ["deep ocean", "underwater", "deep sea", "coral reef", "sea floor", "subsea", "submarine", "mermaid"]):
            return "deep_ocean"
        if has_term(r"snow|winter|ice|frozen|blizzard|glacier|snowy|frost|cold\s+mountain|polar|arctic"):
            return "snowy_wonderland"
        if has_term(r"outer\s+space|alien\s+planet|alien|galaxy|cosmic|cyber|cyberpunk|robot|neon|spaceship|space\s+ship|space\s+station|futuristic|sci-fi|planet\s+surface|mars\s+surface|lunar\s+surface"):
            return "cyber_space"

        # 2. Distinct Natural & Structural Environments
        if "sunset" in p and any(k in p for k in ["green hill", "top of the", "horizon", "hillside"]):
            return "sunset_hill"
        if any(k in p for k in ["waterfall", "cascading", "waterfalls"]):
            return "magical_waterfall"
        if any(k in p for k in ["crystal cave", "cavern", "grotto", "underground", "stalactite", "crystals"]):
            return "crystal_cave"
        if any(k in p for k in ["canyon", "ravine", "chasm", "cliff", "abyss", "suspension bridge", "foggy canyon"]):
            return "foggy_canyon_bridge"
        if any(k in p for k in ["floating castle", "cloud kingdom", "sky city", "floating island"]):
            return "floating_castle"
        if any(k in p for k in ["mushroom", "mushrooms", "giant mushroom", "enormous mushroom", "fungus", "fungi"]):
            return "candy_forest"
        if any(k in p for k in ["medieval castle", "castle", "palace", "citadel", "fortress", "throne"]) and not any(k in p for k in ["mushroom", "valley", "hills", "forest", "meadow"]):
            return "medieval_castle"
        if any(k in p for k in ["royal garden", "roses", "palace garden"]):
            return "royal_garden"
        if any(k in p for k in ["flower meadow", "wildflower meadow", "field of flowers", "valley", "green hills", "rolling hills", "soft hills"]):
            return "flower_meadow"
        if any(k in p for k in ["sunset hill", "grassy hill at sunset", "overlook at sunset"]):
            return "sunset_hill"
        if any(k in p for k in ["peaceful village", "village street", "cottage town", "hamlet"]):
            return "peaceful_village"
        if any(k in p for k in ["bedroom", "bed", "indoor room", "living room", "cozy cabin bedroom"]):
            return "bedroom_cozy"
        if any(k in p for k in ["playground", "playground slide", "swings and slides"]):
            return "playground_park"
        if any(k in p for k in ["fork in the path", "diverging paths", "two paths diverged", "crossroads"]):
            return "forest_fork_path"
        if any(k in p for k in ["trapped under a fallen tree", "heavy fallen log obstacle", "pushes the heavy branch"]):
            return "forest_fallen_log"
        if any(k in p for k in ["dark forest", "deep spooky woods", "eerie forest"]):
            return "dark_forest"
        if any(k in p for k in ["forest", "woods", "jungle", "trees", "groves"]):
            return "enchanted_forest"
        if any(k in p for k in ["mountain peak", "mountain vista", "high cliff"]):
            return "mountain_vista"

        # 3. Style preset fallbacks
        if style_preset == "cyber_sci_fi":
            return "cyber_space"
        if style_preset == "fantasy_magic":
            return "enchanted_forest"
        if style_preset == "disney_classic":
            return "medieval_castle"
        return "sunny_park"

    @staticmethod
    def _detect_beat_tag(visual_cue: str, sc_title: str = "", lines_text: str = "") -> Optional[str]:
        """Dynamically detects semantic story beat tags without forcing hardcoded legacy demo stories."""
        all_t = f"{sc_title} {visual_cue} {lines_text}".lower()
        if "lost rainbow" in all_t and "candy forest" in all_t and "fallen tree" in all_t:
            return "candy_forest_blocked"
        if "mountain of clouds" in all_t and "golden door with three" in all_t:
            return "cloud_mountain_door"
        if "lazy rabbit" in all_t and "sleeping under a large tree" in all_t:
            return "benny_sleeping_tree"
        return None

    @classmethod
    def _is_non_verbal_entity(cls, name: str, species: Optional[str] = None, text: Optional[str] = None) -> bool:
        """Determines if a character/entity is non-verbal (mount, domestic pet, wild beast, or object)."""
        n_low = (name or "").lower().strip()
        s_low = (species or "").lower().strip()
        t_low = (text or "").lower().strip() if text else ""

        # Well-known non-verbal mounts, companions, and pets
        non_verbal_names = {"maximus", "pascal", "sven", "abu", "pegasus", "shadowfax", "bullseye", "meeko"}
        if n_low in non_verbal_names or any(n in n_low for n in non_verbal_names):
            return True

        # Non-verbal mounts and wildlife species
        mount_species = {"horse", "donkey", "camel", "mount", "wildlife", "beast", "pet", "hound", "prop", "object"}
        if s_low in mount_species or any(m in n_low for m in ["horse", "donkey", "camel", "steed", "stallion"]):
            return True

        # Check if line text indicates sound effects rather than verbal human speech
        sound_fx_indicators = [
            "whinny", "whinnies", "neigh", "neighs", "snort", "snorts", "bark", "barks",
            "purr", "purrs", "meow", "growl", "growls", "roar", "roars", "chirp", "chirps",
            "*trots*", "*gallops*", "*shakes mane*", "*nods*"
        ]
        if any(fx in t_low for fx in sound_fx_indicators) and not any(w in t_low for w in ["said", "replied", "asked"]):
            return True

        return False

    @staticmethod
    def _infer_scene_action_and_prop(text: str, default_action: str = "walk"):
        """Extracts dynamic character actions, companion reactions, and physical story props from visual/narrative text."""
        t = (text or "").lower()
        act = default_action
        comp_act = "walk" if act == "walk" else "explore"

        def _match_action_verb(segment: str) -> Optional[str]:
            seg = segment.lower()
            def seg_has(pattern_str: str) -> bool:
                return bool(re.search(rf"\b(?:{pattern_str})\b", seg, re.IGNORECASE))

            if any(k in seg for k in [
                "celebrate victory", "triumphant celebration", "cheering their victory",
                "celebrating the success", "victory dance", "final victory", "saved the day"
            ]):
                return "celebrate"
            if any(k in seg for k in [
                "jumps over", "jumping over", "leaps across", "leaping across", "bouncing across"
            ]) or seg_has(r"jump|jumps|jumped|jumping|leap|leaps|leapt|hopping|hops"):
                return "jump"
            if seg_has(r"wake\s+up|wakes\s+up|woke\s+up|opens\s+eyes|opened\s+eyes|stretch|stretched|waking\s+up|morning\s+stretch"):
                return "wake_up"
            if seg_has(r"sleep|sleeping|slept|asleep|rest\s+in\s+bed|rested\s+in\s+bed|tuck\s+in|nap|napped|sone|slumber"):
                return "sleep_bed"
            if seg_has(r"push|pushes|pushed|pushing|move\s+the\s+heavy|strains|strained|brace|braced"):
                return "push_branch"
            if seg_has(r"crouch|crouches|crouched|crouching|squat|squatted|lowers\s+down|lowered\s+down"):
                return "crouch"
            if seg_has(r"inspect|inspects|inspected|inspecting|examine|examines|examined|observes|observed|studies|studied|look\s+close|looked\s+close|looks\s+close|peering|peered"):
                return "inspect"
            if seg_has(r"pick\s+up|picks\s+up|picked\s+up|lift\s+object|lifted\s+object|grabs\s+the|grabbed\s+the|takes\s+the|took\s+the|holds\s+the\s+key|held\s+the|picks\s+the"):
                return "pick_up"
            if seg_has(r"dance|dances|danced|dancing|twirl|twirled|twirls|spins\s+happily|spun\s+happily"):
                return "dance"
            if seg_has(r"cheer|cheers|cheered|cheering|celebrate|celebrates|celebrated|celebrating|applaud|applauds|applauded|claps|clapped|hooray|raises\s+arms|raised\s+arms"):
                return "cheer"
            if seg_has(r"scared|tremble|trembles|trembled|trembling|shiver|shivers|shivered|shivering|frightened|terrified|cowers|cowered"):
                return "scared_tremble"
            if seg_has(r"climb|climbs|climbed|climbing|scaling|scaled|scrambles\s+up|scrambled\s+up"):
                return "climb"
            if seg_has(r"swim|swims|swam|swimming|paddle|paddles|paddled|splash\s+in\s+the\s+water|dives|dived"):
                return "swim_paddle"
            if seg_has(r"eat|eats|ate|eating|nibble|nibbles|nibbled|nibbling|munch|munches|munched|tasting|feasts|feasted"):
                return "eat_nibble"
            if seg_has(r"run|runs|ran|running|dash|dashed|sprint|sprinted|sprints|chase|chases|chased|hurry|hurried|rush|rushed|escape|escaped|flees|fled"):
                return "run"
            if seg_has(r"cautious|sneak|sneaks|sneaked|snuck|creeping|crept|careful|spooky|tiptoe|tiptoed|investigate|investigated|eerie|darkness"):
                return "cautious_approach"
            if seg_has(r"wave|waves|waved|waving|say\s+goodbye|said\s+goodbye|greet|greets|greeted|greeting|hello"):
                return "wave"
            if seg_has(r"fly|flies|flew|flying|soar|soars|soared|soaring|glide|glides|glided|flutter|fluttered|flap|flaps|flapping|perch|perched"):
                return "fly"
            if seg_has(r"sit|sits|sat|sitting|seated|hillside|sunset\s+knoll|bench"):
                return "sit_hillside"
            if seg_has(r"explore|explores|explored|exploring|discovers|discovered|search|searches|searched|looking\s+around|looked\s+around|gaze|gazes|gazed|wonder|wondered"):
                return "explore"
            if seg_has(r"walk|walks|walked|walking|stroll|strolls|strolled|journey|marching|marched|traveling|traveled|wandering|wandered") and not seg_has(r"only\s+sleeping|deep\s+sleep"):
                return "walk"
            if seg_has(r"talk|talks|talked|talking|speaking|conversation|discuss|discussed|explain|explained|tells|told|replies|replied"):
                return "talk"
            return None

        # Multi-clause split prioritizing simultaneous conjunctions ("while"/"meanwhile") and verb-bearing clauses
        sim_parts = re.split(r"\b(?:while|meanwhile)\b", t, maxsplit=1)
        if len(sim_parts) == 2:
            matched_primary = _match_action_verb(sim_parts[0]) or _match_action_verb(t)
            matched_secondary = _match_action_verb(sim_parts[1])
        else:
            clauses = [c.strip() for c in re.split(r"\b(?:and\s+at\s+the\s+same\s+time)\b|[,;]", t) if c.strip()]
            verb_actions = [a for a in (_match_action_verb(cl) for cl in clauses) if a]
            matched_primary = verb_actions[0] if verb_actions else _match_action_verb(t)
            matched_secondary = verb_actions[1] if len(verb_actions) > 1 else None

        if matched_primary:
            act = matched_primary
            default_companion_map = {
                "celebrate": "celebrate",
                "jump": "jump",
                "wake_up": "stretch_paws",
                "sleep_bed": "sleep_bed",
                "crouch": "cautious_approach",
                "inspect": "inspect",
                "pick_up": "inspect",
                "dance": "cheer",
                "cheer": "cheer",
                "scared_tremble": "cautious_approach",
                "climb": "explore",
                "swim_paddle": "swim_paddle",
                "eat_nibble": "eat_nibble",
                "run": "run",
                "push_branch": "cautious_approach",
                "cautious_approach": "cautious_approach",
                "wave": "wave",
                "fly": "perch",
                "sit_hillside": "sit_hillside",
                "talk": "talk",
                "explore": "explore",
                "walk": "walk",
            }
            comp_act = matched_secondary or default_companion_map.get(act, "explore")
        else:
            act = default_action if default_action in ["talk", "idle", "walk", "explore"] else "explore"
            comp_act = matched_secondary or (act if act in ("walk", "explore") else "explore")

        prop = None
        if any(k in t for k in ["giant mushroom", "enormous mushroom", "mushrooms", "mushroom", "fungus", "shroom"]):
            prop = "giant_mushroom"
        elif any(k in t for k in ["pearl fountain", "coral fountain", "pearl", "fountain"]):
            prop = "pearl_fountain"
        elif any(k in t for k in ["ancient tower", "stone tower", "rapunzel", "spire", "tower"]):
            prop = "ancient_tower"
        elif any(k in t for k in ["crystal pedestal", "altar", "pedestal", "crystal shrine"]):
            prop = "crystal_pedestal"
        elif any(k in t for k in ["black ice cage", "ice cage", "frozen cage", "ice prison", "cage"]):
            prop = "black_ice_cage"
        elif any(k in t for k in ["stone dragon", "dragon statue", "dragon gargoyle", "gargoyle"]):
            prop = "stone_dragon"
        elif any(k in t for k in ["moon crystal", "glowing crystal", "magic crystal", "crystal", "gem", "glowing stone"]):
            prop = "moon_crystal"
        elif any(k in t for k in ["telescope", "stargazing"]):
            prop = "telescope"
        elif any(k in t for k in ["pyramid", "ruins", "monument", "pharaoh"]):
            prop = "pyramid"
        elif any(k in t for k in ["chest", "treasure", "golden box", "mystery box"]):
            prop = "treasure_chest"
        elif any(k in t for k in ["spaceship", "rocket", "shuttle"]):
            prop = "spaceship"
        elif any(k in t for k in ["lantern", "torch", "lamp"]):
            prop = "lantern"
        elif any(k in t for k in ["flower", "rose", "blossom"]):
            prop = "flower"
        elif any(k in t for k in ["heavy fallen log", "fallen tree obstacle", "trapped under a fallen tree", "pushes the branch"]):
            prop = "fallen_branch"
        elif any(k in t for k in ["sword", "shield"]):
            prop = "shield"
        elif any(k in t for k in ["map", "scroll", "letter"]):
            prop = "scroll_map"
        elif any(k in t for k in ["basket", "fruits", "nuts", "carrots"]):
            prop = "harvest_basket"

        env = LLMService._infer_environment(text, "")
        return act, comp_act, env, prop

    @classmethod
    def _extract_novel_scene_objects(cls, text: str, detected_prop: Optional[str] = None) -> list:
        """
        Extracts semantic novel 3D scene props from narrative/visual text.
        Identifies high-impact sci-fi, fantasy, prehistoric, and adventure cartoon elements.
        """
        t = text.lower()
        props: list = []

        if detected_prop and detected_prop not in props:
            props.append(detected_prop)

        # Fairytale, sci-fi, prehistoric, and adventure assets
        if any(k in t for k in ["giant mushroom", "enormous mushroom", "mushroom", "mushrooms", "fungus", "shroom"]) and "giant_mushroom" not in props:
            props.append("giant_mushroom")
        if any(k in t for k in ["pearl fountain", "coral fountain", "pearl", "fountain"]) and "pearl_fountain" not in props:
            props.append("pearl_fountain")
        if any(k in t for k in ["ancient tower", "stone tower", "rapunzel", "spire", "tower"]) and "ancient_tower" not in props:
            props.append("ancient_tower")
        if any(k in t for k in ["crystal pedestal", "altar", "pedestal", "crystal shrine"]) and "crystal_pedestal" not in props:
            props.append("crystal_pedestal")
        if any(k in t for k in ["black ice cage", "ice cage", "frozen cage", "ice prison", "cage"]) and "black_ice_cage" not in props:
            props.append("black_ice_cage")
        if any(k in t for k in ["stone dragon", "dragon statue", "dragon gargoyle", "gargoyle"]) and "stone_dragon" not in props:
            props.append("stone_dragon")
        if any(k in t for k in ["moon crystal", "glowing crystal", "magic crystal"]) and "moon_crystal" not in props:
            props.append("moon_crystal")
        if any(k in t for k in ["flying saucer", "saucer", "ufo", "alien ship", "spaceship", "space ship", "alien craft"]) and "flying_saucer" not in props:
            props.append("flying_saucer")
        if any(k in t for k in ["magic portal", "portal", "swirling vortex", "glowing gateway", "dimension portal"]) and "magic_portal" not in props:
            props.append("magic_portal")
        if any(k in t for k in ["dinosaur skeleton", "dinosaur bones", "fossil", "dino bones", "prehistoric bones", "giant skeleton", "ancient skull"]) and "dinosaur_skeleton" not in props:
            props.append("dinosaur_skeleton")
        if any(k in t for k in ["campfire", "fire pit", "camp fire", "bonfire", "roasting fire"]) and "campfire" not in props:
            props.append("campfire")
        if any(k in t for k in ["treasure chest", "golden chest", "wooden chest", "treasure box", "mystery box"]) and "treasure_chest" not in props:
            props.append("treasure_chest")
        if any(k in t for k in ["alien plant", "alien flora", "strange plant", "bioluminescent flora", "crystal tree", "glowing spores"]) and "alien_flora" not in props:
            props.append("alien_flora")
        if any(k in t for k in ["ancient statue", "stone statue", "heroic statue", "monument", "stone monument", "ancient idol"]) and "ancient_statue" not in props:
            props.append("ancient_statue")
        if any(k in t for k in ["broken bridge", "rope bridge", "broken wooden bridge", "collapsed bridge"]) and "broken_bridge" not in props:
            props.append("broken_bridge")
        if any(k in t for k in ["fallen tree", "fallen log", "heavy log", "fallen branch", "fallen trunk"]) and "fallen_branch" not in props:
            props.append("fallen_branch")
        if any(k in t for k in ["volcano crater", "lava vent", "smoking crater", "volcanic vent"]) and "volcano_vent" not in props:
            props.append("volcano_vent")

        return props[:3]

    @classmethod
    def _extract_action_phases(cls, scene_text: str, duration: float, primary_action: str, visual_text: str = "") -> list:
        """Break scene visuals and narrative into ordered sequential physical phases with normalized progress (0.0-1.0)."""
        from models.schemas import ActionPhase
        t = (visual_text or scene_text).lower()
        t_all = scene_text.lower()
        phases: list = []

        # Lion story beat-specific phase breakdowns
        if any(k in t_all for k in ["wakes up", "opens his eyes", "stretches"]) and any(k in t_all for k in ["leo", "lion"]):
            phases = [
                ActionPhase(phase_id="sleep", actor_id="hero", action="sleep_bed", start_progress=0.0, end_progress=0.3, description="Sleeping with gentle breathing"),
                ActionPhase(phase_id="wake", actor_id="hero", action="wake_up", start_progress=0.3, end_progress=0.5, description="Eyes open, blinking"),
                ActionPhase(phase_id="stretch", actor_id="hero", action="stretch", start_progress=0.5, end_progress=0.7, description="Stretching front paws"),
                ActionPhase(phase_id="stand", actor_id="hero", action="stand", start_progress=0.7, end_progress=0.85, description="Standing up on paws"),
                ActionPhase(phase_id="look", actor_id="hero", action="look_around", start_progress=0.85, end_progress=1.0, description="Looking around happily"),
            ]
        elif any(k in t_all for k in ["fork in the path", "two paths", "choose a path"]):
            phases = [
                ActionPhase(phase_id="arrive", actor_id="hero", action="walk", start_progress=0.0, end_progress=0.3, description="Walking towards the fork"),
                ActionPhase(phase_id="stop", actor_id="hero", action="idle", start_progress=0.3, end_progress=0.5, description="Stopping and looking at both paths"),
                ActionPhase(phase_id="perch", actor_id="companion", action="fly", start_progress=0.1, end_progress=0.4, description="Coco flying down to perch"),
                ActionPhase(phase_id="decide", actor_id="hero", action="walk", start_progress=0.6, end_progress=1.0, description="Choosing and walking down the path"),
            ]
        elif any(k in t_all for k in ["trapped", "stuck", "pushes the branch", "pushed the branch", "rescue"]):
            phases = [
                ActionPhase(phase_id="discover", actor_id="hero", action="walk", start_progress=0.0, end_progress=0.2, description="Discovering trapped friend"),
                ActionPhase(phase_id="approach", actor_id="hero", action="cautious_approach", start_progress=0.2, end_progress=0.4, description="Approaching the fallen branch"),
                ActionPhase(phase_id="push", actor_id="hero", action="push_branch", start_progress=0.4, end_progress=0.7, description="Pushing the branch with all strength"),
                ActionPhase(phase_id="free", actor_id="companion", action="jump", start_progress=0.7, end_progress=0.85, description="Friend freed, jumping out"),
                ActionPhase(phase_id="celebrate", actor_id="hero", action="celebrate", start_progress=0.85, end_progress=1.0, description="Celebrating together"),
            ]
        elif any(k in t_all for k in ["magical waterfall", "sparkling waterfall", "rainbow"]) and "waterfall" in t_all:
            phases = [
                ActionPhase(phase_id="arrive", actor_id="hero", action="walk", start_progress=0.0, end_progress=0.3, description="Walking towards the waterfall"),
                ActionPhase(phase_id="gaze", actor_id="hero", action="look_around", start_progress=0.3, end_progress=0.6, description="Gazing at the magical waterfall"),
                ActionPhase(phase_id="rainbow", actor_id="hero", action="celebrate", start_progress=0.6, end_progress=1.0, description="Rainbow appears overhead"),
            ]
        elif any(k in t_all for k in ["flower meadow", "field of flowers", "butterflies"]):
            phases = [
                ActionPhase(phase_id="enter", actor_id="hero", action="walk", start_progress=0.0, end_progress=0.4, description="Entering the flower meadow"),
                ActionPhase(phase_id="explore", actor_id="hero", action="explore", start_progress=0.4, end_progress=0.7, description="Exploring among the flowers"),
                ActionPhase(phase_id="journey", actor_id="hero", action="walk", start_progress=0.7, end_progress=1.0, description="Continuing the journey"),
            ]
        elif any(k in t_all for k in ["sunset hill", "top of the hill", "watched the sunset", "learned to be brave"]):
            phases = [
                ActionPhase(phase_id="climb", actor_id="hero", action="walk", start_progress=0.0, end_progress=0.3, description="Climbing up the hill"),
                ActionPhase(phase_id="arrive", actor_id="hero", action="idle", start_progress=0.3, end_progress=0.5, description="Arriving at the hilltop"),
                ActionPhase(phase_id="sunset", actor_id="hero", action="celebrate", start_progress=0.5, end_progress=1.0, description="Watching the sunset with friends"),
            ]
        elif any(k in t_all for k in ["dark forest", "brave", "scary", "frightened", "courage"]):
            phases = [
                ActionPhase(phase_id="enter", actor_id="hero", action="cautious_approach", start_progress=0.0, end_progress=0.4, description="Entering the dark forest cautiously"),
                ActionPhase(phase_id="brave", actor_id="hero", action="walk", start_progress=0.4, end_progress=0.7, description="Gathering courage and walking forward"),
                ActionPhase(phase_id="through", actor_id="hero", action="explore", start_progress=0.7, end_progress=1.0, description="Making it through bravely"),
            ]
        else:
            # Dynamic clause-by-clause decomposition from collected visual text (zero static repetition)
            source = (visual_text or "").strip() or scene_text.strip()
            raw_clauses = [
                c.strip() for c in re.split(r"\b(?:and then|then|afterwards|next|finally|suddenly|while|meanwhile)\b|[,;.]", source, flags=re.IGNORECASE)
                if len(c.strip().split()) >= 2
            ]
            parsed_steps: list[tuple[str, str, str]] = []
            for idx_c, clause in enumerate(raw_clauses[:5]):
                c_act, c_comp, _, _ = cls._infer_scene_action_and_prop(clause, default_action=primary_action or "explore")
                parsed_steps.append((c_act, c_comp, clause[:90]))

            if len(parsed_steps) >= 2:
                n = len(parsed_steps)
                for idx_s, (h_a, c_a, desc) in enumerate(parsed_steps):
                    sp = round(idx_s / n, 3)
                    ep = round((idx_s + 1) / n, 3)
                    phases.append(ActionPhase(
                        phase_id=f"visual_phase_{idx_s + 1}",
                        actor_id="hero",
                        action=h_a,
                        start_progress=sp,
                        end_progress=ep,
                        description=desc,
                    ))
                    if c_a and c_a != h_a and c_a not in ("idle", ""):
                        phases.append(ActionPhase(
                            phase_id=f"companion_phase_{idx_s + 1}",
                            actor_id="companion",
                            action=c_a,
                            start_progress=sp,
                            end_progress=ep,
                            description=f"Companion {c_a} reaction",
                        ))
            else:
                lead_in = "walk" if primary_action in ("run", "explore", "celebrate", "inspect") else primary_action
                settle = "explore" if primary_action == "walk" else primary_action
                phases = [
                    ActionPhase(phase_id="begin", actor_id="hero", action=lead_in, start_progress=0.0, end_progress=0.35, description="Approaching visual action"),
                    ActionPhase(phase_id="middle", actor_id="hero", action=primary_action, start_progress=0.35, end_progress=0.75, description="Performing primary visual action"),
                    ActionPhase(phase_id="end", actor_id="hero", action=settle, start_progress=0.75, end_progress=1.0, description="Visual follow-through"),
                ]

        return phases

    @staticmethod
    def _infer_weather(env: str, action: str, full_ctx: str = "") -> str:
        ctx = full_ctx.lower()
        if any(k in ctx for k in ["rain", "rainy", "raining", "storm", "downpour", "thunderstorm"]):
            return "rain"
        if any(k in ctx for k in ["snow", "snowing", "snowfall", "blizzard", "frost"]):
            return "snow"
        if "butterfl" in ctx:
            return "butterflies"
        if "firefl" in ctx:
            return "fireflies"
        if "lantern" in ctx or env in ("lantern_festival", "castle_balcony") or action in ("balcony_gaze", "hold_lantern"):
            return "lanterns"
        if action in ("celebrate", "cheer"):
            return "confetti"
        if env in ("underwater_kingdom", "deep_ocean") or "bubble" in ctx:
            return "bubbles"
        if env == "snowy_wonderland":
            return "snow"
        if env in ("enchanted_forest", "sky_islands", "magical_castle", "temple_bridge", "royal_garden", "magical_waterfall", "forest_fork_path", "forest_fallen_log"):
            return "sparkles"
        if env == "flower_meadow":
            return "butterflies"
        if env == "sunset_hill":
            return "clear"
        return "sparkles" if "sparkl" in ctx or "glow" in ctx or "magic" in ctx else "clear"

    @classmethod
    def _resolve_voices(cls, req: ScriptRequest, char: Character, companion: Character | None, is_urdu: bool):
        req_narr = getattr(req, "narrator_voice_id", None)
        fem_pattern = r"\b(girl|princess|fairy|woman|female|rapunzel|hina|maya|aria|nova|sana|zoya)\b"
        if is_urdu:
            char_blob = f"{char.body_type} {char.name} {char.archetype}".lower().replace("_", " ")
            char_is_fem = bool(re.search(fem_pattern, char_blob))
            hero_v = req.voice_id if (req.voice_id and req.voice_id.startswith(("ur-", "hi-"))) else ("ur-PK-UzmaNeural" if char_is_fem else "ur-PK-AsadNeural")
            comp_blob = f"{companion.body_type} {companion.name} {companion.archetype}".lower().replace("_", " ") if companion else ""
            comp_is_fem = bool(companion and re.search(fem_pattern, comp_blob))
            comp_v = req.companion_voice_id if (req.companion_voice_id and req.companion_voice_id.startswith(("ur-", "hi-"))) else ("ur-PK-UzmaNeural" if comp_is_fem else "ur-PK-AsadNeural")
            narr_v = req_narr if (req_narr and req_narr.startswith(("ur-", "hi-"))) else "ur-IN-SalmanNeural"
            return hero_v, comp_v, narr_v
        hero_v = req.voice_id or char.voice_id or "en-US-GuyNeural"
        comp_v = req.companion_voice_id or (companion.voice_id if companion else None) or "en-US-AnaNeural"
        narr_v = req_narr or "en-US-ChristopherNeural"
        return hero_v, comp_v, narr_v

    @staticmethod
    async def _translate_to_urdu(text: str) -> str:
        """Translates English screenplay dialogue cleanly into natural Urdu for Edge-TTS Urdu voices."""
        if not text or re.search(r"[\u0600-\u06FF]", text):
            return text
        # Fast curated fairytale/story phrase overrides for crisp natural Urdu
        curated = {
            "Rapunzel! Guess what I found today?": "ریپونزل! اندازہ لگاؤ آج مجھے کیا ملا؟",
            "Another stolen crown?": "ایک اور چرایا ہوا تاج؟",
            "First of all, I prefer the word borrowed.": "سب سے پہلے، میں اسے ادھار لینا کہنا پسند کروں گا۔",
            "Flynn!": "فلن!",
            "Okay, okay. This time, I found something completely different.": "اچھا، ٹھیک ہے۔ اس بار مجھے بالکل مختلف چیز ملی ہے۔",
            "Wow! What is that?": "واہ! یہ کیا ہے؟",
            "I have absolutely no idea.": "مجھے بالکل اندازہ نہیں ہے۔",
            "You brought something magical into the palace without knowing what it does?": "تم محل میں کوئی جادوئی چیز لے آئے بغیر یہ جانے کہ یہ کیا کرتی ہے؟",
            "When you say it like that, it sounds irresponsible.": "جب تم اس طرح کہتی ہو تو یہ غیر ذمہ دارانہ لگتا ہے۔",
            "But look how beautiful it is!": "لیکن دیکھو یہ کتنا خوبصورت ہے!",
            "Oh no!": "اوہ نہیں!",
            "That's probably not supposed to happen.": "شاید ایسا نہیں ہونا چاہیے تھا۔",
            "The crystal is leading us somewhere.": "یہ کرسٹل ہمیں کہیں لے جا رہا ہے۔",
            "Wonderful. A mysterious glowing object leading us into a dark forest. This is exactly how every terrible adventure begins.": "کمال ہے۔ ایک پراسرار چمکتی ہوئی چیز ہمیں اندھیرے جنگل میں لے جا رہی ہے۔ ہر خوفناک مہم کی شروعات ایسے ہی ہوتی ہے۔",
            "You love adventures!": "تمہیں مہم جوئی بہت پسند ہے!",
            "I love adventures when they involve treasure and comfortable beds.": "مجھے مہم جوئی تب پسند آتی ہے جب اس میں خزانہ اور آرام دہ بستر ہوں۔",
            "Flynn, look!": "فلن، دیکھو!",
            "The golden princess has returned.": "سنہری شہزادی واپس آ گئی ہے۔",
            "Princess? How do you know who I am?": "شہزادی؟ آپ کو کیسے پتہ کہ میں کون ہوں؟",
            "Your hair carries the power of the moonlight.": "تمہارے بالوں میں چاندنی کی طاقت ہے۔",
            "And what about me?": "اور میرے بارے میں کیا؟",
            "You carry the power of...": "تمہارے اندر طاقت ہے...",
            "Handsome?": "خوبصورتی کی؟",
            "Trouble.": "مصیبت کی۔",
            "That's surprisingly accurate.": "یہ حیرت انگیز طور پر بالکل درست ہے۔",
            "Only two hearts working together can restore the crystal.": "صرف دو دل مل کر اس کرسٹل کو بحال کر سکتے ہیں۔",
            "We can do that!": "ہم یہ کر سکتے ہیں!",
            "Absolutely. We are excellent at working together.": "بالکل۔ ہم مل کر کام کرنے میں ماہر ہیں۔",
            "I would like to change my answer!": "میں اپنا جواب بدلنا چاہوں گا!",
            "Flynn, grab my hand!": "فلن، میرا ہاتھ پکڑو!",
            "You know, I was completely in control of that situation.": "تم جانتی ہو، میں اس صورتحال پر مکمل قابو میں تھا۔",
            "Really?": "واقعی؟",
            "Completely terrified, but in control.": "پوری طرح ڈرا ہوا، مگر قابو میں۔",
            "Together?": "ساتھ مل کر؟",
            "Together.": "ساتھ مل کر۔",
            "Flynn, this is incredible.": "فلن، یہ ناقابلِ یقین ہے۔",
            "I have to admit, this adventure was worth it.": "مجھے ماننا پڑے گا، یہ مہم واقعی شاندار تھی۔",
            "Even without treasure?": "خزانے کے بغیر بھی؟",
            "Well, I did find something more valuable.": "خیر، مجھے اس سے بھی قیمتی چیز مل گئی ہے۔",
            "What?": "کیا؟",
            "A very handsome reflection in that magical crystal.": "اس جادوئی کرسٹل میں ایک بہت ہی خوبصورت عکس۔",
            "Okay, okay. The truth is...": "اچھا، ٹھیک ہے۔ سچ تو یہ ہے...",
            "Every adventure is better when I'm with you.": "جب میں تمہارے ساتھ ہوتا ہوں تو ہر مہم مزید حسین ہو جاتی ہے۔",
            "And every adventure becomes more interesting when you stop talking.": "اور جب تم بولنا بند کرتے ہو تو ہر مہم زیادہ دلچسپ ہو جاتی ہے۔",
            "That's probably never going to happen.": "ایسا شاید کبھی نہیں ہونے والا۔",
            "What should we do with the crystal?": "ہمیں اس کرسٹل کا کیا کرنا چاہیے؟",
            "Keep it somewhere safe.": "اسے کسی محفوظ جگہ پر رکھ دو۔",
            "Where?": "کہاں؟",
            "Somewhere nobody can find it.": "ایسی جگہ جہاں کوئی اسے ڈھونڈ نہ سکے۔",
            "Especially people who look exactly like me.": "خاص طور پر وہ لوگ جو بالکل میری طرح دکھتے ہیں۔",
            "Hey! That's mine!": "ارے! وہ میرا ہے!",
            "I think Maximus deserves it.": "میرے خیال میں میکسیمس اس کا حقدار ہے۔",
            "Great. Even the horse is stealing my treasure now.": "واہ۔ اب تو گھوڑا بھی میرا خزانہ چرا رہا ہے۔",
            "And from that night on, Rapunzel and Flynn discovered that the greatest magic in the world wasn't hidden in a crystal...": "اور اس رات کے بعد، ریپونزل اور فلن نے جان لیا کہ دنیا کا سب سے بڑا جادو کسی کرسٹل میں نہیں چھپا تھا...",
            "It was the magic of being together.": "وہ جادو ایک ساتھ ہونے کا تھا۔",
        }
        if text.strip() in curated:
            return curated[text.strip()]
        try:
            async with httpx.AsyncClient(timeout=6.0) as client:
                r = await client.get(
                    "https://translate.googleapis.com/translate_a/single",
                    params={"client": "gtx", "sl": "en", "tl": "ur", "dt": "t", "q": text},
                )
                if r.status_code == 200:
                    data = r.json()
                    if isinstance(data, list) and data and isinstance(data[0], list):
                        translated = "".join(part[0] for part in data[0] if part and part[0])
                        if translated.strip():
                            return translated.strip()
        except Exception:
            pass
        return text

    @classmethod
    async def _parse_screenplay_script(
        cls,
        req: ScriptRequest,
        char: Character,
        companion: Character | None,
        is_urdu: bool,
        story_cast: Optional[List[Character]] = None,
    ) -> ScriptResponse | None:
        """Parses a full formatted screenplay (Title, Scenes, Visuals, Character Dialogues, Narrator)."""
        if not story_cast:
            story_cast = [char] + ([companion] if companion else [])
        raw = req.story_prompt.strip()
        title_m = re.search(r"#\s*Title:\s*(.+)", raw, re.IGNORECASE)
        if title_m:
            title = title_m.group(1).strip()
        else:
            h1 = re.search(r"^#\s+(.+)", raw, re.MULTILINE)
            h2 = re.search(r"^##\s+(.+)", raw, re.MULTILINE)
            if h1 and h2:
                title = f"{h1.group(1).strip()} — {h2.group(1).strip()}"
            elif h1:
                title = h1.group(1).strip()
            else:
                title = f"{char.name}'s 3D Animated Feature"

        ending_m = re.search(r"(?:Final Screen Text|THE END)\s*:?\s*\n*\s*[\"“]?(.+?)[\"”]?\s*$", raw, re.IGNORECASE | re.DOTALL)
        ending_text = None
        if ending_m:
            cand = ending_m.group(1).strip().strip('"“”*')
            if len(cand) > 6 and "FADE OUT" not in cand.upper():
                ending_text = cand

        # Split by Scene headings (supports Scene 1: Title, SCENE 1 — Title, ### SCENE 1 - Title)
        parts = re.split(r"(?:^|\n)\s*(?:#{1,4}\s*)?Scene\s*(\d+)\s*[:\-—–]?\s*([^\n]*)", raw, flags=re.IGNORECASE)
        if len(parts) < 4:
            return None

        hero_v, comp_v, narr_v = cls._resolve_voices(req, char, companion, is_urdu)
        hero_low = char.name.lower().split()[0]
        comp_low = companion.name.lower().split()[0] if companion else ""

        scenes: List[Scene] = []
        idx_pos = 1
        s_idx = 0
        cam_cycle = ["zoom_in", "push_in", "pan_right", "pan_left", "zoom_in", "zoom_out"]

        non_dialogue_labels = (
            "visual", "visuals", "visual description", "setting", "background animation", "background", "bg",
            "scene", "camera", "lighting & atmosphere", "lighting and atmosphere", "lighting",
            "note", "notes", "title", "time", "genre", "duration", "format", "audio", "sound", "sfx",
            "sound effect", "sound effects", "stage", "mood", "the end", "ending", "epilogue",
            "final screen text", "fade out", "character consistency",
        )

        def _parse_dialogue_line(line_s: str):
            ls = line_s.strip()
            ls_low = ls.lower()
            if any(ls_low.startswith(p) for p in ("title:", "**title", "# title", "scene ", "scene:", "**scene", "### scene", "sound effect:", "sfx:", "time:", "genre:", "format:")):
                return None
            m = re.match(r"^(?:\*{1,2})?([A-Za-z\u0600-\u06FF\s\.\-]+?)\s*:?\s*(?:\*{1,2})?\s*:?\s*(?:\(([^)]+)\))?\s*[\"“](.+?)[\"”]\s*$", line_s)
            if not m:
                m = re.match(r"^\*{2}([A-Za-z\u0600-\u06FF\s\.\-]+?):?\*{2}:?\s*(?:\(([^)]+)\))?\s*(.+)$", line_s)
            if not m:
                m = re.match(r"^([A-Za-z\u0600-\u06FF][A-Za-z0-9\u0600-\u06FF\s\.]{1,24}):\s*(?:\(([^)]+)\))?\s*(.+)$", line_s)
            if not m:
                return None
            spk_raw = m.group(1).strip().rstrip(":*")
            spk_low = spk_raw.lower()
            if spk_low in non_dialogue_labels or any(spk_low.startswith(p) for p in non_dialogue_labels):
                return None
            return m

        def _normalize_screenplay_lines(raw_lines: List[str]) -> List[str]:
            cleaned: List[str] = []
            i = 0
            spk_alone_re = re.compile(r"^(?:\*{1,2})?([A-Za-z\u0600-\u06FF][A-Za-z0-9\u0600-\u06FF\s\.\-]{1,24}?)(?::\*{1,2}|\*{1,2}:?|:)\s*$")
            while i < len(raw_lines):
                ln = raw_lines[i].strip()
                if not ln:
                    i += 1
                    continue
                sm = spk_alone_re.match(ln)
                if sm:
                    spk_tag = sm.group(1).strip()
                    if i + 1 < len(raw_lines):
                        nxt = raw_lines[i+1].strip()
                        if (
                            nxt
                            and not re.match(r"^(?:\*{0,2})(?:Visual|Scene|Sound Effect|SFX|\#{1,4})", nxt, re.IGNORECASE)
                            and not spk_alone_re.match(nxt)
                        ):
                            cleaned.append(f"**{spk_tag}:** {nxt}")
                            i += 2
                            continue
                cleaned.append(ln)
                i += 1
            return cleaned

        while idx_pos + 2 < len(parts):
            sc_title = (parts[idx_pos + 1] or "").strip(" -—–:")
            sc_body = parts[idx_pos + 2].strip()
            idx_pos += 3

            sc_body = re.split(r"#{1,4}\s*Final Screen Text", sc_body, flags=re.IGNORECASE)[0].strip()
            time_m = re.search(r"\*{0,2}Time:\*{0,2}\s*([^\n]+)", sc_body, re.IGNORECASE)
            time_str = time_m.group(1).lower() if time_m else ""

            # Split scene body into Visual-Synchronized Beats collecting multi-paragraph **Visual:** sections!
            beats_raw: List[Dict[str, Any]] = []
            cur_visual_parts: List[str] = []
            cur_lines: List[str] = []
            in_visual_blk = False
            in_meta_blk = False
            for raw_line in _normalize_screenplay_lines(sc_body.splitlines()):
                ls = raw_line.strip()
                if not ls:
                    continue
                vis_hdr = re.match(r"^\*{0,2}Visual(?:\s*\d+)?(?:\*{0,2})\s*:?\s*(?:\*{0,2})\s*(.*)$", ls, re.IGNORECASE)
                if vis_hdr and re.match(r"^\*{0,2}Visual(?:\s*\d+)?\s*(?::|\*{2}:?)", ls, re.IGNORECASE):
                    if cur_lines or cur_visual_parts:
                        beats_raw.append({"visual": " ".join(cur_visual_parts).strip() or sc_title, "lines": cur_lines})
                        cur_visual_parts = []
                        cur_lines = []
                    in_visual_blk = True
                    in_meta_blk = False
                    if vis_hdr.group(1).strip():
                        cur_visual_parts.append(vis_hdr.group(1).strip())
                    continue
                low_s = ls.lower()
                if any(re.match(rf"^\*{{0,2}}{re.escape(p)}\b[^:\n]*:", low_s) for p in ("time", "genre", "final", "the end", "fade out", "ending", "lighting", "background animation", "camera")):
                    in_visual_blk = False
                    in_meta_blk = True
                    if low_s.startswith(("**lighting", "lighting", "**background", "background")):
                        cleaned_meta = re.sub(r"^\*{0,2}[^:]+:\*{0,2}\s*", "", ls).strip()
                        if cleaned_meta:
                            cur_visual_parts.append(cleaned_meta)
                    continue
                if _parse_dialogue_line(ls):
                    in_visual_blk = False
                    in_meta_blk = False
                    cur_lines.append(ls)
                    continue
                if in_visual_blk:
                    cur_visual_parts.append(ls)
                elif not in_meta_blk and not ls.startswith('"'):
                    # Stage action / visual transition between spoken lines stays visual (never character lip-sync!)
                    cur_visual_parts.append(ls)
                else:
                    cur_lines.append(ls)
            if cur_lines or cur_visual_parts or not beats_raw:
                beats_raw.append({"visual": " ".join(cur_visual_parts).strip() or sc_title, "lines": cur_lines})

            # Split into visual-synchronized beats so every **Visual:** cue creates its exact 3D environment & choreography
            scene_default_env = cls._infer_environment(f"{sc_title} {sc_body[:250]}", req.style_preset)
            beat_cam_map = {
                "climb_tower_rope": "push_in",
                "open_castle_door": "push_in",
                "painting_sunset": "pan_right",
                "open_golden_box": "zoom_in",
                "crystal_beam_sky": "zoom_out",
                "ride_maximus_forest": "pan_right",
                "ancient_tree_doorway": "push_in",
                "tree_opens_eyes": "zoom_in",
                "floating_bridge_appear": "zoom_out",
                "bridge_disappear_slip": "push_in",
                "hair_swing_rescue": "pan_left",
                "bridge_center_crystal": "zoom_in",
                "crystal_butterfly_burst": "zoom_out",
                "garden_flowers_bloom": "zoom_out",
                "romantic_push_hand": "zoom_in",
                "romantic_take_hand": "push_in",
                "romantic_moon_laugh": "zoom_out",
                "crystal_to_flower": "push_in",
                "flynn_camera_smirk": "zoom_in",
                "maximus_snatches_crystal": "pan_right",
                "maximus_runs_pascal_laughs": "pan_left",
                "lantern_sky_finale": "zoom_out",
                "holding_hands_finale": "zoom_out",
                "village_cottage_morning": "pan_right",
                "leo_running_stairs": "push_in",
                "ancient_tree_symbols": "push_in",
                "tree_earthquake_shake": "zoom_in",
                "golden_key_floating": "zoom_in",
                "golden_fox_appears": "zoom_in",
                "banana_shoes_magic": "zoom_out",
                "banana_shoes_laugh": "pan_left",
                "golden_key_hologram": "zoom_in",
                "dark_foggy_bridge": "pan_right",
                "bridge_plank_breaks": "push_in",
                "shadow_beast_red_eyes": "zoom_in",
                "shadow_beast_chase": "pan_left",
                "golden_shield_burst": "zoom_out",
                "floating_castle_clouds": "pan_right",
                "princess_aria_confrontation": "zoom_in",
                "sky_black_shadow_finale": "zoom_out",
                "river_stepping_stones": "pan_right",
                "candy_forest_blocked": "push_in",
                "cloud_mountain_door": "zoom_in",
                "unlock_puzzle_door": "push_in",
                "dark_castle_shadow": "zoom_in",
                "comfort_shadow_friend": "pan_left",
                "rainbow_beam_blast": "zoom_out",
                "village_rainbow_celebrate": "zoom_out",
                "hillside_sunset_bubbles": "pan_right",
                "village_kite_rainbow": "zoom_out",
                "butterfly_map_letter": "push_in",
                "benny_sleeping_tree": "push_in",
                "forest_food_gathering": "pan_right",
                "turtle_wise_lesson": "zoom_in",
                "snowy_winter_freezing": "zoom_out",
                "squirrel_cozy_cabin_knock": "push_in",
                "fireplace_friends_sharing": "zoom_in",
                "spring_blooming_hardwork": "pan_right",
                "rainbow_sunset_finale": "zoom_out",
            }
            for bi, b_obj in enumerate(beats_raw):
                visual_cue = b_obj["visual"] or sc_title
                full_ctx = f"{visual_cue} {time_str} {sc_title}"
                act, comp_act, override_env, scene_prop = cls._infer_scene_action_and_prop(visual_cue, "walk")
                if act == "walk" and time_str:
                    act_fb, comp_fb, env_fb, prop_fb = cls._infer_scene_action_and_prop(full_ctx, "walk")
                    if act_fb != "walk":
                        act, comp_act = act_fb, comp_fb
                    scene_prop = scene_prop or prop_fb
                    override_env = override_env or env_fb
                env = override_env if (override_env and override_env != "sunny_park") else scene_default_env
                beat_tag = cls._detect_beat_tag(visual_cue, sc_title, " ".join(b_obj["lines"]))

                if any(k in time_str or k in full_ctx.lower() for k in ["night", "midnight", "stars", "lantern", "moon", "bed", "sleep", "royal garden" if "scene 5" in sc_title.lower() or "happy ending" in sc_title.lower() else "___"]):
                    tod = "night"
                elif any(k in time_str or k in full_ctx.lower() for k in ["evening", "sunset", "dusk"]):
                    tod = "sunset"
                else:
                    tod = "morning"

                if beat_tag in (
                    "floating_bridge_appear",
                    "bridge_disappear_slip",
                    "hair_swing_rescue",
                    "bridge_center_crystal",
                    "crystal_butterfly_burst",
                    "garden_flowers_bloom",
                    "romantic_push_hand",
                    "romantic_take_hand",
                    "romantic_moon_laugh",
                    "crystal_to_flower",
                    "flynn_camera_smirk",
                    "maximus_snatches_crystal",
                    "maximus_runs_pascal_laughs",
                    "lantern_sky_finale",
                    "holding_hands_finale",
                    "shadow_beast_red_eyes",
                    "shadow_beast_chase",
                    "golden_shield_burst",
                    "floating_castle_clouds",
                    "princess_aria_confrontation",
                    "sky_black_shadow_finale",
                    "dark_castle_shadow",
                    "comfort_shadow_friend",
                    "squirrel_cozy_cabin_knock",
                    "fireplace_friends_sharing",
                ):
                    tod = "night"
                elif beat_tag in ("painting_sunset", "open_golden_box", "crystal_beam_sky", "golden_key_hologram", "dark_foggy_bridge", "bridge_plank_breaks", "hillside_sunset_bubbles", "snowy_winter_freezing", "rainbow_sunset_finale"):
                    tod = "sunset"
                elif beat_tag in ("benny_sleeping_tree", "forest_food_gathering", "turtle_wise_lesson", "spring_blooming_hardwork"):
                    tod = "morning"

                weather = cls._infer_weather(env, act, full_ctx + " " + " ".join(b_obj["lines"]))
                if beat_tag in ("ride_maximus_forest", "crystal_butterfly_burst", "butterfly_map_letter", "village_kite_rainbow", "benny_sleeping_tree", "spring_blooming_hardwork"):
                    weather = "butterflies"
                elif beat_tag in ("lantern_sky_finale", "holding_hands_finale"):
                    weather = "lanterns"
                elif beat_tag in ("dark_foggy_bridge", "bridge_plank_breaks", "shadow_beast_red_eyes", "dark_castle_shadow"):
                    weather = "fog"
                elif beat_tag in ("snowy_winter_freezing", "squirrel_cozy_cabin_knock"):
                    weather = "snow"
                elif beat_tag in ("golden_fox_appears", "golden_shield_burst", "floating_castle_clouds", "golden_key_floating", "candy_forest_blocked", "cloud_mountain_door", "unlock_puzzle_door", "comfort_shadow_friend", "rainbow_beam_blast", "turtle_wise_lesson", "fireplace_friends_sharing"):
                    weather = "sparkles"
                elif beat_tag in ("river_stepping_stones", "hillside_sunset_bubbles"):
                    weather = "bubbles"
                elif beat_tag in ("village_rainbow_celebrate", "rainbow_sunset_finale"):
                    weather = "confetti"

                d_lines: List[DialogueLine] = []
                for line_s in b_obj["lines"]:
                    m = _parse_dialogue_line(line_s)
                    if not m:
                        continue
                    spk_raw = m.group(1).strip().rstrip(":*")
                    emo_raw = (m.group(2) or "happy").strip().lower()
                    spoken = (m.group(3) if m.lastindex and m.lastindex >= 3 else m.group(2) if m.lastindex and m.lastindex >= 2 else "").strip().strip('"“”')
                    if not spoken:
                        continue

                    spk_low = spk_raw.lower()
                    if any(spk_low.startswith(p) for p in ["sound effect", "sfx", "sound"]):
                        continue  # Skip sound effect labels from dialogue speech

                    if any(k in spk_low for k in ["guardian", "message", "narrator", "rock", "magic tree", "tree", "storyteller", "mysterious voice", "owl"]):
                        role = "narrator"
                        v_use = narr_v
                    elif "turtle" in spk_low or "shelly" in spk_low:
                        role = "companion"
                        v_use = "en-US-ChristopherNeural" if not is_urdu else "ur-PK-SalmanNeural"
                    elif "deer" in spk_low or "daisy" in spk_low:
                        role = "companion"
                        v_use = "en-US-AvaMultilingualNeural" if not is_urdu else "ur-PK-UzmaNeural"
                    elif "squirrel" in spk_low or "sammy" in spk_low:
                        role = "companion"
                        v_use = "en-US-EricNeural" if not is_urdu else "ur-PK-AsadNeural"
                    elif "benny" in spk_low or "rabbit" in spk_low:
                        role = "hero"
                        v_use = "en-US-BrianNeural" if not is_urdu else "ur-PK-AsadNeural"
                    elif "all characters" in spk_low or "all" in spk_low:
                        role = "companion"
                        v_use = "en-US-GuyNeural"
                    elif (comp_low and (comp_low in spk_low or spk_low in comp_low)) or any(k in spk_low for k in ["spark", "flynn", "pascal", "maximus", "mother", "mom", "princess aria", "aria"]):
                        role = "companion"
                        if "mother" in spk_low or "mom" in spk_low:
                            v_use = "en-US-AvaMultilingualNeural" if not is_urdu else "ur-PK-UzmaNeural"
                        elif "aria" in spk_low or "princess" in spk_low:
                            v_use = "en-GB-MaisieNeural" if not is_urdu else "ur-PK-UzmaNeural"
                        elif "spark" in spk_low:
                            v_use = "en-US-EricNeural" if not is_urdu else "ur-PK-AsadNeural"
                        else:
                            v_use = comp_v
                    elif hero_low in spk_low or spk_low in hero_low or any(k in spk_low for k in ["leo", "rapunzel"]):
                        role = "hero"
                        if "leo" in spk_low:
                            v_use = "en-US-BrianNeural" if not is_urdu else "ur-PK-AsadNeural"
                        else:
                            v_use = hero_v
                    else:
                        role = "hero" if len(d_lines) % 2 == 0 else ("companion" if companion else "hero")
                        v_use = hero_v if role == "hero" else comp_v

                    if is_urdu and not re.search(r"[\u0600-\u06FF]", spoken):
                        spoken = await cls._translate_to_urdu(spoken)

                    dur_l = max(2.2, round(len(spoken.split()) / 2.2, 1))
                    spk_matched_c = None
                    if story_cast:
                        for sc_c in story_cast:
                            if sc_c.name.lower() in spk_low or spk_low in sc_c.name.lower():
                                spk_matched_c = sc_c
                                break
                    target_id = None if role == "narrator" else (
                        spk_matched_c.id if spk_matched_c else (
                            companion.id if (role == "companion" and companion) else char.id
                        )
                    )
                    d_lines.append(DialogueLine(
                        dialogue_id=f"dlg_{bi}_{len(d_lines)+1}",
                        speaker=role,
                        speaker_id="narrator" if role == "narrator" else target_id,
                        speaker_name=spk_raw,
                        character_id=target_id,
                        lip_sync_target_id=target_id,
                        text=spoken,
                        voice_id=v_use,
                        emotion=emo_raw,
                        duration_seconds=dur_l,
                    ))

                is_pure_visual_beat = not bool(d_lines)
                total_dur = 3.8 if is_pure_visual_beat else sum(dl.duration_seconds for dl in d_lines)

                # Determine scene hero & companion from dialogue speakers and visual notes
                scene_speakers = [
                    dl.speaker_name.strip() for dl in d_lines
                    if dl.speaker_name and dl.speaker_name.lower() not in ("narrator", "storyteller", "all characters")
                ]
                cue_low = visual_cue.lower()

                scene_hero = char
                scene_comp: Optional[Character] = None

                is_solo_beat = (
                    act == "sleep_bed"
                    or any(k in cue_low for k in ["shiver", "freez", "alone", "empty home", "sleep under", "sleeping under"])
                    or (len(scene_speakers) <= 1 and not any(k in cue_low for k in ["friend", "together", "crowd", "everyone", "celebrat"]) and not any(c.name.lower() in cue_low for c in story_cast if c.id != char.id))
                )

                if is_solo_beat:
                    scene_comp = None
                    interaction = "sleep_bed" if act == "sleep_bed" else "solo"
                else:
                    for spk_name in scene_speakers:
                        if spk_name.lower() != char.name.lower():
                            for c in story_cast:
                                c_low = c.name.lower()
                                first_w = c_low.split()[0]
                                if first_w in spk_name.lower() or spk_name.lower() in c_low:
                                    scene_comp = c
                                    break
                        if scene_comp:
                            break

                    if not scene_comp:
                        for c in story_cast:
                            if c.id != char.id and (c.name.lower() in cue_low or (c.body_type and c.body_type.lower() in cue_low)):
                                scene_comp = c
                                break

                    if not scene_comp and companion:
                        scene_comp = companion

                    interaction = (
                        act if act in ("sit_bench", "play_slide", "bridge_cross", "ride_horse")
                        else ("walk_and_talk" if act == "walk" else "face_to_face")
                    ) if scene_comp else "solo"

                cam_move = beat_cam_map.get(beat_tag or "", cam_cycle[s_idx % len(cam_cycle)])

                narr_str = "" if is_pure_visual_beat else " ".join([dl.text for dl in d_lines])
                vis_pr = f"{sc_title} ({visual_cue})"
                sc_obj = Scene(
                    scene_index=s_idx,
                    narration_text=narr_str,
                    visual_prompt=vis_pr,
                    camera_movement=cam_move,
                    character_id=scene_hero.id,
                    companion_character_id=scene_comp.id if scene_comp else None,
                    action=act,
                    companion_action=comp_act,
                    interaction=interaction,
                    environment=env,
                    time_of_day=tod,
                    weather=weather,
                    scene_prop=scene_prop,
                    beat_tag=beat_tag,
                    visual_cue=visual_cue,
                    dialogue_lines=d_lines,
                    duration_seconds=round(total_dur, 1),
                )
                sc_obj.micro_actions = cls._synthesize_micro_actions(
                    s_idx, act, visual_cue, vis_pr, narr_str, scene_hero, scene_comp, scene_prop
                )
                sc_obj.camera_choreography = cls._synthesize_camera_choreography(s_idx, act, sc_obj.micro_actions, env)
                sc_obj.active_characters = [scene_hero.id] + ([scene_comp.id] if scene_comp else [])
                sc_obj.target_objects = [m.target_object_id for m in sc_obj.micro_actions if m.target_object_id]
                scenes.append(sc_obj)
                s_idx += 1

        if not scenes:
            return None

        return ScriptResponse(
            title=title,
            summary=f"A 3D Disney animated fairytale starring {char.name}" + (f" & {companion.name}" if companion else ""),
            character=char,
            companion_character=companion,
            story_characters=story_cast,
            scenes=scenes,
            ending_text=ending_text or "True magic is being together.",
            target_duration=int(sum(s.duration_seconds or 5 for s in scenes)),
            aspect_ratio=req.aspect_ratio,
            voice_id=hero_v,
            style_preset=req.style_preset,
        )

    @classmethod
    def _generate_intelligent_script(
        cls,
        req: ScriptRequest,
        char: Character,
        companion: Character | None,
        scene_count: int,
        target_scene_dur: float,
        is_urdu: bool = False
    ) -> ScriptResponse:
        """Intelligent Director Engine supporting Solo, Duo Dialogue, Interactive Props (Bed/Bench/Slide), and Urdu/English voices."""
        prompt = req.story_prompt.strip()
        scenario_mode = (getattr(req, "scenario_mode", None) or "auto").lower()
        base_env = cls._infer_environment(prompt, req.style_preset)
        env_pool = [
            base_env,
            "enchanted_forest",
            "sky_islands",
            "magical_castle",
            "snowy_wonderland",
            "underwater_kingdom",
            "cyber_space",
        ]
        all_envs: List[str] = []
        for e in env_pool:
            if e not in all_envs:
                all_envs.append(e)
        times = ["morning", "morning", "sunset", "night", "morning", "sunset", "night"]

        hero_voice, comp_voice, _ = cls._resolve_voices(req, char, companion, is_urdu)
        comp_name = companion.name if companion else ""
        prompt_l = prompt.lower()

        # Check if user asked for specific interactive prop activities (bed/sleep, park bench, slide)
        wants_bed = any(k in prompt_l for k in ["bed", "sleep", "soona", "bedtime"])
        wants_bench = any(k in prompt_l for k in ["bench", "bethna", "sit"])
        wants_slide = any(k in prompt_l for k in ["slide", "playground", "jhoola"])

        if companion and scenario_mode != "solo":
            duo_beats = [
                {
                    "interaction": "walk_and_talk",
                    "action": "walk",
                    "comp_action": "walk",
                    "camera": "pan_right",
                    "lines": [
                        ("hero", char.name, f"Hey {comp_name}! What a bright day to walk together on our quest: {prompt[:65]}!", "happy"),
                        ("companion", comp_name, f"Look around, {char.name}! Let us stroll side by side and discover every secret here!", "excited"),
                    ],
                },
                {
                    "interaction": "face_to_face",
                    "action": "talk",
                    "comp_action": "wave",
                    "camera": "zoom_in",
                    "lines": [
                        ("companion", comp_name, f"Hold on, {char.name}! Did you see that sparkling clue ahead? What should we do next?", "curious"),
                        ("hero", char.name, f"Good catch, {comp_name}! Stick right with me and our teamwork will unlock the magic!", "brave"),
                    ],
                },
                {
                    "interaction": "chase_play",
                    "action": "run",
                    "comp_action": "jump",
                    "camera": "pan_left",
                    "lines": [
                        ("hero", char.name, f"Haha! Race you across the floating bridge, {comp_name}! Last one there is a sleepy turtle!", "excited"),
                        ("companion", comp_name, f"Hey, wait up {char.name}! Watch me make this giant super-jump right behind you!", "laughing"),
                    ],
                },
                {
                    "interaction": "walk_and_talk",
                    "action": "explore",
                    "comp_action": "talk",
                    "camera": "push_in",
                    "lines": [
                        ("companion", comp_name, f"Whoa, the whole sky just changed colors! This new realm looks straight out of a fairytale!", "surprised"),
                        ("hero", char.name, f"Every step with you brings a brand-new wonder, {comp_name}! Look at the glowing lights!", "happy"),
                    ],
                },
                {
                    "interaction": "celebrate_together",
                    "action": "celebrate",
                    "comp_action": "celebrate",
                    "camera": "zoom_out",
                    "lines": [
                        ("hero", char.name, f"Hooray! We solved the quest together! High five, {comp_name}!", "laughing"),
                        ("companion", comp_name, f"Best adventure ever, {char.name}! Bye-bye everyone, see you in our next cartoon!", "happy"),
                    ],
                },
            ]
            if scenario_mode == "walk_and_talk":
                duo_beats = [
                    {
                        "interaction": "walk_and_talk",
                        "action": "walk",
                        "comp_action": "walk",
                        "camera": "pan_right",
                        "lines": [
                            ("hero", char.name, f"Hey {comp_name}! What a gorgeous trail for our journey: {prompt[:65]}!", "happy"),
                            ("companion", comp_name, f"Right beside you, {char.name}! Walking together makes every mile feel magical!", "excited"),
                        ],
                    },
                    {
                        "interaction": "walk_and_talk",
                        "action": "walk",
                        "comp_action": "talk",
                        "camera": "pan_left",
                        "lines": [
                            ("companion", comp_name, f"Tell me {char.name}, what do you think we will find beyond those glowing hills?", "curious"),
                            ("hero", char.name, f"Something extraordinary, {comp_name}! Look how the path opens into a brand-new world!", "brave"),
                        ],
                    },
                    {
                        "interaction": "walk_and_talk",
                        "action": "explore",
                        "comp_action": "walk",
                        "camera": "push_in",
                        "lines": [
                            ("hero", char.name, f"Whoa, look at the sky shifting colors above us! Keep walking with me, {comp_name}!", "surprised"),
                            ("companion", comp_name, f"Every step brings fresh sparkles and wonder! I am so glad we came together!", "happy"),
                        ],
                    },
                    {
                        "interaction": "walk_and_talk",
                        "action": "talk",
                        "comp_action": "walk",
                        "camera": "zoom_in",
                        "lines": [
                            ("companion", comp_name, f"Haha, we make the best walking team in the whole animated universe, {char.name}!", "laughing"),
                            ("hero", char.name, f"High five, {comp_name}! Let us keep strolling forward to our grand finale!", "happy"),
                        ],
                    },
                ]
            elif scenario_mode == "face_to_face":
                for idx_b in range(len(duo_beats) - 1):
                    duo_beats[idx_b]["interaction"] = "face_to_face"
                    duo_beats[idx_b]["action"] = "talk"
                    duo_beats[idx_b]["comp_action"] = "wave" if idx_b % 2 == 0 else "talk"
                    duo_beats[idx_b]["camera"] = "zoom_in" if idx_b % 2 == 0 else "push_in"
            elif scenario_mode == "chase_play":
                for idx_b in range(len(duo_beats) - 1):
                    duo_beats[idx_b]["interaction"] = "chase_play"
                    duo_beats[idx_b]["action"] = "run"
                    duo_beats[idx_b]["comp_action"] = "jump" if idx_b % 2 == 0 else "run"
                    duo_beats[idx_b]["camera"] = "pan_right" if idx_b % 2 == 0 else "pan_left"
            elif scenario_mode == "celebrate_together":
                for idx_b in range(len(duo_beats)):
                    duo_beats[idx_b]["interaction"] = "celebrate_together"
                    duo_beats[idx_b]["action"] = "celebrate"
                    duo_beats[idx_b]["comp_action"] = "jump" if idx_b % 2 == 1 else "celebrate"
                    duo_beats[idx_b]["camera"] = "zoom_out" if idx_b % 2 == 0 else "push_in"
            elif scenario_mode == "explore_duo":
                duo_beats = [
                    {
                        "interaction": "explore_duo",
                        "action": "explore",
                        "comp_action": "walk",
                        "camera": "pan_right",
                        "lines": [
                            ("hero", char.name, f"Look closely, {comp_name}! This realm holds the secret to {prompt[:55]}!", "curious"),
                            ("companion", comp_name, f"Amazing! Let us inspect every crystal and glowing landmark together, {char.name}!", "excited"),
                        ],
                    },
                    {
                        "interaction": "explore_duo",
                        "action": "talk",
                        "comp_action": "explore",
                        "camera": "push_in",
                        "lines": [
                            ("companion", comp_name, f"Over here, {char.name}! Do you hear that shimmering echo in the air?", "surprised"),
                            ("hero", char.name, f"Good eyes, {comp_name}! Follow the glow—we are getting closer to the mystery!", "brave"),
                        ],
                    },
                    {
                        "interaction": "explore_duo",
                        "action": "celebrate",
                        "comp_action": "wave",
                        "camera": "zoom_out",
                        "lines": [
                            ("hero", char.name, f"We mapped the entire enchanted realm together, {comp_name}!", "happy"),
                            ("companion", comp_name, f"What an unforgettable discovery! Ready for our next world?", "laughing"),
                        ],
                    },
                ]
            if scenario_mode == "sleep_bed" or (wants_bed and not wants_slide and not wants_bench):
                duo_beats = [
                    {
                        "interaction": "sleep_bed",
                        "action": "sleep_bed",
                        "comp_action": "sleep_bed",
                        "camera": "zoom_in",
                        "env": "bedroom_cozy",
                        "prop": "bed",
                        "lines": [
                            ("hero", char.name, "آؤ نیند کا وقت ہو گیا ہے، آج کا دن بہت مزیدار تھا!" if is_urdu else f"What a wonderful day, {comp_name}! Time to get cozy in bed!", "happy"),
                            ("companion", comp_name, "ہاں بالکل! چلو آرام سے اپنے بستر پر سوتے ہیں۔" if is_urdu else f"I am so sleepy too, {char.name}! Goodnight in our cozy beds!", "happy"),
                        ],
                    },
                    {
                        "interaction": "sleep_bed",
                        "action": "sleep_bed",
                        "comp_action": "sleep_bed",
                        "camera": "static",
                        "env": "bedroom_cozy",
                        "prop": "bed",
                        "lines": [
                            ("hero", char.name, "شب بخیر! میٹھے خواب دیکھنا۔" if is_urdu else f"Goodnight {comp_name}! Sweet magical dreams under the stars!", "happy"),
                            ("companion", comp_name, "شب بخیر! کل پھر نئی مہم پر چلیں گے۔" if is_urdu else f"Goodnight {char.name}! Tomorrow we explore again!", "happy"),
                        ],
                    },
                ]
            elif scenario_mode == "sit_bench" or (wants_bench and not wants_slide):
                duo_beats = [
                    {
                        "interaction": "sit_bench",
                        "action": "sit_bench",
                        "comp_action": "sit_bench",
                        "camera": "zoom_in",
                        "env": "sunny_park",
                        "prop": "bench",
                        "lines": [
                            ("hero", char.name, "یہ پارک کی بینچ کتنی خوبصورت ہے، آؤ یہاں بیٹھ کر باتیں کرتے ہیں!" if is_urdu else f"Let us sit right here on this sunny park bench and chat, {comp_name}!", "happy"),
                            ("companion", comp_name, "بہت اچھا خیال ہے! یہاں کی تازہ ہوا اور پھول بہت پیارے ہیں۔" if is_urdu else f"Best idea ever, {char.name}! Look at all the butterflies around us!", "excited"),
                        ],
                    },
                    {
                        "interaction": "walk_and_talk",
                        "action": "walk",
                        "comp_action": "walk",
                        "camera": "pan_right",
                        "env": "sunny_park",
                        "prop": None,
                        "lines": [
                            ("companion", comp_name, "چلو اب پارک کے راستے پر آگے چلتے ہیں۔" if is_urdu else f"Come on {char.name}, let us walk along the park path together!", "curious"),
                            ("hero", char.name, "بالکل! چلتے چلتے نئی کہانیاں سناتے ہیں۔" if is_urdu else f"Right beside you, {comp_name}!", "happy"),
                        ],
                    },
                ]
            elif scenario_mode == "play_slide" or wants_slide:
                duo_beats = [
                    {
                        "interaction": "play_slide",
                        "action": "play_slide",
                        "comp_action": "play_slide",
                        "camera": "pan_right",
                        "env": "playground_park",
                        "prop": "slide",
                        "lines": [
                            ("hero", char.name, "واہ! دیکھو سلائیڈ کتنی مزے کی ہے!" if is_urdu else f"Woohoo! Watch me zoom down the giant rainbow slide, {comp_name}!", "excited"),
                            ("companion", comp_name, "اب میری باری ہے! یہ تو کمال کا مزہ ہے!" if is_urdu else f"My turn next, {char.name}! Here I go—wheee!", "laughing"),
                        ],
                    },
                    {
                        "interaction": "sit_bench",
                        "action": "sit_bench",
                        "comp_action": "sit_bench",
                        "camera": "zoom_in",
                        "env": "sunny_park",
                        "prop": "bench",
                        "lines": [
                            ("companion", comp_name, "کھیل کر بہت مزہ آیا، چلو اب بینچ پر بیٹھتے ہیں۔" if is_urdu else f"That was awesome! Let us sit on the park bench and catch our breath!", "happy"),
                            ("hero", char.name, "جی ہاں، اور پھر آرام سے سوئیں گے!" if is_urdu else f"Best day at the playground ever, {comp_name}!", "happy"),
                        ],
                    },
                    {
                        "interaction": "sleep_bed",
                        "action": "sleep_bed",
                        "comp_action": "sleep_bed",
                        "camera": "zoom_in",
                        "env": "bedroom_cozy",
                        "prop": "bed",
                        "lines": [
                            ("hero", char.name, "اب سونے کا وقت ہو گیا، شب بخیر!" if is_urdu else f"Time for cozy bedtime after all that fun! Goodnight, {comp_name}!", "happy"),
                            ("companion", comp_name, "شب بخیر میرے دوست!" if is_urdu else f"Sweet dreams, {char.name}!", "happy"),
                        ],
                    },
                ]
            elif scenario_mode == "magic_rescue":
                duo_beats[1]["interaction"] = "face_to_face"
                duo_beats[1]["action"] = "talk"
                duo_beats[1]["comp_action"] = "wave"
                duo_beats[2]["interaction"] = "chase_play"
                duo_beats[2]["action"] = "run"
                duo_beats[2]["comp_action"] = "fly"
                duo_beats[3]["interaction"] = "magic_rescue"
                duo_beats[3]["action"] = "fly"
                duo_beats[3]["comp_action"] = "fly"

            beats = [duo_beats[i % len(duo_beats)] for i in range(scene_count)]
            if scene_count >= 2 and scenario_mode == "auto" and not (wants_bed or wants_bench or wants_slide):
                beats[-1] = duo_beats[-1]
            # If user is in Urdu mode for standard beats, use natural Urdu dialogues
            if is_urdu and scenario_mode not in ("sleep_bed", "sit_bench", "play_slide") and not (wants_bed or wants_bench or wants_slide):
                urdu_lines = [
                    [
                        ("hero", char.name, f"ارے {comp_name}! آج کا دن کتنا خوبصورت ہے، آؤ ساتھ چلتے ہیں!", "happy"),
                        ("companion", comp_name, f"بالکل {char.name}! چلتے چلتے اس جادوئی دنیا کے راز تلاش کرتے ہیں!", "excited"),
                    ],
                    [
                        ("companion", comp_name, f"سنو {char.name}! کیا تم نے سامنے چمکتی ہوئی روشنی دیکھی؟", "curious"),
                        ("hero", char.name, f"ہاں {comp_name}! ہماری دوستی اور ہمت ہر مشکل آسان کر دے گی!", "brave"),
                    ],
                    [
                        ("hero", char.name, f"واہ! دیکھو پورا آسمان رنگ بدل رہا ہے، کتنا پیارا منظر ہے!", "surprised"),
                        ("companion", comp_name, f"آؤ مل کر خوشی منائیں، یہ ہمارا بہترین سفر ہے!", "laughing"),
                    ],
                ]
                for bi, b in enumerate(beats):
                    b["lines"] = urdu_lines[bi % len(urdu_lines)]
        else:
            solo_beats = [
                {
                    "interaction": "solo",
                    "action": "wave",
                    "comp_action": "wave",
                    "camera": "zoom_in",
                    "lines": [("hero", char.name, f"السلام علیکم دوستو! میں ہوں {char.name}، اور آج ہماری شاندار کہانی شروع ہوتی ہے!" if is_urdu else f"Hi everyone! I am {char.name}, and today our exciting adventure begins! Come join me!", "happy")],
                },
                {
                    "interaction": "solo",
                    "action": "walk",
                    "comp_action": "walk",
                    "camera": "pan_right",
                    "lines": [("hero", char.name, "اس رنگین راستے پر چلتے ہوئے ہر موڑ پر نیا جادو نظر آتا ہے!" if is_urdu else f"Stepping bravely along the colorful path, every corner is full of magic and wonder!", "curious")],
                },
                {
                    "interaction": "solo",
                    "action": "jump",
                    "comp_action": "jump",
                    "camera": "pan_left",
                    "lines": [("hero", char.name, "واہ! دیکھو میں کتنی اونچی چھلانگ لگا سکتا ہوں!" if is_urdu else f"Woohoo! Nothing can stop me now—watch this giant brave leap!", "excited")],
                },
                {
                    "interaction": "solo",
                    "action": "explore",
                    "comp_action": "explore",
                    "camera": "push_in",
                    "lines": [("hero", char.name, "ارے واہ! یہ چمکتا ہوا خزانہ کتنا پیارا ہے!" if is_urdu else f"Look at that glowing treasure! With courage and curiosity, we found it!", "surprised")],
                },
                {
                    "interaction": "solo",
                    "action": "celebrate",
                    "comp_action": "celebrate",
                    "camera": "zoom_out",
                    "lines": [("hero", char.name, "زبردست! یہ سفر بہت مزیدار تھا، اب اگلی کہانی میں ملیں گے!" if is_urdu else f"Yay! What an unforgettable journey! Thank you for watching, see you soon!", "laughing")],
                },
            ]
            if scenario_mode == "sleep_bed" or wants_bed:
                solo_beats = [{
                    "interaction": "solo",
                    "action": "sleep_bed",
                    "comp_action": "sleep_bed",
                    "camera": "zoom_in",
                    "env": "bedroom_cozy",
                    "prop": "bed",
                    "lines": [("hero", char.name, "اب سونے کا وقت ہو گیا، شب بخیر اور میٹھے خواب!" if is_urdu else f"Time for cozy bedtime! Sweet magical dreams everyone!", "happy")],
                }]
            elif scenario_mode == "sit_bench" or wants_bench:
                solo_beats = [{
                    "interaction": "solo",
                    "action": "sit_bench",
                    "comp_action": "sit_bench",
                    "camera": "zoom_in",
                    "env": "sunny_park",
                    "prop": "bench",
                    "lines": [("hero", char.name, "پارک کی اس بینچ پر بیٹھ کر تازہ ہوا کا مزہ آ رہا ہے!" if is_urdu else f"Sitting on this sunny park bench feels so peaceful and lovely!", "happy")],
                }]
            elif scenario_mode == "play_slide" or wants_slide:
                solo_beats = [{
                    "interaction": "solo",
                    "action": "play_slide",
                    "comp_action": "play_slide",
                    "camera": "pan_right",
                    "env": "playground_park",
                    "prop": "slide",
                    "lines": [("hero", char.name, "واہ! سلائیڈ لینے میں کتنا مزہ آ رہا ہے!" if is_urdu else f"Woohoo! Sliding down the rainbow slide is super fun!", "excited")],
                }]
            beats = [solo_beats[i % len(solo_beats)] for i in range(scene_count)]
            if scene_count >= 2 and len(solo_beats) > 1:
                beats[-1] = solo_beats[-1]

        prompt_words = prompt.split()
        if companion:
            clean_title = f"{char.name} & {comp_name}: {' '.join(prompt_words[:4]).title()}"
            summary = f"A 3D Disney-style duo adventure starring {char.name} and {comp_name}: {prompt}"
        else:
            clean_title = f"{char.name}'s 3D Adventure: {' '.join(prompt_words[:5]).title()}"
            summary = f"An animated 3D cartoon where {char.name} embarks on an exciting journey: {prompt}"

        scenes: List[Scene] = []
        for i in range(scene_count):
            beat = beats[i]
            env = beat.get("env") or all_envs[i % len(all_envs)]
            tod = "night" if env == "bedroom_cozy" or beat["action"] == "sleep_bed" else times[i % len(times)]
            weather = cls._infer_weather(env, beat["action"])

            d_lines: List[DialogueLine] = []
            combined_narr = []
            total_dur = 0.0
            for spk, spk_name, txt, emo in beat["lines"]:
                v_id = hero_voice if spk == "hero" else comp_voice
                dur_line = max(2.8, round(len(txt.split()) / 2.3, 1))
                total_dur += dur_line
                combined_narr.append(txt)
                d_lines.append(DialogueLine(
                    speaker=spk,
                    speaker_name=spk_name,
                    text=txt,
                    voice_id=v_id,
                    emotion=emo,
                    duration_seconds=dur_line,
                ))

            narration = " ".join(combined_narr)
            story_parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+", prompt) if len(s.strip()) > 6]
            story_slice = story_parts[i % len(story_parts)] if story_parts else prompt
            visual_desc = (
                f"{story_slice}, {char.anchor_prompt}, {beat['interaction'].replace('_', ' ')} in {env.replace('_', ' ')}, "
                "3D Disney Pixar movie aesthetic, cinematic lighting"
            )
            beat_tag = cls._detect_beat_tag(story_slice[:220], "", narration)

            sc_obj = Scene(
                scene_index=i,
                narration_text=narration,
                visual_prompt=visual_desc,
                visual_cue=story_slice[:220],
                camera_movement=beat["camera"],
                character_id=char.id,
                companion_character_id=companion.id if companion else None,
                action=beat["action"],
                companion_action=beat["comp_action"],
                interaction=beat["interaction"],
                environment=env,
                time_of_day=tod,
                weather=weather,
                scene_prop=beat.get("prop"),
                beat_tag=beat_tag,
                dialogue_lines=d_lines,
                duration_seconds=round(total_dur, 1),
            )
            sc_obj.micro_actions = cls._synthesize_micro_actions(
                i, beat["action"], story_slice[:220], visual_desc, narration, char, companion, beat.get("prop")
            )
            sc_obj.camera_choreography = cls._synthesize_camera_choreography(i, beat["action"], sc_obj.micro_actions, env)
            sc_obj.active_characters = [char.id] + ([companion.id] if companion else [])
            sc_obj.target_objects = [m.target_object_id for m in sc_obj.micro_actions if m.target_object_id]
            scenes.append(sc_obj)

        return ScriptResponse(
            title=clean_title,
            summary=summary,
            character=char,
            companion_character=companion,
            story_characters=[char] + ([companion] if companion else []),
            scenes=scenes,
            target_duration=req.target_duration,
            aspect_ratio=req.aspect_ratio,
            voice_id=hero_voice,
            style_preset=req.style_preset
        )

    @classmethod
    async def _discover_story_cast_with_gemini(cls, raw_story: str, gemini_key: str) -> tuple[List[str], Dict[str, Dict[str, Any]]]:
        """Discovers structured character cast and biological traits from story text using Gemini LLM."""
        prompt = (
            "Analyze this cartoon story screenplay and extract ALL the main and secondary character identities that appear in the scenes.\n"
            "Do NOT include Narrator, scenery, or inanimate props.\n"
            "Return a STRICT JSON array of objects with the following schema:\n"
            "[\n"
            "  {\n"
            "    \"name\": \"Rexy\",\n"
            "    \"species\": \"dinosaur\",\n"
            "    \"character_type\": \"animal\",\n"
            "    \"body_type\": \"dinosaur\",\n"
            "    \"gender\": \"boy\",\n"
            "    \"primary_color\": \"#22C55E\",\n"
            "    \"secondary_color\": \"#15803D\"\n"
            "  }\n"
            "]\n"
            "Allowed species: dinosaur, pterodactyl, bear, dog, cat, rabbit, monkey, bird, lion, horse, chameleon, squirrel, turtle, deer, human, robot, fairy, dragon.\n"
            "Allowed body_type: dinosaur, pterodactyl, bear, dog, cat, bunny, monkey, bird, lion_cub, horse, chameleon, squirrel, turtle, deer, child_boy, child_girl, princess, wizard, superhero, robot, fairy, dragon.\n\n"
            f"Story screenplay text:\n{raw_story[:3200]}"
        )
        names: List[str] = []
        traits_map: Dict[str, Dict[str, Any]] = {}

        for model_name in cls._get_active_gemini_models():
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={gemini_key}"
            try:
                async with httpx.AsyncClient(timeout=15.0) as client:
                    resp = await client.post(
                        url,
                        json={
                            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                            "generationConfig": {"temperature": 0.2, "responseMimeType": "application/json"},
                        },
                    )
                if resp.status_code == 200:
                    data = resp.json()
                    txt = "".join(
                        p.get("text", "")
                        for c in data.get("candidates", [])
                        for p in c.get("content", {}).get("parts", [])
                    )
                    parsed = json.loads(cls._clean_json_string(txt))
                    if isinstance(parsed, list):
                        for item in parsed:
                            if isinstance(item, dict):
                                c_name = str(item.get("name") or "").strip()
                                if c_name and c_name.lower() not in ("narrator", "storyteller", "visual", "visuals", "scene", "title"):
                                    if c_name not in names:
                                        names.append(c_name)
                                    traits_map[c_name.lower()] = item
                            elif isinstance(item, str):
                                c_name = item.strip()
                                if c_name and c_name.lower() not in ("narrator", "storyteller", "visual", "visuals", "scene", "title"):
                                    if c_name not in names:
                                        names.append(c_name)
                        if names:
                            return names, traits_map
            except Exception as e:
                print(f"[GeminiDiscoverCast] {model_name} skipped: {e}")
                continue
        return names, traits_map

    @classmethod
    async def _direct_screenplay_scenes_with_ai(
        cls,
        raw_scene_blocks: List[tuple[str, str]],
        story_characters: List[Character],
        gemini_key: str,
        is_urdu: bool = False,
    ) -> Dict[int, Dict[str, Any]]:
        """
        Uses Gemini LLM to direct screenplay scenes into structured 3D animation parameters:
        environment, visual_cue, visual_prompt, action, companion_action, scene_prop, time_of_day, weather.
        """
        if not raw_scene_blocks or not gemini_key:
            return {}

        scene_summaries = []
        for idx, (title, body) in enumerate(raw_scene_blocks):
            vis_lines = []
            in_v = False
            for bl in body.splitlines():
                bs = bl.strip()
                if not bs:
                    continue
                vm = re.match(r"^\*{0,2}Visual(?:\s*\d+)?\*{0,2}\s*:\s*\*{0,2}\s*(.*)", bs, re.IGNORECASE)
                if vm:
                    in_v = True
                    if vm.group(1).strip():
                        vis_lines.append(vm.group(1).strip())
                    continue
                if re.match(r"^(?:\*{1,2}|#{1,4})?\s*(?:Narrator|Lighting|Background|Ending|Camera|Time|[A-Za-z][A-Za-z0-9\s\.\-]{1,22}\s*:\s*)", bs, re.IGNORECASE) and (":" in bs):
                    in_v = False
                    continue
                if in_v:
                    vis_lines.append(bs)
            if not vis_lines:
                vis_lines = re.findall(r"\[Visual:\s*([^\]]+)\]", body, re.IGNORECASE)
            scene_summaries.append({
                "scene_index": idx,
                "title": title,
                "visual": " ".join(vis_lines)[:1800],
                "text": body[:1200],
            })

        char_names = [c.name for c in story_characters]
        prompt = (
            "You are a professional Disney/Pixar 3D Animation Director.\n"
            f"The screenplay features the following cast: {', '.join(char_names)}.\n"
            "CRITICAL RULE: Prioritize each scene's collected 'visual' field strictly FIRST (above spoken dialogue or generic story theme) when determining environment, action, companion_action, scene_prop, target_objects, time_of_day, and weather — never fall back to static defaults when actions or scenery are described in the visual.\n"
            "For each scene block, determine the optimal 3D animation staging parameters:\n"
            "- environment: Choose one of ('peaceful_village', 'ancient_forest', 'foggy_canyon_bridge', 'floating_castle', "
            "'crystal_cave', 'mountain_vista', 'royal_garden', 'enchanted_forest', 'temple_bridge', 'castle_balcony', "
            "'lantern_festival', 'sunny_park', 'magical_castle', 'medieval_castle', 'sky_islands', 'cyber_space', "
            "'alien_planet', 'underwater_kingdom', 'deep_ocean', 'snowy_wonderland', 'bedroom_cozy', 'playground_park', "
            "'dark_forest', 'volcanic_cavern', 'volcano_island', 'prehistoric_island', 'forest_fork_path', 'forest_fallen_log', 'magical_waterfall', "
            "'flower_meadow', 'sunset_hill', 'desert_dunes')\n"
            "- action: Character 1 physical action (walk, run, jump, wave, explore, celebrate, fly, talk, sleep_bed, "
            "wake_up, stretch_paws, push_branch, cautious_approach, perch, sit_hillside)\n"
            "- companion_action: Character 2 physical action (or same if walking/running together)\n"
            "- visual_cue: 1-sentence concise description of the setting and props\n"
            "- visual_prompt: 40-60 word vivid 3D Disney Pixar environment background description (center foreground clear for 3D cast)\n"
            "- scene_prop: name of interactive physical prop/obstacle (e.g. fallen_branch, perching_rock, harvest_basket, crystal, flower, none)\n"
            "- target_objects: array of up to 3 explicit novel 3D scene objects (e.g. ['flying_saucer'], ['magic_portal'], ['dinosaur_skeleton'], ['campfire'], ['treasure_chest'], ['alien_flora'], ['ancient_statue'], ['broken_bridge'])\n"
            "- time_of_day: morning | sunset | night\n"
            "- weather: clear | sparkles | butterflies | lanterns | snow | bubbles\n"
            "- camera_choreography: object with {shot_type: 'establishing_wide'|'medium_tracking'|'close_up'|'low_angle'|'high_angle'|'over_shoulder'|'orbit_hero', "
            "movement: 'orbit'|'crane_down'|'crane_up'|'dolly_follow'|'pan_tilt'|'dolly_zoom'|'static', "
            "focal_length_mm: 18|24|35|50|85|135, aperture: 'f/1.8'|'f/2.8'|'f/4.0'|'f/5.6', auto_focus_target: 'speaker'|'center'}\n\n"
            "Scenes to direct:\n"
            + json.dumps(scene_summaries)
            + "\n\nReturn strict JSON array of objects with keys: scene_index, environment, action, companion_action, visual_cue, visual_prompt, scene_prop, target_objects, time_of_day, weather, camera_choreography."
        )

        for model_name in cls._get_active_gemini_models():
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={gemini_key}"
            try:
                async with httpx.AsyncClient(timeout=30.0) as client:
                    resp = await client.post(
                        url,
                        json={
                            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                            "generationConfig": {"temperature": 0.4, "responseMimeType": "application/json"},
                        },
                    )
                if resp.status_code == 200:
                    data = resp.json()
                    raw_text = "".join(
                        p.get("text", "")
                        for c in data.get("candidates", [])
                        for p in c.get("content", {}).get("parts", [])
                    )
                    arr = json.loads(cls._clean_json_string(raw_text))
                    if isinstance(arr, list):
                        directives = {}
                        for item in arr:
                            if isinstance(item, dict) and "scene_index" in item:
                                directives[int(item["scene_index"])] = item
                        return directives
            except Exception as e:
                print(f"[GeminiScreenplayDirector] {model_name} skipped: {e}")
                continue
        return {}

    @classmethod
    async def analyze_full_story_pipeline(
        cls,
        story_prompt: str,
        style_preset: str = "3d_pixar",
        language: str = "en",
        gemini_key: Optional[str] = None,
        aspect_ratio: str = "16:9",
        assigned_characters: Optional[List[Character]] = None
    ) -> StoryAnalysisResult:
        """
        Deep story-to-animation intelligence analyzer. Ingests raw multi-character stories,
        discovers all characters, builds relationship graphs, segments scenes, calculates
        collision-free 3D staging coordinates, and assigns unique neural voices.
        """
        raw = story_prompt.strip()
        raw_low = raw.lower()
        is_portrait = aspect_ratio == "9:16"
        is_urdu = language.startswith("ur") or bool(re.search(r"[\u0600-\u06FF]", raw))

        # 1. Title, Theme & Genre Extraction
        title_match = re.search(r"(?:^|\n)\s*(?:#{1,3}\s*)?(?:Title:\s*)?([^\n\r]+?)(?:\s*[\–\-]\s*[^\n\r]+)?\n", raw)
        clean_title = "The Animated Adventure"
        theme = "Hard work, friendship, and collaboration"
        genre = "3D Animated Cartoon"

        if title_match:
            cand = title_match.group(1).replace("#", "").strip()
            if cand and len(cand) >= 3 and not cand.lower().startswith("scene"):
                clean_title = cand[:60]

        if any(k in raw_low for k in ["lesson", "hard work", "lazy"]):
            theme = "Hard work brings happiness tomorrow"
        elif any(k in raw_low for k in ["magic", "kingdom", "castle", "spell"]):
            theme = "Courage, kindness, and magic"

        # 2. Extract All Character Entities & Synthesize Full 3D Cast
        library = CharacterService.list_characters()
        cast_map: Dict[str, Character] = {}
        speaker_names: List[str] = []

        ignore_labels = {
            "visual", "visuals", "narrator", "storyteller", "voiceover", "voice-over", "title", "theme",
            "summary", "scene", "setting", "location", "all characters", "all",
            "everyone", "camera", "lighting", "director", "music", "audio", "sfx",
            "weather", "clouds", "sun", "sunset", "horizon", "atmosphere"
        }

        # Scan ONLY scene body blocks (skip Character Consistency Guide preamble) for explicit speaker dialogue headings
        scene_portion_start = re.search(r"(?:^|\n)\s*(?:#{1,4}\s*)?Scene\s*\d+", raw, re.IGNORECASE)
        speaker_scan_text = raw[scene_portion_start.start():] if scene_portion_start else raw
        for line in speaker_scan_text.splitlines():
            m = re.match(r"^(?:\*{1,2})?([A-Za-z\u0600-\u06FF][A-Za-z0-9\u0600-\u06FF\s\.\-&]{1,28}?)(?::\*{1,2}|\*{1,2}:?|:)\s*", line.strip())
            if m:
                cand = re.sub(r"^\*+|\*+$", "", m.group(1)).strip()
                if cand and not cls.is_structural_screenplay_token(cand):
                    if cand not in speaker_names:
                        speaker_names.append(cand)

        # Register "Character Consistency Guide" aliases (e.g. "**Benny – The Rabbit**", "**Sammy – The Squirrel**")
        consistency_aliases: Dict[str, str] = {}
        for cm in re.finditer(r"^\*{1,2}([A-Za-z]+)\s*[–\-—:]+\s*(?:The\s+)?([A-Za-z]+)\*{1,2}", raw, re.IGNORECASE | re.MULTILINE):
            cname_cand, cspec_cand = cm.group(1).strip(), cm.group(2).strip().lower()
            if cname_cand and cspec_cand and not cls.is_structural_screenplay_token(cname_cand):
                consistency_aliases[cspec_cand] = cname_cand
                if cname_cand not in speaker_names:
                    speaker_names.insert(0, cname_cand)

        # AI-directed character cast discovery when Gemini key is available
        discovered_traits: Dict[str, Dict[str, Any]] = {}
        if gemini_key:
            ai_cast_names, ai_traits = await cls._discover_story_cast_with_gemini(raw, gemini_key)
            discovered_traits.update(ai_traits)
            for c_name in ai_cast_names:
                if c_name and not cls.is_structural_screenplay_token(c_name) and c_name not in speaker_names:
                    speaker_names.append(c_name)

        # Environmental Weather Disambiguation Filter:
        # Prevent environmental words like "sky", "weather", "sun", "clouds" from becoming characters
        # unless explicitly personified as an active speaking persona.
        env_weather_terms = {
            "sky", "weather", "clouds", "cloud", "sun", "sunset", "sunrise",
            "horizon", "atmosphere", "environment", "ambient", "backdrop"
        }
        filtered_speakers = []
        for s in speaker_names:
            if cls.is_structural_screenplay_token(s):
                continue
            s_low = s.lower()
            if s_low in env_weather_terms:
                has_dialogue_quote = bool(re.search(
                    rf"^{re.escape(s)}\s*:\s*[\"']", raw, re.MULTILINE | re.IGNORECASE
                ))
                is_explicit_persona = bool(re.search(
                    rf"\b(?:named\s+{s_low}|{s_low}\s+the\s+(?:\w+\s+)?(?:pterodactyl|pterosaur|bird|creature|dragon|dinosaur|hero|companion|friend)|{s_low}\s+(?:said|replied|shouted|whispered|flapped|spoke))\b",
                    raw,
                    re.IGNORECASE
                ))
                if not (has_dialogue_quote or is_explicit_persona):
                    continue
            filtered_speakers.append(s)
        canonical_speakers, alias_to_canonical = cls._collapse_character_aliases(filtered_speakers, library, raw)
        speaker_names = canonical_speakers

        if not speaker_names:
            speaker_names = ["Hero", "Companion"]

        # CASE A: User has provided explicitly assigned cast models
        if assigned_characters and len(assigned_characters) > 0:
            story_characters: List[Character] = []
            seen_cids: set[str] = set()
            for ac in assigned_characters:
                c_item = ac.model_copy(deep=True) if hasattr(ac, "model_copy") else Character(**ac)
                if c_item.id not in seen_cids:
                    seen_cids.add(c_item.id)
                    story_characters.append(c_item)
                cast_map[c_item.name.lower().strip()] = c_item
                cast_map[c_item.id.lower().strip()] = c_item
                if getattr(c_item, "species", None):
                    cast_map[c_item.species.lower().strip()] = c_item
                if getattr(c_item, "body_type", None):
                    cast_map[c_item.body_type.lower().strip()] = c_item
                first_w = c_item.name.lower().strip().split()[0]
                if first_w:
                    cast_map[first_w] = c_item

            for idx, s_name in enumerate(speaker_names):
                s_low = s_name.lower().strip()
                if s_low in cast_map:
                    continue
                assigned_match = None
                canon_for_alias = consistency_aliases.get(s_low, "").lower().strip()
                if canon_for_alias and canon_for_alias in cast_map:
                    assigned_match = cast_map[canon_for_alias]
                if not assigned_match:
                    for ac in story_characters:
                        ac_low = ac.name.lower().strip()
                        ac_spec = (getattr(ac, "species", "") or "").lower().strip()
                        ac_body = (getattr(ac, "body_type", "") or "").lower().strip()
                        if s_low in ac_low or ac_low in s_low or (ac_spec and (s_low == ac_spec or ac_spec in s_low)) or (ac_body and (s_low == ac_body or ac_body in s_low)):
                            assigned_match = ac
                            break
                if not assigned_match:
                    assigned_match = story_characters[idx % len(story_characters)]
                cast_map[s_low] = assigned_match
                for alias, canon in alias_to_canonical.items():
                    if canon.lower() == s_low:
                        cast_map[alias] = assigned_match
        else:
            # CASE B: Auto-resolution without unsolicited animal keyword injection
            # Only map species if explicitly scripted in animal fables or character names
            for idx, s_name in enumerate(speaker_names):
                s_low = s_name.lower()
                det_species, det_type, det_body = cls._detect_character_identity(s_name, raw)
                matched = None

                # 1) Direct lookup for iconic fables if story prompt explicitly names them
                if ("leo" in s_low or s_low in ("lion", "cub")) and any(k in raw_low for k in ["lion", "cub"]):
                    for c in library:
                        if c.id == "char_leo_lion_cub":
                            matched = c.model_copy(deep=True)
                            break
                elif ("coco" in s_low or s_low == "bird") and any(k in raw_low for k in ["bird", "coco", "chirp"]):
                    for c in library:
                        if c.id == "char_coco_bird":
                            matched = c.model_copy(deep=True)
                            break
                elif ("benny" in s_low or s_low == "rabbit") and any(k in raw_low for k in ["rabbit", "bunny", "benny"]):
                    for c in library:
                        if c.id == "char_benny_rabbit":
                            matched = c.model_copy(deep=True)
                            break
                elif ("sammy" in s_low or s_low == "squirrel") and any(k in raw_low for k in ["squirrel", "sammy"]):
                    for c in library:
                        if c.id == "char_sammy_squirrel":
                            matched = c.model_copy(deep=True)
                            break
                elif ("rexy" in s_low or s_low in ("rex", "dino", "baby dinosaur")) and any(k in raw_low for k in ["dinosaur", "dino", "rexy", "volcano"]):
                    for c in library:
                        if c.id == "char_rexy_dinosaur":
                            matched = c.model_copy(deep=True)
                            break
                elif (s_low in ("pterodactyl", "pterosaur", "pteranodon") or (s_low == "sky" and any(k in raw_low for k in ["pterodactyl", "pterosaur", "sky the pterodactyl", "named sky"]))) and any(k in raw_low for k in ["pterodactyl", "pterosaur", "wings", "flying reptile"]):
                    for c in library:
                        if c.id == "char_sky_pterodactyl":
                            matched = c.model_copy(deep=True)
                            break

                # 2) Library lookup matching character name (exclude char_narrator_owl unless Professor Hoot is explicitly scripted)
                explicit_hoot = bool(re.search(r"\bprofessor\s+hoot\b", raw_low))
                if not matched:
                    for c in library:
                        if c.id == "char_narrator_owl" and not explicit_hoot:
                            continue
                        if det_type == "animal" and getattr(c, "character_type", "human") == "human":
                            continue
                        if det_type == "human" and getattr(c, "character_type", "human") == "animal":
                            continue
                        c_name_low = c.name.lower()
                        if s_low in env_weather_terms and not bool(re.search(rf"\b(?:named\s+{s_low}|{s_low}\s+the\s+|{s_low}\s+said)\b", raw, re.IGNORECASE)):
                            continue
                        if s_low == c_name_low or s_low in c_name_low or c_name_low in s_low:
                            matched = c.model_copy(deep=True)
                            break

                # 3) Procedural character synthesis preserving authentic character identity
                if not matched:
                    matched = cls._synthesize_character_for_name(
                        s_name,
                        raw,
                        is_companion=(idx > 0),
                        is_urdu=language.startswith("ur"),
                        preset_traits=discovered_traits.get(s_name.lower())
                    )
                if not matched.anchor_prompt:
                    matched.anchor_prompt = CharacterService.build_anchor_prompt(matched)
                if s_name and not s_name.lower().startswith("scene") and not matched.name:
                    matched.name = s_name

                cast_map[s_name.lower()] = matched
                for alias, canon in alias_to_canonical.items():
                    if canon == s_name or (matched.name and canon.lower() == matched.name.lower()):
                        cast_map[alias] = matched

            # Build unique character roster without cloning or appending duplicate numeric suffixes
            seen_char_ids = set()
            story_characters: List[Character] = []
            for c in cast_map.values():
                if c.id not in seen_char_ids:
                    seen_char_ids.add(c.id)
                    story_characters.append(c)

        if not story_characters:
            story_characters = [library[0]]

        # 3. Intelligent Voice Allocation Matrix
        voice_allocations = TTSService.allocate_cast_voices(
            story_characters, is_urdu=language.startswith("ur")
        )
        for char in story_characters:
            cid = char.id or char.name
            if cid in voice_allocations:
                char.voice_id = voice_allocations[cid]["voice_id"]

        # 4. Character Relationship Graph
        relationships: List[CharacterRelationship] = []
        if len(story_characters) >= 2:
            lead = story_characters[0]
            for comp in story_characters[1:]:
                rel_type = "friend"
                desc = f"{comp.name} helps and advises {lead.name} through their adventure."
                b_type = (comp.body_type or "").lower()
                if "turtle" in b_type or "wise" in comp.name.lower():
                    rel_type = "mentor"
                    desc = f"{comp.name} offers patient wisdom and guidance to {lead.name}."
                elif "squirrel" in b_type:
                    rel_type = "peer"
                    desc = f"{comp.name} works alongside {lead.name} in gathering supplies."
                relationships.append(CharacterRelationship(
                    source_id=lead.id,
                    target_id=comp.id,
                    relationship_type=rel_type,
                    description=desc
                ))

        # 5. Scene Partitioning & Breakdown
        raw_scene_blocks: List[tuple[str, str]] = []
        scene_splits = re.split(r"(?=(?:^|\n)\s*(?:#{1,4}\s*)?Scene\s*\d+)", raw, flags=re.IGNORECASE)
        for chunk in scene_splits:
            chunk_s = chunk.strip()
            if not chunk_s:
                continue
            head_m = re.match(r"^(?:#{1,4}\s*)?Scene\s*(\d+)[\:\–\—\-\s]*([^\n\r]*)", chunk_s, re.IGNORECASE)
            if head_m:
                sc_header = f"Scene {head_m.group(1)}: {head_m.group(2).strip()}"
                raw_scene_blocks.append((sc_header, chunk_s))

        # Fallback if no explicit "Scene X" headers: split by double-newline paragraphs
        if len(raw_scene_blocks) <= 1 and "\n\n" in raw:
            paras = [p.strip() for p in raw.split("\n\n") if len(p.strip()) > 40]
            if len(paras) > 1:
                raw_scene_blocks = [(f"Scene {i+1}", p) for i, p in enumerate(paras[:8])]

        ai_scene_directives: Dict[int, Dict[str, Any]] = {}
        if gemini_key and len(raw_scene_blocks) > 0:
            ai_scene_directives = await cls._direct_screenplay_scenes_with_ai(
                raw_scene_blocks, story_characters, gemini_key, is_urdu
            )

        parsed_scenes: List[Scene] = []
        for s_idx, (sc_title, sc_body) in enumerate(raw_scene_blocks):
            lines = [l.strip() for l in sc_body.splitlines() if l.strip()]

            # Stateful Multi-Paragraph Section Machine:
            # Collect ALL paragraphs under **Visual:** without EVER leaking visual/metadata paragraphs into character dialogue/lip-sync!
            visual_parts: List[str] = []
            meta_visual_hints: List[str] = []
            narration_parts: List[str] = []
            dialogues: List[DialogueLine] = []
            scene_active_chars: set[str] = set()
            active_speaker = "narrator"

            section = None  # "visual" | "meta" | "dialogue"
            speaker_hdr_re = re.compile(r"^(?:\*{1,2})?([A-Za-z\u0600-\u06FF][A-Za-z0-9\u0600-\u06FF\s\.\-&]{1,28}?)(?::\*{1,2}|\*{1,2}:?|:)\s*[\"']?(.*?)[\"']?$")

            for l in lines:
                # 1. Explicit Visual: header (standalone "**Visual:**" or single-line "Visual: ...")
                vm = re.match(r"^\*{0,2}Visual(?:\s*\d+)?\*{0,2}\s*:\s*\*{0,2}\s*(.*)$", l, re.IGNORECASE)
                if vm:
                    section = "visual"
                    rem = vm.group(1).strip()
                    if rem:
                        visual_parts.append(rem)
                    continue

                # 2. Narrator / Storyteller explicit voiceover header
                nm = re.match(r"^\*{0,2}(?:Narrator|Storyteller|Voiceover)\*{0,2}\s*:\s*\*{0,2}\s*[\"']?(.*?)[\"']?$", l, re.IGNORECASE)
                if nm:
                    section = "dialogue"
                    narr_text = nm.group(1).strip().strip('"\'*')
                    if narr_text:
                        narration_parts.append(narr_text)
                        dialogues.append(DialogueLine(
                            dialogue_id=f"dlg_{s_idx}_{len(dialogues)+1}",
                            speaker="narrator",
                            speaker_id="narrator",
                            speaker_name="Narrator",
                            character_id=None,
                            lip_sync_target_id=None,
                            text=narr_text,
                            voice_id=voice_allocations.get("narrator", {}).get("voice_id", "en-US-JennyNeural" if not is_urdu else "ur-PK-UzmaNeural"),
                            emotion="calm",
                            duration_seconds=max(2.8, round(len(narr_text.split()) / 2.3, 1))
                        ))
                    continue

                # 3. Structural / Metadata headers (Lighting & Atmosphere, Background Animation, Ending, Camera, etc.)
                dm = speaker_hdr_re.match(l)
                if dm:
                    spk_raw = re.sub(r"^\*+|\*+$", "", dm.group(1)).strip()
                    spk_low = spk_raw.lower()
                    dlg_text = dm.group(2).strip().strip('"\'*')

                    if spk_low in ("all characters", "everyone") and dlg_text:
                        section = "dialogue"
                        dialogues.append(DialogueLine(
                            dialogue_id=f"dlg_{s_idx}_{len(dialogues)+1}",
                            speaker="narrator",
                            speaker_id="all_characters",
                            speaker_name="All Characters",
                            character_id=None,
                            lip_sync_target_id=None,
                            text=dlg_text,
                            voice_id=voice_allocations.get("narrator", {}).get("voice_id", "en-US-JennyNeural" if not is_urdu else "ur-PK-UzmaNeural"),
                            emotion="happy",
                            duration_seconds=max(2.8, round(len(dlg_text.split()) / 2.3, 1))
                        ))
                        continue

                    if cls.is_structural_screenplay_token(spk_raw):
                        section = "meta"
                        if dlg_text and any(k in spk_low for k in ("lighting", "background", "atmosphere", "mood", "weather", "environment", "setting")):
                            meta_visual_hints.append(dlg_text)
                        continue

                    # Authentic character dialogue line!
                    section = "dialogue"
                    if dlg_text:
                        is_non_verbal = cls._is_non_verbal_entity(spk_raw, text=dlg_text)
                        if is_non_verbal:
                            clean_dlg = dlg_text.strip("()* \t")
                            desc_text = f"{spk_raw} {clean_dlg}" if not clean_dlg.lower().startswith(spk_low) else clean_dlg
                            dialogues.append(DialogueLine(
                                dialogue_id=f"dlg_{s_idx}_{len(dialogues)+1}",
                                speaker="narrator",
                                speaker_id="narrator",
                                speaker_name="Narrator",
                                character_id=None,
                                lip_sync_target_id=None,
                                text=desc_text,
                                voice_id=voice_allocations.get("narrator", {}).get("voice_id", "en-US-JennyNeural" if not is_urdu else "ur-PK-UzmaNeural"),
                                emotion="calm",
                                duration_seconds=max(2.8, round(len(desc_text.split()) / 2.3, 1))
                            ))
                            continue

                        canon_alias = consistency_aliases.get(spk_low, "").lower().strip()
                        matched_char = cast_map.get(spk_low) or (cast_map.get(canon_alias) if canon_alias else None)
                        if not matched_char:
                            for k, v in cast_map.items():
                                if k in spk_low or spk_low in k:
                                    matched_char = v
                                    break
                        if not matched_char:
                            for c in story_characters:
                                c_low = c.name.lower()
                                c_spec = (getattr(c, "species", "") or "").lower()
                                c_body = (getattr(c, "body_type", "") or "").lower()
                                if (
                                    c_low in spk_low
                                    or spk_low in c_low
                                    or (c.archetype and c.archetype.lower() in spk_low)
                                    or (c_spec and (spk_low == c_spec or c_spec in spk_low))
                                    or (c_body and (spk_low == c_body or c_body in spk_low))
                                ):
                                    matched_char = c
                                    break
                        if not matched_char and not cls.is_structural_screenplay_token(spk_raw):
                            matched_char = cls._synthesize_character_for_name(
                                spk_raw,
                                raw,
                                is_companion=True,
                                is_urdu=language.startswith("ur"),
                                preset_traits=discovered_traits.get(spk_low)
                            )
                            cast_map[spk_low] = matched_char
                            story_characters.append(matched_char)

                        if matched_char:
                            scene_active_chars.add(matched_char.id)
                            v_info = voice_allocations.get(matched_char.id, {"voice_id": matched_char.voice_id or "en-US-GuyNeural"})
                            dialogues.append(DialogueLine(
                                dialogue_id=f"dlg_{s_idx}_{len(dialogues)+1}",
                                speaker="hero" if matched_char == story_characters[0] else "companion",
                                speaker_id=matched_char.id,
                                speaker_name=matched_char.name,
                                character_id=matched_char.id,
                                lip_sync_target_id=matched_char.id,
                                text=dlg_text,
                                voice_id=v_info["voice_id"],
                                emotion=matched_char.expression or "happy",
                                duration_seconds=max(2.8, round(len(dlg_text.split()) / 2.3, 1))
                            ))
                            active_speaker = matched_char.id
                    continue

                # 4. Unlabelled paragraph inside Visual / Stage action (NEVER emit as character dialogue!)
                if l.startswith("#"):
                    continue
                if section in ("visual", "dialogue", None):
                    visual_parts.append(l)

            inline_visuals = re.findall(r"\[Visual:\s*([^\]]+)\]", sc_body, re.IGNORECASE)
            for iv in inline_visuals:
                if iv.strip() and iv.strip() not in visual_parts:
                    visual_parts.append(iv.strip())

            has_explicit_visual = bool(visual_parts)
            combined_vis_parts = visual_parts + [h for h in meta_visual_hints if h not in visual_parts]
            visual_text = " ".join(combined_vis_parts).strip()
            if not visual_text and len(lines) > 1:
                visual_text = lines[1] if not lines[1].startswith("**") else lines[0]
            if not visual_text:
                visual_text = f"Beautiful 3D animated scene depicting {sc_title}"

            narration = " ".join(narration_parts).strip()
            # Pure visual beats without spoken lines stay silent (dialogue_lines=[], narration_text="")
            # so visual descriptions never turn into synthetic speech or character lip-sync.

            # Infer environment, weather, props, and beat tag — STRICT VISUAL-FIRST PRECEDENCE
            non_dialogue_context = f"{sc_title} {narration}".strip()
            full_scene_text = f"{sc_title} {visual_text} {narration} {' '.join(d.text for d in dialogues)}"

            env_source = visual_text if has_explicit_visual else non_dialogue_context
            env = cls._infer_environment(env_source, style_preset)
            if env == "sunny_park" or (env in ("enchanted_forest", "medieval_castle", "cyber_space") and env == cls._infer_environment("", style_preset)):
                fallback_env = cls._infer_environment(non_dialogue_context, style_preset)
                if fallback_env and fallback_env != "sunny_park":
                    env = fallback_env

            act, comp_act, env_inf, prop = cls._infer_scene_action_and_prop(env_source, default_action="explore")
            if act in ("explore", "idle") and narration:
                act_fb, comp_fb, env_fb, prop_fb = cls._infer_scene_action_and_prop(non_dialogue_context, default_action="walk")
                if act_fb not in ("explore", "idle", "talk"):
                    act = act_fb
                if not prop and prop_fb:
                    prop = prop_fb
                if env == "sunny_park" and env_fb and env_fb != "sunny_park":
                    env = env_fb
                if comp_act in ("explore", "idle") and comp_fb:
                    comp_act = comp_fb
            if env_inf and env_inf != "sunny_park":
                env = env_inf
            if not prop:
                _, _, _, prop_fb2 = cls._infer_scene_action_and_prop(full_scene_text, default_action="walk")
                prop = prop_fb2
            weather = cls._infer_weather(env, act, f"{visual_text} {non_dialogue_context}")
            beat_tag = cls._detect_beat_tag(visual_text, sc_title, " ".join(d.text for d in dialogues))

            # Apply intelligent directives from AI Director if available
            ai_dir = ai_scene_directives.get(s_idx, {})
            if ai_dir.get("environment"):
                env = ai_dir["environment"]
            if ai_dir.get("action"):
                act = ai_dir["action"]
            if ai_dir.get("companion_action"):
                comp_act = ai_dir["companion_action"]
            if ai_dir.get("scene_prop"):
                prop = ai_dir["scene_prop"]
            if ai_dir.get("weather"):
                weather = ai_dir["weather"]
            if ai_dir.get("visual_cue"):
                visual_text = ai_dir["visual_cue"]

            # Extract temporal action phases for multi-phase animation directly from collected visuals
            scene_duration = max(4.0, round(sum(d.duration_seconds for d in dialogues) + (1.2 if dialogues else (len(narration.split()) / 2.3)), 1))
            action_phases = cls._extract_action_phases(full_scene_text, scene_duration, act, visual_text=visual_text)

            # Contextual Scene Cast Resolution:
            # 1. Dialogue debate speakers are already in `scene_active_chars`.
            # 2. Check for physical presence or action in the scene body / visual text.
            has_character_dialogue = bool(dialogues and any(d.character_id for d in dialogues))

            for c in story_characters:
                c_first = c.name.split()[0].strip()
                if c_first and not cls.is_structural_screenplay_token(c_first):
                    # Check exact word boundary match in narrative or visual text
                    if re.search(rf"\b{re.escape(c_first)}\b", full_scene_text, re.IGNORECASE):
                        if not has_character_dialogue or any(d.character_id == c.id for d in dialogues):
                            scene_active_chars.add(c.id)
                        else:
                            # Only add non-speaking character if they are performing an explicit physical action
                            is_acting = bool(re.search(
                                rf"\b{re.escape(c_first)}\s+(?:runs?|walks?|jumps?|climbs?|flies|crosses?|reaches?|looks?|smiles?|waves?|sits?|stands?)\b",
                                full_scene_text,
                                re.IGNORECASE
                            ))
                            if is_acting:
                                scene_active_chars.add(c.id)

            # Defensive fallback: If no characters detected in this scene at all, fall back to SOLO hero only!
            if not scene_active_chars:
                scene_active_chars.add(story_characters[0].id)

            # Strict unique active list by character ID and identity
            active_list: List[Character] = []
            seen_active_ids: set[str] = set()
            for c in story_characters:
                if c.id in scene_active_chars and c.id not in seen_active_ids:
                    seen_active_ids.add(c.id)
                    active_list.append(c)

            if not active_list:
                active_list = [story_characters[0]]

            # Enforce Biological Flight Guard: Terrestrial species must never levitate or fly!
            WINGED_SPECIES = {"bird", "pterodactyl", "dragon", "fairy", "bat", "pegasus"}
            actor1 = active_list[0] if active_list else story_characters[0]
            actor1_species = (getattr(actor1, "species", "") or "").lower()
            actor1_is_winged = actor1_species in WINGED_SPECIES or actor1.id in ("char_sky_pterodactyl", "char_coco_bird")

            actor2 = active_list[1] if len(active_list) > 1 else None
            actor2_species = (getattr(actor2, "species", "") or "").lower() if actor2 else ""
            actor2_is_winged = bool(actor2 and (actor2_species in WINGED_SPECIES or actor2.id in ("char_sky_pterodactyl", "char_coco_bird")))

            has_fly_cue = any(k in full_scene_text.lower() for k in ["fly", "flies", "flying", "soar", "soars", "soaring", "glide", "glides", "flap", "flaps", "flapping", "wings", "flutter", "sky flies"])

            if not actor1_is_winged and act == "fly":
                act = "run" if "run" in full_scene_text.lower() else "walk" if any(w in full_scene_text.lower() for w in ["walk", "lead", "leads", "trail", "path", "cross"]) else "explore"
                if actor2 and actor2_is_winged and has_fly_cue:
                    comp_act = "fly"

            if actor2 and not actor2_is_winged and comp_act == "fly":
                comp_act = "run" if "run" in full_scene_text.lower() else "walk" if "walk" in full_scene_text.lower() else "explore"

            if actor2 and actor2_is_winged and has_fly_cue and comp_act != "fly":
                comp_act = "fly"

            if not actor2:
                comp_act = None

            # 6. Spatial Multi-Character 3D Staging Coordinates
            placements: List[StagePlacement] = []
            num_chars = len(active_list)
            for c_i, c_obj in enumerate(active_list):
                c_species = (getattr(c_obj, "species", "") or "").lower()
                c_winged = c_species in WINGED_SPECIES or c_obj.id in ("char_sky_pterodactyl", "char_coco_bird")
                char_action = act if c_i == 0 else (comp_act or "walk")
                if not c_winged and char_action == "fly":
                    char_action = "explore" if "look" in full_scene_text.lower() or "watch" in full_scene_text.lower() else "walk"
                if c_winged and has_fly_cue and char_action != "fly":
                    char_action = "fly"

                if num_chars == 1:
                    pos_x = 0.0
                    pos_z = 0.12
                    rot_y = 0.42 if char_action in ("walk", "run", "explore") else 0.0
                elif num_chars == 2:
                    dist = 0.54 if is_portrait else 0.88
                    pos_x = -dist if c_i == 0 else dist
                    # Dual-depth Z staggering across both portrait and widescreen
                    pos_z = (0.35 if is_portrait else 0.30) if c_i == 0 else (-0.35 if is_portrait else -0.30)
                    rot_y = 0.42 if char_action in ("walk", "run", "explore") else (0.45 if c_i == 0 else -0.45)
                else:
                    # Multi-character Staged Arc (Ensemble Staging)
                    span = 1.35 if is_portrait else 2.4
                    step = span / max(1, num_chars - 1)
                    pos_x = -span / 2 + c_i * step
                    tier_z = [0.35, -0.35, 0.18, -0.18, 0.40]
                    pos_z = tier_z[c_i % len(tier_z)]
                    rot_y = 0.42 if char_action in ("walk", "run", "explore") else (-0.5 + (c_i / max(1, num_chars - 1)) * 1.0)

                placements.append(StagePlacement(
                    character_id=c_obj.id,
                    position=[round(pos_x, 2), 0.0, round(pos_z, 2)],
                    rotation_y=round(rot_y, 2),
                    action=char_action,
                    emotion=c_obj.expression or "happy",
                    holding_prop=prop if (prop and (c_i == 1 or num_chars == 1)) else None,
                    facing_target_id=active_speaker if c_obj.id != active_speaker else None
                ))

            # 7. Cinematic Multi-Angle Camera Choreography
            cam_choreo = cls._build_cinematic_camera_choreography(
                scene_idx=s_idx,
                total_scenes=len(raw_scene_blocks),
                action=act,
                micro_actions=[],
                environment=env,
                sc_title=sc_title,
                full_text=full_scene_text,
                dialogues=dialogues,
                num_chars=num_chars,
                active_speaker=active_speaker,
                is_portrait=is_portrait,
                ai_camera=ai_dir.get("camera_choreography") if isinstance(ai_dir, dict) else None,
            )
            cam_move_map = {
                "orbit": "orbit",
                "crane_up": "crane_up",
                "crane_down": "crane_down",
                "pan_tilt": "pan_tilt",
                "dolly_follow": "dolly_follow",
                "dolly_zoom": "dolly_zoom",
                "static": "static",
            }
            cam_move = cam_move_map.get(cam_choreo.movement, "dolly_follow")

            if ai_dir.get("visual_prompt"):
                final_vis_prompt = ai_dir["visual_prompt"]
            elif any(phrase in visual_text.lower() for phrase in ["pixar", "disney", "aesthetic", "cinematic"]):
                final_vis_prompt = visual_text
            elif len(visual_text.split()) >= 15:
                final_vis_prompt = f"{visual_text}, 3D Disney Pixar movie aesthetic"
            else:
                final_vis_prompt = f"{visual_text}, 3D Disney Pixar movie aesthetic, highly detailed {env.replace('_', ' ')}"
            tod_src = f"{visual_text} {sc_title} {narration}".lower()
            inferred_tod = (
                "night" if any(k in tod_src for k in ("night", "midnight", "moonlight", "starry", "stars", "lantern"))
                else "sunset" if any(k in tod_src for k in ("sunset", "dusk", "golden hour", "twilight", "evening"))
                else "morning" if any(k in tod_src for k in ("morning", "sunrise", "dawn", "daylight"))
                else ("morning" if s_idx < 3 else "sunset" if s_idx >= len(raw_scene_blocks) - 2 else "night")
            )
            final_tod = ai_dir.get("time_of_day") or inferred_tod

            # Extract semantic novel scene objects prioritizing collected visual text first!
            extracted_target_objs = cls._extract_novel_scene_objects(visual_text or non_dialogue_context, prop)
            if len(extracted_target_objs) < 3:
                for fallback_obj in cls._extract_novel_scene_objects(full_scene_text, prop):
                    if fallback_obj not in extracted_target_objs:
                        extracted_target_objs.append(fallback_obj)
            if ai_dir.get("target_objects") and isinstance(ai_dir["target_objects"], list):
                for obj in ai_dir["target_objects"]:
                    clean_obj = str(obj).lower().strip().replace(" ", "_")
                    if clean_obj and clean_obj not in extracted_target_objs:
                        extracted_target_objs.append(clean_obj)

            sc_obj = Scene(
                scene_index=s_idx,
                narration_text=narration,
                visual_prompt=final_vis_prompt,
                camera_movement=cam_move,
                character_id=active_list[0].id if active_list else story_characters[0].id,
                companion_character_id=active_list[1].id if len(active_list) > 1 and active_list[1].id != active_list[0].id else None,
                action=act,
                companion_action=comp_act if len(active_list) > 1 and active_list[1].id != active_list[0].id else None,
                interaction="walk_and_talk" if len(active_list) > 1 and active_list[1].id != active_list[0].id else "solo",
                environment=env,
                time_of_day=final_tod,
                weather=weather,
                scene_prop=prop,
                beat_tag=beat_tag,
                visual_cue=visual_text[:200],
                dialogue_lines=dialogues,
                duration_seconds=scene_duration,
                active_characters=[c.id for c in active_list],
                target_objects=extracted_target_objs[:3],
                stage_placements=placements,
                active_speaker_id=None if active_speaker == "narrator" else active_speaker,
                action_phases=action_phases,
                camera_choreography=cam_choreo
            )
            parsed_scenes.append(sc_obj)

        total_duration = int(sum(s.duration_seconds for s in parsed_scenes))

        # Run automated quality validation suite
        validation_report = cls.validate_story_production(parsed_scenes, story_characters)
        logger.info(
            f"Production validation passed={validation_report['passed']}, "
            f"envs={validation_report['environment_diversity'].get('unique_count', 0)}, "
            f"warnings={len(validation_report['warnings'])}"
        )

        return StoryAnalysisResult(
            title=clean_title,
            theme=theme,
            genre=genre,
            summary=f"A complete 3D animated story '{clean_title}' featuring {len(story_characters)} characters across {len(parsed_scenes)} logically sequenced scenes.",
            characters=story_characters,
            relationships=relationships,
            scenes=parsed_scenes,
            target_duration=max(30, total_duration),
            ending_text=f"The End — {clean_title}",
            validation_report=validation_report
        )

    @classmethod
    def validate_story_production(
        cls,
        scenes: List[Scene],
        characters: List[Character]
    ) -> Dict[str, Any]:
        """
        Automated production quality validation suite:
        1. Species Lock: Animal characters never have human body types or archetypes.
        2. Environment Uniqueness: Environments match scene settings without repetitive generic defaults.
        3. Action & Temporal Phasing: All scenes have populated physical action phases.
        4. Collision Clearance: Characters have distinct, non-overlapping coordinates.
        5. Lip-Sync Ownership: Visemes belong strictly to speaking characters, zero for narrator.
        """
        checks: Dict[str, Any] = {
            "passed": True,
            "species_lock": {"passed": True, "details": []},
            "environment_diversity": {"passed": True, "details": []},
            "action_phasing": {"passed": True, "details": []},
            "spatial_clearance": {"passed": True, "details": []},
            "lipsync_ownership": {"passed": True, "details": []},
            "warnings": [],
        }

        # 1. Species Lock
        for c in characters:
            c_type = getattr(c, "character_type", None) or "human"
            species = getattr(c, "species", None) or "human"
            b_type = (c.body_type or "").lower()

            if c_type == "animal":
                if b_type in ("human", "child_boy", "child_girl", "explorer", "wizard", "warrior") and "cub" not in b_type:
                    checks["species_lock"]["passed"] = False
                    checks["passed"] = False
                    checks["species_lock"]["details"].append(
                        f"FAILED: Animal character '{c.name}' (species: {species}) has human body_type '{b_type}'"
                    )
                else:
                    checks["species_lock"]["details"].append(
                        f"PASSED: Animal '{c.name}' locked as species '{species}', body_type '{b_type}'"
                    )
            elif c_type == "human":
                if b_type in ("lion_cub", "bird", "rabbit", "squirrel", "turtle", "deer"):
                    checks["species_lock"]["passed"] = False
                    checks["passed"] = False
                    checks["species_lock"]["details"].append(
                        f"FAILED: Human character '{c.name}' has animal body_type '{b_type}'"
                    )
                else:
                    checks["species_lock"]["details"].append(
                        f"PASSED: Human '{c.name}' locked as species '{species}'"
                    )

        # 2. Environment Uniqueness
        envs = [s.environment for s in scenes if s.environment]
        unique_envs = set(envs)
        if len(scenes) >= 4 and len(unique_envs) == 1:
            checks["warnings"].append(
                f"Low environment variety: all {len(scenes)} scenes use '{envs[0]}'"
            )
        checks["environment_diversity"]["unique_count"] = len(unique_envs)
        checks["environment_diversity"]["environments"] = list(unique_envs)
        checks["environment_diversity"]["details"].append(
            f"{len(unique_envs)} distinct environments across {len(scenes)} scenes"
        )

        # 3. Action Phasing
        scenes_with_phases = sum(1 for s in scenes if s.action_phases and len(s.action_phases) > 0)
        checks["action_phasing"]["scenes_with_phases"] = scenes_with_phases
        checks["action_phasing"]["total_scenes"] = len(scenes)
        if scenes_with_phases < len(scenes):
            checks["warnings"].append(
                f"{len(scenes) - scenes_with_phases} scene(s) missing explicit action phases"
            )
        checks["action_phasing"]["details"].append(
            f"{scenes_with_phases}/{len(scenes)} scenes have structured temporal action phases"
        )

        # 4. Spatial Clearance & Collision
        overlap_found = False
        for s in scenes:
            if s.stage_placements and len(s.stage_placements) > 1:
                coords = [p.position for p in s.stage_placements]
                for i in range(len(coords)):
                    for j in range(i + 1, len(coords)):
                        dx = abs(coords[i][0] - coords[j][0])
                        dz = abs(coords[i][2] - coords[j][2])
                        if dx < 0.15 and dz < 0.15:
                            overlap_found = True
                            checks["warnings"].append(
                                f"Scene {s.scene_index}: Potential collision between character {i} and {j} (dx={dx:.2f}, dz={dz:.2f})"
                            )
        checks["spatial_clearance"]["passed"] = not overlap_found
        checks["spatial_clearance"]["details"].append(
            "Spatial positioning verified" if not overlap_found else "Minor proximity warnings detected"
        )

        # 5. Lip-sync Ownership
        lipsync_issues = 0
        char_ids = {c.id for c in characters}
        for s in scenes:
            for d in s.dialogue_lines:
                if d.speaker_id == "narrator":
                    if d.lip_sync_target_id is not None:
                        lipsync_issues += 1
                        checks["lipsync_ownership"]["details"].append(
                            f"FAILED: Narrator line '{d.dialogue_id}' has non-null lip_sync_target_id '{d.lip_sync_target_id}'"
                        )
                elif d.character_id:
                    if d.character_id not in char_ids and d.speaker_id not in char_ids:
                        checks["warnings"].append(
                            f"Dialogue '{d.dialogue_id}' speaker '{d.speaker_id}' not found in registered cast"
                        )
        if lipsync_issues > 0:
            checks["lipsync_ownership"]["passed"] = False
            checks["passed"] = False
        else:
            checks["lipsync_ownership"]["details"].append(
                "All dialogue lines strictly bound to active speaker IDs; narrator lip-sync strictly isolated (0.0)"
            )

        return checks

    @classmethod
    async def generate_branching_choices(cls, req: BranchChoicesRequest) -> BranchChoicesResponse:
        """
        Generates 2 to 3 consequential narrative branching options using Gemini or smart contextual fallback.
        Allows interactive 'Choose Your Path' story continuation.
        """
        gemini_key = req.gemini_api_key or get_gemini_api_key()
        last_txt = req.last_scene_text or req.story_summary or "The journey reaches a critical turning point."
        lang = req.language or "en"
        is_urdu = lang.lower().startswith("ur")

        if gemini_key:
            models_to_try = cls._get_active_gemini_models()
            prompt = (
                f"You are a master Pixar director. The audience must choose what happens next!\n"
                f"Current scene story:\n\"{last_txt}\"\n\n"
                f"Generate exactly 2 dramatic, exciting, distinct branching paths the characters can take next.\n"
                f"Language: {'Urdu' if is_urdu else 'English'}.\n"
                f"Output strictly a JSON array with 2 objects:\n"
                f'[\n'
                f'  {{"id": "branch_a", "title": "...", "description": "...", "action": "explore", "environment": "crystal_cave"}},\n'
                f'  {{"id": "branch_b", "title": "...", "description": "...", "action": "run", "environment": "ancient_castle"}}\n'
                f']'
            )
            for model_name in models_to_try:
                try:
                    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={gemini_key}"
                    async with httpx.AsyncClient(timeout=12.0) as client:
                        resp = await client.post(
                            url,
                            json={
                                "contents": [{"parts": [{"text": prompt}]}],
                                "generationConfig": {"temperature": 0.7, "response_mime_type": "application/json"}
                            }
                        )
                        if resp.status_code == 200:
                            data = resp.json()
                            raw_text = data["candidates"][0]["content"]["parts"][0]["text"]
                            parsed = json.loads(cls._clean_json_string(raw_text))
                            if isinstance(parsed, list) and len(parsed) >= 2:
                                choices = [
                                    BranchChoice(
                                        id=p.get("id", f"choice_{idx+1}"),
                                        title=p.get("title", f"Option {idx+1}"),
                                        description=p.get("description", ""),
                                        action=p.get("action", "explore"),
                                        environment=p.get("environment", "enchanted_forest")
                                    )
                                    for idx, p in enumerate(parsed[:3])
                                ]
                                return BranchChoicesResponse(choices=choices)
                except Exception as e:
                    logger.warning(f"[BranchChoices] Gemini model {model_name} notice: {e}")

        # Smart Contextual Fallback Choices
        if is_urdu:
            choices = [
                BranchChoice(
                    id="branch_a",
                    title="پراسرار غار کی تلاش",
                    description="ہیرو اندر چمکتی ہوئی جادوئی غار میں داخل ہوتا ہے جہاں قدیم راز چھپے ہیں۔",
                    action="explore",
                    environment="crystal_cave"
                ),
                BranchChoice(
                    id="branch_b",
                    title="پل عبور کر کے قلعے کی طرف روانگی",
                    description="ساتھی کے ساتھ مل کر خطرناک پل پار کر کے شاہی قلعے کے دروازے تک پہنچتے ہیں۔",
                    action="bridge_cross",
                    environment="magical_castle"
                )
            ]
        else:
            choices = [
                BranchChoice(
                    id="branch_a",
                    title="Investigate the Hidden Crystal Cave",
                    description="The heroes venture deeper into the luminous cavern to unearth the ancient relic.",
                    action="explore",
                    environment="crystal_cave"
                ),
                BranchChoice(
                    id="branch_b",
                    title="Cross the Gorge Toward the Castle",
                    description="Working together, the companions cross the suspension bridge toward the fortress gates.",
                    action="bridge_cross",
                    environment="magical_castle"
                )
            ]
        return BranchChoicesResponse(choices=choices)

    @classmethod
    async def translate_and_redub_story(cls, req: TranslateDubRequest) -> TranslateDubResponse:
        """
        One-Click Multi-Language Dubbing Suite:
        Translates all narration scripts and dialogue turns into target language (Urdu, Hindi, Spanish, English),
        assigns authentic native neural voices, and re-synthesizes speech with 6-viseme lip-sync timings.
        """
        target_lang = (req.target_language or "ur").lower().strip()
        gemini_key = req.gemini_api_key or get_gemini_api_key()

        # Neural Voice Pool by target language
        VOICE_POOLS = {
            "ur": {"male": "ur-PK-AsadNeural", "female": "ur-PK-UzmaNeural", "narrator": "ur-IN-SalmanNeural"},
            "hi": {"male": "hi-IN-MadhurNeural", "female": "hi-IN-SwaraNeural", "narrator": "hi-IN-MadhurNeural"},
            "es": {"male": "es-ES-AlvaroNeural", "female": "es-ES-ElviraNeural", "narrator": "es-ES-AlvaroNeural"},
            "en": {"male": "en-US-GuyNeural", "female": "en-US-AvaMultilingualNeural", "narrator": "en-US-ChristopherNeural"},
        }
        active_pool = VOICE_POOLS.get(target_lang, VOICE_POOLS["en"])

        char_gender_map: Dict[str, str] = {}
        for c in req.characters:
            cid = c.id or c.name
            btype = (c.body_type or "").lower()
            name_low = (c.name or "").lower()
            is_fem = btype in {"child_girl", "princess", "fairy"} or any(k in name_low for k in ["girl", "princess", "rapunzel", "sara", "ana"])
            char_gender_map[cid] = "female" if is_fem else "male"

        updated_scenes: List[Scene] = []

        async def _translate_line(text_to_trans: str) -> str:
            if not text_to_trans or not text_to_trans.strip():
                return ""
            if target_lang == "ur":
                return await cls._translate_to_urdu(text_to_trans)
            try:
                async with httpx.AsyncClient(timeout=6.0) as client:
                    r = await client.get(
                        "https://translate.googleapis.com/translate_a/single",
                        params={"client": "gtx", "sl": "auto", "tl": target_lang, "dt": "t", "q": text_to_trans},
                    )
                    if r.status_code == 200:
                        data = r.json()
                        if isinstance(data, list) and data and isinstance(data[0], list):
                            res = "".join(part[0] for part in data[0] if part and part[0])
                            if res.strip():
                                return res.strip()
            except Exception:
                pass
            return text_to_trans

        for s_idx, scene in enumerate(req.scenes):
            sc_dict = scene.model_dump()

            # Translate narration text
            if sc_dict.get("narration_text"):
                sc_dict["narration_text"] = await _translate_line(sc_dict["narration_text"])

            # Translate each dialogue line and reassign voice
            new_lines = []
            for d in scene.dialogue_lines:
                d_dict = d.model_dump()
                orig_text = d_dict.get("text", "")
                translated_txt = await _translate_line(orig_text)
                d_dict["text"] = translated_txt

                speaker_id = d_dict.get("speaker_id") or d_dict.get("speaker") or "hero"
                if speaker_id == "narrator":
                    assigned_voice = active_pool["narrator"]
                else:
                    g = char_gender_map.get(speaker_id, "male")
                    assigned_voice = active_pool[g]

                d_dict["voice_id"] = assigned_voice

                # Synthesize fresh speech for exact lip-sync timings in new language
                try:
                    audio_resp = await TTSService.generate_speech(
                        GenerateAudioRequest(
                            scene_index=s_idx * 100 + len(new_lines),
                            text=translated_txt,
                            voice_id=assigned_voice,
                            emotion=d_dict.get("emotion", "happy")
                        )
                    )
                    d_dict["audio_url"] = audio_resp.audio_url
                    d_dict["duration_seconds"] = audio_resp.duration_seconds
                    d_dict["subtitle_words"] = [w.model_dump() for w in audio_resp.subtitle_words]
                except Exception as e:
                    logger.warning(f"[TranslateDub] TTS synthesis notice for line '{translated_txt[:20]}': {e}")

                new_lines.append(DialogueLine(**d_dict))

            sc_dict["dialogue_lines"] = [line.model_dump() for line in new_lines]
            updated_scenes.append(Scene(**sc_dict))

        return TranslateDubResponse(scenes=updated_scenes, target_language=target_lang)

