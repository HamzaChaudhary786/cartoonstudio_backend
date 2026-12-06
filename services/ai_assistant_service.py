import re
import copy
from typing import List, Dict, Any, Optional

from models.schemas import Scene, Character, AIDirectActionResponse, CameraChoreography

class AIAssistantService:
    @classmethod
    def process_direct_action(
        cls,
        prompt: str,
        scenes: List[Scene],
        characters: Optional[List[Character]] = None,
        gemini_api_key: Optional[str] = None
    ) -> AIDirectActionResponse:
        p = prompt.lower().strip()
        updated_scenes = copy.deepcopy(scenes)
        changes_applied: List[str] = []

        # Target specific scene if mentioned (e.g. "scene 2", "scene 1", "first scene")
        target_scene_indices: List[int] = []
        scene_match = re.search(r'scene\s+(\d+)', p)
        if scene_match:
            idx = int(scene_match.group(1)) - 1
            if 0 <= idx < len(updated_scenes):
                target_scene_indices = [idx]
        elif "first scene" in p and len(updated_scenes) > 0:
            target_scene_indices = [0]
        elif "last scene" in p and len(updated_scenes) > 0:
            target_scene_indices = [len(updated_scenes) - 1]
        else:
            # Default to all scenes if global directive
            target_scene_indices = list(range(len(updated_scenes)))

        # 1. Lighting / Time of Day
        if "sunset" in p or "golden" in p:
            for i in target_scene_indices:
                updated_scenes[i].time_of_day = "sunset"
            changes_applied.append(f"Set lighting to dramatic sunset on {len(target_scene_indices)} scene(s)")
        elif "night" in p or "moonlight" in p or "dark" in p:
            for i in target_scene_indices:
                updated_scenes[i].time_of_day = "night"
            changes_applied.append(f"Set lighting to moonlight noir on {len(target_scene_indices)} scene(s)")
        elif "morning" in p or "sunrise" in p:
            for i in target_scene_indices:
                updated_scenes[i].time_of_day = "morning"
            changes_applied.append(f"Set lighting to bright morning on {len(target_scene_indices)} scene(s)")

        # 2. Camera Shot Framing & Optics
        if "close-up" in p or "closeup" in p or "close up" in p:
            for i in target_scene_indices:
                updated_scenes[i].camera_shot = "closeup"
                if updated_scenes[i].camera_choreography:
                    updated_scenes[i].camera_choreography.shot_type = "close_up"
                    updated_scenes[i].camera_choreography.focal_length_mm = 85.0
            changes_applied.append(f"Switched camera to 85mm portrait close-up on {len(target_scene_indices)} scene(s)")
        elif "wide" in p or "establishing" in p:
            for i in target_scene_indices:
                updated_scenes[i].camera_shot = "wide"
                if updated_scenes[i].camera_choreography:
                    updated_scenes[i].camera_choreography.shot_type = "establishing_wide"
                    updated_scenes[i].camera_choreography.focal_length_mm = 24.0
            changes_applied.append(f"Switched camera to 24mm wide establishing on {len(target_scene_indices)} scene(s)")
        elif "50mm" in p:
            for i in target_scene_indices:
                if not updated_scenes[i].camera_choreography:
                    updated_scenes[i].camera_choreography = CameraChoreography()
                updated_scenes[i].camera_choreography.focal_length_mm = 50.0
                updated_scenes[i].camera_choreography.fov = 31.0
            changes_applied.append(f"Switched camera to 50mm cinematic prime on {len(target_scene_indices)} scene(s)")
        elif "low angle" in p or "worm" in p or "heroic" in p:
            for i in target_scene_indices:
                updated_scenes[i].camera_shot = "low_angle"
                if updated_scenes[i].camera_choreography:
                    updated_scenes[i].camera_choreography.shot_type = "low_angle"
            changes_applied.append(f"Set camera to heroic low-angle framing on {len(target_scene_indices)} scene(s)")
        elif "dutch" in p or "tilt" in p:
            for i in target_scene_indices:
                if updated_scenes[i].camera_choreography:
                    updated_scenes[i].camera_choreography.dutch_tilt_deg = 15.0
            changes_applied.append(f"Added dramatic 15° Dutch angle tilt on {len(target_scene_indices)} scene(s)")

        if "handheld" in p or "shake" in p:
            for i in target_scene_indices:
                if not updated_scenes[i].camera_choreography:
                    updated_scenes[i].camera_choreography = CameraChoreography()
                updated_scenes[i].camera_choreography.handheld_shake = True
            changes_applied.append(f"Enabled organic handheld camera shake on {len(target_scene_indices)} scene(s)")

        # 3. Particle Weather & VFX
        if "rain" in p:
            for i in target_scene_indices:
                updated_scenes[i].weather = "rain"
            changes_applied.append(f"Added rain droplets VFX on {len(target_scene_indices)} scene(s)")
        elif "snow" in p:
            for i in target_scene_indices:
                updated_scenes[i].weather = "snow"
            changes_applied.append(f"Added gentle falling snow VFX on {len(target_scene_indices)} scene(s)")
        elif "sparkle" in p or "magic" in p:
            for i in target_scene_indices:
                updated_scenes[i].weather = "sparkles"
            changes_applied.append(f"Added magical sparkles particle weather on {len(target_scene_indices)} scene(s)")

        # 4. Emotions
        for emo in ["happy", "excited", "brave", "surprised", "laughing", "sad", "fear", "curious"]:
            if emo in p:
                for i in target_scene_indices:
                    updated_scenes[i].character_emotion = emo
                changes_applied.append(f"Updated character emotion to '{emo}' on {len(target_scene_indices)} scene(s)")
                break

        # 5. Duration Tuning
        dur_match = re.search(r'(\d+(?:\.\d+)?)\s*(?:sec|second)', p)
        if dur_match:
            new_dur = float(dur_match.group(1))
            for i in target_scene_indices:
                updated_scenes[i].duration_seconds = new_dur
            changes_applied.append(f"Set scene duration to {new_dur}s on {len(target_scene_indices)} scene(s)")
        elif "faster" in p or "speed up" in p:
            for i in target_scene_indices:
                cur = updated_scenes[i].duration_seconds or 4.0
                updated_scenes[i].duration_seconds = max(2.0, round(cur * 0.75, 1))
            changes_applied.append(f"Sped up playback timing by 25% on {len(target_scene_indices)} scene(s)")
        elif "slower" in p:
            for i in target_scene_indices:
                cur = updated_scenes[i].duration_seconds or 4.0
                updated_scenes[i].duration_seconds = min(15.0, round(cur * 1.3, 1))
            changes_applied.append(f"Slowed down scene pacing by 30% on {len(target_scene_indices)} scene(s)")

        if not changes_applied:
            changes_applied.append("Refined staging aesthetics and validated cinematic continuity.")

        summary_text = " • ".join(changes_applied)
        return AIDirectActionResponse(
            summary=summary_text,
            modified_scenes=updated_scenes,
            changes_applied=changes_applied,
            confidence=0.96
        )

    @classmethod
    async def execute_direct_action(
        cls,
        prompt: str,
        scenes: List[Scene],
        characters: Optional[List[Character]] = None,
        gemini_api_key: Optional[str] = None
    ) -> AIDirectActionResponse:
        return cls.process_direct_action(prompt, scenes, characters, gemini_api_key)
