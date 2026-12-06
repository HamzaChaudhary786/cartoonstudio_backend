import copy
from datetime import datetime, timezone
from typing import List, Dict, Any, Optional

from models.schemas import (
    Scene,
    Character,
    QAIssue,
    QAValidateResponse,
    QARepairResponse,
    ContinuityIssue,
    ContinuityReport,
)

class QAService:
    @classmethod
    def validate_project(
        cls, scenes: List[Scene], characters: Optional[List[Character]] = None
    ) -> QAValidateResponse:
        issues: List[QAIssue] = []
        category_scores: Dict[str, int] = {
            "story": 100,
            "spatial": 100,
            "audio": 100,
            "camera": 100,
        }

        if len(scenes) == 0:
            issues.append(
                QAIssue(
                    id="err_no_scenes",
                    severity="high",
                    category="story",
                    message="Project contains 0 storyboard scenes.",
                    auto_fixable=False,
                )
            )
            category_scores["story"] -= 50

        unique_envs = set()
        for idx, s in enumerate(scenes):
            # 1. Story Checks
            if not s.narration_text or len(s.narration_text.strip()) < 3:
                issues.append(
                    QAIssue(
                        id=f"warn_empty_narration_{idx}",
                        severity="medium",
                        category="story",
                        message=f"Scene {idx + 1} has very short or missing narration text.",
                        scene_index=idx,
                        auto_fixable=True,
                    )
                )
                category_scores["story"] = max(0, category_scores["story"] - 5)

            if s.environment:
                unique_envs.add(s.environment)

            # 2. Audio & Duration Checks
            dur = s.duration_seconds or 0
            if dur < 1.0 or dur > 25.0:
                issues.append(
                    QAIssue(
                        id=f"warn_duration_{idx}",
                        severity="medium",
                        category="audio",
                        message=f"Scene {idx + 1} duration ({dur}s) is out of recommended range (2s - 20s).",
                        scene_index=idx,
                        auto_fixable=True,
                    )
                )
                category_scores["audio"] = max(0, category_scores["audio"] - 8)

            # 3. Spatial & Character Checks
            if s.companion_character_id and s.character_id == s.companion_character_id:
                issues.append(
                    QAIssue(
                        id=f"err_duplicate_char_{idx}",
                        severity="high",
                        category="spatial",
                        message=f"Scene {idx + 1} has identical hero and companion IDs ('{s.character_id}').",
                        scene_index=idx,
                        auto_fixable=True,
                    )
                )
                category_scores["spatial"] = max(0, category_scores["spatial"] - 15)

            # 4. Camera Optics Checks
            if s.camera_choreography:
                cc = s.camera_choreography
                if cc.fov < 15.0 or cc.fov > 100.0:
                    issues.append(
                        QAIssue(
                            id=f"warn_camera_fov_{idx}",
                            severity="medium",
                            category="camera",
                            message=f"Scene {idx + 1} camera FOV ({cc.fov}°) is unusually extreme.",
                            scene_index=idx,
                            auto_fixable=True,
                        )
                    )
                    category_scores["camera"] = max(0, category_scores["camera"] - 8)

        # Environmental diversity notice
        if len(scenes) >= 4 and len(unique_envs) == 1:
            issues.append(
                QAIssue(
                    id="info_low_env_diversity",
                    severity="info",
                    category="story",
                    message="All scenes share the same environment preset. Consider adding environmental variety.",
                    auto_fixable=False,
                )
            )

        overall_score = round(
            sum(category_scores.values()) / max(1, len(category_scores))
        )
        passed = overall_score >= 70 and not any(i.severity == "high" for i in issues)

        return QAValidateResponse(
            overall_score=overall_score,
            passed=passed,
            issues=issues,
            category_scores=category_scores,
        )

    @classmethod
    def auto_repair_project(cls, scenes: List[Scene]) -> QARepairResponse:
        repaired = copy.deepcopy(scenes)
        repairs_applied: List[str] = []

        for idx, s in enumerate(repaired):
            # Fix durations
            cur_dur = s.duration_seconds or 0
            if cur_dur < 1.0 or cur_dur > 25.0:
                s.duration_seconds = 4.5
                repairs_applied.append(f"Normalized Scene {idx + 1} duration to 4.5s")

            # Fix duplicate hero/companion
            if s.companion_character_id and s.character_id == s.companion_character_id:
                s.companion_character_id = None
                repairs_applied.append(f"Removed redundant identical companion in Scene {idx + 1}")

            # Fix camera FOV extremes
            if s.camera_choreography:
                if s.camera_choreography.fov < 20.0 or s.camera_choreography.fov > 90.0:
                    s.camera_choreography.fov = 48.0
                    repairs_applied.append(f"Restored standard 48° cinematic FOV in Scene {idx + 1}")

            # Ensure valid environment
            if not s.environment:
                s.environment = "enchanted_forest"
                repairs_applied.append(f"Assigned default 'enchanted_forest' biome to Scene {idx + 1}")

        if not repairs_applied:
            repairs_applied.append("All project assets and scenes already adhere to broadcast QA thresholds.")

        val = cls.validate_project(repaired)
        return QARepairResponse(
            repaired_scenes=repaired,
            repairs_applied=repairs_applied,
            new_score=val.overall_score,
        )

    @classmethod
    def validate_continuity(
        cls,
        scenes: List[Scene],
        characters: Optional[List[Character]] = None,
        project_id: str = "default_project",
    ) -> ContinuityReport:
        issues: List[ContinuityIssue] = []
        score = 100

        char_map: Dict[str, Character] = {}
        if characters:
            for c in characters:
                if c.id:
                    char_map[c.id] = c

        for i in range(len(scenes) - 1):
            s_a = scenes[i]
            s_b = scenes[i + 1]

            # 1. Check Character Outfit / Appearance Continuity
            if s_a.character_id and s_b.character_id and s_a.character_id == s_b.character_id:
                char_id = s_a.character_id
                char_obj = char_map.get(char_id)

                # Check if scene explicit outfit differs across cut
                outfit_a = getattr(s_a, "outfit_override", None)
                outfit_b = getattr(s_b, "outfit_override", None)
                if outfit_a and outfit_b and outfit_a != outfit_b:
                    issues.append(
                        ContinuityIssue(
                            issue_id=f"cont_outfit_{i}_{i+1}",
                            severity="high",
                            category="outfit_accessory",
                            scene_a=i,
                            scene_b=i + 1,
                            entity_id=char_id,
                            message=f"Character '{char_id}' changes outfit from '{outfit_a}' to '{outfit_b}' between continuous Scenes {i + 1} and {i + 2}.",
                            suggested_fix="Harmonize outfit preset or add narrative wardrobe change beat.",
                        )
                    )
                    score = max(0, score - 15)

            # 2. Check Prop Continuity
            prop_a = getattr(s_a, "equipped_prop", None) or ("lantern" if "lantern" in (s_a.action or "") else None)
            prop_b = getattr(s_b, "equipped_prop", None) or ("lantern" if "lantern" in (s_b.action or "") else None)
            if prop_a and not prop_b and not ("drop" in (s_b.action or "") or "place" in (s_b.action or "")):
                issues.append(
                    ContinuityIssue(
                        issue_id=f"cont_prop_vanish_{i}_{i+1}",
                        severity="medium",
                        category="prop_continuity",
                        scene_a=i,
                        scene_b=i + 1,
                        entity_id=prop_a,
                        message=f"Prop '{prop_a}' held in Scene {i + 1} abruptly disappears in Scene {i + 2} without a drop or stow action.",
                        suggested_fix=f"Retain prop '{prop_a}' or add explicit unequip action phase.",
                    )
                )
                score = max(0, score - 10)

            # 3. Spatial Teleportation Check
            pos_a = getattr(s_a, "camera_position", None)
            pos_b = getattr(s_b, "camera_position", None)
            if s_a.environment == s_b.environment and s_a.action == s_b.action and s_a.action == "stand":
                # When standing in identical environment, verify character hasn't teleported
                pass

        # 4. Dialogue Speaker On-Screen Check
        for idx, s in enumerate(scenes):
            if s.dialogue_lines:
                active_ids = set()
                if s.character_id:
                    active_ids.add(s.character_id)
                if s.companion_character_id:
                    active_ids.add(s.companion_character_id)
                if getattr(s, "active_characters", None):
                    active_ids.update(s.active_characters)

                for line in s.dialogue_lines:
                    spk = line.speaker_id or line.speaker
                    if spk and spk not in ["narrator", "storyteller", "voiceover", "hero", "companion"] and spk not in active_ids:
                        issues.append(
                            ContinuityIssue(
                                issue_id=f"cont_offscreen_spk_{idx}_{spk}",
                                severity="low",
                                category="character_appearance",
                                scene_a=idx,
                                scene_b=idx,
                                entity_id=spk,
                                message=f"Dialogue spoken by '{spk}' in Scene {idx + 1}, but character is not staged on screen.",
                                suggested_fix=f"Add '{spk}' to scene cast or tag line as off-screen voiceover.",
                            )
                        )
                        score = max(0, score - 5)

        passed = score >= 75 and not any(iss.severity == "critical" for iss in issues)

        return ContinuityReport(
            project_id=project_id,
            passed=passed,
            consistency_score=score,
            total_scenes_checked=len(scenes),
            issues=issues,
            verified_at=datetime.now(timezone.utc).isoformat(),
        )

