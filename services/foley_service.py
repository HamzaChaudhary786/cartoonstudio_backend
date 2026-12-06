import re
import subprocess
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from config import AUDIO_DIR
from models.schemas import Scene

class FoleyService:
    """
    Atmospheric Foley & Procedural Sound Effects Generator:
    Automatically selects, generates, and mixes terrain footsteps,
    biome ambient soundscapes, and action sound cues without external paid sound libraries.
    """

    BIOME_AMBIENCE = {
        "enchanted_forest": {"filter": "bandpass=f=2200:w=1200", "freq": 432, "drone": "sine=f=108:b=4", "gain": 0.08},
        "ancient_forest": {"filter": "lowpass=f=1800", "freq": 380, "drone": "sine=f=95:b=3", "gain": 0.09},
        "forest_fork_path": {"filter": "bandpass=f=2000:w=1100", "freq": 410, "drone": "sine=f=102:b=3", "gain": 0.08},
        "forest_fallen_log": {"filter": "lowpass=f=1600", "freq": 360, "drone": "sine=f=92:b=3", "gain": 0.09},
        "sunny_park": {"filter": "bandpass=f=2800:w=1500", "freq": 520, "drone": "sine=f=130:b=2", "gain": 0.06},
        "flower_meadow": {"filter": "bandpass=f=2900:w=1400", "freq": 540, "drone": "sine=f=135:b=2", "gain": 0.06},
        "sunset_hill": {"filter": "bandpass=f=2400:w=1200", "freq": 460, "drone": "sine=f=116:b=2", "gain": 0.07},
        "playground_park": {"filter": "bandpass=f=3000:w=1600", "freq": 580, "drone": "sine=f=140:b=2", "gain": 0.07},
        "peaceful_village": {"filter": "bandpass=f=2500:w=1300", "freq": 480, "drone": "sine=f=122:b=3", "gain": 0.06},
        "royal_garden": {"filter": "bandpass=f=2600:w=1400", "freq": 510, "drone": "sine=f=128:b=3", "gain": 0.06},
        "bedroom_cozy": {"filter": "lowpass=f=1100", "freq": 280, "drone": "sine=f=88:b=2", "gain": 0.04},
        "snowy_wonderland": {"filter": "highpass=f=3500", "freq": 800, "drone": "sine=f=180:b=1", "gain": 0.05},
        "mountain_vista": {"filter": "highpass=f=2400", "freq": 640, "drone": "sine=f=150:b=2", "gain": 0.08},
        "sky_islands": {"filter": "bandpass=f=3200:w=1600", "freq": 660, "drone": "sine=f=164:b=2", "gain": 0.08},
        "magical_castle": {"filter": "bandpass=f=1500:w=800", "freq": 330, "drone": "sine=f=110:b=5", "gain": 0.08},
        "medieval_castle": {"filter": "lowpass=f=1350", "freq": 290, "drone": "sine=f=98:b=5", "gain": 0.09},
        "floating_castle": {"filter": "bandpass=f=2100:w=900", "freq": 440, "drone": "sine=f=118:b=4", "gain": 0.08},
        "ancient_castle": {"filter": "lowpass=f=1200", "freq": 240, "drone": "sine=f=80:b=6", "gain": 0.10},
        "crystal_cave": {"filter": "bandpass=f=3600:w=1000", "freq": 880, "drone": "sine=f=220:b=4", "gain": 0.07},
        "cyber_space": {"filter": "bandpass=f=1800:w=600", "freq": 220, "drone": "sine=f=55:b=8", "gain": 0.12},
        "alien_planet": {"filter": "bandpass=f=1600:w=700", "freq": 310, "drone": "sine=f=72:b=7", "gain": 0.10},
        "underwater_kingdom": {"filter": "lowpass=f=600", "freq": 160, "drone": "sine=f=60:b=10", "gain": 0.14},
        "deep_ocean": {"filter": "lowpass=f=520", "freq": 140, "drone": "sine=f=54:b=10", "gain": 0.14},
        "magical_waterfall": {"filter": "lowpass=f=2400", "freq": 500, "drone": "sine=f=120:b=6", "gain": 0.12},
        "dark_forest": {"filter": "lowpass=f=900", "freq": 200, "drone": "sine=f=65:b=7", "gain": 0.11},
        "volcanic_cavern": {"filter": "lowpass=f=750", "freq": 150, "drone": "sine=f=50:b=9", "gain": 0.12},
        "volcano_island": {"filter": "lowpass=f=820", "freq": 165, "drone": "sine=f=58:b=8", "gain": 0.11},
        "desert_dunes": {"filter": "bandpass=f=1900:w=1100", "freq": 340, "drone": "sine=f=90:b=3", "gain": 0.07},
        "foggy_canyon_bridge": {"filter": "bandpass=f=1700:w=900", "freq": 300, "drone": "sine=f=84:b=4", "gain": 0.09},
        "prehistoric_island": {"filter": "lowpass=f=1700", "freq": 390, "drone": "sine=f=96:b=4", "gain": 0.09},
    }

    ACTION_FOLEY = {
        "walk": {"type": "footstep", "rate_hz": 1.8, "base_freq": 180},
        "run": {"type": "footstep", "rate_hz": 3.2, "base_freq": 220},
        "explore": {"type": "footstep_curious", "rate_hz": 1.3, "base_freq": 195},
        "bridge_cross": {"type": "footstep", "rate_hz": 1.7, "base_freq": 145},
        "cautious_approach": {"type": "footstep", "rate_hz": 1.1, "base_freq": 160},
        "jump": {"type": "swoosh", "pitch_sweep": "up", "rate_hz": 0.8},
        "fly": {"type": "swoosh_air", "pitch_sweep": "glide", "rate_hz": 1.4},
        "push_branch": {"type": "foliage_rustle", "rate_hz": 2.1},
        "touch_flower": {"type": "sparkle", "harmonics": [880, 1320, 1760]},
        "open_box": {"type": "creak_click"},
        "knock_door": {"type": "wood_strike"},
        "celebrate": {"type": "fanfare_chime", "harmonics": [523, 659, 784, 1046]},
        "sleep_bed": {"type": "lullaby_drone"},
        "sit_bench": {"type": "soft_settle"},
        "perch": {"type": "wing_flutter"},
        "talk": {"type": "ambient"},
        "wave": {"type": "ambient"},
    }

    TERRAIN_FILTERS = {
        "snow": "highpass=f=1400,lowpass=f=4200,volume=0.11",
        "stone": "bandpass=f=680:w=520,volume=0.15",
        "metal": "bandpass=f=1250:w=450,volume=0.14",
        "water": "bandpass=f=950:w=900,volume=0.14",
        "wood": "bandpass=f=260:w=220,volume=0.17",
        "dirt": "lowpass=f=320,volume=0.13",
        "grass": "lowpass=f=240,volume=0.12",
    }

    @classmethod
    def infer_terrain(cls, environment: str, action: str = "", visual_cue: str = "") -> str:
        env = (environment or "sunny_park").lower()
        act = (action or "walk").lower()
        cue = (visual_cue or "").lower()
        if "snow" in env or "snow" in cue:
            return "snow"
        if "castle" in env or "temple" in env or "cave" in env or "canyon" in env:
            return "stone"
        if "cyber" in env:
            return "metal"
        if "waterfall" in env or "underwater" in env or "beach" in env or "ocean" in env or "river" in cue:
            return "water"
        if "forest" in env or "village" in env:
            return "wood" if ("bridge" in act or "floor" in env or "bridge" in cue or "log" in env) else "grass"
        if "desert" in env or "mountain" in env or "volcano" in env:
            return "dirt"
        return "grass"

    @classmethod
    def get_foley_cues_for_scene(cls, scene: Scene) -> Dict[str, Any]:
        """Maps scene environment and action to atmospheric Foley sound cues."""
        env = (scene.environment or "sunny_park").lower()
        action = (scene.action or "walk").lower()

        ambience = cls.BIOME_AMBIENCE.get(env, cls.BIOME_AMBIENCE["sunny_park"])
        action_foley = cls.ACTION_FOLEY.get(action, {"type": "ambient"})
        terrain = cls.infer_terrain(env, action, getattr(scene, "visual_cue", "") or "")

        return {
            "environment": env,
            "ambient_profile": ambience,
            "action": action,
            "action_foley": action_foley,
            "terrain": terrain,
        }

    @classmethod
    def generate_procedural_foley_track(
        cls, scene_index: int, environment: str, action: str, duration: float, visual_cue: str = ""
    ) -> Optional[Path]:
        """
        Synthesizes a layered ambient Foley audio track using FFmpeg lavfi filters.
        Produces surface-matched footsteps, action accents, and biome ambience at zero cost.
        """
        dur = max(1.0, min(60.0, float(duration)))
        safe_env = re.sub(r"[^a-zA-Z0-9_]", "_", (environment or "sunny_park").lower())
        safe_act = re.sub(r"[^a-zA-Z0-9_]", "_", (action or "walk").lower())
        terrain = cls.infer_terrain(safe_env, safe_act, visual_cue)
        out_name = f"foley_scene_{scene_index}_{safe_env}_{safe_act}_{terrain}.mp3"
        out_path = AUDIO_DIR / out_name
        AUDIO_DIR.mkdir(parents=True, exist_ok=True)

        if out_path.exists() and out_path.stat().st_size > 1024:
            return out_path

        amb = cls.BIOME_AMBIENCE.get(safe_env, cls.BIOME_AMBIENCE["sunny_park"])
        drone_gain = amb["gain"]
        terrain_filter = cls.TERRAIN_FILTERS.get(terrain, cls.TERRAIN_FILTERS["grass"])

        try:
            if safe_act in {"walk", "run", "explore", "bridge_cross", "cautious_approach"}:
                step_freq = 3.2 if safe_act == "run" else (1.3 if safe_act == "explore" else 1.8)
                filter_complex = (
                    f"anoisesrc=d={dur:.2f}:c=pink:r=44100,volume={drone_gain*0.75:.3f},{amb['filter']}[amb];"
                    f"aevalsrc='max(0,sin(2*PI*{step_freq}*t))^4*(0.5+0.5*sin(2*PI*170*t))':d={dur:.2f}[steps];"
                    f"[steps]{terrain_filter}[step_track];"
                    f"[amb][step_track]amix=inputs=2:duration=first[out]"
                )
            elif safe_act in {"fly", "jump", "perch"}:
                sweep = "aevalsrc='sin(2*PI*(240+180*sin(2*PI*1.4*t))*t)*0.18':d={dur:.2f}".format(dur=dur)
                filter_complex = (
                    f"anoisesrc=d={dur:.2f}:c=pink:r=44100,volume={drone_gain*0.9:.3f},bandpass=f=1100:w=700[wind];"
                    f"{sweep}[whoosh];"
                    f"[wind][whoosh]amix=inputs=2:duration=first[out]"
                )
            elif safe_act == "push_branch":
                filter_complex = (
                    f"anoisesrc=d={dur:.2f}:c=pink:r=44100,volume={drone_gain*0.8:.3f},{amb['filter']}[amb];"
                    f"anoisesrc=d={dur:.2f}:c=white:r=44100,bandpass=f=2400:w=1400,volume=0.07[rustle];"
                    f"[amb][rustle]amix=inputs=2:duration=first[out]"
                )
            elif safe_act == "celebrate":
                filter_complex = (
                    f"anoisesrc=d={dur:.2f}:c=pink:r=44100,volume={drone_gain*0.7:.3f},{amb['filter']}[amb];"
                    f"aevalsrc='(sin(2*PI*523*t)+0.7*sin(2*PI*659*t)+0.5*sin(2*PI*784*t))*exp(-mod(t,1.5)*2.5)*0.12':d={dur:.2f}[chime];"
                    f"[amb][chime]amix=inputs=2:duration=first[out]"
                )
            else:
                filter_complex = (
                    f"anoisesrc=d={dur:.2f}:c=pink:r=44100,volume={drone_gain:.3f},{amb['filter']}[out]"
                )

            cmd = [
                "ffmpeg", "-y",
                "-filter_complex", filter_complex,
                "-map", "[out]",
                "-t", f"{dur:.2f}",
                "-acodec", "libmp3lame",
                "-b:a", "96k",
                str(out_path)
            ]
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
            if out_path.exists() and out_path.stat().st_size > 512:
                return out_path
        except Exception as e:
            print(f"[FoleyService] Procedural synthesis notice: {e}")

        return None

    @classmethod
    def build_master_audio_filtergraph(
        cls,
        has_dialogue: bool,
        has_bgm: bool,
        has_foley: bool,
        gains: Optional[Dict[str, float]] = None,
    ) -> Tuple[List[str], str]:
        """
        Constructs FFmpeg filtergraph combining dialogue, sidechain-ducked BGM,
        and procedural scene Foley stems scaled by studio Audio Console gains.
        """
        g = gains or {}
        master_g = max(0.0, min(1.5, float(g.get("master", 1.0))))
        dlg_g = max(0.0, min(1.5, float(g.get("dialogue", 1.0)) * master_g))
        bgm_g = max(0.0, min(1.5, float(g.get("bgm", 0.28)) * master_g))
        foley_raw = (float(g.get("foley", 0.75)) + float(g.get("ambience", 0.35))) * 0.5
        foley_g = max(0.0, min(1.5, foley_raw * master_g))

        filters: List[str] = []
        mix_labels: List[str] = []
        idx = 0

        if has_dialogue:
            filters.append(f"[{idx}:a]volume={dlg_g:.3f}[dlg_bus]")
            mix_labels.append("[dlg_bus]")
            idx += 1

        if has_bgm:
            filters.append(f"[{idx}:a]volume={bgm_g:.3f},aloop=loop=-1:size=2e+09[bgm_loop]")
            if has_dialogue:
                filters.append("[bgm_loop][dlg_bus]sidechaincompress=threshold=0.08:ratio=5:attack=50:release=350[bgm_bus]")
                mix_labels.append("[bgm_bus]")
            else:
                mix_labels.append("[bgm_loop]")
            idx += 1

        if has_foley:
            filters.append(f"[{idx}:a]volume={foley_g:.3f}[foley_bus]")
            mix_labels.append("[foley_bus]")
            idx += 1

        if not mix_labels:
            return [], ""

        if len(mix_labels) == 1:
            filters.append(f"{mix_labels[0]}acopy[aout]")
        else:
            filters.append(f"{''.join(mix_labels)}amix=inputs={len(mix_labels)}:duration=first:dropout_transition=2:normalize=0[aout]")
        return filters, ";".join(filters)

    @classmethod
    def detect_missing_audio_cues(cls, scenes: List[Scene]) -> List[Dict[str, Any]]:
        """
        Module 31: Audits all production scenes to identify missing dialogue,
        narration audio stems, or unassigned Foley action sound effects.
        """
        missing_cues: List[Dict[str, Any]] = []
        for sc in scenes:
            scene_idx = sc.scene_index
            # Check dialogue audio stems
            if sc.dialogue_lines:
                for d_idx, d_line in enumerate(sc.dialogue_lines):
                    if not d_line.audio_url and d_line.text.strip():
                        missing_cues.append({
                            "scene_index": scene_idx,
                            "cue_type": "dialogue",
                            "speaker": d_line.speaker or "unknown",
                            "severity": "medium",
                            "message": f"Scene {scene_idx + 1} dialogue line {d_idx + 1} lacks synthesized audio stem",
                        })
            elif not sc.narration_text and not sc.audio_url:
                missing_cues.append({
                    "scene_index": scene_idx,
                    "cue_type": "narration",
                    "speaker": "narrator",
                    "severity": "low",
                    "message": f"Scene {scene_idx + 1} has no dialogue or narration track assigned",
                })

            # Check locomotion actions without environment mapping
            action = (sc.action or "walk").lower()
            if action in {"walk", "run", "jump"} and not sc.environment:
                missing_cues.append({
                    "scene_index": scene_idx,
                    "cue_type": "foley_footstep",
                    "severity": "low",
                    "message": f"Scene {scene_idx + 1} action '{action}' has unspecified environment for surface footsteps",
                })

        return missing_cues

