from typing import List, Optional, Literal, Dict, Any
from pydantic import BaseModel, Field

CameraMovementType = Literal[
    "zoom_in", "zoom_out", "pan_left", "pan_right", "push_in", "crane_up", "crane_down", "hero_drift", "orbit", "pan_tilt", "dolly_follow", "dolly_zoom", "static"
]
AspectRatioType = Literal["16:9", "9:16"]
StylePresetType = Literal["3d_pixar", "disney_classic", "cyber_sci_fi", "fantasy_magic", "whimsical_clay"]
CharacterActionType = Literal[
    "walk", "run", "jump", "wave", "explore", "celebrate", "fly", "talk",
    "sleep_bed", "sit_bench", "play_slide", "balcony_gaze", "hold_lantern",
    "bridge_cross", "touch_flower", "open_box", "hold_hands", "ride_horse"
]
EnvironmentType = Literal[
    "sunny_park", "sky_islands", "enchanted_forest", "cyber_space",
    "magical_castle", "underwater_kingdom", "snowy_wonderland",
    "castle_balcony", "bedroom_cozy", "playground_park", "temple_bridge",
    "lantern_festival", "royal_garden",
    "peaceful_village", "ancient_forest", "foggy_canyon_bridge",
    "floating_castle", "crystal_cave", "mountain_vista",
    "rapunzel_stone_tower", "ancient_castle", "dark_forest"
]

class Character(BaseModel):
    id: str = Field(default="", description="Unique character identifier")
    name: str = Field(..., description="Name of the character")
    archetype: str = Field(default="Human Hero", description="Role or species archetype")
    body_type: str = Field(default="child_boy", description="3D rig model type (child_boy, child_girl, chibi_hero, teen_hero, fairy, princess, wizard, superhero, astronaut, robot, dragon, cat, bunny, professor)")
    skin_tone: str = Field(default="#FCD5B5", description="Skin or base surface hex color")
    face_shape: str = Field(default="oval_hero", description="3D facial sculpt (oval_hero, round_cute, heart_anime, square_strong, chibi_sweet, fox_clever)")
    eye_style: str = Field(default="pixar_sparkle", description="Eye style (pixar_sparkle, hero_determined, almond_grace, wide_wonder, cyber_visor, starry_anime)")
    hair_style: str = Field(default="spiky_hero", description="Haircut / head shape")
    hair_color: str = Field(default="Chestnut Brown", description="Hair or helmet color")
    eye_color: str = Field(default="Warm Amber", description="Eye color")
    outfit_style: str = Field(default="adventurer_jacket", description="3D outfit geometry preset")
    outfit_description: str = Field(default="Stylized adventurer jacket with cargo pants", description="Clothing outfit")
    primary_color: str = Field(default="#3B82F6", description="Signature primary color")
    secondary_color: str = Field(default="#F59E0B", description="Secondary accent color")
    accessory_type: str = Field(default="aviator_goggles", description="3D prop accessory preset")
    signature_accessory: str = Field(default="Brass goggles on head", description="Iconic accessory")
    facial_detail: str = Field(default="rosy_cheeks", description="Facial details (rosy_cheeks, freckles, cheek_star, dimples, blush_glow, whiskers, bandaid, none)")
    expression: str = Field(default="happy", description="Default facial expression (happy, excited, curious, brave, surprised, laughing, cool)")
    voice_id: str = Field(default="en-US-GuyNeural", description="Default voice for this character")
    distinctive_features: str = Field(default="Rosy cheeks and curious bright expression", description="Key facial details")
    anchor_prompt: str = Field(default="", description="Algorithmic character consistency prompt anchor")
    is_brand: bool = Field(default=False, description="Flag indicating if this is an official top brand character")
    species: str = Field(default="human", description="Biological species: lion, bird, rabbit, squirrel, deer, turtle, owl, cat, dog, horse, dragon, chameleon, human")
    character_type: str = Field(default="human", description="Character category: animal, human, creature, robot")
    category: Optional[str] = Field(default="general", description="Character category: brand, kids, fairytale, creatures, custom")
    preview_image_url: Optional[str] = None
    preview_image_data: Optional[str] = Field(default=None, description="Optional base64 PNG snapshot from 3D studio")
    model_3d_url: Optional[str] = Field(default=None, description="URL or path to custom 3D model (.glb/.gltf)")
    custom_model_data: Optional[str] = Field(default=None, description="Base64 or blob data for custom 3D model")
    custom_model_filename: Optional[str] = Field(default=None, description="Original filename of custom 3D model")
    is_custom_model: bool = Field(default=False, description="Flag indicating custom 3D model asset")
    created_at: Optional[str] = None

class SubtitleWord(BaseModel):
    word: str
    start: float
    end: float
    score: Optional[float] = None

class DialogueLine(BaseModel):
    dialogue_id: Optional[str] = Field(default=None, description="Unique dialogue line ID")
    speaker: str = Field(default="hero", description="Speaker role: hero, companion, narrator, or character ID")
    speaker_id: Optional[str] = Field(default=None, description="Specific character ID or 'narrator'")
    speaker_name: str = Field(default="", description="Human-readable speaker name")
    character_id: Optional[str] = Field(default=None, description="Alias for speaker_id")
    text: str
    voice_id: str = "en-US-GuyNeural"
    emotion: str = "happy"
    audio_url: Optional[str] = None
    duration_seconds: float = 3.5
    subtitle_words: List[SubtitleWord] = Field(default_factory=list)
    lip_sync_target_id: Optional[str] = Field(default=None, description="Target character ID whose mouth animates, or None for narration")

class MicroAction(BaseModel):
    action_id: str = Field(default="", description="Unique micro-action ID")
    actor_id: str = Field(default="hero", description="Actor performing action ('hero', 'companion', or character ID)")
    actor_name: Optional[str] = Field(default=None, description="Human readable name of the actor")
    action_type: str = Field(
        default="locomotion",
        description="Category: locomotion, prop_manipulation, climbing, interaction, posture, ride"
    )
    action_name: str = Field(default="walk", description="Specific action key (e.g. walk_to_tower, equip_rope, throw_rope, climb_rope, reach_ledge, open_door)")
    description: str = Field(default="", description="Narrative description of this physical action")
    start_time: float = Field(default=0.0, description="Offset in seconds from shot start")
    duration: float = Field(default=2.5, description="Duration in seconds")
    target_object_id: Optional[str] = Field(default=None, description="Target prop or environment entity ID (e.g. prop_climbing_rope, castle_gate_door)")
    target_position: Optional[List[float]] = Field(default=None, description="Target 3D position [X, Y, Z]")
    target_rotation: Optional[List[float]] = Field(default=None, description="Target 3D Euler angles [X, Y, Z]")
    attachment_socket: Optional[str] = Field(default="none", description="Socket: right_hand, left_hand, back, head, saddle, none")
    trajectory_type: Optional[str] = Field(default="linear", description="Trajectory: linear, ballistic, spline_climb, ik_reach, static")
    emotion: str = Field(default="neutral", description="Expression: happy, excited, curious, brave, surprised, fear, angry, sad, neutral")

class ActionPhase(BaseModel):
    phase_id: str = Field(default="", description="Identifier for this action phase")
    actor_id: str = Field(default="hero", description="Actor performing phase (character ID or 'hero'/'companion')")
    action: str = Field(default="walk", description="Specific action key for this phase")
    start_progress: float = Field(default=0.0, ge=0.0, le=1.0, description="Normalized start progress (0.0 to 1.0)")
    end_progress: float = Field(default=1.0, ge=0.0, le=1.0, description="Normalized end progress (0.0 to 1.0)")
    description: Optional[str] = Field(default="", description="Phase action description")

class StagePlacement(BaseModel):
    character_id: str = Field(..., description="ID or key of the character on stage")
    position: List[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0], description="Target 3D position [X, Y, Z]")
    rotation_y: float = Field(default=0.0, description="Orientation angle around Y axis in radians")
    action: str = Field(default="idle", description="Current 3D animation action for this character")
    emotion: str = Field(default="happy", description="Facial expression state for this character")
    holding_prop: Optional[str] = Field(default=None, description="Prop ID or socket attachment if holding something")
    facing_target_id: Optional[str] = Field(default=None, description="Character or object ID this character is looking at")

class CharacterRelationship(BaseModel):
    source_id: str = Field(..., description="Source character name or ID")
    target_id: str = Field(..., description="Target character name or ID")
    relationship_type: str = Field(default="friend", description="Type of relationship: friend, mentor, rival, sibling, advisor, stranger")
    description: str = Field(default="", description="Narrative description of their dynamic")

class CameraChoreography(BaseModel):
    shot_type: str = Field(
        default="medium_tracking",
        description="Shot framing: establishing_wide, medium_tracking, close_up, extreme_close_up, low_angle, high_angle, crane_vertical, orbit_hero, over_shoulder, follow_dolly"
    )
    movement: str = Field(default="dolly_follow", description="Movement: static, pan_tilt, dolly_follow, crane_up, crane_down, orbit")
    target_actor_id: Optional[str] = Field(default="hero", description="Primary actor or object camera tracks")
    start_pos: List[float] = Field(default_factory=lambda: [0.0, 1.6, 5.0])
    end_pos: List[float] = Field(default_factory=lambda: [0.0, 1.8, 4.2])
    look_at_pos: List[float] = Field(default_factory=lambda: [0.0, 1.2, 0.0])
    fov: float = Field(default=45.0)
    focal_length_mm: Optional[float] = Field(default=35.0, description="Optical focal length in mm: 18, 24, 35, 50, 85, 135")
    aperture: Optional[str] = Field(default="f/2.8", description="Aperture f-stop: f/1.4, f/1.8, f/2.8, f/4.0, f/5.6, f/11")
    focus_distance: Optional[float] = Field(default=4.0, description="Focus plane distance in meters")
    auto_focus_target: Optional[str] = Field(default="speaker", description="Auto-focus target: speaker, center, manual")
    dutch_tilt_deg: Optional[float] = Field(default=0.0, description="Dutch angle camera tilt in degrees")
    handheld_shake: Optional[bool] = Field(default=False, description="Simulate organic handheld camera shake")
    camera_tracks: Optional[List[Dict[str, Any]]] = Field(default_factory=list, description="Sub-camera tracks for dynamic multi-cam cuts")

class Shot(BaseModel):
    shot_id: str = Field(default="", description="Unique shot identifier")
    shot_number: int = Field(default=1, description="Sequential shot number within the scene")
    duration_seconds: float = Field(default=3.5, description="Shot duration in seconds")
    camera_shot: str = Field(default="medium", description="Camera framing: wide, medium, close_up, extreme_close_up, low_angle, over_shoulder, dolly, orbit")
    camera_choreography: Optional[CameraChoreography] = Field(default=None, description="Cinematic camera path for this shot")
    description: str = Field(default="", description="Shot visual description")
    active_characters: List[str] = Field(default_factory=list, description="IDs of characters appearing in this shot")
    dialogue_line_ids: List[str] = Field(default_factory=list, description="IDs of dialogue lines delivered in this shot")
    micro_actions: List[MicroAction] = Field(default_factory=list, description="Micro-actions executed within this shot")

class Sequence(BaseModel):
    sequence_id: str = Field(default="", description="Unique sequence identifier")
    sequence_number: int = Field(default=1, description="Sequential sequence number")
    title: str = Field(default="Sequence", description="Sequence title or act name")
    description: Optional[str] = Field(default="", description="Dramatic summary of this sequence")
    scene_indices: List[int] = Field(default_factory=list, description="Indices of scenes belonging to this sequence")

class Scene(BaseModel):
    scene_index: int = Field(..., description="Zero-based or 1-based scene ordering index")
    narration_text: str = Field(..., description="Spoken voiceover script for this scene")
    visual_prompt: str = Field(..., description="Detailed 3D visual description")
    camera_movement: CameraMovementType = Field(default="zoom_in", description="2.5D camera parallax movement")
    character_id: Optional[str] = Field(default=None, description="Primary character ID on stage in this scene")
    companion_character_id: Optional[str] = Field(default=None, description="Co-star / companion character ID in this scene (or None for solo)")
    action: str = Field(default="walk", description="Hero 3D character animation action")
    companion_action: Optional[str] = Field(default=None, description="Companion 3D character animation action (or None for solo)")
    interaction: str = Field(default="walk_and_talk", description="Scenario mode")
    environment: str = Field(default="sunny_park", description="3D background environment preset")
    time_of_day: str = Field(default="morning", description="Lighting mood (morning, sunset, night)")
    weather: str = Field(default="sparkles", description="Particle weather (clear, sparkles, snow, bubbles, confetti, lanterns)")
    scene_prop: Optional[str] = Field(default=None, description="Interactive 3D prop (bed, bench, slide, balcony, lantern, bridge, guardian_temple, rope, door)")
    beat_tag: Optional[str] = Field(default=None, description="Exact scripted visual choreography beat tag")
    visual_cue: Optional[str] = Field(default=None, description="Original visual stage direction for this beat")
    character_emotion: Optional[str] = Field(default=None, description="Optional per-scene facial expression override (happy, excited, curious, brave, surprised, laughing, cool)")
    camera_shot: Optional[str] = Field(default="auto", description="Camera shot preset (auto, wide, medium, closeup, over_shoulder, low_angle)")
    dialogue_lines: List[DialogueLine] = Field(default_factory=list, description="Multi-character back-and-forth dialogue turns")
    duration_seconds: Optional[float] = Field(default=5.0, description="Estimated or actual audio duration")
    image_url: Optional[str] = Field(default=None, description="Path or URL to generated 3D image")
    audio_url: Optional[str] = Field(default=None, description="Path or URL to synthesized narration audio")
    subtitle_words: Optional[List[SubtitleWord]] = Field(default_factory=list, description="Word-level timings")
    micro_actions: List[MicroAction] = Field(default_factory=list, description="Sequential atomic physical actions executed in 3D")
    camera_choreography: Optional[CameraChoreography] = Field(default=None, description="Cinematic camera path & framing for this shot")
    active_characters: List[str] = Field(default_factory=list, description="IDs of characters appearing in this shot")
    target_objects: List[str] = Field(default_factory=list, description="Interactive props required (e.g. rope, sword, door, lantern)")
    stage_placements: List[StagePlacement] = Field(default_factory=list, description="Per-character 3D staging coordinates, poses, and rotations")
    action_phases: List[ActionPhase] = Field(default_factory=list, description="Sequential physical action phases across scene progress (0.0 to 1.0)")
    active_speaker_id: Optional[str] = Field(default=None, description="Current primary speaking character ID or 'narrator'")
    is_locked: Optional[bool] = Field(default=False, description="Flag indicating this scene is locked against automated AI script regeneration")
    shots: List[Shot] = Field(default_factory=list, description="Granular shot breakdown for this scene")

class StoryAnalysisResult(BaseModel):
    title: str = Field(default="Untitled Story", description="Title of the analyzed story")
    theme: str = Field(default="Adventure", description="Core theme or moral of the story")
    genre: str = Field(default="Kids Animation", description="Genre classification")
    summary: str = Field(default="", description="High-level narrative summary")
    characters: List[Character] = Field(default_factory=list, description="All discovered characters with complete 3D rig configs")
    relationships: List[CharacterRelationship] = Field(default_factory=list, description="Discovered relationships between cast members")
    scenes: List[Scene] = Field(default_factory=list, description="Sequenced dramatic scenes with dialogue and staging")
    target_duration: int = Field(default=60, description="Estimated total run duration in seconds")
    ending_text: Optional[str] = Field(default="Crafted with 3D Animated Cartoon Studio", description="Closing title card")
    validation_report: Optional[Dict[str, Any]] = Field(default_factory=dict, description="Pre-render quality validation report")

class ScriptRequest(BaseModel):
    story_prompt: str = Field(..., min_length=3, description="User's story concept or full screenplay script")
    character_id: Optional[str] = Field(default=None, description="Selected character ID")
    character: Optional[Character] = Field(default=None, description="Character object with consistency details")
    companion_character_id: Optional[str] = Field(default=None, description="Optional second co-star character ID")
    companion_character: Optional[Character] = Field(default=None, description="Optional second co-star character object")
    story_characters: Optional[List[Character]] = Field(default=None, description="User-assigned 3D cast models for story characters")
    target_duration: int = Field(default=30, ge=15, le=600, description="Target total video duration in seconds")
    aspect_ratio: AspectRatioType = Field(default="16:9", description="Video format aspect ratio")
    voice_id: str = Field(default="en-US-GuyNeural", description="Voice identifier for Hero")
    companion_voice_id: Optional[str] = Field(default="en-US-AnaNeural", description="Voice identifier for Companion")
    narrator_voice_id: Optional[str] = Field(default=None, description="Optional Voice identifier for Narrator / Magic Tree")
    style_preset: StylePresetType = Field(default="3d_pixar", description="3D art style preset")
    scenario_mode: Optional[str] = Field(default="auto", description="Scenario mode")
    language: Optional[str] = Field(default="en", description="Script & voiceover language (en or ur)")
    script_mode: Literal["ai_story", "custom_script"] = Field(
        default="ai_story",
        description="ai_story generates scenes from idea; custom_script keeps user's exact script & lines and builds matching visuals/cast",
    )
    auto_cast_from_script: bool = Field(
        default=True,
        description="Automatically match or create 3D character models based on speakers & descriptions in the script",
    )
    gemini_api_key: Optional[str] = Field(default=None, description="Optional user-supplied free Gemini API key")

class ScriptResponse(BaseModel):
    title: str
    summary: str
    character: Character
    companion_character: Optional[Character] = None
    story_characters: List[Character] = Field(default_factory=list, description="All cast members appearing across scenes")
    scenes: List[Scene]
    ending_text: Optional[str] = None
    target_duration: int
    aspect_ratio: AspectRatioType
    voice_id: str
    style_preset: StylePresetType

class GenerateImageRequest(BaseModel):
    scene_index: int = 0
    visual_prompt: str
    character_anchor: Optional[str] = None
    character: Optional[Character] = None
    companion_character: Optional[Character] = None
    story_characters: Optional[List[Character]] = None
    scene_characters: Optional[List[Character]] = None
    action: str = "walk"
    environment: str = "sunny_park"
    visual_cue: Optional[str] = None
    beat_tag: Optional[str] = None
    time_of_day: Optional[str] = None
    weather: Optional[str] = None
    gemini_api_key: Optional[str] = None
    aspect_ratio: AspectRatioType = "16:9"
    style_preset: StylePresetType = "3d_pixar"
    seed: Optional[int] = None
    scenery_only: bool = Field(default=False, description="When True, paint a pure environment vista")
    provider: Optional[str] = Field(default=None, description="Specific AI provider to use: pollinations, cloudflare, gemini, leonardo, hf, auto")

class GenerateImageResponse(BaseModel):
    scene_index: int
    image_url: str
    seed: int
    prompt_used: str
    ai_provider: Optional[str] = None

class GenerateAudioRequest(BaseModel):
    scene_index: int = 0
    text: str
    voice_id: str = "en-US-GuyNeural"
    rate: str = "+0%"
    pitch: str = "+0Hz"
    emotion: Optional[str] = "happy"

class GenerateAudioResponse(BaseModel):
    scene_index: int
    audio_url: str
    duration_seconds: float
    subtitle_words: List[SubtitleWord]

class RenderVideoRequest(BaseModel):
    project_title: str = "My 3D Cartoon Masterpiece"
    aspect_ratio: AspectRatioType = "16:9"
    voice_id: str = "en-US-GuyNeural"
    companion_voice_id: Optional[str] = "en-US-AnaNeural"
    narrator_voice_id: Optional[str] = "en-US-ChristopherNeural"
    character: Optional[Character] = None
    companion_character: Optional[Character] = None
    story_characters: Optional[List[Character]] = None
    stage_placements_enabled: bool = True
    scenes: List[Scene] = Field(default_factory=list)
    background_music: str = "pixar_wonder"
    subtitle_style: str = "cartoon_bold"
    include_subtitles: bool = True
    ending_text: Optional[str] = None
    watermark_enabled: bool = True
    watermark_channel_name: str = "Zunivo Studio"
    watermark_handle: str = "@TheZunivoStudio"
    watermark_position: str = "top_right"  # "top_right" or "top_left"
    fps: int = 30
    quality: str = "1080p"
    transitions: str = "crossfade"

class RenderJobStatus(BaseModel):
    job_id: str
    status: Literal["queued", "processing", "completed", "failed"] = "queued"
    progress: int = 0
    current_stage: str = "Initializing studio pipeline..."
    video_url: Optional[str] = None
    thumbnail_url: Optional[str] = None
    error_message: Optional[str] = None
    created_at: str = ""
    duration_seconds: Optional[float] = None
    scenes_count: Optional[int] = None

class FrameTimelineLine(BaseModel):
    dialogue_id: Optional[str] = None
    line_index: int = 0
    speaker: str = "hero"
    speaker_id: Optional[str] = None
    speaker_name: str = ""
    character_id: Optional[str] = None
    lip_sync_target_id: Optional[str] = None
    text: str = ""
    audio_url: Optional[str] = None
    subtitle_words: List[SubtitleWord] = Field(default_factory=list)
    start_frame: int = 0
    frames: int = 0

class FrameTimelineScene(BaseModel):
    scene_index: int = 0
    start_frame: int = 0
    total_frames: int = 0
    duration_seconds: float = 0.0
    lines: List[FrameTimelineLine] = Field(default_factory=list)

class FrameRenderSession(BaseModel):
    job_id: str
    fps: int = 24
    intro_frames: int = 0
    outro_frames: int = 0
    total_frames: int = 0
    scenes_timeline: List[FrameTimelineScene] = Field(default_factory=list)

class StartFrameRenderRequest(BaseModel):
    render_config: RenderVideoRequest
    fps: int = 24
    intro_seconds: float = 2.4
    outro_seconds: float = 2.8
    export_profile: Optional["VideoCodecProfile"] = None

class UploadFrameChunkRequest(BaseModel):
    job_id: str
    start_index: int
    frames: List[str]

class FinishFrameRenderRequest(BaseModel):
    job_id: str
    background_music: Optional[str] = None
    export_profile: Optional["VideoCodecProfile"] = None
    audio_channel_gains: Optional[Dict[str, float]] = None

class StudioSettingsRequest(BaseModel):
    preferred_provider: Optional[str] = "pollinations"
    gemini_api_key: Optional[str] = None
    cloudflare_account_id: Optional[str] = None
    cloudflare_api_token: Optional[str] = None
    leonardo_api_key: Optional[str] = None
    pollinations_api_key: Optional[str] = None
    hf_token: Optional[str] = None
    video_fps: Optional[int] = 30
    video_quality: Optional[str] = "1080p"
    watermark_enabled: Optional[bool] = True
    watermark_channel_name: Optional[str] = "Zunivo Studio"
    watermark_handle: Optional[str] = "@TheZunivoStudio"
    watermark_position: Optional[str] = "top_right"

class TestProviderRequest(BaseModel):
    provider: str
    api_key: Optional[str] = None
    account_id: Optional[str] = None
    api_token: Optional[str] = None

class BranchChoice(BaseModel):
    id: str = Field(default="choice_1")
    title: str = Field(..., description="Short catchy choice title")
    description: str = Field(..., description="Narrative outcome of selecting this choice")
    action: Optional[str] = Field(default="explore", description="Suggested character action")
    environment: Optional[str] = Field(default="enchanted_forest", description="Suggested environment preset")

class BranchChoicesRequest(BaseModel):
    story_summary: str = Field(default="", description="Summary of current narrative")
    last_scene_text: str = Field(default="", description="Script text of the current climax scene")
    language: str = Field(default="en", description="Story language")
    gemini_api_key: Optional[str] = None

class BranchChoicesResponse(BaseModel):
    choices: List[BranchChoice]

class TranslateDubRequest(BaseModel):
    scenes: List[Scene]
    characters: List[Character] = Field(default_factory=list)
    target_language: str = Field(default="ur", description="Target ISO code: ur, en, hi, es")
    gemini_api_key: Optional[str] = None

class TranslateDubResponse(BaseModel):
    scenes: List[Scene]
    target_language: str

class ProjectMetadata(BaseModel):
    project_id: str = Field(default="", description="Unique project ID")
    title: str = Field(default="Untitled 3D Movie", description="Project title")
    description: Optional[str] = Field(default="", description="Project logline or description")
    scenes_count: int = Field(default=0, description="Total scene count")
    total_duration: float = Field(default=0.0, description="Total duration in seconds")
    aspect_ratio: AspectRatioType = Field(default="16:9", description="Aspect ratio")
    style_preset: StylePresetType = Field(default="3d_pixar", description="3D art style")
    language: str = Field(default="en", description="Language mode: en or ur")
    thumbnail_url: Optional[str] = Field(default=None, description="Project thumbnail image URL")
    created_at: str = Field(default="", description="Creation timestamp")
    updated_at: str = Field(default="", description="Last modified timestamp")

class Project(BaseModel):
    project_id: str = Field(default="", description="Unique project ID")
    metadata: ProjectMetadata = Field(default_factory=ProjectMetadata, description="Project metadata summary")
    story_prompt: str = Field(default="", description="Original story prompt or screenplay")
    character_cast: List[Character] = Field(default_factory=list, description="Assigned cast of 3D characters")
    scenes: List[Scene] = Field(default_factory=list, description="Sequenced 3D scenes")
    sequences: List[Sequence] = Field(default_factory=list, description="Optional act/sequence groupings")
    settings: Dict[str, Any] = Field(default_factory=dict, description="Project-specific director settings")

AssetCategoryType = Literal["character", "prop", "environment", "audio", "texture"]

class AssetItem(BaseModel):
    asset_id: str = Field(default="", description="Unique asset identifier")
    name: str = Field(default="", description="Display name of the asset")
    category: AssetCategoryType = Field(default="character", description="Asset category")
    file_path: str = Field(default="", description="Relative or absolute path / URL to asset file")
    file_size: int = Field(default=0, description="Size in bytes")
    format: str = Field(default="", description="File extension/format: glb, vrm, mp3, wav, png, etc.")
    tags: List[str] = Field(default_factory=list, description="Search and filter tags")
    thumbnail_url: Optional[str] = Field(default=None, description="Optional preview thumbnail URL")
    dependencies: List[str] = Field(default_factory=list, description="IDs of scenes, projects, or characters referencing this asset")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Asset specific properties like poly count, duration, etc.")
    created_at: str = Field(default="", description="Creation timestamp")
    updated_at: str = Field(default="", description="Last update timestamp")

class AssetUploadResponse(BaseModel):
    success: bool
    asset: Optional[AssetItem] = None
    message: str = ""

class AssetListResponse(BaseModel):
    assets: List[AssetItem] = Field(default_factory=list)
    total: int = 0

class ProjectBundle(BaseModel):
    version: str = Field(default="2.0", description="Export schema version")
    project: Project
    exported_at: str = Field(default="", description="Export timestamp")
    client_version: Optional[str] = "1.0.0"

class AIDirectActionRequest(BaseModel):
    prompt: str = Field(..., description="Natural language directing instruction")
    scenes: List[Scene] = Field(default_factory=list, description="Current storyboard scenes")
    characters: List[Character] = Field(default_factory=list, description="Active cast of characters")
    gemini_api_key: Optional[str] = None

class AIDirectActionResponse(BaseModel):
    summary: str = Field(..., description="Human-readable summary of what the AI Director modified")
    modified_scenes: List[Scene] = Field(default_factory=list, description="Updated scenes with changes applied")
    changes_applied: List[str] = Field(default_factory=list, description="List of discrete modifications made")
    confidence: float = Field(default=0.95, description="Confidence score between 0.0 and 1.0")

class QAIssue(BaseModel):
    id: str
    severity: Literal["high", "medium", "info"] = "medium"
    category: Literal["story", "spatial", "audio", "camera"] = "story"
    message: str
    scene_index: Optional[int] = None
    auto_fixable: bool = True

class QAValidateRequest(BaseModel):
    scenes: List[Scene] = Field(default_factory=list)
    characters: List[Character] = Field(default_factory=list)

class QAValidateResponse(BaseModel):
    overall_score: int = Field(default=100, description="Quality health score 0 to 100")
    passed: bool = Field(default=True, description="Whether project passes production thresholds")
    issues: List[QAIssue] = Field(default_factory=list, description="Audited issues list")
    category_scores: Dict[str, int] = Field(default_factory=dict, description="Per-discipline scores")

class QARepairResponse(BaseModel):
    repaired_scenes: List[Scene] = Field(default_factory=list)
    repairs_applied: List[str] = Field(default_factory=list)
    new_score: int = 100

# =========================================================================
# REAL-TIME MULTI-USER COLLABORATION & PRESENCE (PHASE 1)
# =========================================================================

CollaboratorRole = Literal["director", "animator", "audio", "viewer"]

class Collaborator(BaseModel):
    user_id: str = Field(..., description="Unique client session identifier")
    name: str = Field(default="Creator", description="Display name of the collaborator")
    avatar_color: str = Field(default="#4F46E5", description="Hex color for avatar badge")
    role: CollaboratorRole = Field(default="animator", description="Collaborator studio role")
    is_idle: bool = Field(default=False, description="Whether user is currently idle")
    connected_at: str = Field(default="", description="ISO timestamp of connection")
    last_active: str = Field(default="", description="ISO timestamp of last activity")

class SceneLock(BaseModel):
    scene_index: int = Field(..., description="Index of locked scene")
    user_id: str = Field(..., description="ID of collaborator holding the lock")
    user_name: str = Field(default="", description="Name of collaborator holding lock")
    avatar_color: str = Field(default="#4F46E5", description="Avatar color of lock holder")
    locked_at: str = Field(default="", description="ISO timestamp when lock was acquired")
    expires_at: str = Field(default="", description="ISO timestamp when lock automatically expires")

class ReviewComment(BaseModel):
    comment_id: str = Field(..., description="Unique comment identifier")
    scene_index: Optional[int] = Field(default=None, description="Optional target scene index")
    user_id: str = Field(..., description="Author user ID")
    user_name: str = Field(..., description="Author display name")
    role: str = Field(default="director", description="Role of the commenter")
    text: str = Field(..., description="Comment content")
    approval_status: Optional[Literal["draft", "in_review", "approved"]] = Field(
        default=None, description="Optional scene approval status flag"
    )
    created_at: str = Field(default="", description="Creation timestamp")

class CollaborationMessage(BaseModel):
    type: str = Field(..., description="Message event type")
    payload: Dict[str, Any] = Field(default_factory=dict, description="Event payload data")
    sender_id: Optional[str] = Field(default=None, description="Client ID of sender")
    timestamp: str = Field(default="", description="Event timestamp")

class CollaborationRoomState(BaseModel):
    project_id: str = Field(..., description="Active project ID")
    collaborators: List[Collaborator] = Field(default_factory=list)
    locks: List[SceneLock] = Field(default_factory=list)
    comments: List[ReviewComment] = Field(default_factory=list)

# ---------------------------------------------------------------------------
# PHASE 4: DISTRIBUTED CLOUD RENDER FARM & CLOUD STORAGE SCHEMAS
# ---------------------------------------------------------------------------

WorkerPodStatus = Literal["idle", "busy", "offline"]
JobPriority = Literal["high", "normal", "batch"]
FarmJobStatus = Literal["queued", "rendering", "completed", "failed", "cancelled"]
StorageProvider = Literal["s3", "cloudflare_r2", "minio", "local"]

class WorkerPod(BaseModel):
    id: str = Field(..., description="Unique worker pod identifier")
    name: str = Field(..., description="Worker display name")
    region: str = Field(default="us-east-1", description="Worker cloud compute region")
    status: WorkerPodStatus = Field(default="idle", description="Operational state")
    gpu_device: str = Field(default="NVIDIA A10G (24GB)", description="Hardware GPU accelerator")
    cpu_usage_pct: float = Field(default=12.5, description="Current CPU utilization percentage")
    memory_usage_mb: float = Field(default=2400.0, description="Allocated VRAM and system memory in MB")
    active_job_id: Optional[str] = Field(default=None, description="Active job ID currently being processed")
    completed_jobs: int = Field(default=0, description="Total jobs completed by this pod")
    render_fps: float = 0.0
    last_heartbeat: str = Field(default="", description="ISO timestamp of last worker heartbeat")

class RenderFarmJob(BaseModel):
    job_id: str = Field(..., description="Unique cluster render job ID")
    project_title: str = Field(default="Untitled Production", description="Project screenplay title")
    priority: JobPriority = Field(default="normal", description="Task queue priority")
    status: FarmJobStatus = Field(default="queued", description="Cluster processing status")
    progress_pct: float = 0.0
    current_frame: int = 0
    total_frames: int = 0
    assigned_worker_id: Optional[str] = None
    created_at: str = Field(default="", description="Submission timestamp")
    eta_seconds: float = 0.0
    video_url: Optional[str] = None

class DispatchRenderFarmRequest(BaseModel):
    project_id: Optional[str] = None
    project_title: str = "Animated Feature"
    priority: JobPriority = "normal"
    scenes: List[Dict[str, Any]] = Field(default_factory=list)
    resolution: str = "1080p"
    fps: int = 30
    quality: str = "broadcast"

class CloudStorageConfig(BaseModel):
    provider: StorageProvider = Field(default="local", description="Object storage provider")
    bucket_name: str = Field(default="anima3d-production-bucket", description="Target bucket name")
    region: str = Field(default="us-east-1", description="Cloud bucket region")
    endpoint_url: Optional[str] = Field(default="", description="Custom S3/R2/MinIO endpoint URL")
    access_key_id: Optional[str] = Field(default="", description="Access Key ID")
    secret_access_key: Optional[str] = Field(default="", description="Secret Access Key")
    is_active: bool = True

class StorageTestRequest(BaseModel):
    provider: StorageProvider = "local"
    bucket_name: str = "anima3d-production-bucket"
    region: str = "us-east-1"
    endpoint_url: Optional[str] = ""
    access_key_id: Optional[str] = ""
    secret_access_key: Optional[str] = ""

class StorageTestResponse(BaseModel):
    success: bool
    provider: str
    bucket: str
    latency_ms: float
    message: str

class ProjectSyncRequest(BaseModel):
    project_id: str
    include_renders: bool = True
    include_audio: bool = True

class ProjectSyncResponse(BaseModel):
    success: bool
    project_id: str
    provider: str
    bucket: str
    synced_files: int
    total_bytes: int
    cloud_url: str
    timestamp: str

# -------------------------------------------------------------
# Module 19, 20, 21, 22: Advanced Rigging, Mocap & Animation Schemas
# -------------------------------------------------------------

ArmatureType = Literal["humanoid", "quadruped", "avian", "creature", "custom"]
AnimationCategory = Literal["locomotion", "action", "acting", "dance", "combat", "idle"]

class BoneNode(BaseModel):
    name: str = Field(..., description="Unique bone name in hierarchy")
    parent: Optional[str] = Field(default=None, description="Parent bone name or None for root")
    head: List[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0], description="Local head position [X, Y, Z]")
    tail: List[float] = Field(default_factory=lambda: [0.0, 1.0, 0.0], description="Local tail position [X, Y, Z]")
    rotation: List[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0, 1.0], description="Quaternion [X, Y, Z, W]")
    ik_constraint: Optional[str] = Field(default=None, description="IK constraint solver: two_bone_ik, look_at, foot_ground")

class SkeletalHierarchy(BaseModel):
    armature_type: ArmatureType = Field(default="humanoid", description="Skeleton template type")
    root_bone: str = Field(default="Hips", description="Root bone identifier")
    bones: List[BoneNode] = Field(default_factory=list, description="Ordered skeletal bones")
    symmetry_axis: str = Field(default="X", description="Mirror symmetry axis for validation")

class SkinWeightBuffer(BaseModel):
    vertex_count: int = Field(default=0, description="Total mesh vertices")
    bone_indices: List[List[int]] = Field(default_factory=list, description="Top 4 influencing bone indices per vertex")
    bone_weights: List[List[float]] = Field(default_factory=list, description="Normalized weights corresponding to bone indices")

class AutoRigRequest(BaseModel):
    character_id: str = Field(..., description="Character identifier")
    model_url: Optional[str] = Field(default=None, description="Path or URL to 3D model (GLB/GLTF/VRM)")
    species: str = Field(default="human", description="Biological species: human, lion, rabbit, bird, etc.")
    armature_type: ArmatureType = Field(default="humanoid", description="Target armature template")
    generate_weights: bool = Field(default=True, description="Automatically calculate normalized skin weights")

class AutoRigResponse(BaseModel):
    success: bool
    character_id: str
    armature_type: ArmatureType
    skeleton: SkeletalHierarchy
    vertex_count: int
    bone_count: int
    has_skin_weights: bool = True
    warnings: List[str] = Field(default_factory=list)

class RetargetProfile(BaseModel):
    profile_id: str = Field(..., description="Unique retarget profile ID")
    source_type: Literal["mixamo", "bvh", "vrm", "custom"] = Field(default="mixamo")
    target_armature_type: ArmatureType = Field(default="humanoid")
    bone_map: Dict[str, str] = Field(default_factory=dict, description="Source bone name to target bone name map")
    preserve_root_motion: bool = Field(default=True, description="Extract and apply root motion")
    foot_locking: bool = Field(default=True, description="Ground raycast foot contact locking")

class AnimationClipMeta(BaseModel):
    clip_id: str = Field(..., description="Unique animation clip identifier")
    name: str = Field(..., description="Display name of clip")
    category: AnimationCategory = Field(default="locomotion")
    duration_seconds: float = Field(default=2.0)
    loop: bool = Field(default=True)
    species: str = Field(default="human")
    keyframe_count: int = Field(default=60)
    tracks: List[str] = Field(default_factory=list, description="Target bone tracks animated in clip")

class FacialExpressionConfig(BaseModel):
    emotion: str = Field(default="happy", description="Emotion: happy, sad, angry, surprised, crying, laughing")
    intensity: float = Field(default=1.0, ge=0.0, le=1.0)
    eyebrow_elevation: float = Field(default=0.0, ge=-1.0, le=1.0)
    eye_squint: float = Field(default=0.0, ge=0.0, le=1.0)
    mouth_tension: float = Field(default=0.0, ge=0.0, le=1.0)
    viseme_aperture: float = Field(default=0.5, ge=0.0, le=1.0)

# -------------------------------------------------------------
# Module 34: AI Visual Consistency & Continuity Validator
# -------------------------------------------------------------

class ContinuityIssue(BaseModel):
    issue_id: str
    severity: Literal["low", "medium", "high", "critical"] = "medium"
    category: Literal["character_appearance", "outfit_accessory", "scale_consistency", "environment_match", "prop_continuity", "spatial_teleport"]
    scene_a: int
    scene_b: int
    entity_id: str
    message: str
    suggested_fix: str

class ContinuityReport(BaseModel):
    project_id: str = "default_project"
    passed: bool
    consistency_score: int
    total_scenes_checked: int
    issues: List[ContinuityIssue] = Field(default_factory=list)
    verified_at: str = ""

# -------------------------------------------------------------
# Module 33: Automated Production Pipeline & Scene Orchestrator
# -------------------------------------------------------------

PipelineStageStatus = Literal["pending", "running", "completed", "failed"]

class PipelineStage(BaseModel):
    stage_id: str
    name: str
    status: PipelineStageStatus = "pending"
    progress_pct: float = 0.0
    details: str = ""
    error_message: Optional[str] = None
    started_at: Optional[str] = None
    completed_at: Optional[str] = None

class ProductionPipelineRun(BaseModel):
    pipeline_id: str
    project_title: str
    status: Literal["running", "completed", "failed", "paused"] = "running"
    overall_progress: float = 0.0
    current_stage_id: str = "story_analysis"
    stages: List[PipelineStage] = Field(default_factory=list)
    scenes_generated: int = 0
    audio_stems_generated: int = 0
    created_at: str = ""
    completed_at: Optional[str] = None
    render_job_id: Optional[str] = None
    result_payload: Optional[Dict[str, Any]] = None

class OrchestrateProductionRequest(BaseModel):
    project_title: str = "Automated Animated Production"
    story_script: str
    style_preset: str = "3d_pixar"
    aspect_ratio: str = "16:9"
    auto_render: bool = False

# -------------------------------------------------------------
# Module 23, 24, 27, 28: Physics, Terrain, Rendering & Color
# -------------------------------------------------------------

class RigidBodyConfig(BaseModel):
    id: str
    mass: float = 1.0
    restitution: float = 0.6
    friction: float = 0.5
    collider_type: Literal["box", "sphere", "plane", "capsule"] = "box"
    dimensions: List[float] = Field(default_factory=lambda: [1.0, 1.0, 1.0])
    position: List[float] = Field(default_factory=lambda: [0.0, 1.0, 0.0])
    rotation: List[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0, 1.0])
    velocity: List[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    angular_velocity: List[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])

class JiggleChainConfig(BaseModel):
    id: str
    target_bone_or_mesh: str
    chain_type: Literal["hair", "tail", "ears", "cape"] = "hair"
    node_count: int = 4
    segment_length: float = 0.25
    stiffness: float = 0.4
    damping: float = 0.85
    gravity_scale: float = 0.5
    wind_influence: float = 0.3

class PhysicsSimConfig(BaseModel):
    gravity: List[float] = Field(default_factory=lambda: [0.0, -9.81, 0.0])
    fixed_time_step: float = 1.0 / 60.0
    sub_steps: int = 2
    ground_y: float = 0.0
    props: List[RigidBodyConfig] = Field(default_factory=list)
    jiggle_chains: List[JiggleChainConfig] = Field(default_factory=list)

class BakedKeyframe(BaseModel):
    time: float
    position: List[float]
    rotation: List[float]

class BakedTrack(BaseModel):
    target_id: str
    keyframes: List[BakedKeyframe] = Field(default_factory=list)

class PhysicsBakeResult(BaseModel):
    duration_seconds: float
    fps: int
    total_frames: int
    tracks: List[BakedTrack] = Field(default_factory=list)

BiomeType = Literal["meadow_green", "alpine_snow", "desert_dunes", "cyber_grid", "autumn_forest", "rocky_canyon"]

class VegetationScatterConfig(BaseModel):
    density: float = 0.5
    tree_ratio: float = 0.4
    rock_ratio: float = 0.3
    flower_ratio: float = 0.3
    seed: int = 42

class TerrainConfig(BaseModel):
    seed: int = 1337
    width: float = 100.0
    depth: float = 100.0
    resolution: int = 64
    max_height: float = 12.0
    octaves: int = 4
    roughness: float = 0.5
    amplitude: float = 1.0
    biome: BiomeType = "meadow_green"
    water_enabled: bool = True
    water_level: float = 0.8
    time_of_day: float = 14.0
    sun_intensity: float = 1.5
    fog_density: float = 0.008
    sky_preset: str = "sunny_clear"
    vegetation: VegetationScatterConfig = Field(default_factory=VegetationScatterConfig)

class RenderPipelineConfig(BaseModel):
    profile_name: str = "cinematic_hdr"
    shadow_map_resolution: int = 2048
    soft_shadows: bool = True
    shadow_bias: float = -0.0001
    ssao_enabled: bool = True
    ssao_radius: float = 0.5
    ssao_kernel_size: int = 16
    ssr_enabled: bool = False
    bloom_enabled: bool = True
    bloom_strength: float = 0.3
    bloom_threshold: float = 0.85
    tone_mapping: Literal["ACESFilmic", "Cineon", "Reinhard", "AgX", "Linear"] = "ACESFilmic"
    anti_aliasing: Literal["FXAA", "SMAA", "TAA_1x", "TAA_2x"] = "SMAA"
    hdr_exposure: float = 1.0

class ColorProfileConfig(BaseModel):
    color_space: Literal["sRGB", "ACEScg", "Rec709", "DCI-P3"] = "ACEScg"
    exposure_ev: float = 0.0
    contrast: float = 1.0
    saturation: float = 1.0
    temperature: float = 0.0
    tint: float = 0.0
    lut_name: Optional[str] = None
    lut_cube_data: Optional[str] = None

# -------------------------------------------------------------
# Module 29, 30, 31: Audio Mastering, Voice Identity & Foley
# -------------------------------------------------------------

class CharacterVoiceProfile(BaseModel):
    character_id: str
    voice_id: str = "en-US-GuyNeural"
    pitch_offset: str = "+0Hz"
    rate_offset: str = "+0%"
    emotion_intensity: float = 1.0
    timbre_descriptor: str = "balanced"
    pronunciation_lexicon: Dict[str, str] = Field(default_factory=dict)

class ParametricEQBand(BaseModel):
    band_type: Literal["low_shelf", "peaking", "high_shelf", "low_pass", "high_pass"] = "peaking"
    frequency: float = 1000.0
    gain_db: float = 0.0
    q: float = 1.0

class AudioMasteringConfig(BaseModel):
    eq_bands: List[ParametricEQBand] = Field(default_factory=list)
    compressor_threshold_db: float = -18.0
    compressor_ratio: float = 3.0
    compressor_attack_ms: float = 10.0
    compressor_release_ms: float = 100.0
    limiter_ceiling_db: float = -0.5
    stereo_width: float = 1.0
    target_lufs: float = -14.0 # -14 for YouTube/Streaming, -24 for Broadcast EBU R128
    normalize: bool = True

class FoleyAudioCue(BaseModel):
    cue_id: str
    scene_index: int
    time_offset: float
    cue_type: Literal["footstep", "action_sfx", "ambient_loop", "impact"]
    surface: Optional[str] = "grass"
    sound_key: str
    volume: float = 0.8

# -------------------------------------------------------------
# Module 32: Advanced Video Export & Multi-Codec Management
# -------------------------------------------------------------

VideoCodecType = Literal["h264", "hevc", "vp9", "av1", "prores422"]
VideoContainerType = Literal["mp4", "webm", "mov"]
VideoResolutionType = Literal["720p", "1080p", "1440p", "4k"]

class VideoCodecProfile(BaseModel):
    codec: VideoCodecType = "h264"
    container: VideoContainerType = "mp4"
    resolution: VideoResolutionType = "1080p"
    fps: int = 30
    bitrate_mode: Literal["cbr", "vbr"] = "vbr"
    video_bitrate_mbps: float = 8.0
    crf: int = 18
    audio_codec: Literal["aac", "opus", "pcm"] = "aac"
    audio_bitrate_kbps: int = 192
    hardware_accel: bool = False

class VideoStreamVerification(BaseModel):
    is_valid: bool
    format_name: str
    codec_name: str
    width: int
    height: int
    duration_seconds: float
    frame_count: int
    sha256_checksum: str
    error_message: Optional[str] = None

# -------------------------------------------------------------
# Module 36, 37: Asset Pipeline Optimization & Performance
# -------------------------------------------------------------

class AssetValidationReport(BaseModel):
    asset_id: str
    file_path: str
    sha256: str
    is_duplicate: bool = False
    duplicate_of: Optional[str] = None
    triangle_count: int = 0
    vertex_count: int = 0
    texture_count: int = 0
    missing_textures: List[str] = Field(default_factory=list)
    has_unsupported_materials: bool = False
    lod_levels_available: List[int] = Field(default_factory=list)

class PerformanceTelemetry(BaseModel):
    fps: float
    frame_time_ms: float
    draw_calls: int
    triangle_count: int
    geometry_count: int
    texture_count: int
    complexity_tier: Literal["optimal", "balanced", "heavy", "critical"] = "optimal"
    recommendations: List[str] = Field(default_factory=list)

# -------------------------------------------------------------
# Module 35, 38, 39: Version Control, Security & Distributed Queue
# -------------------------------------------------------------

class ProjectSnapshot(BaseModel):
    snapshot_id: str
    project_id: str
    tag: str
    description: str = ""
    created_at: str
    scenes_count: int
    data_json: str

class SceneDiffResult(BaseModel):
    scene_index: int
    has_changes: bool
    changed_fields: List[str] = Field(default_factory=list)
    details: Dict[str, Any] = Field(default_factory=dict)

UserRoleType = Literal["Owner", "Director", "Animator", "Viewer"]

class AuditLogEntry(BaseModel):
    log_id: str
    timestamp: str
    user_id: str
    user_role: UserRoleType = "Director"
    action: str
    resource_type: str
    resource_id: str
    ip_address: str = "127.0.0.1"
    status: Literal["success", "denied", "error"] = "success"

class DistributedTask(BaseModel):
    task_id: str
    idempotent_key: str
    task_type: str
    payload: Dict[str, Any] = Field(default_factory=dict)
    status: Literal["queued", "running", "completed", "failed"] = "queued"
    assigned_worker_id: Optional[str] = None
    created_at: str
    updated_at: str
    retry_count: int = 0

# ---------------------------------------------------------------------------
# MODULE 42: PRODUCTION ANALYTICS & COST MANAGEMENT
# ---------------------------------------------------------------------------

class SceneCostItem(BaseModel):
    scene_index: int
    duration_seconds: float = 0.0
    render_time_seconds: float = 0.0
    ai_tokens_used: int = 0
    estimated_cost_usd: float = 0.0

class AnalyticsMetricSummary(BaseModel):
    project_id: str
    total_render_duration_seconds: float = 0.0
    gpu_compute_hours: float = 0.0
    cpu_compute_hours: float = 0.0
    total_ai_tokens: int = 0
    estimated_cost_usd: float = 0.0
    cost_per_animation_minute: float = 0.0
    budget_limit_usd: float = 50.0
    is_budget_exceeded: bool = False
    scene_cost_breakdown: List[SceneCostItem] = Field(default_factory=list)

# ---------------------------------------------------------------------------
# MODULE 41: ACCESSIBILITY & SUBTITLE STUDIO SCHEMAS
# ---------------------------------------------------------------------------

class SubtitleExportResponse(BaseModel):
    format: str = "srt"
    content: str
    track_count: int = 0
    language: str = "en"

StartFrameRenderRequest.model_rebuild()
FinishFrameRenderRequest.model_rebuild()









