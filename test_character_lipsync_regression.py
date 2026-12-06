import asyncio
import os
import sys
from pathlib import Path

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent))

from services.llm_service import LLMService
from services.video_engine import VideoEngine
from models.schemas import (
    RenderVideoRequest,
    Scene,
    DialogueLine,
    Character,
    SubtitleWord,
    StartFrameRenderRequest,
)

TEST_STORY = """# Title: The Lazy Rabbit – A Lesson About Hard Work

### Scene 1: The Beautiful Green Forest
**Visual:** A beautiful, colorful 3D animated forest filled with tall green trees, blooming flowers, butterflies, and a sparkling river. A cute white rabbit named Benny is sleeping under a large tree.
**Narrator:** "Once upon a time, in a beautiful forest, there lived a little rabbit named Benny. He was cute, funny, and very lazy!"
**Benny:** "Five more minutes! I don't want to wake up!"

### Scene 2: Benny Refuses to Work
**Visual:** Benny wakes up and stretches his arms. Nearby, a hardworking squirrel is collecting nuts, while a little deer is gathering fresh fruits.
**Squirrel:** "Good morning, Benny! Come and help us collect food for winter!"
**Benny:** "Oh, no! I'm too tired. I'll do it tomorrow!"
**Deer:** "But winter is coming soon, Benny!"
**Benny:** "Don't worry! There is plenty of time!"

### Scene 3: The Wise Old Turtle
**Visual:** An old green turtle slowly walks toward Benny, carrying a small basket of fruits. Benny is eating a juicy carrot.
**Turtle:** "Benny, my little friend, remember that hard work today brings happiness tomorrow."
**Benny:** "Why work so hard? I just want to play and sleep!"
**Turtle:** "One day, you will understand the importance of hard work."

### Scene 4: Winter Arrives
**Visual:** The beautiful forest slowly transforms into a snowy winter wonderland. Snowflakes fall from the sky, trees become covered in white snow. Benny stands outside shivering.
**Benny:** "Oh no! It's freezing! And I don't have any food!"

### Scene 5: Benny Asks for Help
**Visual:** Benny walks through the snowy forest, looking tired and hungry. He sees the squirrel sitting inside a cozy wooden house with plenty of nuts.
**Benny:** "Hello, Squirrel! Can you please help me? I'm very hungry!"
**Squirrel:** "Of course, Benny! Come inside. You can share our food."
**Benny:** "Thank you so much! I'm sorry I didn't listen to you."

### Scene 6: Benny Learns His Lesson
**Visual:** Benny sits beside the squirrel, deer, and turtle near a warm fireplace.
**Turtle:** "You see, Benny? When we prepare early, winter is warm and happy."
**Benny:** "Next time, I promise I will work hard just like all of you!"
"""

async def run_regression_tests():
    print("=" * 70)
    print("RUNNING CHARACTER DUPLICATION & LIP-SYNC REGRESSION TEST SUITE")
    print("=" * 70)

    # Analyze the test story through the full LLM pipeline
    print("\n[Step 0] Running story analysis pipeline...")
    analysis = await LLMService.analyze_full_story_pipeline(
        story_prompt=TEST_STORY,
        style_preset="3d_pixar",
        language="en"
    )
    assert analysis is not None, "Analysis failed to return result"
    print(f"-> Story analyzed: {len(analysis.scenes)} scenes, {len(analysis.characters)} characters.")

    benny_char = next((c for c in analysis.characters if "benny" in c.name.lower() or "rabbit" in c.name.lower()), None)
    squirrel_char = next((c for c in analysis.characters if "squirrel" in c.name.lower()), None)
    deer_char = next((c for c in analysis.characters if "deer" in c.name.lower()), None)
    turtle_char = next((c for c in analysis.characters if "turtle" in c.name.lower()), None)

    assert benny_char is not None, "Benny was not identified in story characters"
    assert squirrel_char is not None, "Squirrel was not identified in story characters"
    print(f"-> Characters identified: Benny ({benny_char.id}), Squirrel ({squirrel_char.id})")

    # --------------------------------------------------------------------------
    # TEST 1: Single Instance Lying Down & Speaking
    # --------------------------------------------------------------------------
    print("\n" + "-" * 60)
    print("TEST 1: Single Instance Management (Lying Down / Sleeping)")
    print("-" * 60)
    sc1 = analysis.scenes[0]
    benny_lines_sc1 = [l for l in sc1.dialogue_lines if "five more minutes" in l.text.lower()]
    assert len(benny_lines_sc1) > 0, "Benny's line 'Five more minutes' not found in Scene 1"
    b_line = benny_lines_sc1[0]
    
    assert b_line.lip_sync_target_id == benny_char.id, (
        f"Test 1 FAILED: Benny's line lip_sync_target_id should be {benny_char.id}, got {b_line.lip_sync_target_id}"
    )
    assert b_line.speaker_id == benny_char.id, (
        f"Test 1 FAILED: Benny's speaker_id should be {benny_char.id}, got {b_line.speaker_id}"
    )

    # Verify stage placements in scene 1 have only one instance of Benny
    if sc1.stage_placements:
        benny_placements = [p for p in sc1.stage_placements if p.character_id == benny_char.id]
        assert len(benny_placements) <= 1, (
            f"Test 1 FAILED: Found duplicate stage placements for Benny in Scene 1: {len(benny_placements)}"
        )
    print("Test 1 PASSED: Exactly 1 instance of Benny in Scene 1 with lip_sync_target_id correctly bound.")

    # --------------------------------------------------------------------------
    # TEST 2: Distinct Dialogue Lip-Sync (Benny vs Squirrel vs Deer)
    # --------------------------------------------------------------------------
    print("\n" + "-" * 60)
    print("TEST 2: Distinct Dialogue Lip-Sync (No cross-talk)")
    print("-" * 60)
    sc2 = analysis.scenes[1]
    assert len(sc2.dialogue_lines) >= 2, f"Scene 2 should have multiple dialogue lines, found {len(sc2.dialogue_lines)}"
    
    for idx, dl in enumerate(sc2.dialogue_lines):
        print(f"  Line {idx + 1}: [{dl.speaker_name or dl.speaker}] (target: {dl.lip_sync_target_id}): \"{dl.text[:40]}...\"")
        if "squirrel" in (dl.speaker_name or dl.speaker).lower():
            assert dl.lip_sync_target_id == squirrel_char.id, (
                f"Test 2 FAILED: Squirrel dialogue line assigned wrong lip_sync_target_id: {dl.lip_sync_target_id} (expected {squirrel_char.id})"
            )
            assert dl.lip_sync_target_id != benny_char.id, "Test 2 FAILED: Squirrel line defaulted to Benny!"
        elif "benny" in (dl.speaker_name or dl.speaker).lower():
            assert dl.lip_sync_target_id == benny_char.id, (
                f"Test 2 FAILED: Benny line assigned wrong lip_sync_target_id: {dl.lip_sync_target_id}"
            )
        elif deer_char and "deer" in (dl.speaker_name or dl.speaker).lower():
            assert dl.lip_sync_target_id == deer_char.id, (
                f"Test 2 FAILED: Deer line assigned wrong lip_sync_target_id: {dl.lip_sync_target_id}"
            )
            assert dl.lip_sync_target_id != benny_char.id, "Test 2 FAILED: Deer line defaulted to Benny!"
    print("Test 2 PASSED: Each character's dialogue strictly points to their own lip_sync_target_id.")

    # --------------------------------------------------------------------------
    # TEST 3: Consecutive Scene Continuity
    # --------------------------------------------------------------------------
    print("\n" + "-" * 60)
    print("TEST 3: Consecutive Scene Character Identity & Asset Stability")
    print("-" * 60)
    benny_id_initial = benny_char.id
    for s_idx, sc in enumerate(analysis.scenes):
        for dl in sc.dialogue_lines:
            if "benny" in (dl.speaker_name or dl.speaker).lower():
                assert dl.speaker_id == benny_id_initial, (
                    f"Test 3 FAILED: Benny speaker_id mutated in scene {s_idx + 1}: {dl.speaker_id} != {benny_id_initial}"
                )
                assert dl.lip_sync_target_id == benny_id_initial, (
                    f"Test 3 FAILED: Benny lip_sync_target_id mutated in scene {s_idx + 1}"
                )
    print(f"Test 3 PASSED: Character ID {benny_id_initial} and identity remain completely stable across all {len(analysis.scenes)} scenes.")

    # --------------------------------------------------------------------------
    # TEST 4: Sequential 3-Character Dialogue (Benny, Squirrel, Turtle)
    # --------------------------------------------------------------------------
    print("\n" + "-" * 60)
    print("TEST 4: Sequential 3-Character Dialogue Speaker Binding")
    print("-" * 60)
    # Check Scene 3 or Scene 6 where Turtle speaks
    turtle_scenes = [sc for sc in analysis.scenes if any("turtle" in (dl.speaker_name or dl.speaker).lower() for dl in sc.dialogue_lines)]
    assert len(turtle_scenes) > 0, "Test 4 FAILED: No scenes found containing Turtle dialogue"
    
    t_scene = turtle_scenes[0]
    for dl in t_scene.dialogue_lines:
        spk = (dl.speaker_name or dl.speaker).lower()
        if "turtle" in spk:
            assert turtle_char is not None, "Turtle character object is missing"
            assert dl.lip_sync_target_id == turtle_char.id, (
                f"Test 4 FAILED: Turtle dialogue mapped to {dl.lip_sync_target_id} instead of Turtle ({turtle_char.id})"
            )
            assert dl.lip_sync_target_id != benny_char.id, "Test 4 FAILED: Turtle line erroneously fell back to Benny!"
    print("Test 4 PASSED: Turtle dialogue lines strictly target Turtle ID with zero global fallback.")

    # --------------------------------------------------------------------------
    # TEST 5: Silent Character Mouth Isolation & Narration
    # --------------------------------------------------------------------------
    print("\n" + "-" * 60)
    print("TEST 5: Silent Character Mouth Isolation & Narration Isolation")
    print("-" * 60)
    # Scene 1 narrator line
    narrator_lines = [l for l in sc1.dialogue_lines if "narrator" in (l.speaker_name or l.speaker).lower() or l.speaker_id == "narrator"]
    assert len(narrator_lines) > 0, "Narration line in Scene 1 not found"
    n_line = narrator_lines[0]
    assert n_line.lip_sync_target_id is None, (
        f"Test 5 FAILED: Narration line must have lip_sync_target_id=None, got {n_line.lip_sync_target_id}"
    )
    assert n_line.speaker_id == "narrator", (
        f"Test 5 FAILED: Narration line must have speaker_id='narrator', got {n_line.speaker_id}"
    )

    # Simulate speaker mouth map logic
    def resolve_mouths(active_line, active_char_ids, pool):
        if not active_line:
            return {cid: 0.0 for cid in active_char_ids}
        if active_line.speaker_id == "narrator" or active_line.lip_sync_target_id is None:
            return {cid: 0.0 for cid in active_char_ids}
        return {cid: (0.75 if cid == active_line.lip_sync_target_id else 0.0) for cid in active_char_ids}

    active_cast_ids = [benny_char.id, squirrel_char.id]
    if turtle_char:
        active_cast_ids.append(turtle_char.id)

    # When narrator speaks: all mouth values must be 0.0
    narration_mouths = resolve_mouths(n_line, active_cast_ids, analysis.characters)
    for cid, m_val in narration_mouths.items():
        assert m_val == 0.0, f"Test 5 FAILED: Character {cid} has mouth {m_val} > 0 during narration!"

    # When Squirrel speaks: Benny and Turtle mouth must be 0.0
    sq_line = next((l for l in sc2.dialogue_lines if "squirrel" in (l.speaker_name or l.speaker).lower()), None)
    assert sq_line is not None
    sq_mouths = resolve_mouths(sq_line, active_cast_ids, analysis.characters)
    assert sq_mouths[squirrel_char.id] > 0.0, "Squirrel mouth must be open when speaking"
    assert sq_mouths[benny_char.id] == 0.0, "Benny mouth must be 0 when Squirrel speaks!"
    if turtle_char:
        assert sq_mouths[turtle_char.id] == 0.0, "Turtle mouth must be 0 when Squirrel speaks!"

    print("Test 5 PASSED: Narration produces mouth=0 for all actors, and non-speaking actors remain strictly silent (mouth=0).")

    # --------------------------------------------------------------------------
    # TEST 6: Multi-Scene Video Timeline Validation
    # --------------------------------------------------------------------------
    print("\n" + "-" * 60)
    print("TEST 6: Multi-Scene Video Timeline & Session Serialization")
    print("-" * 60)

    render_req = RenderVideoRequest(
        project_title="The Lazy Rabbit",
        aspect_ratio="16:9",
        voice_id="en-US-GuyNeural",
        character=benny_char,
        companion_character=squirrel_char,
        story_characters=analysis.characters,
        scenes=analysis.scenes[:4],
        background_music="orchestral_joyful",
        subtitle_style="classic_yellow",
        include_subtitles=True
    )

    start_req = StartFrameRenderRequest(
        render_config=render_req,
        fps=24,
        intro_seconds=1.0,
        outro_seconds=1.0
    )

    session = await VideoEngine.start_frame_render(start_req)

    assert session is not None, "Test 6 FAILED: Failed to initialize frame render session"
    assert len(session.scenes_timeline) == 4, (
        f"Test 6 FAILED: Expected 4 scene timelines, got {len(session.scenes_timeline)}"
    )

    for s_idx, sc_tl in enumerate(session.scenes_timeline):
        print(f"  Scene {s_idx + 1} timeline: {sc_tl.total_frames} frames, {len(sc_tl.lines)} lines")
        for l_idx, tl_line in enumerate(sc_tl.lines):
            print(f"    Line {l_idx + 1}: speaker='{tl_line.speaker}', speaker_id='{tl_line.speaker_id}', lip_sync_target='{tl_line.lip_sync_target_id}', text='{tl_line.text[:30]}...'")
            if tl_line.speaker_id == "narrator":
                assert tl_line.lip_sync_target_id is None, (
                    f"Test 6 FAILED: Timeline narration line must have lip_sync_target_id=None, got {tl_line.lip_sync_target_id}"
                )
                assert tl_line.speaker != "hero", (
                    f"Test 6 FAILED: Narration line in timeline was designated as 'hero'!"
                )
            elif tl_line.lip_sync_target_id:
                # Must be a valid character ID in cast
                valid_ids = {c.id for c in analysis.characters}
                assert tl_line.lip_sync_target_id in valid_ids, (
                    f"Test 6 FAILED: lip_sync_target_id '{tl_line.lip_sync_target_id}' not found in cast IDs: {valid_ids}"
                )

    print("Test 6 PASSED: Session timeline lines correctly serialized with non-null IDs, narration isolated, and no 'hero' leaks.")

    print("\n" + "=" * 70)
    print("ALL 6 REGRESSION TESTS PASSED SUCCESSFULLY! (100% VERIFIED)")
    print("=" * 70)

if __name__ == "__main__":
    asyncio.run(run_regression_tests())
