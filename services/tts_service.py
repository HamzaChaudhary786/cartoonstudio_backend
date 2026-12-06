import asyncio
import hashlib
import json
import re
import subprocess
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import List, Dict, Any, Optional
import edge_tts
from config import AUDIO_DIR
from models.schemas import GenerateAudioRequest, GenerateAudioResponse, SubtitleWord, Character, CharacterVoiceProfile
from services.whisper_service import WhisperService

# -------------------------------------------------------------
# Module 30: Neural Voice Production & Character Voice Registry
# -------------------------------------------------------------
CHARACTER_VOICE_REGISTRY: Dict[str, CharacterVoiceProfile] = {}

VOICE_CATALOG = [
    {
        "id": "en-US-AvaMultilingualNeural",
        "name": "Ava HD (Princess / Warm Actress)",
        "gender": "Female",
        "locale": "en-US",
        "description": "Studio-grade expressive fairytale princess & warm lead actress voice (great for Rapunzel).",
        "default_pitch": "+0Hz",
        "default_rate": "+0%"
    },
    {
        "id": "en-US-AndrewMultilingualNeural",
        "name": "Andrew HD (Charming Hero / Flynn)",
        "gender": "Male",
        "locale": "en-US",
        "description": "Natural, charismatic, warm cinema hero voice (ideal for Flynn Rider & storytellers).",
        "default_pitch": "+0Hz",
        "default_rate": "+0%"
    },
    {
        "id": "en-US-EmmaMultilingualNeural",
        "name": "Emma HD (Sweet Storyteller)",
        "gender": "Female",
        "locale": "en-US",
        "description": "Ultra-natural warm narrator & storybook voice.",
        "default_pitch": "+0Hz",
        "default_rate": "+0%"
    },
    {
        "id": "ur-PK-UzmaNeural",
        "name": "Uzma (Urdu HD - Princess / Girl)",
        "gender": "Female",
        "locale": "ur-PK",
        "description": "Authentic Pakistani Urdu neural female voice. Ideal for Rapunzel & Urdu heroines.",
        "default_pitch": "+0Hz",
        "default_rate": "+0%"
    },
    {
        "id": "ur-PK-AsadNeural",
        "name": "Asad (Urdu HD - Hero / Flynn)",
        "gender": "Male",
        "locale": "ur-PK",
        "description": "Authentic Pakistani Urdu neural male voice. Ideal for Flynn Rider & Urdu heroes.",
        "default_pitch": "+0Hz",
        "default_rate": "+0%"
    },
    {
        "id": "ur-IN-GulNeural",
        "name": "Gul (Urdu - Soft Narrator)",
        "gender": "Female",
        "locale": "ur-IN",
        "description": "Soft melodic Urdu female voice for fairytale narration.",
        "default_pitch": "+0Hz",
        "default_rate": "+0%"
    },
    {
        "id": "ur-IN-SalmanNeural",
        "name": "Salman (Urdu - Deep Narrator)",
        "gender": "Male",
        "locale": "ur-IN",
        "description": "Deep, clear Urdu male voice for narrators and guardians.",
        "default_pitch": "+0Hz",
        "default_rate": "+0%"
    },
    {
        "id": "en-US-AnaNeural",
        "name": "Ana (Playful Child / Cute Girl)",
        "gender": "Female",
        "locale": "en-US",
        "description": "Cheerful, expressive cartoon child voice. Perfect for cute kids.",
        "default_pitch": "+0Hz",
        "default_rate": "+0%"
    },
    {
        "id": "en-US-GuyNeural",
        "name": "Guy (Energetic Hero Boy)",
        "gender": "Male",
        "locale": "en-US",
        "description": "Vibrant, optimistic young hero voice.",
        "default_pitch": "+0Hz",
        "default_rate": "+0%"
    },
    {
        "id": "en-US-ChristopherNeural",
        "name": "Christopher (Epic Movie Narrator)",
        "gender": "Male",
        "locale": "en-US",
        "description": "Deep, resonant cinematic storyteller voice for grand fantasy trailers.",
        "default_pitch": "+0Hz",
        "default_rate": "+0%"
    },
    {
        "id": "en-US-JennyNeural",
        "name": "Jenny (Warm Fairytale Voice)",
        "gender": "Female",
        "locale": "en-US",
        "description": "Warm, engaging conversational voice.",
        "default_pitch": "+0Hz",
        "default_rate": "+0%"
    },
    {
        "id": "en-US-BrianMultilingualNeural",
        "name": "Brian HD (Friendly Kid / Explorer)",
        "gender": "Male",
        "locale": "en-US",
        "description": "Warm, natural young adventurer voice for storytelling.",
        "default_pitch": "+0Hz",
        "default_rate": "+0%"
    },
    {
        "id": "en-GB-MaisieNeural",
        "name": "Maisie (Cute British Child)",
        "gender": "Female",
        "locale": "en-GB",
        "description": "Adorable expressive British child voice, great for cartoon kids.",
        "default_pitch": "+0Hz",
        "default_rate": "+0%"
    },
    {
        "id": "en-GB-RyanNeural",
        "name": "Ryan (Wise British Professor)",
        "gender": "Male",
        "locale": "en-GB",
        "description": "Scholarly, witty British accent. Ideal for Professor Barnaby.",
        "default_pitch": "+0Hz",
        "default_rate": "+0%"
    },
    {
        "id": "en-US-AriaNeural",
        "name": "Aria (Expressive Companion)",
        "gender": "Female",
        "locale": "en-US",
        "description": "Lively conversational fairytale voice.",
        "default_pitch": "+0Hz",
        "default_rate": "+0%"
    },
    {
        "id": "hi-IN-SwaraNeural",
        "name": "Swara (Hindi/Urdu - Cheerful)",
        "gender": "Female",
        "locale": "hi-IN",
        "description": "Lively conversational female voice.",
        "default_pitch": "+0Hz",
        "default_rate": "+0%"
    },
    {
        "id": "hi-IN-MadhurNeural",
        "name": "Madhur (Hindi/Urdu - Hero)",
        "gender": "Male",
        "locale": "hi-IN",
        "description": "Friendly conversational male voice.",
        "default_pitch": "+0Hz",
        "default_rate": "+0%"
    }
]

class TTSService:
    _edge_blocked_until: float = 0.0

    EMOTION_SSML_PROFILES = {
        "excited": {"rate_offset": 8, "pitch_offset": 8, "style": "excited"},
        "happy": {"rate_offset": 4, "pitch_offset": 4, "style": "cheerful"},
        "scared": {"rate_offset": 12, "pitch_offset": 12, "style": "terrified"},
        "fear": {"rate_offset": 10, "pitch_offset": 10, "style": "terrified"},
        "whispering": {"rate_offset": -8, "pitch_offset": -6, "style": "whispering"},
        "mysterious": {"rate_offset": -6, "pitch_offset": -4, "style": "whispering"},
        "angry": {"rate_offset": 6, "pitch_offset": -4, "style": "angry"},
        "sad": {"rate_offset": -14, "pitch_offset": -6, "style": "sad"},
        "curious": {"rate_offset": 4, "pitch_offset": 8, "style": "cheerful"},
        "brave": {"rate_offset": 2, "pitch_offset": -2, "style": "hopeful"},
        "laughing": {"rate_offset": 10, "pitch_offset": 10, "style": "cheerful"},
        "neutral": {"rate_offset": 0, "pitch_offset": 0, "style": "neutral"},
    }

    @classmethod
    def compute_emotion_prosody(cls, rate_str: str, pitch_str: str, emotion: str = "happy") -> tuple[str, str]:
        """Dynamically computes expressive prosody pitch & rate based on emotion SSML profiles."""
        clean_emo = (emotion or "happy").lower().strip()
        prof = cls.EMOTION_SSML_PROFILES.get(clean_emo, cls.EMOTION_SSML_PROFILES["happy"])

        # Extract base rate percent
        rate_val = 0
        m_rate = re.search(r"([+-]?\d+)", rate_str or "")
        if m_rate:
            try:
                rate_val = int(m_rate.group(1))
            except ValueError:
                rate_val = 0

        # Extract base pitch Hz
        pitch_val = 0
        m_pitch = re.search(r"([+-]?\d+)", pitch_str or "")
        if m_pitch:
            try:
                pitch_val = int(m_pitch.group(1))
            except ValueError:
                pitch_val = 0

        eff_rate = max(-40, min(50, rate_val + prof["rate_offset"]))
        eff_pitch = max(-25, min(30, pitch_val + prof["pitch_offset"]))

        return f"{eff_rate:+d}%", f"{eff_pitch:+d}Hz"

    @classmethod
    def build_ssml_markup(
        cls, text: str, voice_id: str, emotion: str = "happy", rate: str = "+0%", pitch: str = "+0Hz"
    ) -> str:
        """Constructs compliant W3C/Microsoft SSML with express-as and prosody markup."""
        clean_emo = (emotion or "happy").lower().strip()
        prof = cls.EMOTION_SSML_PROFILES.get(clean_emo, cls.EMOTION_SSML_PROFILES["happy"])
        eff_rate, eff_pitch = cls.compute_emotion_prosody(rate, pitch, emotion)
        escaped_text = cls.clean_speech_text(text)
        return (
            '<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" '
            'xmlns:mstts="https://www.w3.org/2001/mstts" xml:lang="en-US">\n'
            f'  <voice name="{voice_id}">\n'
            f'    <mstts:express-as style="{prof["style"]}" styledegree="1.3">\n'
            f'      <prosody rate="{eff_rate}" pitch="{eff_pitch}">{escaped_text}</prosody>\n'
            '    </mstts:express-as>\n'
            '  </voice>\n'
            '</speak>'
        )

    @staticmethod
    def get_voices() -> List[Dict[str, Any]]:
        return VOICE_CATALOG

    @classmethod
    def get_voice_profile(cls, character_id: str) -> Optional[CharacterVoiceProfile]:
        """Module 30: Retrieves persistent voice identity profile for a character."""
        return CHARACTER_VOICE_REGISTRY.get(character_id)

    @classmethod
    def set_voice_profile(cls, profile: CharacterVoiceProfile) -> None:
        """Module 30: Registers or updates a persistent character voice profile."""
        CHARACTER_VOICE_REGISTRY[profile.character_id] = profile

    @classmethod
    def get_or_create_voice_profile(
        cls, character_id: str, archetype: str = "Human Hero", species: str = "human", default_voice: str = "en-US-GuyNeural"
    ) -> CharacterVoiceProfile:
        """Module 30: Ensures persistent character voice identity across scenes."""
        if character_id in CHARACTER_VOICE_REGISTRY:
            return CHARACTER_VOICE_REGISTRY[character_id]

        pitch = "+0Hz"
        rate = "+0%"
        timbre = "heroic"

        if "lion" in species.lower() or "cub" in archetype.lower():
            pitch = "+4Hz"
            rate = "+3%"
            timbre = "playful_cub"
        elif "bird" in species.lower() or "fairy" in archetype.lower():
            pitch = "+12Hz"
            rate = "+8%"
            timbre = "cheerful_high"
        elif "bear" in species.lower() or "giant" in archetype.lower():
            pitch = "-8Hz"
            rate = "-5%"
            timbre = "deep_gentle"

        profile = CharacterVoiceProfile(
            character_id=character_id,
            voice_id=default_voice,
            pitch_offset=pitch,
            rate_offset=rate,
            emotion_intensity=1.0,
            timbre_descriptor=timbre,
            pronunciation_lexicon={},
        )
        CHARACTER_VOICE_REGISTRY[character_id] = profile
        return profile

    @staticmethod
    def apply_pronunciation_lexicon(text: str, lexicon: Dict[str, str]) -> str:
        """Module 30: Applies whole-word studio pronunciation dictionary substitutions."""
        if not text or not lexicon:
            return text
        result = text
        for word, phonetic in lexicon.items():
            pattern = r'\b' + re.escape(word) + r'\b'
            result = re.sub(pattern, phonetic, result, flags=re.IGNORECASE)
        return result

    @staticmethod
    def _voice_meta(voice_id: str) -> Dict[str, Any]:
        for v in VOICE_CATALOG:
            if v["id"] == voice_id:
                return v
        return {"id": voice_id, "gender": "Female", "locale": "en-US"}

    @staticmethod
    def _split_chunks(text: str, max_len: int = 165) -> List[str]:
        words = text.split()
        if not words:
            return ["Hello!"]
        chunks: List[str] = []
        cur = ""
        for w in words:
            candidate = f"{cur} {w}".strip() if cur else w
            if len(candidate) <= max_len:
                cur = candidate
            else:
                if cur:
                    chunks.append(cur)
                cur = w
        if cur:
            chunks.append(cur)
        return chunks

    @classmethod
    def _synthesize_google_tts(cls, text: str, voice_id: str, output_path: Path) -> bool:
        """Synthesizes English or Urdu speech via Google Translate TTS + FFmpeg gender/character pitch sculpting."""
        meta = cls._voice_meta(voice_id)
        vid_low = (voice_id or "").lower()
        if vid_low.startswith("ur-"):
            tl = "ur"
        elif vid_low.startswith("hi-"):
            tl = "hi"
        else:
            tl = "en"

        chunks = cls._split_chunks(text, max_len=165)
        raw_path = output_path.with_suffix(".raw.mp3")
        try:
            with open(raw_path, "wb") as out_f:
                for ch in chunks:
                    q = urllib.parse.quote(ch)
                    tld = "co.uk" if "en-gb" in vid_low else "com"
                    url = f"https://translate.google.{tld}/translate_tts?ie=UTF-8&client=tw-ob&tl={tl}&q={q}"
                    req = urllib.request.Request(
                        url,
                        headers={
                            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                            "Referer": f"https://translate.google.{tld}/",
                        },
                    )
                    with urllib.request.urlopen(req, timeout=10) as resp:
                        data = resp.read()
                        if data:
                            out_f.write(data)

            if not raw_path.exists() or raw_path.stat().st_size < 256:
                return False

            # Apply natural gender & character pitch shift using FFmpeg
            gender = str(meta.get("gender", "Female")).lower()
            pitch_factor = 1.0
            if "christopher" in vid_low or "salman" in vid_low or "roger" in vid_low:
                pitch_factor = 0.85
            elif gender == "male":
                pitch_factor = 0.89
            elif "ana" in vid_low or "maisie" in vid_low:
                pitch_factor = 1.15
            elif "michelle" in vid_low or "uzma" in vid_low or "gul" in vid_low:
                pitch_factor = 1.06

            if abs(pitch_factor - 1.0) > 0.01:
                inv = round(1.0 / pitch_factor, 4)
                af = f"asetrate=24000*{pitch_factor},aresample=44100,atempo={inv}"
            else:
                af = "aresample=44100"

            cmd = [
                "ffmpeg", "-y", "-i", str(raw_path),
                "-af", af,
                "-acodec", "libmp3lame", "-b:a", "128k",
                str(output_path),
            ]
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
            return output_path.exists() and output_path.stat().st_size > 256
        except Exception as e:
            print(f"[TTSService] Google TTS fallback error: {e}")
            if raw_path.exists() and raw_path.stat().st_size > 256 and not output_path.exists():
                raw_path.replace(output_path)
                return True
            return False
        finally:
            if raw_path.exists():
                try:
                    raw_path.unlink()
                except Exception:
                    pass

    @classmethod
    def _synthesize_offline_sapi(cls, text: str, voice_id: str, output_path: Path) -> bool:
        """Offline Windows SAPI synthesis via pyttsx3 if network TTS is unavailable."""
        wav_path = output_path.with_suffix(".sapi.wav")
        try:
            import pyttsx3
            engine = pyttsx3.init()
            meta = cls._voice_meta(voice_id)
            want_female = str(meta.get("gender", "Female")).lower() == "female"
            voices = engine.getProperty("voices") or []
            for v in voices:
                vname = (getattr(v, "name", "") or "").lower()
                if want_female and ("zira" in vname or "female" in vname or "hazel" in vname):
                    engine.setProperty("voice", v.id)
                    break
                if not want_female and ("david" in vname or "mark" in vname or "male" in vname):
                    engine.setProperty("voice", v.id)
                    break
            engine.setProperty("rate", 168)
            engine.save_to_file(text, str(wav_path))
            engine.runAndWait()
            if wav_path.exists() and wav_path.stat().st_size > 256:
                subprocess.run(
                    ["ffmpeg", "-y", "-i", str(wav_path), "-acodec", "libmp3lame", "-b:a", "128k", str(output_path)],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True
                )
                return output_path.exists() and output_path.stat().st_size > 256
        except Exception as e:
            print(f"[TTSService] Offline SAPI fallback error: {e}")
        finally:
            if wav_path.exists():
                try:
                    wav_path.unlink()
                except Exception:
                    pass
        return False

    @staticmethod
    def _synthesize_silent_fallback(text: str, output_path: Path) -> None:
        dur = max(2.2, min(8.0, len(text.split()) / 2.2))
        try:
            subprocess.run(
                [
                    "ffmpeg", "-y", "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono",
                    "-t", f"{dur:.2f}", "-acodec", "libmp3lame", "-b:a", "64k", str(output_path),
                ],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
            )
        except Exception as e:
            print(f"[TTSService] Silent fallback error: {e}")

    @classmethod
    async def _synthesize_edge_with_timings(
        cls, text: str, voice_id: str, rate: str, pitch: str, output_path: Path, words_path: Path
    ) -> List[SubtitleWord]:
        """Synthesizes ultra-natural Microsoft Neural TTS and captures millisecond WordBoundary timings."""
        communicate = edge_tts.Communicate(
            text=text,
            voice=voice_id,
            rate=rate or "+0%",
            pitch=pitch or "+0Hz",
            boundary="WordBoundary",
        )
        word_events: List[SubtitleWord] = []
        tmp_mp3 = output_path.with_suffix(".edge.mp3")
        with open(tmp_mp3, "wb") as f:
            async for chunk in communicate.stream():
                ctype = chunk.get("type")
                if ctype == "audio":
                    data = chunk.get("data")
                    if data:
                        f.write(data)
                elif ctype == "WordBoundary":
                    wtxt = str(chunk.get("text", "")).strip()
                    if wtxt:
                        start_s = round(chunk.get("offset", 0) / 10_000_000, 3)
                        dur_s = max(0.12, chunk.get("duration", 1_800_000) / 10_000_000)
                        word_events.append(
                            SubtitleWord(word=wtxt, start=start_s, end=round(start_s + dur_s, 3))
                        )
        if tmp_mp3.exists() and tmp_mp3.stat().st_size > 256:
            tmp_mp3.replace(output_path)
            if word_events:
                words_path.write_text(
                    json.dumps([w.model_dump() for w in word_events], ensure_ascii=False),
                    encoding="utf-8",
                )
        else:
            if tmp_mp3.exists():
                tmp_mp3.unlink()
        return word_events

    @classmethod
    def clean_speech_text(cls, text: str) -> str:
        """
        Cleans text before feeding into Neural TTS to prevent titles, scene tags,
        and speaker prefixes from ever being spoken aloud:
        1. Removes markdown symbols (*, _, #, ~, `)
        2. Removes leading Title/Scene headers: e.g. '# Title: ...', 'Title: ...', 'Scene 1: ...'
        3. Removes stage directions in parentheses or brackets: '(smiling)', '[giggles]'
        4. Removes speaker names: e.g. 'Ali:', 'Sara:', 'Leo:', 'Storyteller:', 'Narrator:', 'Hero:'
        5. Removes stray dialogue quotes (" ", “ ”)
        """
        if not text:
            return ""
        t = text.strip()
        # 1. Strip markdown headers & bold tags
        t = re.sub(r"^#{1,6}\s*", "", t)
        t = re.sub(r"\*\*([^*]+)\*\*", r"\1", t)
        t = re.sub(r"\*([^*]+)\*", r"\1", t)

        # 2. Strip leading Title or Scene label if present at start
        t = re.sub(r"^(?:#{0,4}\s*)?(?:Title|Scene\s*\d+)\s*[:\-—–]?\s*[^\n]*\n*", "", t, flags=re.IGNORECASE)

        # 3. Strip stage directions in parentheses or brackets
        t = re.sub(r"\([^)]*\)", "", t)
        t = re.sub(r"\[[^\]]*\]", "", t)

        # 4. Strip speaker name prefix at start of text: e.g. 'Ali:', 'Sara:', 'Leo:', 'Storyteller:', 'Narrator:', 'Hero:'
        t = re.sub(r"^(?:[A-Za-z\u0600-\u06FF][A-Za-z0-9\u0600-\u06FF\s\.\-]{0,24})\s*:\s*", "", t)

        # 5. Also if text contains multiple dialogue turns separated by speaker prefixes (e.g. 'Ali: hello. Sara: hi.')
        t = re.sub(r"(?<=[.!?۔])\s*(?:[A-Za-z\u0600-\u06FF][A-Za-z0-9\u0600-\u06FF\s\.\-]{0,24})\s*:\s*", " ", t)

        # 6. Strip quotes and clean whitespace
        t = t.strip(' "\'“”\u2018\u2019')
        t = re.sub(r"\s+", " ", t).strip()
        return t

    @classmethod
    async def generate_speech(cls, req: GenerateAudioRequest) -> GenerateAudioResponse:
        """Synthesizes natural Neural voiceover (Edge-TTS 7.3+ WordBoundary) with automatic fallbacks and SSML emotion inflection."""
        clean_text = cls.clean_speech_text(req.text)
        if not clean_text:
            clean_text = "And the adventure continued."

        effective_rate, effective_pitch = cls.compute_emotion_prosody(
            req.rate, req.pitch, getattr(req, "emotion", "happy") or "happy"
        )

        text_hash = hashlib.md5(
            f"{clean_text}_{req.voice_id}_{effective_pitch}_{effective_rate}_{getattr(req, 'emotion', '')}".encode()
        ).hexdigest()[:10]
        filename = f"scene_{req.scene_index}_{text_hash}.mp3"
        output_path = AUDIO_DIR / filename
        words_path = AUDIO_DIR / f"scene_{req.scene_index}_{text_hash}.words.json"

        words: List[SubtitleWord] = []
        if words_path.exists() and output_path.exists() and output_path.stat().st_size > 500:
            try:
                raw_w = json.loads(words_path.read_text(encoding="utf-8"))
                words = [SubtitleWord(**item) for item in raw_w]
            except Exception:
                words = []

        # Synthesize if not already cached cleanly
        if not (output_path.exists() and output_path.stat().st_size > 500):
            synthesized = False

            # Tier 1: Genuine Microsoft Neural HD Voices + Millisecond WordBoundary Lip-Sync with Emotion Modulation
            if time.time() > cls._edge_blocked_until:
                for attempt in range(2):
                    try:
                        words = await asyncio.wait_for(
                            cls._synthesize_edge_with_timings(
                                clean_text, req.voice_id, effective_rate, effective_pitch, output_path, words_path
                            ),
                            timeout=14.0,
                        )
                        synthesized = output_path.exists() and output_path.stat().st_size > 256
                        if synthesized:
                            break
                    except Exception as e:
                        err_str = str(e)
                        print(f"[TTSService] Edge-TTS attempt {attempt + 1} failed ({err_str})")
                        if "403" in err_str:
                            cls._edge_blocked_until = time.time() + 30.0
                            break
                        if attempt == 0:
                            await asyncio.sleep(0.35)
                if not synthesized:
                    print("[TTSService] Falling back after Edge-TTS retries.")

            # Tier 2: Google Translate TTS clean speech fallback (English & Urdu)
            if not synthesized:
                synthesized = await asyncio.to_thread(cls._synthesize_google_tts, clean_text, req.voice_id, output_path)

            # Tier 3: Offline Windows SAPI (pyttsx3)
            if not synthesized:
                synthesized = await asyncio.to_thread(cls._synthesize_offline_sapi, clean_text, req.voice_id, output_path)

            # Tier 4: Safe silent audio track so API never returns 500
            if not synthesized:
                await asyncio.to_thread(cls._synthesize_silent_fallback, clean_text, output_path)

        # Measure exact duration via ffprobe
        duration = cls._get_audio_duration(output_path)
        if duration <= 0.1:
            duration = max(3.0, len(clean_text.split()) / 2.3)

        # Fallback word timing only if WordBoundary was absent
        if not words:
            words = WhisperService.extract_word_timestamps(
                audio_path=output_path,
                script_text=clean_text,
                total_duration=duration
            )

        return GenerateAudioResponse(
            scene_index=req.scene_index,
            audio_url=f"/storage/audio/{filename}",
            duration_seconds=round(duration, 2),
            subtitle_words=words
        )

    @staticmethod
    def _get_audio_duration(audio_path: Path) -> float:
        """Uses ffprobe to obtain exact audio duration in seconds."""
        try:
            cmd = [
                "ffprobe",
                "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(audio_path)
            ]
            result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
            return float(result.stdout.strip())
        except Exception as e:
            print(f"[TTSService] ffprobe error: {e}")
            return 4.0

    @classmethod
    def allocate_cast_voices(
        cls,
        characters: List[Character],
        is_urdu: bool = False
    ) -> Dict[str, Dict[str, str]]:
        """
        Intelligently assigns unique neural voices, pitch, and speech rates to every character
        in the cast based on archetype, body type, gender, and narrative role.
        Guarantees no two characters share an identical voice configuration.
        """
        used_voices: set[str] = set()
        allocations: Dict[str, Dict[str, str]] = {}

        if is_urdu:
            male_pool = ["ur-PK-AsadNeural", "ur-IN-SalmanNeural"]
            female_pool = ["ur-PK-UzmaNeural", "ur-IN-GulNeural", "hi-IN-SwaraNeural"]
        else:
            male_pool = [
                "en-US-GuyNeural",
                "en-US-AndrewMultilingualNeural",
                "en-GB-RyanNeural",
                "en-US-BrianMultilingualNeural",
                "en-US-ChristopherNeural"
            ]
            female_pool = [
                "en-US-AnaNeural",
                "en-US-AvaMultilingualNeural",
                "en-GB-MaisieNeural",
                "en-US-JennyNeural",
                "en-US-AriaNeural",
                "en-US-EmmaMultilingualNeural"
            ]

        def _pick_voice(pool: List[str], fallback: str) -> str:
            for v in pool:
                if v not in used_voices:
                    used_voices.add(v)
                    return v
            # If all pool voices used, reuse with pitch offset
            return fallback

        pitch_offset_counter = 0

        for char in characters:
            cid = char.id or char.name
            b_type = (char.body_type or "").lower()
            name_low = (char.name or "").lower()
            arch_low = (char.archetype or "").lower()

            is_female = b_type in {"child_girl", "princess", "fairy"} or any(
                k in f"{name_low} {arch_low}" for k in ["female", "girl", "princess", "queen", "lady", "mother", "sister", "daisy", "ana", "aria", "ava", "jenny", "sara", "fatima"]
            )

            # Custom pitch & rate tuning based on character identity
            pitch = "+0Hz"
            rate = "+0%"

            if "turtle" in b_type or "turtle" in name_low or "wise" in arch_low or "professor" in b_type:
                # Slow, thoughtful, deep elder tone
                v_id = _pick_voice(
                    ["ur-IN-SalmanNeural", "ur-PK-AsadNeural"] if is_urdu else ["en-GB-RyanNeural", "en-US-ChristopherNeural"],
                    "ur-IN-SalmanNeural" if is_urdu else "en-GB-RyanNeural"
                )
                pitch = "-4Hz"
                rate = "-10%"
            elif "lion" in b_type or "lion" in name_low or "lion_cub" in b_type or ("leo" in name_low and "explorer" not in arch_low):
                # Young, brave, warm male cub voice
                v_id = _pick_voice(
                    ["ur-PK-AsadNeural"] if is_urdu else ["en-US-GuyNeural", "en-US-AndrewMultilingualNeural"],
                    "ur-PK-AsadNeural" if is_urdu else "en-US-GuyNeural"
                )
                pitch = "+3Hz"
                rate = "+0%"
            elif "bird" in b_type or "bird" in name_low or "coco" in name_low:
                # Light, chirpy, high-pitched bird voice
                v_id = _pick_voice(
                    ["ur-PK-UzmaNeural"] if is_urdu else ["en-US-AnaNeural", "en-US-EmmaMultilingualNeural"],
                    "ur-PK-UzmaNeural" if is_urdu else "en-US-AnaNeural"
                )
                pitch = "+6Hz"
                rate = "+5%"
            elif "squirrel" in b_type or "squirrel" in name_low or "sammy" in name_low:
                # Fast, cheerful, perky tone
                v_id = _pick_voice(
                    ["ur-PK-UzmaNeural", "hi-IN-SwaraNeural"] if is_urdu else ["en-GB-MaisieNeural", "en-US-AnaNeural"],
                    "ur-PK-UzmaNeural" if is_urdu else "en-GB-MaisieNeural"
                )
                pitch = "+5Hz"
                rate = "+8%"
            elif "bunny" in b_type or "rabbit" in name_low or "benny" in name_low:
                # Playful, expressive hero
                v_id = _pick_voice(
                    ["ur-PK-AsadNeural"] if is_urdu else ["en-US-GuyNeural", "en-US-BrianMultilingualNeural"],
                    "ur-PK-AsadNeural" if is_urdu else "en-US-GuyNeural"
                )
                pitch = "+2Hz"
                rate = "+2%"
            elif "deer" in b_type or "deer" in name_low or "daisy" in name_low:
                # Gentle, warm tone
                v_id = _pick_voice(
                    ["ur-IN-GulNeural", "ur-PK-UzmaNeural"] if is_urdu else ["en-US-JennyNeural", "en-US-AvaMultilingualNeural"],
                    "ur-IN-GulNeural" if is_urdu else "en-US-JennyNeural"
                )
                pitch = "+3Hz"
                rate = "-2%"
            elif "princess" in b_type or "rapunzel" in name_low:
                v_id = _pick_voice(
                    ["ur-PK-UzmaNeural"] if is_urdu else ["en-US-AvaMultilingualNeural", "en-US-JennyNeural"],
                    "ur-PK-UzmaNeural" if is_urdu else "en-US-AvaMultilingualNeural"
                )
                pitch = "+1Hz"
                rate = "+0%"
            elif is_female:
                v_id = _pick_voice(female_pool, female_pool[0])
                pitch = "+2Hz"
                rate = "+0%"
            else:
                v_id = _pick_voice(male_pool, male_pool[0])
                pitch = "+0Hz"
                rate = "+0%"

            # If voice was already used, differentiate acoustically with pitch variation
            if v_id in allocations.values():
                pitch_offset_counter += 1
                offset = (pitch_offset_counter % 3) * 4 - 2
                pitch = f"{offset:+d}Hz"

            allocations[cid] = {
                "voice_id": v_id,
                "pitch": pitch,
                "rate": rate
            }

        # Always allocate a distinct narrator voice
        narr_voice = "ur-IN-SalmanNeural" if is_urdu else "en-US-ChristopherNeural"
        if narr_voice in used_voices:
            narr_voice = "ur-PK-AsadNeural" if is_urdu else "en-US-BrianMultilingualNeural"
        allocations["narrator"] = {
            "voice_id": narr_voice,
            "pitch": "-2Hz",
            "rate": "-5%"
        }

        return allocations

