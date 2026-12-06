import subprocess
from pathlib import Path
from typing import List, Optional
import numpy as np
from models.schemas import SubtitleWord

_whisper_model = None

class WhisperService:
    @classmethod
    def get_model(cls):
        global _whisper_model
        if _whisper_model is None:
            try:
                from faster_whisper import WhisperModel
                # Use tiny model for blazing speed and low CPU memory overhead
                _whisper_model = WhisperModel("tiny", device="cpu", compute_type="int8")
            except Exception as e:
                print(f"[WhisperService] Error loading Whisper model: {e}")
                _whisper_model = False
        return _whisper_model

    @classmethod
    def extract_word_timestamps(cls, audio_path: Path, script_text: str = "", total_duration: float = 5.0) -> List[SubtitleWord]:
        """Extracts word-level timestamps from narration audio using faster-whisper with FFmpeg audio decoding."""
        # For non-Latin scripts (e.g., Urdu/Arabic/Hindi), preserve exact script words via rhythmic distribution
        if script_text and any(ord(ch) > 127 for ch in script_text):
            return cls._algorithmic_word_distribution(script_text, total_duration)

        model = cls.get_model()

        if model:
            try:
                # 1. Decode audio to 16kHz float32 mono via FFmpeg to guarantee OS & AV compatibility
                cmd = ["ffmpeg", "-y", "-i", str(audio_path), "-f", "s16le", "-ac", "1", "-ar", "16000", "-"]
                proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
                raw_bytes, _ = proc.communicate()

                if raw_bytes and len(raw_bytes) > 0:
                    audio_arr = np.frombuffer(raw_bytes, np.int16).flatten().astype(np.float32) / 32768.0
                    segments, _ = model.transcribe(audio_arr, word_timestamps=True)

                    words: List[SubtitleWord] = []
                    for seg in segments:
                        if hasattr(seg, "words") and seg.words:
                            for w in seg.words:
                                clean_word = w.word.strip()
                                if clean_word:
                                    words.append(SubtitleWord(
                                        word=clean_word,
                                        start=round(w.start, 2),
                                        end=round(w.end, 2),
                                        score=round(w.probability, 2) if hasattr(w, "probability") else 0.95
                                    ))
                    if words:
                        return words
            except Exception as e:
                print(f"[WhisperService] Faster-whisper transcription error: {e}. Using algorithmic fallback.")

        # Algorithmic fallback: evenly distribute words across audio duration
        return cls._algorithmic_word_distribution(script_text, total_duration)

    @staticmethod
    def _algorithmic_word_distribution(script_text: str, total_duration: float) -> List[SubtitleWord]:
        words = script_text.strip().split()
        if not words:
            return []

        word_dur = total_duration / len(words)
        result: List[SubtitleWord] = []
        for i, w in enumerate(words):
            start = round(i * word_dur, 2)
            end = round(min(total_duration, (i + 1) * word_dur), 2)
            result.append(SubtitleWord(
                word=w,
                start=start,
                end=end,
                score=1.0
            ))
        return result

