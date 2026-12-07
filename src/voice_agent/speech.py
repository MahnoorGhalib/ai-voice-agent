"""Speech in and out, all local and free.

Speech-to-text (STT_PROVIDER):
- whisper:    faster-whisper (local, the "small" model by default). Each caller turn is transcribed separately.
- transcript: no model. Uses the matching text transcript next to the WAV (booking_01.wav -> booking_01.txt,
              one caller turn per line). This is how the demo and CI run without speech models.
- auto:       whisper when it's installed, otherwise transcript.

A recorded call contains only the caller's side. It is split into turns at pauses with a simple energy-based
voice-activity detector (numpy), so the agent can answer turn by turn.

Text-to-speech (TTS_PROVIDER): piper (needs a downloaded voice), pyttsx3 (uses the voices of the operating
system, e.g. SAPI5 on Windows), flite (through ffmpeg, if it was built with libflite), or none. auto picks the
first that works.
"""

from __future__ import annotations

import importlib.util
import io
import shutil
import subprocess
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

RATE = 16000


class SpeechError(RuntimeError):
    pass


# ---------- audio ----------
def read_wav(source: str | Path | bytes) -> np.ndarray:
    """Any PCM WAV -> mono float32 at 16 kHz, in [-1, 1]."""
    handle = io.BytesIO(source) if isinstance(source, bytes) else open(source, "rb")
    try:
        with wave.open(handle, "rb") as w:
            channels, width, rate = w.getnchannels(), w.getsampwidth(), w.getframerate()
            raw = w.readframes(w.getnframes())
    except (wave.Error, EOFError) as err:
        raise SpeechError(f"not a readable PCM WAV file: {err}") from err
    finally:
        handle.close()
    dtype = {1: np.uint8, 2: np.int16, 4: np.int32}.get(width)
    if dtype is None:
        raise SpeechError(f"unsupported sample width: {width * 8} bit")
    audio = np.frombuffer(raw, dtype=dtype).astype(np.float32)
    if width == 1:
        audio = (audio - 128) / 128
    else:
        audio /= float(2 ** (8 * width - 1))
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    if rate != RATE and len(audio):
        positions = np.linspace(0, len(audio) - 1, int(len(audio) * RATE / rate))
        audio = np.interp(positions, np.arange(len(audio)), audio).astype(np.float32)
    return audio


def write_wav(path: str | Path, audio: np.ndarray, rate: int = RATE) -> Path:
    path = Path(path)
    pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())
    return path


def split_turns(audio: np.ndarray, min_silence: float = 0.8, min_speech: float = 0.25,
                frame: float = 0.03) -> list[np.ndarray]:
    """Split a recording at pauses of at least `min_silence` seconds. Returns the speech segments."""
    size = int(RATE * frame)
    if len(audio) < size:
        return []
    frames = len(audio) // size
    rms = np.sqrt(np.mean(audio[: frames * size].reshape(frames, size) ** 2, axis=1))
    floor = np.percentile(rms, 10)
    threshold = max(floor * 4, rms.max() * 0.05, 1e-3)
    voiced = rms > threshold
    segments, start, quiet = [], None, 0
    gap = int(min_silence / frame)
    for i, is_voice in enumerate(voiced):
        if is_voice:
            start = i if start is None else start
            quiet = 0
        elif start is not None:
            quiet += 1
            if quiet >= gap:
                segments.append((start, i - quiet + 1))
                start, quiet = None, 0
    if start is not None:
        segments.append((start, frames - quiet))
    pad = int(0.15 / frame)
    return [audio[max(0, a - pad) * size: min(frames, b + pad) * size] for a, b in segments
            if (b - a) * frame >= min_speech]


# ---------- speech-to-text ----------
@dataclass
class Transcription:
    turns: list[str]
    method: str              # whisper | transcript
    segments: int            # speech segments found in the audio
    note: str = ""


def whisper_available() -> bool:
    return importlib.util.find_spec("faster_whisper") is not None


_WHISPER = {}


def _whisper(model: str):
    if model not in _WHISPER:
        from faster_whisper import WhisperModel

        _WHISPER[model] = WhisperModel(model, device="cpu", compute_type="int8")
    return _WHISPER[model]


def transcribe_audio(audio: np.ndarray, model: str = "small") -> str:
    segments, _info = _whisper(model).transcribe(audio, beam_size=1, vad_filter=False)
    return " ".join(s.text.strip() for s in segments).strip()


def transcript_for(path: Path) -> Path:
    return path.with_suffix(".txt")


def transcribe_call(path: str | Path, provider: str = "auto", model: str = "small") -> Transcription:
    """A call recording (or its .txt transcript) -> the caller's turns."""
    path = Path(path)
    if not path.exists():
        raise SpeechError(f"file not found: {path}")
    if path.suffix.lower() == ".txt":
        return Transcription(_read_transcript(path), "transcript", 0, "text transcript given directly")
    if path.suffix.lower() != ".wav":
        raise SpeechError(f"{path.name}: use a .wav recording or a .txt transcript")
    segments = split_turns(read_wav(path))
    if provider == "whisper" or (provider == "auto" and whisper_available()):
        if not whisper_available():
            raise SpeechError("faster-whisper is not installed: pip install -e \".[voice]\"")
        turns = [t for t in (transcribe_audio(s, model) for s in segments) if t]
        return Transcription(turns, "whisper", len(segments))
    sidecar = transcript_for(path)
    if not sidecar.exists():
        raise SpeechError(f"no speech-to-text model installed and no transcript {sidecar.name} next to the WAV. "
                          "Install faster-whisper (pip install -e \".[voice]\") or add the transcript.")
    turns = _read_transcript(sidecar)
    note = "faster-whisper not installed: used the matching text transcript" if provider == "auto" else ""
    if len(segments) != len(turns):
        note += f" (audio has {len(segments)} speech segments, transcript {len(turns)} lines)"
    return Transcription(turns, "transcript", len(segments), note.strip())


def _read_transcript(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# ---------- text-to-speech ----------
def ffmpeg_has_flite() -> bool:
    exe = shutil.which("ffmpeg")
    if not exe:
        return False
    try:
        out = subprocess.run([exe, "-hide_banner", "-filters"], capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        return False
    return " flite " in out


def tts_backend(provider: str = "auto", piper_voice: str = "") -> str:
    """Which text-to-speech engine to use: piper | pyttsx3 | flite | none."""
    available = {
        "piper": bool(piper_voice) and importlib.util.find_spec("piper") is not None,
        "pyttsx3": importlib.util.find_spec("pyttsx3") is not None,
        "flite": ffmpeg_has_flite(),
        "none": True,
    }
    if provider != "auto":
        if not available.get(provider, False):
            raise SpeechError(f"text-to-speech '{provider}' is not available here")
        return provider
    return next(name for name in ("piper", "pyttsx3", "flite", "none") if available[name])


def synthesize(text: str, path: str | Path, backend: str, piper_voice: str = "", voice: str = "slt") -> Path | None:
    """Speak `text` into a WAV file. Returns the path, or None for the 'none' backend."""
    path = Path(path)
    if backend == "none" or not text.strip():
        return None
    if backend == "flite":
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as handle:
            handle.write(text)
            text_file = Path(handle.name)
        try:
            escaped = str(text_file).replace("\\", "/").replace(":", "\\:")
            subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                            f"flite=textfile='{escaped}':voice={voice}", "-ar", str(RATE), "-ac", "1", str(path)],
                           check=True, timeout=60)
        finally:
            text_file.unlink(missing_ok=True)
        return path
    if backend == "pyttsx3":
        import pyttsx3

        engine = pyttsx3.init()
        engine.save_to_file(text, str(path))
        engine.runAndWait()
        return path
    if backend == "piper":
        from piper import PiperVoice

        model = PiperVoice.load(piper_voice)
        with wave.open(str(path), "wb") as w:
            if hasattr(model, "synthesize_wav"):
                model.synthesize_wav(text, w)
            else:  # older piper-tts
                model.synthesize(text, w)
        return path
    raise SpeechError(f"unknown text-to-speech backend: {backend}")
