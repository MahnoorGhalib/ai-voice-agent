"""Make the 12 demo calls from demo_data/calls/calls.yaml: a transcript (<id>.txt, one caller turn per line) and a
WAV recording of the caller's side (<id>.wav), spoken by a local text-to-speech engine with a pause between turns.

    python scripts/make_demo_calls.py            # uses flite (through ffmpeg), pyttsx3 or piper, whichever works

The voices are synthetic and the German call is read by an English voice when only flite is available.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from voice_agent.speech import RATE, read_wav, synthesize, tts_backend, write_wav  # noqa: E402

CALLS = ROOT / "demo_data" / "calls"
VOICES = ["slt", "rms", "awb", "kal"]  # flite voices, rotated so the callers sound different
PAUSE_SECONDS = 1.4


def main() -> None:
    calls = yaml.safe_load((CALLS / "calls.yaml").read_text(encoding="utf-8"))
    backend = tts_backend("auto")
    if backend == "none":
        raise SystemExit("No text-to-speech engine found (flite in ffmpeg, pyttsx3 or piper).")
    with tempfile.TemporaryDirectory() as tmp:
        for n, call in enumerate(calls):
            (CALLS / f"{call['id']}.txt").write_text("\n".join(call["turns"]) + "\n", encoding="utf-8")
            pieces = [np.zeros(int(RATE * 0.5), dtype=np.float32)]
            for i, turn in enumerate(call["turns"]):
                part = synthesize(turn, Path(tmp) / f"{n}_{i}.wav", backend, voice=VOICES[n % len(VOICES)])
                pieces += [read_wav(part), np.zeros(int(RATE * PAUSE_SECONDS), dtype=np.float32)]
            write_wav(CALLS / f"{call['id']}.wav", np.concatenate(pieces))
            print(f"{call['id']}.wav  ({len(call['turns'])} turns, {backend})")


if __name__ == "__main__":
    main()
