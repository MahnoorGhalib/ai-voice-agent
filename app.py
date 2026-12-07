"""Streamlit app: the receptionist on a voice call or in a text chat, next to today's calendar and the call log.

    streamlit run app.py
"""

from __future__ import annotations

import sys
import tempfile
from datetime import timedelta
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))

from voice_agent.agent import CallSession, Receptionist  # noqa: E402
from voice_agent.calendar import build_demo_calendar  # noqa: E402
from voice_agent.config import DEMO_DIR, Settings  # noqa: E402
from voice_agent.pipeline import load_demo_calls, run_call  # noqa: E402
from voice_agent.speech import (  # noqa: E402
    SpeechError,
    read_wav,
    synthesize,
    transcribe_audio,
    tts_backend,
    whisper_available,
)

st.set_page_config(page_title="AI Voice Receptionist", page_icon="📞", layout="wide")
CALLS_DIR = DEMO_DIR / "calls"


@st.cache_resource
def get_receptionist(provider: str) -> Receptionist:
    return Receptionist(settings=Settings(provider=provider))


@st.cache_data
def tts_name(provider: str, voice: str) -> str:
    try:
        return tts_backend(provider, voice)
    except SpeechError:
        return "none"


settings = Settings()
receptionist = get_receptionist(settings.provider)
calendar = receptionist.calendar
tts = tts_name(settings.tts, settings.piper_voice)
stt_ready = whisper_available()


def speak(text: str) -> bytes | None:
    """The spoken reply as WAV bytes, or None when no text-to-speech engine is installed."""
    if tts == "none":
        return None
    with tempfile.TemporaryDirectory() as tmp:
        path = synthesize(text, Path(tmp) / "reply.wav", tts, settings.piper_voice)
        return path.read_bytes() if path else None


def new_session(source: str) -> CallSession:
    return receptionist.start_call(caller_id=None, source=source)


def show_turns(turns, audio: dict[int, bytes] | None = None) -> None:
    for i, turn in enumerate(turns):
        with st.chat_message("assistant" if turn.speaker == "agent" else "user",
                             avatar="🩺" if turn.speaker == "agent" else "📞"):
            st.markdown(turn.text)
            if audio and i in audio:
                st.audio(audio[i], format="audio/wav")


with st.sidebar:
    st.subheader("Lindenhof Physio")
    st.caption("A fictional physiotherapy practice. The demo runs on Monday 11 January 2027, 09:00.")
    st.markdown(f"**Model:** {settings.provider}  \n**Speech-to-text:** "
                f"{'faster-whisper' if stt_ready else 'demo transcripts (faster-whisper not installed)'}  \n"
                f"**Text-to-speech:** {tts}")
    if st.button("Reset demo calendar and call log", width="stretch"):
        build_demo_calendar(settings.db_path, settings.current_time())
        st.cache_resource.clear()
        st.session_state.clear()
        st.rerun()

st.title("AI Voice Receptionist")
left, right = st.columns([1.35, 1], gap="large")

with left:
    voice_tab, chat_tab = st.tabs(["📞 Voice call", "💬 Text chat"])

    with voice_tab:
        st.markdown("**Play a recorded call**: one of the demo calls, or your own WAV with the caller's side.")
        demo_calls = {c["id"]: c for c in load_demo_calls()}
        pick = st.selectbox("Demo call", list(demo_calls), format_func=lambda k: f"{k}: {demo_calls[k]['title']}")
        upload = st.file_uploader("…or upload a WAV file", type=["wav"])
        if pick and not upload:
            st.audio(str(CALLS_DIR / f"{pick}.wav"))
        if st.button("Process call", type="primary"):
            with tempfile.TemporaryDirectory() as tmp:
                if upload:
                    path = Path(tmp) / upload.name
                    path.write_bytes(upload.getvalue())
                    caller_id = None
                else:
                    path, caller_id = CALLS_DIR / f"{pick}.wav", demo_calls[pick]["caller_id"]
                try:
                    run = run_call(receptionist, path, caller_id, Path(tmp) / "replies")
                    audio = {}
                    agent_turns = [i for i, t in enumerate(run.result.transcript) if t.speaker == "agent"]
                    for i, wav in zip(agent_turns, run.audio_replies, strict=False):
                        audio[i] = wav.read_bytes()
                    st.session_state["voice_run"] = (run, audio)
                except SpeechError as err:
                    st.session_state.pop("voice_run", None)
                    st.error(str(err))
        if "voice_run" in st.session_state:
            run, audio = st.session_state["voice_run"]
            st.caption(f"Speech-to-text: {run.transcription.method}"
                       + (f" ({run.transcription.note})" if run.transcription.note else ""))
            show_turns(run.result.transcript, audio)
            st.success(f"**{run.result.outcome.capitalize()}**: {run.result.summary}")

        st.divider()
        st.markdown("**Talk to the receptionist**: record one sentence at a time.")
        recording = st.audio_input("Press to record")
        if recording is not None:
            if not stt_ready:
                st.info("Speech-to-text needs faster-whisper: `pip install -e \".[voice]\"`. "
                        "Use the text chat or a demo call meanwhile.")
            elif st.session_state.get("last_recording") != recording.file_id:
                st.session_state["last_recording"] = recording.file_id
                text = transcribe_audio(read_wav(recording.getvalue()), settings.whisper_model)
                session = st.session_state.setdefault("live", new_session("live recording"))
                if text:
                    reply = session.handle(text)
                    st.session_state.setdefault("live_audio", {})[len(session.transcript) - 1] = speak(reply)
        if "live" in st.session_state:
            show_turns(st.session_state["live"].transcript, st.session_state.get("live_audio"))
            if st.button("End voice call", key="end_live"):
                result = st.session_state.pop("live").finish()
                st.session_state.pop("live_audio", None)
                st.success(f"**{result.outcome.capitalize()}**: {result.summary}")

    with chat_tab:
        st.markdown("Type as the caller, for testing without a microphone.")
        session = st.session_state.setdefault("chat", new_session("text chat"))
        speak_replies = st.toggle("Speak the replies", value=False, disabled=tts == "none")
        message = st.chat_input("Say something to the receptionist…")
        if message:
            reply = session.handle(message)
            if speak_replies:
                st.session_state.setdefault("chat_audio", {})[len(session.transcript) - 1] = speak(reply)
        show_turns(session.transcript, st.session_state.get("chat_audio"))
        c1, c2 = st.columns(2)
        if c1.button("End call", width="stretch", disabled=len(session.transcript) < 2):
            result = session.finish()
            st.session_state["chat_result"] = result
            st.session_state["chat"] = new_session("text chat")
            st.session_state.pop("chat_audio", None)
            st.rerun()
        if c2.button("New call", width="stretch"):
            st.session_state["chat"] = new_session("text chat")
            st.session_state.pop("chat_audio", None)
            st.session_state.pop("chat_result", None)
            st.rerun()
        if "chat_result" in st.session_state:
            result = st.session_state["chat_result"]
            st.success(f"Last call: **{result.outcome}**. {result.summary}")

with right:
    today = settings.current_time().date()
    days = [today + timedelta(days=i) for i in range(14) if (today + timedelta(days=i)).weekday() < 5]
    day = st.selectbox("Calendar", days, format_func=lambda d: f"{d:%A %d %B}" + (" (today)" if d == today else ""))
    view = pd.DataFrame(calendar.day_view(day))
    booked = int((view["status"] == "booked").sum()) if len(view) else 0
    st.caption(f"{booked} of {len(view)} slots booked")
    st.dataframe(view, hide_index=True, width="stretch", height=300)

    st.markdown("**Call log**")
    calls = calendar.calls(20)
    if calls:
        st.dataframe(pd.DataFrame([{"#": c["id"], "source": c["source"], "outcome": c["outcome"],
                                    "summary": c["summary"]} for c in calls]),
                     hide_index=True, width="stretch")
    else:
        st.caption("No calls yet.")
    callbacks = [c for c in calendar.callbacks() if c["status"] == "open"]
    if callbacks:
        st.markdown(f"**Callbacks to make: {len(callbacks)}**")
        for c in callbacks:
            st.warning(f"{c['name'] or 'Unknown caller'}: {c['reason']}")
