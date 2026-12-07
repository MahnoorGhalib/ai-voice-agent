# 📞 AI Voice Receptionist

**Service: a phone receptionist that never misses a call.** A caller speaks; the agent understands what they want, answers questions from the practice's own information, **books, moves or cancels appointments** in the calendar (without ever double-booking), answers out loud, and **hands over to a person** when it's unsure, the caller is upset, or they ask for one. Every call is saved as a transcript with a one-line summary. The demo is set up for **Lindenhof Physio**, a fictional physiotherapy practice, in English and German.

![Demo](assets/demo.gif)

## The business problem

Small practices lose patients on the phone: the line is busy during treatments, nobody answers at lunchtime, and half the calls are the same questions about opening hours and prices. Every missed booking call is lost revenue, and every repeated question takes a therapist away from a patient. This agent answers every call, handles the routine requests completely, and passes everything else to the team as a callback with a summary.

## What it does

1. **Speech-to-text:** turns the caller's speech into text with [faster-whisper](https://github.com/SYSTRAN/faster-whisper), locally and for free. A recording is split into the caller's turns at pauses (a small energy-based voice-activity detector). Without a speech model, the demo uses the text transcripts of the demo calls.
2. **Understands the caller:** an LLM reads each turn and returns the intent (book, reschedule, cancel, opening hours, prices, address, other questions, talk to a person, yes / no, goodbye ...), plus the name, day and time **as said**, the language, and whether the caller is upset.
3. **Answers from the practice's information:** questions are answered only from a small FAQ file (retrieval + the LLM), never from the model's general knowledge.
4. **Books, moves and cancels appointments** in a SQLite calendar. Code, not the model, does this:

   | Rule | How |
   |---|---|
   | Asks for missing details | name, then day and time; offers the free times of a day when only the day is given |
   | Never double-books | checked before booking **and** enforced by a unique index in the database |
   | No past dates, opening hours only | Mon–Thu 08:00–18:00, Fri 08:00–14:00, 30-minute slots, within the next two weeks |
   | Offers alternatives | closest free times on the same day, or the next free days when a day is full or closed |
   | Asks before cancelling | "I can see your appointment on Thursday 14 January at 08:30. Shall I cancel it?" |

5. **Answers out loud** with local text-to-speech: piper, pyttsx3 (the voices built into Windows) or flite.
6. **Hands over to a person** when the caller asks, is upset, or the agent didn't understand twice in a row. A callback request is logged with the name and the reason.
7. **Logs every call** with the full transcript, the outcome and a one-line summary for the team.
8. **Speaks English and German**: when a caller switches to German, the agent continues in German.

## Architecture

```mermaid
flowchart LR
    A([Caller audio<br/>WAV / microphone]) --> V[Split into turns<br/>at pauses]
    V --> S[Speech-to-text<br/>faster-whisper<br/>or demo transcript]
    T([Text chat]) --> U
    S --> U[Understand the turn<br/>LLM: intent, name, day,<br/>time, language, angry]
    U --> P{Policy in code}
    P -->|question| F[FAQ retrieval<br/>+ LLM answer]
    P -->|book / move / cancel| C[(Calendar SQLite<br/>rules + unique slot index)]
    P -->|asked / angry / unclear twice| H[Handover<br/>callback logged]
    F --> R[Reply text<br/>English or German]
    C --> R
    H --> R
    R --> TTS[Text-to-speech<br/>piper / pyttsx3 / flite]
    TTS --> O([Spoken reply])
    R --> L[(Call log<br/>transcript + summary)]
```

![Screenshot](assets/screenshot.png)

| Part | File | What it does |
|---|---|---|
| Dialogue | `src/voice_agent/agent.py` | One session per call: understanding → policy → calendar / FAQ / handover → reply templates (en / de) |
| Calendar | `src/voice_agent/calendar.py` | Opening hours, slots, booking rules, call log and callbacks in SQLite |
| Dates and times | `src/voice_agent/when.py` | "Tuesday at 10 in the morning", "Monday the 18th", "am Freitag um neun Uhr" → date and time |
| FAQ | `src/voice_agent/faq.py`, `demo_data/faq.yaml` | Keyword retrieval over the practice information |
| Speech | `src/voice_agent/speech.py` | Turn splitting, faster-whisper or the transcript fallback, piper / pyttsx3 / flite |
| Pipeline | `src/voice_agent/pipeline.py` | A whole recorded call end to end, and the checks for the demo calls |
| LLM | `src/voice_agent/llm.py`, `demo.py`, `prompts.py` | `complete(system, user)` for demo, Gemini or Ollama |
| CLI / App | `src/voice_agent/cli.py`, `app.py` | `voice-agent` commands and the Streamlit app |
| Demo calls | `demo_data/calls/`, `scripts/make_demo_calls.py` | 12 calls as WAV + transcript, with the expected results |

## Setup

Requires Python 3.11+. Windows (PowerShell or Command Prompt):

```bat
git clone https://github.com/MahnoorGhalib/ai-voice-agent.git
cd ai-voice-agent
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[ui,dev]"
copy .env.example .env
```

On macOS / Linux use `source .venv/bin/activate` and `cp .env.example .env`.

That's enough for the demo: the demo model and the demo transcripts work offline. For real speech:

```bat
pip install -e ".[voice]"
```

This installs **faster-whisper** (speech-to-text; the "small" model, about 500 MB, is downloaded on first use) and **pyttsx3** (text-to-speech with the voices built into Windows). For more natural voices, install `pip install -e ".[piper]"`, download a [piper voice](https://github.com/rhasspy/piper/blob/master/VOICES.md) (for example `en_US-amy-medium.onnx` and its `.json`), and set `TTS_PROVIDER=piper` and `PIPER_VOICE=C:\voices\en_US-amy-medium.onnx`.

Pick the language model in `.env`:

| Option | Cost | Steps |
|---|---|---|
| **Demo** (default) | Free, offline | Nothing to do. Rules handle all 12 demo calls and similar requests |
| **Gemini** | Free tier | Get a key at [Google AI Studio](https://aistudio.google.com/apikey), set `LLM_PROVIDER=gemini` and `GOOGLE_API_KEY` |
| **Ollama** | Free, runs locally | Install [Ollama](https://ollama.com), run `ollama pull llama3.1:8b`, set `LLM_PROVIDER=ollama` |

> Gemini's free tier is for demo data only, because Google may use free-tier prompts to improve its products. For real patient calls, use **Ollama** and faster-whisper, so no voice or text leaves the computer.

The demo calendar runs on a fixed date, **Monday 11 January 2027, 09:00**, so the demo calls always give the same results. Set `AGENT_NOW=real` to use the computer's clock.

## Usage

Streamlit app (voice call, text chat, today's calendar and the call log):

```bat
streamlit run app.py
```

CLI:

```bat
voice-agent call demo_data\calls\booking_01.wav
voice-agent call demo_data\calls\booking_01.wav --speak output\replies
voice-agent call my_recording.wav --stt whisper
voice-agent chat
voice-agent demo
voice-agent calendar --day 2027-01-14
voice-agent log
voice-agent reset
```

- `call` handles a recorded call (the caller's side as a WAV, turns separated by pauses) or a `.txt` transcript with one caller turn per line. `--speak` saves the spoken replies as WAV files.
- `chat` lets you type as the caller; an empty line ends the call.
- `demo` runs and checks all 12 demo calls, each on a fresh calendar.
- `calendar`, `log` and `reset` show a day, show recent calls and open callbacks, and rebuild the demo calendar.

Exit codes for `call` and `chat`: `0` handled by the agent, `1` not resolved, `2` bad input (missing file, unreadable audio, no speech-to-text), `3` handed over to a person.

## Example calls with results

All 12 demo calls are in [`demo_data/calls/`](demo_data/calls/) as a WAV recording (synthetic voices made with flite) and a transcript, with the expected result in `calls.yaml`.

| Call | What happens | Result |
|---|---|---|
| `booking_01` | Asks to book; gives the name, then "Tuesday at 10 in the morning" | **Booked** Tue 12 Jan, 10:00 |
| `booking_02_slot_taken` | Wants Thursday at 2 pm; it's taken, so the agent offers 12:00, 15:00 or 15:30; "3:30 then" | **Booked** Thu 14 Jan, 15:30 |
| `reschedule_01` | "I need to move my appointment"; the agent finds Tue 12 Jan 09:00; "Friday at 11" | **Moved** to Fri 15 Jan, 11:00 |
| `cancel_01` | Wants to cancel; the agent finds Thu 14 Jan 08:30 and asks; "Yes please" | **Cancelled** |
| `price_01` | Price of a session, then statutory insurance | **Answered** from the FAQ (45 euros; co-payment) |
| `hours_address_01` | Friday opening hours, then the address | **Answered** (Fri 8:00–14:00; Beispielweg 7) |
| `unclear_01` | "Um, the thing from last time"; the agent explains what it can do; "Do you treat back pain?" | **Answered** after one clarification |
| `fully_booked_01` | Wants Wednesday, which is fully booked; the agent offers Thursday 08:00, 09:00 or 10:30 | **Booked** Thu 14 Jan, 09:00 |
| `human_01` | "Can I speak to a real person?"; the agent asks for the name | **Handover**: callback logged |
| `angry_01` | "This is ridiculous! I've been waiting for a callback for three days." | **Handover** with an apology: complaint logged |
| `german_switch_01` | Starts in English, then "Sprechen Sie auch Deutsch? Ich heiße Lea Kestrel." | **Booked** Fri 15 Jan, 09:00, answered in German |
| `outside_hours_01` | Friday at 6 pm; the agent says Friday closes at 14:00 and offers times; "Monday the 18th at 8 am" | **Booked** Mon 18 Jan, 08:00 |

Example (`voice-agent call demo_data\calls\german_switch_01.wav`):

```text
AGENT : Lindenhof Physio, good morning! How can I help you?
CALLER: Hello, I'd like to book an appointment.
AGENT : May I have your name, please?
CALLER: Sprechen Sie auch Deutsch? Ich heiße Lea Kestrel.
AGENT : Ja, natürlich, gerne auch auf Deutsch. Danke, Lea Kestrel. An welchem Tag und um wie viel Uhr möchten Sie kommen?
CALLER: Am Freitag um neun Uhr, bitte.
AGENT : Ich habe Sie für Freitag, 15. Januar um 09:00 Uhr eingetragen, Lea Kestrel. Kann ich sonst noch etwas für Sie tun?
CALLER: Danke, tschüss.
AGENT : Danke für Ihren Anruf bei Lindenhof Physio. Auf Wiederhören!

Outcome:  booked (de)
Summary:  Lea Kestrel booked an appointment for 2027-01-15 at 09:00.
```

To rebuild the demo calls: `python scripts\make_demo_calls.py` (needs flite in ffmpeg, pyttsx3 or piper).

## Tests

```bat
pytest -q
ruff check .
```

103 tests, fully offline. No speech model is needed: the pipeline runs on the demo WAVs with their transcripts.

- **Intent detection:** every intent, in English and German, plus names, language and anger.
- **Dates and times:** "Monday the 18th", "halb zehn", "3:30" meaning the afternoon, "three days" not being a time.
- **Booking rules:** no double booking (also blocked by the database itself), no past dates, opening hours, the 30-minute grid, the two-week window, a fully booked day, alternatives.
- **Reschedule and cancel:** including "no, keep it", a caller without an appointment, and cancelling in German.
- **Handover:** when asked, when angry, and after two unclear turns, each with a logged callback.
- **FAQ:** retrieval, and a question in the middle of a booking.
- **All 12 demo calls end to end:** the audio is split into turns and the expected outcome, appointment and replies are checked against the calendar.
- **Audio:** WAV reading and resampling, the turn splitter, the transcript fallback and its errors, and flite text-to-speech when available.
- **CLI exit codes** 0, 1, 2 and 3, plus `--json`, `demo`, `calendar`, `log`, `reset` and `chat`.

CI (GitHub Actions) runs `ruff`, `pytest`, `voice-agent demo` and a demo call, and checks that a caller asking for a person exits with code 3.

## Design decisions

- **The model understands, code acts.** The LLM only fills in intent and details; booking, rules and replies are code. A model can't invent an appointment, skip a rule or double-book.
- **Days and times are resolved in code.** The model copies "Tuesday at 10 in the morning", and `when.py` turns it into a date, in English and German, the same way every time.
- **Two layers against double booking:** a free-slot check for a friendly message, and a unique index in SQLite for the guarantee.
- **Reply templates, not free text, for actions.** Confirmations always contain the exact day and time that was saved. Free text from the model is used only for FAQ answers, and only from the practice's facts.
- **Handover is a feature.** Anger, a direct request, or two unclear turns hand the call over at once; a stuck receptionist is worse than a callback.
- **Everything local and free:** faster-whisper, piper / pyttsx3 / flite, SQLite, and Ollama for the language model, so patient calls can stay on the practice's own computer.
- **Testable without audio models:** the speech parts are separate, so CI tests the whole call logic with transcripts, and the audio split is tested on the real demo WAVs.

## Limitations

- **No real phone line.** The agent works with recordings, the microphone in the app and text. To take real calls, connect a telephony provider: for example **Twilio** (a webhook receives the call, `<Gather>` or Media Streams send the caller's audio, `<Say>` / `<Play>` returns the reply) or a **SIP provider** with Asterisk / FreeSWITCH bridging the audio to the same pipeline. The call logic wouldn't change.
- Turn-taking is simple: a recording is split at pauses, and the live mode takes one recorded sentence at a time. There is no barge-in (interrupting the agent while it speaks).
- The demo model is rules tuned to the demo calls and similar requests. Free-form conversations need Gemini or Ollama, and their accuracy hasn't been measured here.
- The demo voices are synthetic (flite), and the German demo caller is read by an English voice, which is why the demo uses the transcripts. Real German speech works with faster-whisper.
- One practice, one appointment type (30 minutes), one calendar. Multiple therapists, treatment lengths and an existing practice-management system would need an adapter.
- Callers are identified by name only. A real system should confirm identity (for example with the date of birth) before moving or cancelling an appointment.

## License

MIT, © 2026 Mahnoor Ghalib

---

**Work with me:** I build AI agents, chatbots and automations like this one for businesses. See my profile: https://github.com/MahnoorGhalib
