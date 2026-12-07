# Interview guide: AI Voice Receptionist

## 30-second summary

> "It's a voice receptionist for a physiotherapy practice. Audio is split into caller turns with an energy-based VAD, and transcribed locally with faster-whisper; without a model, it falls back to transcripts, which is how CI runs. Each turn goes to an LLM behind a `complete(system, user)` interface (demo rules, Gemini or Ollama), which only returns structured understanding: intent, name, day and time as said, language and anger. Everything after that is code: days and times are resolved in `when.py`; a dialogue policy fills the booking details; a SQLite calendar enforces the rules (past, opening hours, 30-minute grid, two-week window) with a partial unique index against double booking; FAQ questions use retrieval plus the LLM; and handover happens on request, anger or two unclear turns. Replies come from English and German templates and are spoken with piper, pyttsx3 or flite. Every call is logged with a summary. 103 offline tests, including all 12 demo calls end to end."

## Code walk-through

**`agent.py`**: `Receptionist` holds the shared parts (LLM, calendar, FAQ). `start_call()` returns a `CallSession`.
- `handle(text)`:
  1. `_understand` sends `UNDERSTAND_SYSTEM` plus what the agent is currently waiting for ("the caller's name", "a day and time", "yes or no"), so a bare "Ida Merriweather." is read as a name.
  2. `Understanding.from_reply` validates the JSON: unknown intents become `unclear`, names are trimmed, and the language is normalised.
  3. Language switching: German switches the call to German at once; English switches back only on a real request, not on "OK" or a name.
  4. `_decide` is the policy, in priority order: anger → handover; "human" → handover; a pending handover waits for the name; a new task (book / reschedule / cancel) resets the details; FAQ intents are answered, and a booking in progress continues with its next question; goodbye; then `_progress` for the active task; otherwise unclear, which becomes a handover after `MAX_UNCLEAR`.
- `_progress` is the booking state machine. It needs a name; for reschedule and cancel, it finds the appointment; then a day; then a time (offering that day's free times); then it books or moves through the calendar. A `BookingError` turns into a reply that explains the rule and offers alternatives. Cancelling needs an explicit yes.
- `finish()` builds the call facts, asks the LLM for a one-sentence summary, logs the call and links the callback to it.

**`calendar.py`**: opening hours give the slots (`slot_times`).
- `check_day` and `check_slot` raise `BookingError` with a code: `past`, `closed`, `outside_hours`, `off_grid`, `outside_window` or `taken`.
- `book()` inserts and maps an `IntegrityError` from the partial unique index (`(day, time) WHERE status = 'booked'`) to `taken`, so a cancelled slot can be booked again.
- `alternatives()` returns the free times closest to the wish on the same day, or the next free days.
- `build_demo_calendar()` is seeded (40% booked, Wednesday full, plus fixed slots the demo calls depend on), so the results are reproducible.

**`when.py`**: weekday names (today counts), today / tomorrow / morgen, "next week Tuesday", "the 18th", "18.01.", "20 January", ISO dates. For times: "10 in the morning", "2 pm", "3:30", "half past ten", "halb zehn" (9:30), "um neun Uhr", and a bare number only when the agent asked for a time. Hours 1–7 without am/pm are read as the afternoon, because the practice opens at 8.

**`faq.py`**: token overlap weighted by IDF, with question words counted half, umlaut folding and naive plural stripping. Up to two facts go to `FAQ_SYSTEM`, which must answer only from them, in the caller's language. The demo model returns the best fact.

**`speech.py`**:
- `read_wav` converts any PCM WAV to mono 16 kHz float32.
- `split_turns` measures the RMS of 30 ms frames against a threshold from the noise floor and the peak; a pause of 0.8 s or more ends a turn, and fragments shorter than 0.25 s are dropped.
- `transcribe_call` chooses faster-whisper (each segment separately) or the `.txt` transcript next to the WAV.
- `tts_backend` / `synthesize` handle piper, pyttsx3, ffmpeg's flite filter, or none.

**`pipeline.py`**: `run_call` takes the file through the turns, the session and the summary, with optional spoken replies. `run_demo_calls` runs each demo call on its own fresh calendar. `check_call` compares the outcome, language, appointment (also in the calendar itself), previous slot, topics, callback and expected reply text.

## Likely questions

**Why not let the LLM handle the whole conversation with function calling?**
For a receptionist, the risky parts are actions: booking the wrong day, double-booking, booking in the past. A model that only fills a small, validated structure, with deterministic code deciding and acting, is predictable and testable. It would still work with function calling: the tools would be `book`, `move`, `cancel` and `handover`, with the same calendar rules behind them.

**How do you prevent double booking under concurrency?**
Two layers. `is_free` gives a friendly message, but the guarantee is the partial unique index on `(day, time)` for booked rows: two simultaneous inserts can't both succeed, and the loser gets `taken` with alternatives.

**Why resolve dates in code instead of asking the model for ISO dates?**
Models get relative dates wrong, especially weekdays and "today". The model copies the phrase, and `when.py` resolves it against the calendar's "now", the same way every time, in two languages, and it's unit-tested.

**How do you handle German?**
The understanding step reports the language of each turn. The session switches to German at once and stays there unless the caller clearly makes a new request in English. Replies are templates in both languages, and FAQ facts exist in both.

**When does it hand over?**
When the caller asks for a person, is angry (complaints shouldn't be handled by a bot), or after two unclear turns in a row. The callback is logged with the name, the caller ID and the reason.

**How would you connect a real phone line?**
- **Twilio:** an incoming call hits a webhook, `<Gather input="speech">` or a Media Stream (WebSocket) delivers audio, and the agent's reply is returned with `<Say>` or `<Play>` of the TTS file. One `CallSession` per Call SID.
- **SIP:** Asterisk or FreeSWITCH bridges RTP audio to the same pipeline.

Barge-in and streaming STT would be the next improvements for natural turn-taking.

**Why faster-whisper and these TTS engines?**
They're free and run locally, so patient audio never leaves the practice. faster-whisper (CTranslate2, int8) runs well on a normal CPU. pyttsx3 uses the Windows voices with no download, piper sounds much more natural, and flite is a tiny fallback.

**How is it tested without speech models?**
STT is behind an interface with a transcript fallback, so all call logic runs on text in CI. The audio part that doesn't need a model, splitting turns at pauses, is tested on the real demo WAVs (exactly one segment per transcript line).

**What about privacy and consent?**
Tell callers that they're talking to an automated receptionist and that calls are logged. Keep everything local, delete recordings after transcription, and limit what the log stores.

**What would you add next?**
A real phone line (Twilio), streaming STT with barge-in, identity checks before changes (for example the date of birth), multiple therapists and treatment types, SMS confirmations, and an evaluation set of real anonymised calls.
