# Client guide: AI Voice Receptionist

## 30-second pitch

> "Your phone is answered every time, even during treatments and at lunchtime. The receptionist answers questions about opening hours, prices and your address, and books, moves or cancels appointments straight into your calendar, without ever double-booking. When a caller is upset, asks for a person, or wants something it can't handle, it takes their name and puts a callback on your list. You see every call as a transcript with a one-line summary."

## What you get

- **A receptionist that answers calls** in English and German, and books, moves and cancels appointments within your opening hours.
- **Answers from your own information:** your hours, prices, address, insurance rules and services, taken from a simple file you can edit. It doesn't make things up.
- **A callback list:** every handover has the caller's name and the reason ("asked for a person", "complaint").
- **A call log:** a transcript and a one-line summary of every call, for example "Clara Redfern moved her appointment from Tuesday 09:00 to Friday 11:00."
- **A dashboard** in the browser with today's calendar, the call log and the open callbacks. You can also test the receptionist by typing.
- **Setup, adjustments and a handover:** your FAQ, your opening hours and appointment types, your wording, and connection to your phone line (see below).

## How a call works, in simple words

1. The caller speaks. The speech is turned into text, on your computer.
2. The AI works out what the caller wants and picks out the name, day and time.
3. For questions, it looks up the answer in your practice information.
4. For appointments, it checks the calendar: is it in the future, within opening hours, and still free? If not, it offers the nearest free times.
5. It answers out loud.
6. If it's unsure, if the caller is upset, or if the caller asks for a person, it promises a callback and puts it on your list.

## Questions clients ask

**"Can it double-book or book outside our hours?"**
No. Those rules are checked in the program, not left to the AI, and the database itself refuses a second booking for the same slot.

**"What happens if it doesn't understand someone?"**
It says what it can help with. If it still doesn't understand, it takes the caller's name and asks a colleague to call back. Nobody gets stuck in a loop.

**"Is patient data safe?"**
It can run entirely on your own computer: speech-to-text, the AI model and text-to-speech are all local and free. Nothing has to go to the cloud. With a cloud model, we use one with a data-processing agreement.

**"Does it work with our phone number?"**
The demo works with recordings, a microphone and text. For live calls, it's connected to a phone service such as Twilio or your SIP provider. Your number can forward to it, for example only when the line is busy or outside opening hours.

**"Can it use our practice software's calendar?"**
The demo has its own calendar. Connecting to your system (for example through its booking interface) is a separate step; the rules stay the same.

**"What does it cost to run?"**
Locally, nothing per call. A phone line costs a few cents per minute with providers like Twilio.

**"Can callers tell it's an AI?"**
Yes, and they should know. We add a short sentence at the start of the call that says so.

## Demo script (3 minutes)

1. Open the app. In **Text chat**, type: "I'd like to book an appointment", then "My name is Jonas Fairbank", then "Tuesday at 10 in the morning". The booking appears in the calendar on the right.
2. Type the same booking again as someone else: the slot is taken, and the agent offers the nearest free times.
3. In **Voice call**, pick `german_switch_01` and click **Process call**: the caller switches to German, and so does the agent, with spoken replies.
4. Pick `angry_01`: the agent apologises, takes the name, and a callback appears in the list.
5. Pick `fully_booked_01`: Wednesday is full, so it offers Thursday.
6. In a terminal: `voice-agent demo` shows **12/12 demo calls passed**.

All demo data is fictional: an invented practice, invented callers, and caller IDs that are all zeros.
