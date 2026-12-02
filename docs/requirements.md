# Project Requirements (v1)

## Scope (MVP)
- Core loop: ASR → NLU (intent + emotion) → Dialogue policy → Action → TTS  
- Features:
  - Reminders: create / show / cancel
  - Summarise short clinic-style notes (1–3 sentences)
  - Wellbeing check (empathetic reply; optional check-in reminder)
  - General QnA: help / repeat / slow / stop
- Storage: local reminders + anonymised logs
- Accessibility: confirmations, repeat-back, Slow Mode
- Evaluation: WER, macro-F1 (intent & emotion), ROUGE, scripted task success/latency

## Out of scope (v1)
- Medical advice/emergencies, external calendars/contacts, multi-user profiles, long free chat

## Intents & Slots
- set_medication_reminder — req: medication, time|datetime; opt: repeat (once/daily/weekly), date, note
- show_reminders — opt: date_range
- cancel_reminder — req: reminder_id OR (medication + time/date)
- summarise_note — req: note_text; opt: length (short/very_short)
- wellbeing_check — opt: symptom
- general_qna — help / repeat / slow / stop

## Example Utterances (seed)
- set: “Remind me to take Metformin at 6 pm.” | “Every morning 8, Amlodipine.”
- show: “Show my reminders today.” | “Any reminders this week?”
- cancel: “Cancel the Metformin reminder at 6.” | “Delete my 8 am reminder.”
- summarise: “Summarise this note.” | “One-line summary, please.”
- wellbeing: “I feel dizzy today.” | “I’m a bit down.”
- qna: “What can you do?” | “Repeat that.” | “Slow down.”

## NLU Output Contract (to policy)
```json
{ 
  "intent":"set_medication_reminder",
  "intent_conf":0.92,
  "slots":{"medication":"Metformin","time":"18:00","repeat":"daily"},
  "emotion":"concerned",
  "emotion_conf":0.80,
  "asr_conf":0.85,
  "raw_text":"remind me to take metformin at 6 pm every day"
}
