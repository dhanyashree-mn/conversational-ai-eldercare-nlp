# dialogue/policy.py
from __future__ import annotations
from typing import Dict, Any

# --- Tone helpers (emotion-aware) ---
def tone_prefix(
    emotion_label: str,
    emotion_conf: float,
    enabled_for_intent: str,
    emotion_threshold: float = 0.70
) -> str:
    # Don’t decorate generic Q&A replies with emotion
    if enabled_for_intent == "general_qna":
        return ""
    # Only speak about emotion when confident
    if emotion_conf < emotion_threshold:
        return ""
    if emotion_label == "concerned":
        return "I hear some worry in your voice. "
    if emotion_label == "positive":
        return "Great! "
    return ""  # neutral / other

def soften_if_uncertain(emotion_conf: float, threshold: float = 0.70) -> str:
    return "" if emotion_conf >= threshold else " If I misunderstood, please tell me."

# --- Simple text renderers for intents ---
def build_set_reminder_reply(slots: Dict[str, Any]) -> str:
    med  = slots.get("medication") or "your tablets"
    time = slots.get("time") or "the set time"
    freq = slots.get("frequency")
    if freq:
        return f"Okay, I’ll remind you to take {med} at {time} {freq}."
    return f"Okay, I’ll remind you to take {med} at {time}."

def build_show_reminders_reply(slots: Dict[str, Any]) -> str:
    items = slots.get("reminders")
    if items:
        lines = "; ".join(items)
        return f"Here are your reminders: {lines}."
    return "You have no active reminders."

def build_cancel_reminder_reply(slots: Dict[str, Any]) -> str:
    what = slots.get("medication") or slots.get("title") or "that reminder"
    when = slots.get("time")
    if when:
        return f"Done. I’ve cancelled the reminder for {what} at {when}."
    return f"Done. I’ve cancelled {what}."

def build_summary_reply(slots: Dict[str, Any]) -> str:
    summ = slots.get("summary") or "Here’s a short summary of your note."
    return summ

def build_wellbeing_reply(slots: Dict[str, Any]) -> str:
    return "I'm here with you. How are you feeling today?"

def build_general_qna_reply(slots: Dict[str, Any]) -> str:
    ans = slots.get("answer") or "Okay. What would you like to know?"
    return ans
def build_call_contact_reply(slots: Dict[str, Any]) -> str:
    name = slots.get("contact_name") or "that contact"
    phone = slots.get("contact_phone") or ""
    if phone:
        return f"I can help you call {name}. Please press the call button to start the call. If this is an emergency, call 999 or 112."
    return f"I couldn't find a phone number for {name}. Please ask someone to add it in contacts."

def build_show_quick_dials_reply() -> str:
    return "Here are your quick dial contacts. Tap a button to call."

# --- Main: one return point; tone-aware wrapper ---
def handle_intent(
    intent: str,
    slots: Dict[str, Any],
    emotion_label: str = "neutral",
    emotion_conf: float = 1.0,
    emotion_threshold: float = 0.70   # NEW: configurable
) -> str:
    if intent == "set_medication_reminder":
        reply_text = build_set_reminder_reply(slots)
    elif intent == "show_reminders":
        reply_text = build_show_reminders_reply(slots)
    elif intent == "cancel_reminder":
        reply_text = build_cancel_reminder_reply(slots)
    elif intent == "summarise_note":
        reply_text = build_summary_reply(slots)
    elif intent == "wellbeing_check":
        reply_text = build_wellbeing_reply(slots)
    elif intent == "call_nurse":
        reply_text = build_call_nurse_reply(slots)
    elif intent == "call_contact":
        reply_text = build_call_contact_reply(slots)

    elif intent == "show_quick_dials":
        reply_text = build_show_quick_dials_reply()
    else:
        reply_text = build_general_qna_reply(slots)
    

    prefix = tone_prefix(emotion_label, emotion_conf, intent, emotion_threshold)
    suffix = soften_if_uncertain(emotion_conf, threshold=emotion_threshold)
    return prefix + reply_text + suffix
