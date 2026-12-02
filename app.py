# app.py
from __future__ import annotations
import os
import json
import uuid
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Dict, Any
import re
from collections import deque
from datetime import datetime, timezone
# ...
from reminders.scheduler import ReminderScheduler
from actions.reminders import create as create_reminder_action, list_pending, cancel_by_id, cancel_fuzzy, get_one
from services.summarizer import summarise_text as summarise_text

from services.faq import FAQIndex



# in-memory queue of due events (most recent first)
DUE_EVENTS = deque(maxlen=100)
SCHEDULER: ReminderScheduler | None = None

from reminders.store import init_db

from flask import Flask, request, jsonify, render_template

# app.py (add near the top)
import yaml
BASE_DIR = Path(__file__).resolve().parent
CONFIGS_DIR = BASE_DIR / "configs"
THRESHOLDS_YAML = CONFIGS_DIR / "thresholds.yaml"
FAQ = FAQIndex(str(BASE_DIR / "data" / "faq.csv"))
FAQ.load()  # optional but nice
def load_thresholds():
    defaults = {"intent_threshold": 0.60, "emotion_threshold": 0.70}
    try:
        with open(THRESHOLDS_YAML, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        for k in defaults.keys():
            if k in data and isinstance(data[k], (int, float)):
                defaults[k] = float(data[k])
    except Exception:
        # keep defaults if file missing or invalid
        pass
    return defaults

THRESHOLDS = load_thresholds()
CONTACTS_YAML = CONFIGS_DIR / "contacts.yaml"

CONTACTS_YAML = CONFIGS_DIR / "contacts.yaml"

def load_quick_dials():
    """
    Returns:
      - quick_dials: list of dicts [{key,name,phone}, ...]
      - by_key: dict mapping key->dict
    """
    quick_dials = []
    try:
        with open(CONTACTS_YAML, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        items = data.get("quick_dials", [])
        if isinstance(items, list):
            for item in items:
                if not isinstance(item, dict):
                    continue
                key = str(item.get("key") or "").strip().lower()
                name = str(item.get("name") or "").strip() or key.title()
                phone = str(item.get("phone") or "").strip()
                if key:
                    quick_dials.append({"key": key, "name": name, "phone": phone})
    except Exception:
        pass

    by_key = {c["key"]: c for c in quick_dials}
    return quick_dials, by_key

QUICK_DIALS, QUICK_DIALS_BY_KEY = load_quick_dials()


GREETING_RE = re.compile(r"\b(hi|hello|hey|good (morning|afternoon|evening))\b", re.I)
SMALLTALK_RE = re.compile(r"\b(how (are|r) (you|ya)|what(?:'s| is) up|hows? it going)\b", re.I)

def rule_intent(text: str):
    t = (text or "").lower().strip()

    if GREETING_RE.search(t) or SMALLTALK_RE.search(t):
        return "wellbeing_check", {"checkin": "I'm here. How are you feeling today?"}, 0.9

    if re.search(r"\b(remind|set (an )?alarm|set .*reminder)\b", t):
        # naive slot parse
        med = None
        m = re.search(r"(tablet|medicin|pill|insulin|bp|blood pressure|metformin|paracetamol)", t)
        if m: med = m.group(0)
        time = None
        m = re.search(r"\b(\d{1,2}(:\d{2})?\s?(am|pm)?)\b", t)
        if m: time = m.group(1)
        return "set_medication_reminder", {"medication": med, "time": time}, 0.8

    if re.search(r"\b(cancel|delete|remove)\b.*\b(reminder|alarm)\b", t):
        return "cancel_reminder", {}, 0.8

    if re.search(r"\b(show|list|what|which)\b.*\b(reminders?)\b", t):
        return "show_reminders", {}, 0.8

    if re.search(r"\b(summary|summari[sz]e|summari[sz]ing|tldr|tl;dr|make.*short|shorten)\b", t):
        return "summarise_note", {}, 0.7
    
    # Show quick dials
    if re.search(r"\b(show|list|display|open)\b.*\b(quick dials|contacts|dial list|speed dial)\b", t):
        return "show_quick_dials", {}, 0.9

    # Call contact (call/phone/dial + a known key)
    if re.search(r"\b(call|phone|dial)\b", t):
        # Try to match a configured contact key inside the text
        for k in QUICK_DIALS_BY_KEY.keys():
            if re.search(rf"\b{re.escape(k)}\b", t):
                return "call_contact", {"contact_key": k}, 0.95

        # Also handle common phrases if keys differ (optional)
        # e.g. "car driver" -> key "driver"
        if re.search(r"\bcar driver\b", t) and "driver" in QUICK_DIALS_BY_KEY:
            return "call_contact", {"contact_key": "driver"}, 0.95


    return "general_qna", {}, 0.5


# ASR
from asr.whisper_wrapper import transcribe
# Dialogue policy (tone-aware)
from dialogue.policy import handle_intent
# Emotion
from emotion.infer import predict as predict_emotion

# Optional: NLU (intent). If missing, we fall back to a simple default.
try:
    from nlu.infer import predict_intent  # expected to return (intent, slots, conf)
    HAS_NLU = True
except Exception:
    HAS_NLU = False


UPLOAD_DIR = BASE_DIR / "data" / "requests"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)

# --- small utility: ensure 16kHz mono WAV (for emotion model) ---
def convert_to_wav_16k_mono(input_path: Path) -> Path:
    out_path = input_path.with_suffix(".16k.wav")
    cmd = [
        "ffmpeg", "-hide_banner", "-y",
        "-i", str(input_path),
        "-ac", "1",
        "-ar", "16000",
        "-f", "wav",
        str(out_path)
    ]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"FFmpeg conversion failed: {e}")
    return out_path

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")

@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})

@app.get("/api/due")
def api_due():
    """
    Return recent 'due' events. Use ?clear=1 to also clear the queue after reading.
    """
    clear = request.args.get("clear") in ("1", "true", "yes")
    data = list(DUE_EVENTS)
    if clear:
        DUE_EVENTS.clear()
    return jsonify({"due": data, "count": len(data)})

@app.post("/api/reminders")
def api_create_reminder():
    """
    JSON body options:
      - title: str (optional, e.g., "take tablets")
      - medication: str (optional)
      - due_utc: ISO8601 Z (e.g., "2025-10-30T18:00:00Z")  OR
      - due_local: "HH[:MM][am/pm]" plus optional "date": "YYYY-MM-DD", "tz": "Europe/London"
    """
    data = request.get_json(silent=True) or {}
    title = data.get("title")
    medication = data.get("medication")
    due_utc_iso = data.get("due_utc")
    due_local = data.get("due_local")
    date_str = data.get("date")
    tz_name = data.get("tz") or "Europe/London"

    from datetime import date as _date
    on_date = None
    if date_str:
        try:
            y, m, d = map(int, date_str.split("-"))
            on_date = _date(y, m, d)
        except Exception:
            return jsonify({"error": "Invalid date; expected YYYY-MM-DD"}), 400

    try:
        res = create_reminder_action(
            title=title,
            medication=medication,
            due_utc_iso=due_utc_iso,
            due_local_hm=due_local,
            on_date=on_date,
            tz_name=tz_name,
        )
        item = get_one(res.id)
        return jsonify({"ok": True, "id": res.id, "item": item}), 201
    except ValueError as ve:
        return jsonify({"ok": False, "error": str(ve)}), 400
    except Exception as e:
        return jsonify({"ok": False, "error": "server_error"}), 500

@app.get("/api/reminders")
def api_list_reminders():
    # pending | done | cancelled | all
    status = request.args.get("status", default="pending").lower()
    limit = request.args.get("limit", default=100, type=int)

    if status == "all":
        # show everything: pending + done + cancelled
        from reminders.store import list_reminders as _list_all
        items = _list_all(status=None, limit=limit)
    else:
        if status not in {"pending", "done", "cancelled"}:
            status = "pending"
        if status == "pending":
            from actions.reminders import list_pending
            items = list_pending(limit=limit)
        else:
            # done/cancelled -> read directly from store
            from reminders.store import list_reminders as _list_by
            items = _list_by(status=status, limit=limit)

    return jsonify({"items": items, "count": len(items), "status": status}), 200


@app.delete("/api/reminders/<int:rid>")
def api_cancel_reminder(rid: int):
    ok = cancel_by_id(rid)
    return jsonify({"ok": ok, "id": rid}), (200 if ok else 404)

@app.post("/api/reminders/cancel")
def api_cancel_fuzzy():
    """
    JSON body: { "title_contains": "tablet", "due_utc": "2025-10-30T18:00:00Z" } (either or both)
    """
    data = request.get_json(silent=True) or {}
    title_contains = data.get("title_contains")
    due_utc = data.get("due_utc")
    if not title_contains and not due_utc:
        return jsonify({"error": "Provide title_contains and/or due_utc"}), 400
    n = cancel_fuzzy(title_contains=title_contains, due_utc_iso=due_utc)
    return jsonify({"ok": True, "cancelled": n}), 200


@app.route("/api/voice", methods=["POST"])
def api_voice():
    if "audio" not in request.files:
        return jsonify({"error": "No audio file with field name 'audio'"}), 400

    f = request.files["audio"]
    if not f.filename:
        return jsonify({"error": "Empty filename"}), 400

    # --- defaults to avoid UnboundLocalError ---
    text = ""
    intent = "general_qna"
    slots: Dict[str, Any] = {}
    intent_conf = 0.0
    emotion_label = "neutral"
    emotion_conf = 0.0
    reply = "Sorry, I didn’t catch that. Could you say it again?"

    # save upload
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    uid = uuid.uuid4().hex[:8]
    raw_dir = UPLOAD_DIR / f"{ts}_{uid}"
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_path = raw_dir / f.filename
    f.save(str(raw_path))

    # convert for emotion (best-effort)
    try:
        wav16_path = convert_to_wav_16k_mono(raw_path)
    except Exception:
        wav16_path = None  # keep going; emotion stays neutral

    # ASR (best-effort)
    try:
        asr = transcribe(str(raw_path))
        text = (asr.get("text") or "").strip()
    except Exception:
        asr = {"model": None, "latency_ms": None, "rt_factor": None}
        # keep defaults; reply stays generic

    # Intent (best-effort)
    try:
        if text:
            if HAS_NLU:
                try:
                    it, sl, ic = predict_intent(text)
                    if ic is None or ic < THRESHOLDS["intent_threshold"]:
                        it, sl, ic = rule_intent(text)
                except Exception:
                    it, sl, ic = rule_intent(text)
            else:
                it, sl, ic = rule_intent(text)

            intent, slots, intent_conf = it, sl, ic

            # Hard override: summary keywords should always become summarise_note
            t = (text or "").lower()
            if re.search(r"\b(summary|summari[sz]e|summari[sz]ing|tldr|tl;dr|shorten|make.*short)\b", t):
                intent = "summarise_note"
                intent_conf = max(float(intent_conf or 0.0), 0.9)

    except Exception as e:
        print("[WARN] intent inference failed:", e)
        # keep defaults

    
    # Emotion (best-effort)
    try:
        if wav16_path is not None:
            emo = predict_emotion(str(wav16_path))
            emotion_label = emo.get("label", emotion_label)
            emotion_conf  = float(emo.get("confidence", emotion_conf))
    except Exception:
        pass  # keep neutral defaults

    # --- INTEGRATE REMINDER ACTIONS FOR VOICE INTENTS ---
    try:
        slots = slots or {}

        # 1) Set medication reminder: actually create a reminder
        if intent == "set_medication_reminder":
            lower_text = (text or "").lower()

            # Guess medication if not present in slots
            med = slots.get("medication")
            if not med:
                if "tablet" in lower_text:
                    med = "tablets"
                elif "pill" in lower_text:
                    med = "pills"
                else:
                    med = "your tablets"

            # Guess time if not present in slots
            time_str = slots.get("time")
            if not time_str:
                if " at " in lower_text:
                    time_str = lower_text.split(" at ", 1)[1].strip()
                else:
                    time_str = "this time"

            try:
                res = create_reminder_action(
                    title=f"take {med}",
                    medication=med,
                    due_utc_iso=None,
                    due_local_hm=time_str,
                    on_date=None,
                    tz_name="Europe/London",
                )
                slots["reminder_id"] = res.id
                slots["medication"] = med
                slots["time"] = time_str
                slots["create_ok"] = True
            except Exception:
                slots["create_ok"] = False

        # 2) Show reminders: fetch pending reminders and pass into slots
        elif intent == "show_reminders":
            try:
                items = list_pending(limit=20)
            except Exception:
                items = []

            if items:
                lines = []
                for it in items:
                    rid = it.get("id")
                    title = it.get("title", "reminder")
                    due_local = it.get("due_local") or it.get("due_utc") or ""
                    if due_local:
                        lines.append(f"{rid}: {title} at {due_local}")
                    else:
                        lines.append(f"{rid}: {title}")
                slots["reminders"] = lines
            else:
                slots["reminders"] = []

        # 3) Cancel reminder: cancel the most recent pending reminder
        elif intent == "cancel_reminder":
            try:
                pending = list_pending(limit=1)
            except Exception:
                pending = []

            if pending:
                target = pending[0]
                rid = target.get("id")
                ok = cancel_by_id(rid)
                slots["cancel_ok"] = ok
                slots["medication"] = target.get("medication") or target.get("title")
                slots["time"] = target.get("due_local") or target.get("due_utc")
                slots["cancelled_id"] = rid
            else:
                slots["cancel_ok"] = False

    except Exception as e:
        print("[WARN] reminder integration failed:", e)

    slots = slots or {}

    if intent == "summarise_note":
        summary = summarise_text(text, max_sentences=2)
        slots["summary"] = summary if summary else "I couldn't summarise that — please try again with a bit more detail."

    elif intent == "general_qna":
        ans, match_q, score = FAQ.answer(text)
        if ans:
            slots["answer"] = ans
        else:
            slots["answer"] = "I don’t have that in my saved knowledge yet. You can add it to data/faq.csv."
    # Always attempt to build a reply

    # --- call nurse action payload (UI uses this to render a button) ---
    # --- quick dial action payload (UI uses this to render buttons) ---
    action = None

    if intent == "call_contact":
        ck = (slots or {}).get("contact_key") or ""
        ck = str(ck).strip().lower()
        contact = QUICK_DIALS_BY_KEY.get(ck)

        if contact:
            slots["contact_name"] = contact["name"]
            slots["contact_phone"] = contact["phone"]
            action = {
                "type": "dial",
                "label": f"Call {contact['name']}",
                "tel": contact["phone"],
                "key": contact["key"],
            }
        else:
            # Unknown contact
            action = {"type": "dial", "label": "Contact not found", "tel": ""}

    elif intent == "show_quick_dials":
        action = {
            "type": "quick_dials",
            "items": [
                {"key": c["key"], "label": c["name"], "tel": c["phone"]}
                for c in QUICK_DIALS
            ]
        }

    try:
        reply = handle_intent(
            intent=intent,
            slots=slots,
            emotion_label=emotion_label,
            emotion_conf=emotion_conf,
            emotion_threshold=THRESHOLDS["emotion_threshold"],
        )
    except Exception:
        # last-resort fallback
        reply = "Okay. What would you like to know?"

    # response
    return jsonify({
        "transcript": text,
        "intent": intent,
        "intent_conf": intent_conf,
        "debug_slots": slots, 
        "emotion": {"label": emotion_label, "confidence": emotion_conf},
        "reply": reply,
        "action": action,
        "asr_meta": {
            "model": asr.get("model") if isinstance(asr, dict) else None,
            "latency_ms": asr.get("latency_ms") if isinstance(asr, dict) else None,
            "rt_factor": asr.get("rt_factor") if isinstance(asr, dict) else None,
        }
    }), 200

# Ensure DB schema exists
init_db()

def _on_reminder_due(rem: dict):
    """
    rem contains: id, title, medication, due_utc, tz, status, created_at
    We’ll push a friendly message for the UI.
    """
    msg = {
        "id": rem["id"],
        "title": rem.get("title") or "reminder",
        "medication": rem.get("medication"),
        "due_utc": rem.get("due_utc"),
        "tz": rem.get("tz"),
        "message": f"⏰ Due now: {rem.get('title') or 'reminder'}",
        "at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
    }
    DUE_EVENTS.appendleft(msg)
    # Optional: print to server logs too
    print(f"[REMINDER DUE] {msg['message']} (id={msg['id']}, due={msg['due_utc']})")

# Start background scheduler
SCHEDULER = ReminderScheduler(on_due=_on_reminder_due, interval_seconds=30)
SCHEDULER.start()


if __name__ == "__main__":
    # For local dev only; use a production WSGI server otherwise
    app.run(host="0.0.0.0", port=5000, debug=True)
