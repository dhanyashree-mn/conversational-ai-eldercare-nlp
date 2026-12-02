# nlu/infer.py
import os
import re

HAS_TRANSFORMERS = False
_MODEL = None
_TOKENIZER = None

def _lazy_load_transformers(model_dir="models/intent_distilbert"):
    global HAS_TRANSFORMERS, _MODEL, _TOKENIZER
    if _MODEL is not None and _TOKENIZER is not None:
        return True

    if not os.path.isdir(model_dir):
        return False

    try:
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        import torch
        HAS_TRANSFORMERS = True
    except Exception:
        return False

    try:
        _TOKENIZER = AutoTokenizer.from_pretrained(model_dir)
        _MODEL = AutoModelForSequenceClassification.from_pretrained(model_dir)
        _MODEL.eval()
        return True
    except Exception:
        _MODEL = None
        _TOKENIZER = None
        return False

def _rule_intent(text: str) -> str:
    t = (text or "").lower().strip()

    # Summary intent triggers
    if re.search(r"\b(summary|summarise|summarize|shorten|make it shorter|tl;dr|tldr)\b", t):
        return "summarise_note"

    # Reminder triggers (keep aligned with your existing intents)
    if re.search(r"\b(remind me|set .*reminder|medication reminder|pill reminder)\b", t):
        return "set_medication_reminder"

    if re.search(r"\b(show|list|what are).*(reminders?)\b", t):
        return "show_reminders"

    if re.search(r"\b(cancel|delete|remove).*(reminder)\b", t):
        return "cancel_reminder"

    if re.search(r"\b(how are you|i feel|feeling|not well|anxious|sad|lonely)\b", t):
        return "wellbeing_check"

    return "general_qna"

def predict_intent(text: str) -> str:
    """
    Returns one of:
    cancel_reminder, general_qna, set_medication_reminder, show_reminders, summarise_note, wellbeing_check
    """
    # Try model first (if present)
    if _lazy_load_transformers():
        try:
            import torch
            inputs = _TOKENIZER(text, return_tensors="pt", truncation=True, padding=True)
            with torch.no_grad():
                logits = _MODEL(**inputs).logits
            pred_id = int(torch.argmax(logits, dim=-1).item())

            # If your model has id2label configured, use it
            if hasattr(_MODEL.config, "id2label") and _MODEL.config.id2label:
                label = _MODEL.config.id2label.get(pred_id)
                if label:
                    return label

            # Fallback mapping if id2label isn't set
            # IMPORTANT: adjust this order to match your training label order if needed.
            fallback_labels = [
                "cancel_reminder",
                "general_qna",
                "set_medication_reminder",
                "show_reminders",
                "summarise_note",
                "wellbeing_check",
            ]
            if 0 <= pred_id < len(fallback_labels):
                return fallback_labels[pred_id]
        except Exception:
            pass

    # Otherwise rule-based fallback
    return _rule_intent(text)
