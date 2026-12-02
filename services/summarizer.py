# services/summarizer.py (replace content with this)
import re

def summarise_text(text: str, max_sentences: int = 2) -> str:
    if not text:
        return ""

    t = text.lower()

    # Extract key facts
    bp = re.search(r"blood pressure.*?(high|normal|low)", t)
    dizzy = "dizzy" in t or "dizziness" in t
    dehydrated = "dehydrated" in t or "dehydration" in t
    gel = "pain relief gel" in t or "pain relief" in t
    physio = "physiotherapist" in t or "physio" in t
    clinic = "clinic" in t or "clinic visit" in t
    hospital = "hospital" in t
    appointment = re.search(r"appointment.*?(tomorrow|monday|next week|\d{1,2}\s?(am|pm))", t)
    call = "call my son" in t or "call my daughter" in t or "call my" in t

    points = []

    if clinic:
        points.append("Visited clinic")
    if hospital or hospital and dehydrated:
        points.append("Went to hospital")
    if dizzy:
        points.append("Felt dizzy")
    if dehydrated:
        points.append("Is dehydrated")
    if bp:
        points.append(f"BP is {bp.group(1)}")
    if physio:
        points.append("Physio visited home")
    if gel:
        points.append("Applied pain relief gel")
    if appointment:
        points.append("Has follow-up appointment")
    if call:
        points.append("Needs to call family")

    # Build final summary
    if not points:
        # fallback compression
        sents = re.split(r"[.!?]", text)
        first = sents[0].strip().capitalize()
        return first if first else ""

    return ". ".join(points[:max_sentences])
