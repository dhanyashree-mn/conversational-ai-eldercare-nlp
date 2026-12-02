import re, csv, random
from pathlib import Path
import yaml

# Paths
CREMAD_DIR = Path(r"data\emotion\cremad\raw")
RAVDESS_DIR = Path(r"data\emotion\ravdess\raw")
OUT_DIR = Path(r"data\emotion\processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_CSV = OUT_DIR / "dataset.csv"

# Load mapping
with open(r"configs\emotion_labels.yaml", "r", encoding="utf-8") as f:
    CFG = yaml.safe_load(f)
MAP = {k.lower(): v for k, v in CFG["mapping"].items()}
TARGETS = set(CFG["target_labels"])

random.seed(42)

def map_bucket(label: str) -> str:
    return MAP.get(label.lower(), None)

# --- CREMA-D ---
# Example: 1001_DFA_ANG_XX.wav
# speaker = first 4 digits, label = 3-letter code
CREMAD_RE = re.compile(r"(?P<spk>\d{4})_[A-Z]{3}_(?P<lab>[A-Z]{3})_.*\.wav$", re.IGNORECASE)
CREMAD_MAP = {
    "ANG":"angry", "DIS":"disgust", "FEA":"fear", "HAP":"happy", "NEU":"neutral", "SAD":"sad"
}

def scan_cremad():
    rows = []
    if not CREMAD_DIR.exists():
        return rows
    for p in CREMAD_DIR.rglob("*.wav"):
        m = CREMAD_RE.search(p.name)
        if not m:
            continue
        spk = m.group("spk")
        lab3 = m.group("lab").upper()
        fine = CREMAD_MAP.get(lab3, None)
        if not fine:
            continue
        bucket = map_bucket(fine)
        if bucket not in TARGETS:
            continue
        rows.append({"path": str(p).replace("\\", "/"), "dataset": "cremad", "speaker": spk, "fine": fine, "label": bucket})
    return rows

# --- RAVDESS ---
# Example: 03-01-05-01-02-01-01.wav
# field 3 (05) encodes emotion: 01 neutral, 02 calm, 03 happy, 04 sad, 05 angry, 06 fearful, 07 disgust, 08 surprised
RAV_RE = re.compile(r"(?P<mod>\d{2})-(?P<voc>\d{2})-(?P<emo>\d{2})-(?P<int>\d{2})-(?P<sta>\d{2})-(?P<rep>\d{2})-(?P<spk>\d{2})\.wav$", re.IGNORECASE)
RAV_EMO = {
    "01":"neutral", "02":"calm", "03":"happy", "04":"sad",
    "05":"angry", "06":"fearful", "07":"disgust", "08":"surprised"
}

def scan_ravdess():
    rows = []
    if not RAVDESS_DIR.exists():
        return rows
    for p in RAVDESS_DIR.rglob("*.wav"):
        m = RAV_RE.search(p.name)
        if not m:
            continue
        spk = f"rav{m.group('spk')}"
        fine = RAV_EMO.get(m.group("emo"))
        if not fine:
            continue
        bucket = map_bucket(fine)
        if bucket not in TARGETS:
            continue
        rows.append({"path": str(p).replace("\\", "/"), "dataset": "ravdess", "speaker": spk, "fine": fine, "label": bucket})
    return rows

def speaker_stratified_split(rows, train=0.7, val=0.15, test=0.15):
    # split by speaker to avoid leak
    by_spk = {}
    for r in rows:
        by_spk.setdefault(r["speaker"], []).append(r)
    spks = sorted(by_spk.keys())
    random.shuffle(spks)
    n = len(spks)
    n_tr = max(1, int(round(train*n)))
    n_va = max(1, int(round(val*n)))
    tr_spk = set(spks[:n_tr])
    va_spk = set(spks[n_tr:n_tr+n_va])
    te_spk = set(spks[n_tr+n_va:])
    out = []
    for r in rows:
        spk = r["speaker"]
        split = "train" if spk in tr_spk else ("val" if spk in va_spk else "test")
        rr = dict(r)
        rr["split"] = split
        out.append(rr)
    return out

def main():
    cremad = scan_cremad()
    rav = scan_ravdess()
    all_rows = cremad + rav
    if not all_rows:
        print("No audio found. Place WAVs under data/emotion/cremad/raw and data/emotion/ravdess/raw.")
        return

    # basic report
    from collections import Counter
    c_ds = Counter(r["dataset"] for r in all_rows)
    c_lab = Counter(r["label"] for r in all_rows)
    print("Found:", dict(c_ds))
    print("Buckets:", dict(c_lab))

    # split by speaker
    split_rows = speaker_stratified_split(all_rows)

    # write CSV
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["path","dataset","speaker","fine","label","split"])
        w.writeheader()
        w.writerows(split_rows)

    # small summary per split
    from collections import defaultdict
    per_split = defaultdict(list)
    for r in split_rows:
        per_split[r["split"]].append(r)
    print({k: len(v) for k,v in per_split.items()})
    print(f"Wrote {OUT_CSV}")

if __name__ == "__main__":
    main()
