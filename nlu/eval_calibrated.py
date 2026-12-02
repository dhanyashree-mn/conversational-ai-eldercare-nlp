import json
import pandas as pd
from pathlib import Path
from joblib import load
from sklearn.metrics import f1_score, accuracy_score

CAL_MODEL = Path(r"models\intent_baseline_calibrated.joblib")
ASR_TEST  = Path(r"data\intents\utterances_asr_test.csv")
OUT_JSON  = Path(r"eval\intent_baseline_calibrated.json")

pipe = load(CAL_MODEL)
df = pd.read_csv(ASR_TEST)

proba = pipe.predict_proba(df["asr_text"])
classes = pipe.classes_
pred   = classes[proba.argmax(1)]

acc   = accuracy_score(df["intent"], pred)
macro = f1_score(df["intent"], pred, average="macro")

maxp = proba.max(1)
s = pd.Series(maxp)
suggested = float(s.quantile(0.30))  # flag ~30% lowest-confidence as “clarify”

out = {
  "accuracy": round(acc,4),
  "macro_f1": round(macro,4),
  "suggested_threshold": round(suggested,2),
  "max_prob_stats": {
    "p10": round(float(s.quantile(0.10)),2),
    "p25": round(float(s.quantile(0.25)),2),
    "p50": round(float(s.quantile(0.50)),2),
    "p75": round(float(s.quantile(0.75)),2),
    "p90": round(float(s.quantile(0.90)),2)
  }
}
OUT_JSON.write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
