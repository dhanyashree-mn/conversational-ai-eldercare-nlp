import pandas as pd
from pathlib import Path
from joblib import load, dump
from sklearn.calibration import CalibratedClassifierCV

PIPE_PATH = Path(r"models\intent_baseline.joblib")
VAL_CSV   = Path(r"data\intents\val.csv")
OUT_PATH  = Path(r"models\intent_baseline_calibrated.joblib")

pipe = load(PIPE_PATH)
val = pd.read_csv(VAL_CSV)

# Use the already-fitted TF-IDF to transform VAL, then calibrate the LR head
tfidf = pipe.named_steps["tfidf"]
clf   = pipe.named_steps["clf"]   # this is the fitted LogisticRegression

X_val = tfidf.transform(val["text"])
y_val = val["intent"]

cal = CalibratedClassifierCV(
    estimator=clf,          # <- updated arg name
    method="isotonic",
    cv="prefit"
)
cal.fit(X_val, y_val)

# Put the calibrated wrapper back into the pipeline
pipe.named_steps["clf"] = cal
dump(pipe, OUT_PATH)
print(f"Saved calibrated pipeline -> {OUT_PATH}")
