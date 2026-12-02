# eval/split_intents.py
import csv, os, random
from collections import defaultdict

SRC = r"data\intents\utterances.csv"
OUT_DIR = r"data\intents"
random.seed(42)

def main():
    with open(SRC, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    by_intent = defaultdict(list)
    for r in rows:
        by_intent[r["intent"]].append(r)

    train, val, test = [], [], []
    for intent, items in by_intent.items():
        random.shuffle(items)
        n = len(items)
        n_train = max(1, int(0.7 * n))
        n_val   = max(1, int(0.15 * n))
        n_test  = max(1, n - n_train - n_val)
        split = (items[:n_train], items[n_train:n_train+n_val], items[n_train+n_val:])
        train += split[0]; val += split[1]; test += split[2]

    for name, part in [("train",train),("val",val),("test",test)]:
        path = os.path.join(OUT_DIR, f"{name}.csv")
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["text","intent"])
            w.writeheader(); w.writerows(part)
        print(f"Wrote {path}  ({len(part)} rows)")

if __name__ == "__main__":
    main()
