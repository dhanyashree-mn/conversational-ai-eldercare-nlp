# services/faq.py
import csv
import os
import re
from collections import Counter
from math import sqrt

STOPWORDS = {
    "a","an","the","and","or","but","if","then","so","because","as","at","by","for","from",
    "in","into","on","onto","of","off","out","over","to","up","with","without","about",
    "is","am","are","was","were","be","been","being","do","does","did","done",
    "i","you","he","she","it","we","they","me","him","her","us","them","my","your","his",
    "their","our","mine","yours","hers","theirs","ours",
    "this","that","these","those","there","here",
    "what","which","who","whom","when","where","why","how",
    "can","could","will","would","should","may","might","must",
}

def _tokenize(text: str):
    return [w for w in re.findall(r"[a-zA-Z']+", text.lower()) if w not in STOPWORDS and len(w) > 2]

def _vec(tokens):
    return Counter(tokens)

def _cosine(a: Counter, b: Counter) -> float:
    if not a or not b:
        return 0.0
    dot = sum(a[k] * b.get(k, 0) for k in a)
    na = sqrt(sum(v*v for v in a.values()))
    nb = sqrt(sum(v*v for v in b.values()))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)

class FAQIndex:
    def __init__(self, faq_path: str):
        self.faq_path = faq_path
        self.items = []  # list of dicts: {q, a, vec}
        self.loaded = False

    def load(self):
        self.items = []
        if not os.path.exists(self.faq_path):
            self.loaded = True
            return

        with open(self.faq_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                q = (row.get("question") or "").strip()
                a = (row.get("answer") or "").strip()
                if not q or not a:
                    continue
                vec = _vec(_tokenize(q))
                self.items.append({"question": q, "answer": a, "vec": vec})

        self.loaded = True

    def answer(self, query: str, min_score: float = 0.22):
        """
        Returns (answer, matched_question, score) or (None, None, 0.0)
        """
        if not self.loaded:
            self.load()

        qvec = _vec(_tokenize(query))
        best = (0.0, None, None)

        for item in self.items:
            score = _cosine(qvec, item["vec"])
            if score > best[0]:
                best = (score, item["answer"], item["question"])

        score, ans, match_q = best
        if score >= min_score:
            return ans, match_q, score

        return None, None, score
