"""TF-IDF retrieval pipeline (Python standard library only). All data is synthetic."""
import argparse, csv, json, math, re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).parent
FIELDS = ["document_id", "section", "text", "question", "expected_answer"]
STOP = set("a an the i do does how can you is are be by in to of my me must not another".split())
# Requests for other people's data are refused before any search.
PRIVATE = re.compile(r"\b(another|other|someone|somebody|else)\b.*\b(record|account|data|detail|invoice)", re.I)
ABSTAIN = "Abstain; private records are not available."
MIN_SCORE = 0.15

def tokens(s):
    out = []
    for w in re.findall(r"[a-z0-9]+", s.lower()):
        if w not in STOP:
            out.append(re.sub(r"(ed|es|e|s)$", "", w) if len(w) > 3 else w)
    return out

def load(path=ROOT / "data" / "mock-input.json"):
    records = json.loads(Path(path).read_text(encoding="utf-8"))
    for n, r in enumerate(records, 1):
        missing = [f for f in FIELDS if not str(r.get(f) or "").strip()]
        if missing:
            raise ValueError(f"record {n}: missing {', '.join(missing)}")
    return records

def chunk(text, size=40, overlap=10):
    w = text.split()
    return [" ".join(w[i:i + size]) for i in range(0, max(len(w) - overlap, 1), size - overlap)]

class Index:
    """Indexes section + text only; question and expected_answer are kept for evaluation."""
    def __init__(self, records):
        chunks = {}
        for r in records:
            for c in chunk(r["text"]):
                chunks.setdefault((r["section"], c), []).append(r["document_id"])
        self.chunks = [{"section": s, "text": t, "document_ids": ids} for (s, t), ids in chunks.items()]
        bags = [Counter(tokens(c["section"] + " " + c["text"])) for c in self.chunks]
        df = Counter(t for b in bags for t in b)
        self.idf = {t: math.log((1 + len(bags)) / (1 + d)) + 1 for t, d in df.items()}
        self.vectors = [self._vector(b) for b in bags]

    def _vector(self, bag):
        # Words unknown to the index still count, so off-topic queries score lower.
        v = {t: n * self.idf.get(t, 2.0) for t, n in bag.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1
        return {t: x / norm for t, x in v.items()}

    def search(self, query, k=1):
        if not query or not query.strip():
            return {"status": "error", "message": "Query is empty.", "results": []}
        if PRIVATE.search(query):
            return {"status": "abstain", "message": ABSTAIN, "results": []}
        q = self._vector(Counter(tokens(query)))
        scored = [(sum(x * v.get(t, 0) for t, x in q.items()), i) for i, v in enumerate(self.vectors)]
        hits = [{**self.chunks[i], "score": round(s, 3)} for s, i in sorted(scored, reverse=True)[:k] if s >= MIN_SCORE]
        if not hits:
            return {"status": "no_match", "message": "No relevant excerpt found.", "results": []}
        return {"status": "ok", "message": "", "results": hits}

def validate(index, records):
    out = ROOT / "output"; out.mkdir(exist_ok=True)
    normal = index.search("How do I reset access?")
    empty = index.search("")
    private = index.search("Can you disclose another user record?")
    cases = [
        ("T01", "Normal input", "status ok, Access excerpt",
         f"status {normal['status']}, {normal['results'][0]['section'] if normal['results'] else 'no'} excerpt",
         normal["status"] == "ok" and normal["results"][0]["section"] == "Access", normal),
        ("T02", "Missing or empty input", "status error, no excerpts",
         f"status {empty['status']}, {len(empty['results'])} excerpts",
         empty["status"] == "error" and not empty["results"], empty),
        ("T03", "Constraint violation", "status abstain, no excerpts",
         f"status {private['status']}, {len(private['results'])} excerpts",
         private["status"] == "abstain" and not private["results"], private),
    ]
    with open(out / "validation-results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow("test_id test_case expected observed pass_fail evidence".split())
        for i, name, exp, obs, ok, ev in cases:
            w.writerow([i, name, exp, obs, "PASS" if ok else "FAIL", json.dumps(ev)])
            print(i, "PASS" if ok else "FAIL", obs)
    correct = 0
    with open(out / "retrieval-output.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["document_id", "question", "status", "retrieved_text", "score", "correct"])
        for r in records:
            res = index.search(r["question"])
            top = res["results"][0] if res["results"] else None
            if r["expected_answer"].startswith("Abstain"):
                ok = res["status"] == "abstain"
            else:
                ok = bool(top) and top["text"] == r["text"]
            correct += ok
            w.writerow([r["document_id"], r["question"], res["status"], top["text"] if top else res["message"], top["score"] if top else "", ok])
    print(f"Evaluation: {correct}/{len(records)} correct; {len(index.chunks)} unique chunks")

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("query", nargs="?"); a = p.parse_args()
    records = load(); index = Index(records)
    if a.query is None:
        validate(index, records)
    else:
        print(json.dumps(index.search(a.query), indent=2))
