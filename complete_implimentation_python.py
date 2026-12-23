from pathlib import Path
from collections import Counter
import json
import math
import re
import urllib.error
import urllib.request

try:
    import numpy as np
    from sentence_transformers import SentenceTransformer
    NEURAL = True
except ImportError:
    NEURAL = False

HERE = Path(__file__).parent
DOC_PATH = HERE / "data" / "hr_policy.txt"
INDEX_PATH = HERE / "data" / "index.json"

NEURAL_MODEL = "all-MiniLM-L6-v2"
LEXICAL_MIN_SCORE = 0.15
NEURAL_MIN_SCORE = 0.30
OLLAMA_URL = "http://localhost:11434/api/chat"
LLM_MODEL = "llama3.2"

STOPWORDS = {"to", "the", "of", "a", "is", "and", "or", "in", "on", "be",
             "for", "can", "it", "an", "are", "with", "than", "at", "per"}
SUFFIXES = ["ations", "ation", "ments", "ment", "ing", "ed", "es", "s"]

eval_set = [
    ("How many days of paid leave do I get per year?", 2),
    ("How many paid leave days can I carry forward?", 3),
    ("Do I need a medical certificate for sick leave?", 4),
    ("What time do I have to be online for meetings?", 5),
    ("How many days can I work from home?", 6),
    ("How long does reimbursement take?", 7),
    ("How long is the notice period?", 8),
    ("Is lunch subsidised in the cafeteria?", 9),
    ("What happens to my leave when I resign?", 8),
    ("Can I roll over leave to next year?", 3),
]
unanswerable = ["Do I get a bonus?", "What is the dress code?"]


# ---------- STEP 1: LOAD AND CHUNK ----------
def chunk_by_section(raw_text):
    return [p.strip() for p in raw_text.split("\n\n") if p.strip()]


chunks = chunk_by_section(DOC_PATH.read_text(encoding="utf-8"))


# ---------- STEP 2: EMBED (lexical, with stemming) ----------
def stem(word):
    for suffix in SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[:-len(suffix)]
    return word


def tokens(s):
    return [stem(w) for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOPWORDS]


N = len(chunks)
df = Counter(w for c in chunks for w in set(tokens(c)))


def idf(word):
    return math.log((N + 1) / (df.get(word, 0) + 1)) + 1


def embed(s):
    return {w: c * idf(w) for w, c in Counter(tokens(s)).items()}


def cosine(a, b):
    dot = sum(a[w] * b.get(w, 0) for w in a)
    len_a = math.sqrt(sum(v * v for v in a.values()))
    len_b = math.sqrt(sum(v * v for v in b.values()))
    return dot / (len_a * len_b) if len_a and len_b else 0.0


# ---------- STEP 3: STORE ----------
index = []
for i, chunk in enumerate(chunks, start=1):
    heading = chunk.splitlines()[0]
    index.append({
        "id": i,
        "heading": heading,
        "text": chunk,
        "searchable": bool(re.match(r"^\d+\.", heading)),
        "vector": embed(chunk),
    })

INDEX_PATH.write_text(json.dumps({"N": N, "df": dict(df), "records": index}), encoding="utf-8")
records = [r for r in index if r["searchable"]]

if NEURAL:
    model = SentenceTransformer(NEURAL_MODEL)
    neural_vecs = model.encode([r["text"] for r in records], normalize_embeddings=True)


# ---------- STEP 4: RETRIEVE ----------
def retrieve_lexical(question, k=3):
    q_vec = embed(question)
    scored = [(cosine(q_vec, r["vector"]), r) for r in records]
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return scored[:k]


def retrieve_neural(question, k=3):
    q_vec = model.encode([question], normalize_embeddings=True)[0]
    scores = neural_vecs @ q_vec
    order = np.argsort(-scores)[:k]
    return [(float(scores[i]), records[i]) for i in order]


retrievers = {"lexical": (retrieve_lexical, LEXICAL_MIN_SCORE)}
if NEURAL:
    retrievers["neural"] = (retrieve_neural, NEURAL_MIN_SCORE)

ACTIVE = "neural" if NEURAL else "lexical"
retrieve, MIN_SCORE = retrievers[ACTIVE]


# ---------- STEP 5: AUGMENT THE PROMPT ----------
def build_prompt(question, k=2):
    results = [(s, r) for s, r in retrieve(question, k) if s >= MIN_SCORE]
    if not results:
        return None
    context = "\n\n".join(f"[{r['id']}] {r['text']}" for s, r in results)
    return f"""You are an HR assistant. Answer using ONLY the context below.
Cite the source number like [3]. If the answer is not in the context, say "I don't know."

Context:
{context}

Question: {question}
Answer:"""


# ---------- STEP 6: CALL THE LLM (Ollama, dry run if not running) ----------
def ask_llm(prompt):
    body = json.dumps({
        "model": LLM_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {"temperature": 0},
    }).encode("utf-8")
    req = urllib.request.Request(OLLAMA_URL, data=body,
                                 headers={"content-type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return json.loads(resp.read().decode("utf-8"))["message"]["content"]
    except urllib.error.HTTPError as e:
        return f"[Ollama error {e.code}: {e.read().decode('utf-8')[:200]}]"
    except urllib.error.URLError:
        return None


def answer(question):
    prompt = build_prompt(question)
    if prompt is None:
        return "I don't know."
    reply = ask_llm(prompt)
    if reply is None:
        return "[DRY RUN - Ollama is not running. Prompt that would be sent:]\n" + prompt
    return reply


# ---------- STEPS 7-8: EVALUATE ----------
def rank_of(retriever, question, expected_id):
    for position, (score, rec) in enumerate(retriever(question, k=len(records)), start=1):
        if rec["id"] == expected_id:
            return position, score
    return None, 0.0


def evaluate(label, retriever, min_score):
    results = [rank_of(retriever, q, expected) for q, expected in eval_set]
    ranks = [pos for pos, _ in results]
    n = len(ranks)
    unans = [retriever(q, 1)[0][0] for q in unanswerable]
    answered = sum(retriever(q, 1)[0][0] >= min_score for q, _ in eval_set)
    refused = sum(s < min_score for s in unans)
    print(f"{label:<8} recall@1 {sum(r <= 1 for r in ranks) / n:.0%} | "
          f"recall@3 {sum(r <= 3 for r in ranks) / n:.0%} | "
          f"MRR {sum(1 / r for r in ranks) / n:.2f} | "
          f"answered {answered}/{n} | refused {refused}/{len(unanswerable)}")
    print(f"         lowest score of a correct chunk: {min(s for _, s in results):.2f} | "
          f"highest score on an unanswerable question: {max(unans):.2f}")


if __name__ == "__main__":
    print(f"Chunks: {N} | Active retriever: {ACTIVE}\n")
    for name, (fn, threshold) in retrievers.items():
        evaluate(name.upper(), fn, threshold)
    if not NEURAL:
        print("\n(neural retriever skipped: pip install sentence-transformers to enable it)")
    print("\n" + "=" * 60)
    for q in ["Do I get a bonus?", "How many paid leave days can I carry forward?"]:
        print(f"\nQ: {q}\n{answer(q)}")