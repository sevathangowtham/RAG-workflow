import math
import re 
from collections import Counter

docs = [
    "Employees get 18 days of paid leave per year.",
    "Unused paid leave can be carried forward up to 6 days.",
    "The office cafeteria is open from 9 am to 6 pm.",
]
question = "How many paid leave days can I carry forward?"


def tokens (text) :
    return re.findall(r"[a-z0-9]+" , text.lower())

N = len(docs)
df = Counter(word for d in docs for word in set(tokens(d)))

def embed(text):
    tf = Counter(tokens(text))
    return {w: c * (math.log((N + 1) / (df[w] + 1)) + 1) for w, c in tf.items()}

def cosine(a, b):
    dot = sum(a[w] * b.get(w, 0) for w in a)
    norm_a = math.sqrt(sum(v * v for v in a.values()))
    norm_b = math.sqrt(sum(v * v for v in b.values()))
    return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0

index = [(d, embed(d)) for d in docs]
q_vec = embed(question)
ranked = sorted(index, key=lambda item: cosine(q_vec, item[1]), reverse=True)
top_chunks = [d for d, _ in ranked[:1]]
context = "\n".join(f"[{i}] {c}" for i, c in enumerate(top_chunks, 1))

prompt = f"""Answer using only the context. Cite the source number.
If the answer is not there, say you do not know.

Context:
{context}

Question: {question}"""

print(prompt)