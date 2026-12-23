from pathlib import Path
import math
import re
import json
from collections import Counter
#DOC_PATH = Path("data/hr_policy.txt")
DOC_PATH = Path(__file__).parent / "data/hr_policy.txt"

text = DOC_PATH.read_text(encoding="utf-8")

#chunk 
def chunk_by_section (raw_text):
    pieces = raw_text.split('\n\n')
    chunk = []
    for piece in pieces :
        cleaned = piece.strip()
        if cleaned:
            chunk.append(cleaned)
    return chunk
print(len(text)) 
chunks = chunk_by_section(text)
#print(len(chunks))

# inspect 

print(f'Tota chunk : {len(chunks)}\n')
for i ,chunk in enumerate(chunks , start =1):
    n_words = len(chunk.split())
    #print(n_words > 30 )
    print(f"[{i}] {n_words:>3} words | {chunk.splitlines()[0]}")

print(chunks[1])

text = (Path(__file__).parent / "data/hr_policy.txt").read_text(encoding="utf-8")
chunks = [p.strip() for p in text.split("\n\n") if p.strip()]
def tokens(s):
    return re.findall(r"[a-z0-9]+", s.lower())
N = len(chunks)
df = Counter(w for c in chunks for w in set(tokens(c)))
def idf(word):
    return math.log((N + 1) / (df.get(word, 0) + 1)) + 1
def embed(s):
    tf = Counter(tokens(s))
    return {w: count * idf(w) for w, count in tf.items()}
vectors = [embed(c) for c in chunks]
def cosine(a, b):
    dot = sum(a[w] * b.get(w, 0) for w in a)
    len_a = math.sqrt(sum(v * v for v in a.values()))
    len_b = math.sqrt(sum(v * v for v in b.values()))
    return dot / (len_a * len_b) if len_a and len_b else 0.0
print(f"Chunks: {N} | Distinct words (dimensions): {len(df)}\n")
print("Chunk 3 (Carry Forward) - top 5 weighted words:")
top5 = sorted(vectors[2].items(), key=lambda kv: kv[1], reverse=True)[:5]
for word, weight in top5:
    print(f"  {word:<10} {weight:.2f}")
print("\nSimilarity of 'Carry Forward' to each chunk:")
for i, v in enumerate(vectors, start=1):
    score = cosine(vectors[2], v)
    print(f"  [{i}] {chunks[i-1].splitlines()[0]:<45} {score:.2f}")


HERE = Path(__file__).parent
text = (HERE / "data/hr_policy.txt").read_text(encoding="utf-8")
chunks = [p.strip() for p in text.split("\n\n") if p.strip()]
STOPWORDS = {"to", "the", "of", "a", "is", "and", "or", "in", "on", "be",
             "for", "can", "it", "an", "are", "with", "than", "at", "per"}
def tokens(s):
    # Lowercase, keep letters/digits only, then drop stopwords.
    return [w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOPWORDS]


N = len(chunks)
df = Counter(w for c in chunks for w in set(tokens(c)))


def idf(word):
    return math.log((N + 1) / (df.get(word, 0) + 1)) + 1


def embed(s):
    return {w: c * idf(w) for w, c in Counter(tokens(s)).items()}
index = []
for i, chunk in enumerate(chunks, start=1):
    heading = chunk.splitlines()[0]
    is_policy = bool(re.match(r"^\d+\.", heading))
    index .append({
        "id": i,                    
        "heading": heading,            
        "text": chunk,                
        "searchable": is_policy,     
        "vector": embed(chunk),       })
    

store = {"N": N, "df": dict(df), "records": index}
out_path = HERE / "data/index.json"
out_path.write_text(json.dumps(store), encoding="utf-8")
loaded = json.loads(out_path.read_text(encoding="utf-8"))
print(f"Saved {len(store['records'])} records -> loaded {len(loaded['records'])}")
print(f"index.json size: {out_path.stat().st_size / 1024:.1f} KB")
r = loaded["records"][2]
print("\nRecord 3 holds:")
print(f"  id={r['id']}  heading='{r['heading']}'  searchable={r['searchable']}")
print(f"  text   : {r['text'][:60]}...")
print(f"  vector : {len(r['vector'])} non-zero words, e.g. "
      f"{dict(list(r['vector'].items())[:3])}")

skipped = [x["heading"] for x in loaded["records"] if not x["searchable"]]
print(f"\nNot searchable: {skipped}")


same = loaded["records"][2]["vector"] == index[2]["vector"]
print(f"Round trip identical: {same}")

# ---------- STEP 4: RETRIEVE ----------
def retrieve(question, k=3):                      
    q_vec = embed(question)                      
    scored = []                                   
    for rec in index:                             
        if not rec["searchable"]:                 
            continue                              
        score = cosine(q_vec, rec["vector"])      
        scored.append((score, rec))              
    scored.sort(key=lambda pair: pair[0], reverse=True)  
    return scored[:k]                  

test_questions = [                                
    "How many paid leave days can I carry forward?",
    "Can I work from home?",
    "When does the cafeteria open?",
    "How long is the notice period?",
    "Do I get a bonus?", 
    'What happens to my leave when I resign?'                      
]

for q in test_questions:                          
    print(f"\nQ: {q}")                            
    for score, rec in retrieve(q):                
        print(f"  {score:.2f}  [{rec['id']}] {rec['heading']}")

MIN_SCORE = 0.15                                  # below this, the match is too weak to trust


def build_prompt(question, k=2):                  
    results = retrieve(question, k)               
    results = [(s, rec) for s, rec in results if s >= MIN_SCORE]  
    if not results:                               
        return None                              
    context = "\n\n".join(f"[{rec['id']}] {rec['text']}" for s, rec in results)  
    prompt = f"""You are an HR assistant. Answer using ONLY the context below.
Cite the source number like [3]. If the answer is not in the context, say "I don't know."
Context:
{context}

Question: {question}
Answer:"""                                        
    return prompt                                 


for q in ["How many paid leave days can I carry forward?", "Do I get a bonus?"]:  
    p = build_prompt(q)                           
    print("\n" + "=" * 60)                       
    print(p if p else f"Q: {q}\n-> No chunk scored above {MIN_SCORE}. Skip the LLM: answer \"I don't know.\"")