from pathlib import Path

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