from pathlib import Path

#DOC_PATH = Path("data/hr_policy.txt")
DOC_PATH = Path(__file__).parent / "data/hr_policy.txt"

text = DOC_PATH.read_text(encoding="utf-8")


print(text) 