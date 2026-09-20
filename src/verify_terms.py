import pathlib
import re


CHECKS = [
    "13.7848",
    "72.54",
    "0.875%",
    "December 1, 2028",
    "December 5, 2026",
    "130%",
    "Fundamental Change",
    "Make-Whole",
    "CUSIP",
    "capped call",
    "Cash Settlement",
    "Combination Settlement",
]


for path in sorted(pathlib.Path("data/raw/UBER").rglob("*.htm")):
    text = re.sub(r"<[^>]+>", " ", path.read_text(errors="ignore"))
    text = re.sub(r"\s+", " ", text)
    print(f"\n##### {path}")
    for key in CHECKS:
        hits = [match.start() for match in re.finditer(re.escape(key), text)]
        print(f"[{key}] {len(hits)} hits")
        for hit in hits[:2]:
            print("    ..." + text[max(0, hit - 150) : hit + 250] + "...")
