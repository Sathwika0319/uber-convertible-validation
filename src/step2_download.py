import pathlib
import re
import sys

from sec_helpers import folder_files, sec_get


cik, ticker, accession = int(sys.argv[1]), sys.argv[2], sys.argv[3]
folder = (
    f"https://www.sec.gov/Archives/edgar/data/{cik}/"
    f"{accession.replace('-', '')}"
)
output_dir = pathlib.Path(f"data/raw/{ticker}/{accession}")
output_dir.mkdir(parents=True, exist_ok=True)

files = [
    name
    for name in folder_files(folder)
    if name.lower().endswith((".htm", ".txt")) and "index" not in name.lower()
]
print("files in filing:", files)

for name in files:
    (output_dir / name).write_bytes(sec_get(f"{folder}/{name}").content)
    print("saved", name)

keys = [
    "Conversion Rate",
    "Conversion Price",
    "Maturity Date",
    "Interest Rate",
    "Optional Redemption",
    "Fundamental Change",
    "Make-Whole",
    "Settlement",
    "Physical Settlement",
    "Cash Settlement",
    "Combination Settlement",
    "Convertible Senior Notes",
    "CUSIP",
]

for path in sorted(output_dir.iterdir()):
    text = re.sub(r"<[^>]+>", " ", path.read_text(errors="ignore"))
    text = re.sub(r"\s+", " ", text)
    print(f"\n=== {path.name} ({len(text):,} chars) ===")
    for key in keys:
        match = re.search(re.escape(key) + r".{0,300}", text)
        if match:
            print(f"[{key}] ...{match.group(0)}")