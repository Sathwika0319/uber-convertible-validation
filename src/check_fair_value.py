import html
import re
from pathlib import Path

import pandas as pd

from sec_helpers import sec_get


CIK = 1543151
START_DATE = "2023-11-24"
OUTPUT = Path("data/processed/uber_2028_fair_value.csv")


def clean_html(source):
    text = re.sub(r"<[^>]+>", " ", source)
    return re.sub(r"\s+", " ", html.unescape(text))


def filing_text(url):
    return clean_html(sec_get(url).text)


def contexts(text, pattern, limit=3):
    matches = list(re.finditer(pattern, text, re.IGNORECASE))
    return [text[max(0, match.start() - 250) : match.end() + 900] for match in matches[:limit]]


def note_fair_value(text):
    match = re.search(
        r"fair value of our 2028 Convertible Notes was \$\s*([\d,.]+)\s*"
        r"(million|billion) as of ([A-Za-z]+ \d{1,2}, \d{4}) and was determined "
        r"based on ([^.]+(?:\.\s*[^.]+)?)",
        text,
        re.IGNORECASE,
    )
    if not match:
        return None
    amount = float(match.group(1).replace(",", ""))
    if match.group(2).lower() == "billion":
        amount *= 1000
    return {
        "fair_value_usd_millions": amount,
        "fair_value_as_of": match.group(3),
        "valuation_basis": re.sub(r"\s+", " ", match.group(4).strip()),
        "evidence": match.group(0),
    }


submissions = sec_get(f"https://data.sec.gov/submissions/CIK{CIK:010d}.json").json()
recent = submissions["filings"]["recent"]
rows = []

for index, form in enumerate(recent["form"]):
    filing_date = recent["filingDate"][index]
    if form not in ("10-Q", "10-K") or filing_date < START_DATE:
        continue

    accession = recent["accessionNumber"][index]
    accession_path = accession.replace("-", "")
    document = recent["primaryDocument"][index]
    url = f"https://www.sec.gov/Archives/edgar/data/{CIK}/{accession_path}/{document}"
    text = filing_text(url)
    note_contexts = contexts(text, r"2028 Convertible Notes|A2028ConvertibleNote")
    disclosure = note_fair_value(text)
    evidence = disclosure["evidence"] if disclosure else " || ".join(note_contexts)
    rows.append(
        {
            "period_end": disclosure["fair_value_as_of"] if disclosure else recent["reportDate"][index],
            "filing_date": filing_date,
            "form": form,
            "accession": accession,
            "carrying_value_usd_millions": None,
            "fair_value_usd_millions": disclosure["fair_value_usd_millions"] if disclosure else None,
            "valuation_basis": disclosure["valuation_basis"] if disclosure else None,
            "matched_2028_note_text": bool(note_contexts),
            "evidence": evidence,
            "source_url": url,
        }
    )

result = pd.DataFrame(rows).sort_values("filing_date")
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
result.to_csv(OUTPUT, index=False)
print(result[[
    "period_end",
    "filing_date",
    "form",
    "accession",
    "carrying_value_usd_millions",
    "fair_value_usd_millions",
    "valuation_basis",
    "matched_2028_note_text",
]].to_string(index=False))
