import re

from sec_helpers import sec_get


cik = 1543151
submissions = sec_get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json").json()
recent = submissions["filings"]["recent"]

for index, form in enumerate(recent["form"]):
    if form in ("10-Q", "10-K"):
        accession = recent["accessionNumber"][index].replace("-", "")
        url = (
            f"https://www.sec.gov/Archives/edgar/data/{cik}/"
            f"{accession}/{recent['primaryDocument'][index]}"
        )
        print(form, recent["filingDate"][index], url)
        break

text = re.sub(r"<[^>]+>", " ", sec_get(url).text)
text = re.sub(r"\s+", " ", text)
for match in list(re.finditer(r"2028 Notes|0\.875%", text))[:6]:
    print("\n..." + text[max(0, match.start() - 200) : match.end() + 350] + "...")
