import sys
import os
from datetime import date

from edgar import Company, set_identity


set_identity(os.environ["SEC_USER_AGENT"])

cik = int(sys.argv[1])
since = sys.argv[2] if len(sys.argv) > 2 else "2023-01-01"
f = Company(cik).get_filings(
    form="8-K",
    filing_date=(since, date.today().isoformat()),
).to_pandas()
f = f.rename(columns={"filing_date": "filingDate"})
c = f[
    f["items"].fillna("").str.contains("1.01|2.03", regex=True)
]
print(c[["filingDate", "accession_number", "items", "primaryDocument"]].to_string(index=False))