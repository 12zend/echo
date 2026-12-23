"""IF97 region 1 Table 2 (R7-97(2012)) extractor.

Reads the text layer of a page extracted from IF97-Rev.pdf (page 7 of the release) and prints
`index I J n` for each of the 34 terms of Eq. (7). Each coefficient is kept as the printed
decimal string (mantissa digits and exponent), so no rounding happens before Rust reads it.

Usage: python3 extract_if97_table2.py <page-7 text file> > rows.txt
"""

import re
import sys

txt = open(sys.argv[1], encoding="utf-8").read().replace("–", "-")
mant = r"(\d\.\d{3} \d{3} \d{3} \d{3} \d{2})"
pat = re.compile(r"(\d+) (\d+) (-?\d+) (-? ?)" + mant + r"(?: × 10(-?\d+))?")
rows = []
for m in pat.finditer(txt):
    idx, i_, j_, sgn, man, ex = m.groups()
    sign = "-" if "-" in sgn else ""
    rows.append((int(idx), int(i_), int(j_), sign + man.replace(" ", "") + "e" + (ex or "0")))
rows.sort()
if len(rows) != 34:
    raise SystemExit(f"expected 34 terms, found {len(rows)}")
for r in rows:
    print(*r)
