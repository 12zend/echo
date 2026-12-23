"""IAPWS R1-76(2014) Table 1 extractor.

Reads the text layer of Surf-H2O-2014.pdf and writes the rows
`t_C, sigma_exp, uncertainty, sigma_calc_printed, diff_printed` (mN/m) as CSV.

Usage: python3 extract_surface_table.py <release text file> <output csv>
"""

import re
import sys

txt = open(sys.argv[1], encoding="utf-8").read()
pat = re.compile(r"^\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$", re.M)
rows = [m.groups() for m in pat.finditer(txt)]
with open(sys.argv[2], "w", encoding="utf-8") as f:
    f.write(
        "# IAPWS R1-76(2014) Table 1 (Surf-H2O-2014): t_C, sigma_exp_mN_per_m, uncertainty_mN_per_m, "
        "sigma_calc_mN_per_m, difference_mN_per_m\n"
    )
    f.write("t_c,sigma_exp_mn_per_m,unc_mn_per_m,sigma_calc_printed_mn_per_m,diff_printed_mn_per_m\n")
    for r in rows:
        f.write(",".join(r) + "\n")
print(len(rows), "rows")
