"""Horizons の生の応答（horizons_fetch.sh の出力）から、data/cosmos の表を作る。

使い方: python3 -I data/cosmos/horizons_parse.py <生の応答のディレクトリ> data/cosmos

出力：
  horizons_j2000_states.toml   J2000.0 TDB の太陽系重心基準の状態（km、km/s、km^3/s^2）
  horizons_geocentric_check.csv 地球中心の太陽・月の照合点（km、ICRF、幾何学的）
"""

import re
import sys

NAMES = {
    "10": ("Sun", "sun"),
    "199": ("Mercury", "mercury"),
    "299": ("Venus", "venus"),
    "399": ("Earth", "earth"),
    "301": ("Moon", "moon"),
    "499": ("Mars", "mars"),
    "599": ("Jupiter", "jupiter"),
    "699": ("Saturn", "saturn"),
    "799": ("Uranus", "uranus"),
    "899": ("Neptune", "neptune"),
}
ORDER = ["10", "199", "299", "399", "301", "499", "599", "699", "799", "899"]
NUM = r"([-+]?\d\.\d+E[-+]\d+)"
VEC = re.compile(
    r"X =\s*" + NUM + r"\s+Y =\s*" + NUM + r"\s+Z =\s*" + NUM
    + r"\s*\n\s*VX=\s*" + NUM + r"\s+VY=\s*" + NUM + r"\s+VZ=\s*" + NUM
)
GM_RE = re.compile(r"GM[ ,]*\(?km\^3/s\^2\)?\s*=\s*([\d.]+)")
CHECK_ROW = re.compile(
    r"^(\d+\.\d+) = A\.D\. (\S+ \S+) TDB\s*\n\s*X =\s*" + NUM + r"\s+Y =\s*" + NUM + r"\s+Z =\s*" + NUM,
    re.M,
)


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def soe(text):
    return re.search(r"\$\$SOE(.*?)\$\$EOE", text, re.S).group(1)


def states_toml(raw):
    lines = [
        "# JPL Horizons の J2000.0（TDB）の太陽系重心（SSB）基準の状態ベクトル（ICRF、幾何学的、光行差なし）。",
        "# 取得と変換：data/cosmos/horizons_fetch.sh と data/cosmos/horizons_parse.py。",
        "# 単位：位置 km、速度 km/s、GM km^3/s^2。Terms: PH-18-002",
        "# 天体の中心：太陽・水星〜海王星は惑星の中心（系の重心 5〜9 ではない）、地球は 399、月は 301（地球・月重心 3 ではない）。",
        "# GM は各天体のヘッダ（同じ取得結果、DE441）。params/astro の値との照合は tests/ephemeris.rs で行う。",
        "",
        "[source]",
        'name = "JPL Horizons (https://ssd.jpl.nasa.gov/horizons/), ephemeris DE441"',
        "epoch_jd_tdb = 2451545.0",
        'epoch_note = "J2000.0 (2000-01-01 12:00:00 TDB)"',
        'frame = "ICRF, solar system barycenter"',
        'units = "position km, velocity km/s, GM km^3 s^-2"',
        'query_api = "https://ssd.jpl.nasa.gov/api/horizons.api (version 1.2)"',
        'retrieved = "2026-12-22"',
        "",
    ]
    for code in ORDER:
        text = read(f"{raw}/j2000_{code}.txt")
        m = VEC.search(soe(text))
        if m is None:
            raise SystemExit(f"no state vector in j2000_{code}.txt")
        x, y, z, vx, vy, vz = [float(v) for v in m.groups()]
        gm = float(GM_RE.search(text).group(1))
        name, key = NAMES[code]
        lines += [
            f"[body.{key}]",
            f'name = "{name}"',
            f'horizons_id = "{code}"',
            f"gm_km3_s2 = {gm!r}",
            f"position_km = [{x!r}, {y!r}, {z!r}]",
            f"velocity_km_s = [{vx!r}, {vy!r}, {vz!r}]",
            "",
        ]
    return "\n".join(lines)


def check_csv(raw):
    out = ["jd_tdb,date_tdb,body,target_center,x_km,y_km,z_km"]
    for code, fname in (("10", "geo_10.txt"), ("301", "geo_301.txt")):
        rows = CHECK_ROW.findall(soe(read(f"{raw}/{fname}")))
        if len(rows) != 13:
            raise SystemExit(f"{fname}: expected 13 rows, got {len(rows)}")
        for jd, date, x, y, z in rows:
            out.append(f"{jd},{date},{NAMES[code][0]},Earth,{x},{y},{z}")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    raw_dir, out_dir = sys.argv[1], sys.argv[2]
    with open(f"{out_dir}/horizons_j2000_states.toml", "w", encoding="utf-8") as f:
        f.write(states_toml(raw_dir))
    with open(f"{out_dir}/horizons_geocentric_check.csv", "w", encoding="utf-8") as f:
        f.write(check_csv(raw_dir))
    print("wrote", out_dir)
