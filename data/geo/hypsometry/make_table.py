"""Build the hypsometric node table used by echo-geo (T-0091 revision).

Input: NOAA NGDC, "Hypsographic Curve of Earth's Surface from ETOPO1"
(Eakins & Sharman 2012), Table 1 histogram: one row per integer elevation z [m]
with the area [km^2] of the 1 arc-minute grid cells at that elevation.
Only the area statistics are used. No location information is read or kept.

Output: nodes.csv with columns `cum_area_fraction` (fraction of the total area
at elevations <= z) and `elevation_m` (z). These are the nodes of the monotone
cubic (Fritsch-Butland / PCHIP) quantile function in echo-geo/src/hypsometry.rs.
The nodes are chosen greedily: at each step the node is added where the
interpolation error (in metres, against the exact step quantile) is largest,
until the error is below the tolerance or the node count limit is reached.

Usage (the xls is not committed; pass its path):
    python3 make_table.py <h2.xls> [--pylib <dir containing xlrd>] [--out nodes.csv]

Requires numpy and scipy (scipy only for PCHIP in this script, as a cross-check
of the Rust implementation, which is tested against the same node values).
Terms: (planet terrain, card pending)
"""

import argparse
import sys

import numpy as np


def load_histogram(xls_path, pylib):
    if pylib:
        sys.path.insert(0, pylib)
    import xlrd  # noqa: E402

    sheet = xlrd.open_workbook(xls_path).sheets()[0]
    rows = [(sheet.cell_value(r, 0), sheet.cell_value(r, 1)) for r in range(1, sheet.nrows)]
    rows.sort(key=lambda t: t[0])
    z = np.array([r[0] for r in rows], dtype=float)
    a = np.array([r[1] for r in rows], dtype=float)
    keep = a > 0.0
    return z[keep], a[keep]


def stats(z, a):
    total = a.sum()
    land = a[z > 0].sum() / total
    sea_level = a[z == 0].sum() / total
    ocean_le0 = a[z <= 0].sum() / total
    mean_ocean_le0 = (a[z <= 0] * z[z <= 0]).sum() / a[z <= 0].sum()
    mean_land = (a[z > 0] * z[z > 0]).sum() / a[z > 0].sum()
    return {
        "total_km2": total,
        "land_fraction_z_gt_0": land,
        "sea_level_fraction_z_eq_0": sea_level,
        "ocean_fraction_z_le_0": ocean_le0,
        "mean_ocean_depth_m": -mean_ocean_le0,
        "mean_land_elevation_m": mean_land,
        "min_m": z.min(),
        "max_m": z.max(),
    }


def greedy_nodes(z, a, tol_m, max_nodes, n_eval=200001):
    from scipy.interpolate import PchipInterpolator

    total = a.sum()
    cum = np.cumsum(a) / total
    cum[-1] = 1.0
    ug = np.linspace(0.0, 1.0, n_eval)[1:-1]
    # Exact quantile: the smallest elevation whose cumulative fraction reaches u.
    z_exact = z[np.minimum(np.searchsorted(cum, ug, side="left"), len(z) - 1)]

    sea_index = int(np.where(z == 0)[0][0])
    selected = {0, len(z) - 1, sea_index}
    while True:
        order = sorted(selected)
        cu = cum[order]
        zz = z[order]
        interp = PchipInterpolator(cu, zz, extrapolate=True)
        pred = interp(np.clip(ug, cu[0], cu[-1]))
        err = np.abs(pred - z_exact)
        worst = int(np.argmax(err))
        if err[worst] <= tol_m or len(selected) >= max_nodes:
            break
        k = int(min(np.searchsorted(cum, ug[worst], side="left"), len(z) - 1))
        if k in selected:
            break
        selected.add(k)
    order = sorted(selected)
    return order, err.max(), err


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("xls")
    parser.add_argument("--pylib", default=None)
    parser.add_argument("--out", default="nodes.csv")
    parser.add_argument("--tol-m", type=float, default=5.0)
    parser.add_argument("--max-nodes", type=int, default=200)
    args = parser.parse_args()

    z, a = load_histogram(args.xls, args.pylib)
    s = stats(z, a)
    for key, value in s.items():
        print(f"{key}: {float(value)!r}")

    order, worst, err = greedy_nodes(z, a, args.tol_m, args.max_nodes)
    cum = np.cumsum(a) / a.sum()
    cum[-1] = 1.0
    print(f"nodes: {len(order)}, max quantile error: {worst:.3f} m")
    near = err[np.abs(np.interp(np.linspace(0, 1, len(err) + 2)[1:-1], cum, z)) < 200.0]
    if near.size:
        print(f"max error within +-200 m of sea level: {near.max():.3f} m")

    with open(args.out, "w", encoding="utf-8") as f:
        f.write("cum_area_fraction,elevation_m\n")
        for k in order:
            f.write(f"{float(cum[k])!r},{float(z[k]):.1f}\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
