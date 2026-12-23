"""Fit Hapke regolith parameters to the ROLO lunar disk model (Kieffer & Stone 2005, Table 4).

This is echo's own fit, not a published Hapke fit. It is deterministic: there are no
random numbers, and every optimizer starts from fixed values.

Procedure
- Per-band scale: Table 4 holds the coefficients before the Apollo adjustment of Sec. 4.2, so the
  absolute level jumps between bands (mean 2.7 %, up to 9.5 %), which is a calibration effect of
  the instrument, not the Moon. Following the idea of Sec. 4.2 (one factor per band, the phase
  dependence is kept), each band is multiplied by smooth(lambda) / A(7 deg), where smooth is the
  least-squares quadratic of A(7 deg) in wavelength over the 20 bands. The Apollo spectra are not
  used here (assumption of echo): weak real features (< a few percent) are smoothed away too.
- Reference band 553.8 nm: fit w, h, B0, b, c with theta_bar = 20 deg (the disk-integrated
  value of Helfenstein & Veverka 1987, Table 1). Then h, B0 and theta_bar are kept fixed for
  all bands (the lead's decision).
- Every other band: fit w, b, c with h, B0, theta_bar fixed.
- Residual: ln(Phi_model(g)) - ln(A_ROLO(g)) on the grid 2..97 deg (the ROLO validity range
  is 1.55..97 deg).
- Phi_model is the disk-integrated reflectance (1/pi) * integral (I/F) mu dOmega, which
  equals integral f_r mu0 mu dOmega with f_r = (I/F)/(pi mu0), the same normalization as
  echo_optmat::regolith::phase_function.

The ROLO side (Eq. 10 of Kieffer & Stone 2005) keeps the phase polynomial and the two
exponential and cosine terms. The sun-longitude and libration terms are set to zero, as in
the paper's average over the lunar cycle.

Usage (from any directory):
    python3 fit_rolo_hapke.py            # writes hapke_moon_rolo.toml next to this file
    python3 fit_rolo_hapke.py --check    # also prints residuals with a finer grid (n = 200)
"""

import pathlib
import sys
import tomllib

import numpy as np
from scipy.optimize import least_squares

HERE = pathlib.Path(__file__).resolve().parent
THETA_DEG = 20.0
REF_NM = 553.8
GRID_DEG = np.array([2, 3, 4, 5, 7, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 90, 97.0])
N_GAUSS = 100


def load_rolo():
    with open(HERE / "rolo_311g_table4.toml", "rb") as f:
        return tomllib.load(f)


def rolo_ln_albedo(rolo, band, g_deg):
    """ln A_ROLO(g) of one band; g_deg in degrees (array-like)."""
    g_deg = np.asarray(g_deg, dtype=float)
    g = np.radians(g_deg)
    a = [rolo[k][band] for k in ("a0", "a1", "a2", "a3")]
    d1, d2, d3 = rolo["d1"][band], rolo["d2"][band], rolo["d3"][band]
    return (
        a[0] + a[1] * g + a[2] * g**2 + a[3] * g**3
        + d1 * np.exp(-g_deg / rolo["p1"])
        + d2 * np.exp(-g_deg / rolo["p2"])
        + d3 * np.cos((g_deg - rolo["p3"]) / rolo["p4"])
    )


SCALE_DEG = 7.0


def band_scales(rolo):
    """Per-band factor smooth(lambda) / A(7 deg) (see the module text)."""
    wl = np.array(rolo["wavelength_nm"])
    a7 = np.exp([rolo_ln_albedo(rolo, k, SCALE_DEG) for k in range(len(wl))])
    x = (wl - 600.0) / 250.0
    return np.polyval(np.polyfit(x, a7, 2), x) / a7


def H(x, gam):
    return (1 + 2 * x) / (1 + 2 * x * gam)


def ir(i_mu0, mu, g, w, h, S0, b, c, th):
    """I/F of the regolith (Hapke 1981/1984 with macroscopic roughness th, radians)."""
    cg = np.cos(g)
    P = 1 + b * cg + c * (1.5 * cg**2 - 0.5)
    B = S0 / (w * (1 + b + c)) / (1 + np.tan(g / 2) / h) if S0 else 0.0
    gam = np.sqrt(1 - w)
    if th == 0:
        return w / 4 * i_mu0 / (i_mu0 + mu) * ((1 + B) * P - 1 + H(i_mu0, gam) * H(mu, gam))
    t = np.tan(th)
    ct = 1 / t
    chi = 1 / np.sqrt(1 + np.pi * t * t)
    i = np.arccos(np.clip(i_mu0, 1e-9, 1))
    e = np.arccos(np.clip(mu, 1e-9, 1))
    si, se = np.sin(i), np.sin(e)
    cps = np.clip((cg - i_mu0 * mu) / np.maximum(si * se, 1e-12), -1, 1)
    psi = np.arccos(cps)
    f = np.exp(-2 * np.tan(np.minimum(psi / 2, np.pi / 2 - 1e-9)))

    def E1(x):
        return np.exp(-2 / np.pi * ct / np.tan(np.maximum(x, 1e-9)))

    def E2(x):
        return np.exp(-1 / np.pi * ct**2 / np.tan(np.maximum(x, 1e-9)) ** 2)

    def eta(x):
        return chi * (np.cos(x) + np.sin(x) * t * E2(x) / (2 - E1(x)))

    s2 = np.sin(psi / 2) ** 2
    A = i <= e
    d = np.where(A, 2 - E1(e) - psi / np.pi * E1(i), 2 - E1(i) - psi / np.pi * E1(e))
    m0 = chi * (np.cos(i) + si * t * np.where(A, cps * E2(e) + s2 * E2(i), E2(i) - s2 * E2(e)) / d)
    m = chi * (np.cos(e) + se * t * np.where(A, E2(e) - s2 * E2(i), cps * E2(i) + s2 * E2(e)) / d)
    Sh = m / eta(e) * i_mu0 / eta(i) * chi / (1 - f + f * chi * np.where(A, i_mu0 / eta(i), mu / eta(e)))
    return w / 4 * m0 / (m0 + m) * ((1 + B) * P - 1 + H(m0, gam) * H(m, gam)) * Sh


def disk(g, w, h, S0, b, c, th, n=N_GAUSS):
    """Disk-integrated reflectance (1/pi) integral (I/F) mu dOmega, Gauss-Legendre quadrature."""
    x, wx = np.polynomial.legendre.leggauss(n)
    lam = (g - np.pi / 2 + np.pi / 2) / 2 + (np.pi - g) / 2 * x
    wl = wx * (np.pi - g) / 2
    beta = np.pi / 2 * x
    L, Bt = np.meshgrid(lam, beta, indexing="ij")
    W = np.outer(wl, wx * np.pi / 2)
    m = np.cos(Bt) * np.cos(L)
    m0 = np.cos(Bt) * np.cos(L - g)
    return (ir(m0, m, g, w, h, S0, b, c, th) * m * np.cos(Bt) * W).sum() / np.pi


def model_phi(params, g_deg, th_deg, n):
    """Phi_model at each phase angle; params = (w, h, S0, b, c)."""
    w, h, S0, b, c = params
    th = np.radians(th_deg)
    return np.array([disk(np.radians(x), w, h, S0, b, c, th, n) for x in g_deg])


def residual(rolo, band, params_fn, g_deg, th_deg, n):
    target = rolo_ln_albedo(rolo, band, g_deg) + np.log(rolo["band_scale"][band])
    phi = model_phi(params_fn, g_deg, th_deg, n)
    return np.log(np.maximum(phi, 1e-9)) - target


def main():
    check = "--check" in sys.argv
    rolo = load_rolo()
    rolo["band_scale"] = band_scales(rolo)
    wl = np.array(rolo["wavelength_nm"])
    ref = int(np.argmin(np.abs(wl - REF_NM)))
    assert abs(wl[ref] - REF_NM) < 1e-9

    # Stage 1: reference band, w h B0 b c free (B0 = S0 / (w (1+b+c))).
    def res_ref(p):
        w, h, B0, b, c = p
        S0 = B0 * w * (1 + b + c)
        return residual(rolo, ref, (w, h, S0, b, c), GRID_DEG, THETA_DEG, N_GAUSS)

    r1 = least_squares(
        res_ref,
        x0=[0.25, 0.07, 1.0, 0.3, 0.3],
        bounds=([0.02, 0.01, 0.0, -1.5, -1.0], [0.99, 1.0, 10.0, 1.5, 1.5]),
        xtol=1e-12, ftol=1e-12, gtol=1e-12,
    )
    h_fix, B0_fix = r1.x[1], r1.x[2]
    print(f"reference {REF_NM} nm: w={r1.x[0]:.5f} h={h_fix:.5f} B0={B0_fix:.5f} "
          f"b={r1.x[3]:.5f} c={r1.x[4]:.5f} max|dlnA|={np.max(np.abs(r1.fun)):.4f} "
          f"rms={np.sqrt(np.mean(r1.fun**2)):.4f}")

    # Stage 2: all bands, w b c free with h, B0, theta fixed.
    results = []
    for k in range(len(wl)):
        def res_band(p, k=k):
            w, b, c = p
            S0 = B0_fix * w * (1 + b + c)
            return residual(rolo, k, (w, h_fix, S0, b, c), GRID_DEG, THETA_DEG, N_GAUSS)

        x0 = r1.x[[0, 3, 4]] if k == ref else results[-1][1:4] if results else [0.25, 0.3, 0.3]
        r2 = least_squares(
            res_band,
            x0=list(x0),
            bounds=([0.02, -1.5, -1.0], [0.99, 1.5, 1.5]),
            xtol=1e-12, ftol=1e-12, gtol=1e-12,
        )
        w, b, c = r2.x
        results.append([wl[k], w, b, c, B0_fix * w * (1 + b + c),
                        float(np.max(np.abs(r2.fun))), float(np.sqrt(np.mean(r2.fun**2)))])
        print(f"{wl[k]:7.1f} nm  w={w:.5f} b={b:.5f} c={c:.5f} S0={results[-1][4]:.5f} "
              f"max|dlnA|={results[-1][5]:.4f} rms={results[-1][6]:.4f}")

    if check:
        fine = np.linspace(GRID_DEG[0], GRID_DEG[-1], 40)
        for row in results:
            k = int(np.argmin(np.abs(wl - row[0])))
            r = residual(rolo, k, (row[1], h_fix, row[4], row[2], row[3]), fine, THETA_DEG, 200)
            print(f"check n=200 fine grid {row[0]:7.1f} nm: max|dlnA|={np.max(np.abs(r)):.4f}")

    w_arr = np.array([row[1] for row in results])
    out = [
        "# Hapke parameters of the lunar regolith fitted to the ROLO disk model. Terms: PH-18-053",
        "#",
        "# echo's own fit (lead, 2026-12-23), not a published Hapke fit.",
        "# Script: data/optics/regolith/fit_rolo_hapke.py (deterministic, no random numbers).",
        "# Input: rolo_311g_table4.toml (Kieffer & Stone 2005, Table 4, version 311g).",
        "# Fit: residual ln Phi_model - ln A_ROLO on g = 2..97 deg (17 points), quadrature 100 x 100.",
        "# A_ROLO is Table 4 times band_scale (one factor per band that makes A(7 deg) a smooth quadratic",
        "# of wavelength; the table is before the Apollo adjustment of Sec. 4.2). See the script.",
        "# Shared over all bands: h, B0, theta_bar, from the 553.8 nm fit (all five free there).",
        "# Per band: w, b, c free. S0 = B0 w (1 + b + c) (B0 is the derived opposition amplitude).",
        "# B0 above 1 is not clamped. The bound on B0 has not been confirmed against the source.",
        "# Interpolation: linear in w, b, c over wavelength (regolith::RoloHapkeTable). Outside",
        "# [350.0, 872.6] nm this is an error.",
        "# Per-band residuals are the maximum and rms of ln Phi - ln A over the grid.",
        "",
        f"reference_nm = {REF_NM}",
        f"h = {h_fix:.8f}",
        f"b0 = {B0_fix:.8f}",
        f"theta_bar_deg = {THETA_DEG}",
        "",
        "wavelength_nm = [" + ", ".join(f"{r[0]:.1f}" for r in results) + "]",
        "w = [" + ", ".join(f"{r[1]:.8f}" for r in results) + "]",
        "b = [" + ", ".join(f"{r[2]:.8f}" for r in results) + "]",
        "c = [" + ", ".join(f"{r[3]:.8f}" for r in results) + "]",
        "s0 = [" + ", ".join(f"{r[4]:.8f}" for r in results) + "]",
        "band_scale = [" + ", ".join(f"{s:.6f}" for s in rolo["band_scale"]) + "]",
        "max_abs_dlnA = [" + ", ".join(f"{r[5]:.5f}" for r in results) + "]",
        "rms_dlnA = [" + ", ".join(f"{r[6]:.5f}" for r in results) + "]",
        "",
    ]
    (HERE / "hapke_moon_rolo.toml").write_text("\n".join(out), encoding="utf-8")
    print("wrote", HERE / "hapke_moon_rolo.toml", "| w range", w_arr.min(), w_arr.max())


if __name__ == "__main__":
    main()
