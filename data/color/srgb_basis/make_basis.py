"""Generate the linear RGB -> reflectance basis used by echo-studio (T-0300).

Three spectra r(l), g(l), b(l) with r + g + b = 1 and 0 <= each <= 1 (so any linear sRGB value in
[0,1]^3 gives a reflectance in [0,1]), whose colours under CIE D65 are the sRGB primaries. Among those
the sum of squared second differences is minimised. The construction follows Mallett & Yuksel (2019),
"Spectral Primary Decomposition for Rendering with sRGB Reflectance" (EGSR), computed here from the CIE
tables in this repository, not copied from the paper.

Input: ../cie/CIE_xyz_1931_2deg.csv, CIE_std_illum_D65.csv. Output: srgb_basis_5nm.csv
"""
import numpy as np
from scipy.optimize import minimize, LinearConstraint, Bounds

cmf = np.loadtxt("../cie/CIE_xyz_1931_2deg.csv", delimiter=",")
d65 = np.loadtxt("CIE_std_illum_D65.csv", delimiter=",")
nm = np.arange(360, 831, 1.0)
xyz = np.stack([np.interp(nm, cmf[:, 0], cmf[:, i]) for i in (1, 2, 3)])
ill = np.interp(nm, d65[:, 0], d65[:, 1])
nodes = np.arange(360, 831, 5.0)
m = len(nodes)
hat = np.stack([np.interp(nm, nodes, np.eye(m)[i]) for i in range(m)])  # node -> 1 nm
w = xyz * ill
w = w / w[1].sum()
A = w @ hat.T  # 3 x m: node reflectance -> XYZ under D65 (Y = 1 for a perfect reflector)
white = A.sum(axis=1)
# sRGB primaries, scaled so that r + g + b is exactly this D65 white.
xy = np.array([[0.64, 0.33], [0.30, 0.60], [0.15, 0.06]])
P = np.stack([xy[:, 0] / xy[:, 1], np.ones(3), (1 - xy.sum(1)) / xy[:, 1]])
P = P * np.linalg.solve(P, white)
D = np.diff(np.eye(m), 2, axis=0)
Q = D.T @ D
# Unknowns: r, b (g = 1 - r - b). Equality: A r = P_r, A b = P_b (g follows).
one = np.ones(m)
def f(x):
    r, b = x[:m], x[m:]
    g = 1 - r - b
    return 0.5 * (r @ Q @ r + g @ Q @ g + b @ Q @ b)
def df(x):
    r, b = x[:m], x[m:]
    g = 1 - r - b
    return np.concatenate([Q @ r - Q @ g, Q @ b - Q @ g])
H = np.block([[2 * Q, Q], [Q, 2 * Q]])
Z = np.zeros((3, m))
cons = [
    LinearConstraint(np.block([[A, Z], [Z, A]]) * 100, np.concatenate([P[:, 0], P[:, 2]]) * 100,
                     np.concatenate([P[:, 0], P[:, 2]]) * 100),
    LinearConstraint(np.hstack([np.eye(m), np.eye(m)]), 0, 1),
]
s = lambda c, k: 1 / (1 + np.exp(-(nodes - c) / k))
x0 = np.concatenate([s(590, 8), 1 - s(490, 8)])
res = minimize(f, x0, jac=df, hess=lambda x: H, method="trust-constr", bounds=Bounds(0, 1),
               constraints=cons, options=dict(maxiter=4000, gtol=1e-10, xtol=1e-12))
r, b = res.x[:m], res.x[m:]
g = 1 - r - b
B = np.clip(np.stack([r, g, b]), 0, 1)
B /= B.sum(0)
err = np.linalg.solve(P, A @ B.T)
print(res.status, res.fun, "linear sRGB of the basis (should be I):\n", err.round(5))
np.savetxt("srgb_basis_5nm.csv", np.column_stack([nodes, B.T]), fmt=["%d", "%.6f", "%.6f", "%.6f"],
           delimiter=",")
