import numpy as np, sys, struct, zlib
# Independent check for T-0298 (rounded outer bottom edge of the glass). Extends
# glass_independent_trace.py (same stochastic tracer, shares no code with echo) with a quarter-circle
# arc between the outer wall and the base. Units: cm. Numpy only.
# Usage: python glass_round_trace.py <output directory> [paths per run]
# Sunlight at altitude 25 deg through the water-filled glass of the L6 frame, fill 6.0 cm, for the
# sharp edge (rb = 0) and rb = 0.2 cm (2 mm), at 650, 550 and 450 nm.
import os
rng = np.random.default_rng(int(os.environ.get('SEED', '1')))  # SEED selects an independent run
KARC = 96  # samples per ray along the arc's parameter range (sign changes are then bisected)
Ro, Ri, H, B = 4.0, 3.7, 9.0, 0.6
ALT, FILL = 25.0, 6.0
# Water: the values of glass_independent_trace.py (650, 550, 450 nm).
WATER = {'r': 1.3310, 'g': 1.3345, 'b': 1.3400}
# N-BK7 from the SCHOTT Sellmeier coefficients of data/optics/glass/N-BK7.toml (lambda in um).
BK7_B = np.array([1.03961212, 0.231792344, 1.01046945])
BK7_C = np.array([0.00600069867, 0.0200179144, 103.560653])
LAMBDA = {'r': 0.650, 'g': 0.550, 'b': 0.450}


def bk7(lam_um):
    l2 = lam_um * lam_um
    return np.sqrt(1 + np.sum(BK7_B * l2 / (l2 - BK7_C)))


def indices(c):
    return np.array([1.0, WATER[c], bk7(LAMBDA[c])])


def solid(p, rb):
    """True where the glass solid is (outer wall, base, rounded corner)."""
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    r = np.hypot(x, y)
    cr, cz = Ro - rb, rb
    corner = (z < rb) & (r > cr) & ((r - cr) ** 2 + (z - cz) ** 2 > rb * rb)
    return (r < Ro) & (z > 0) & (z < H) & ~corner


def med(p, fill, rb):
    r = np.hypot(p[:, 0], p[:, 1]); z = p[:, 2]
    m = np.zeros(len(p), int)
    s = solid(p, rb)
    m[s] = 2
    w = s & (r < Ri) & (z > B)
    m[w] = 0
    m[w & (z < fill)] = 1
    return m


def hit_arc(p, d, rb):
    """First crossing of the rounded corner arc (quadrant r >= Ro - rb, z <= rb), vectorised.

    The ray is sampled on the interval where z is in [0, rb]; sign changes of the signed distance
    to the arc circle are refined by bisection. Returns t (inf if none) and the normal."""
    n = len(p)
    cr, cz = Ro - rb, rb
    dz = d[:, 2]
    # Parameter range where z is in [0, rb] (the slab of the arc) ...
    with np.errstate(divide='ignore', invalid='ignore'):
        ta = (0 - p[:, 2]) / dz
        tb = (rb - p[:, 2]) / dz
    zlo = np.where(dz != 0, np.minimum(ta, tb), np.where((p[:, 2] >= 0) & (p[:, 2] <= rb), -np.inf, np.inf))
    zhi = np.where(dz != 0, np.maximum(ta, tb), np.where((p[:, 2] >= 0) & (p[:, 2] <= rb), np.inf, -np.inf))
    # ... intersected with the range where r <= Ro (a chord of the outer circle in the xy-plane).
    dxy2 = d[:, 0] ** 2 + d[:, 1] ** 2
    Bq = p[:, 0] * d[:, 0] + p[:, 1] * d[:, 1]
    Cq = p[:, 0] ** 2 + p[:, 1] ** 2 - Ro * Ro
    disc = Bq * Bq - dxy2 * Cq
    with np.errstate(divide='ignore', invalid='ignore'):
        sq = np.sqrt(np.maximum(disc, 0))
        rlo = (-Bq - sq) / dxy2
        rhi = (-Bq + sq) / dxy2
    inside_now = Cq <= 0
    # Vertical rays keep their radius: all t if inside the outer circle, none otherwise.
    rlo = np.where(dxy2 > 1e-14, np.where(disc > 0, rlo, np.inf), np.where(inside_now, -np.inf, np.inf))
    rhi = np.where(dxy2 > 1e-14, np.where(disc > 0, rhi, -np.inf), np.where(inside_now, np.inf, -np.inf))
    lo = np.maximum(np.maximum(zlo, rlo), 1e-9)
    hi = np.minimum(np.minimum(zhi, rhi), 1e3)
    K = KARC
    def G(t):
        x = p[:, 0] + t * d[:, 0]; y = p[:, 1] + t * d[:, 1]; z = p[:, 2] + t * d[:, 2]
        return np.hypot(np.hypot(x, y) - cr, z - cz) - rb
    best_t = np.full(n, np.inf)
    span = hi - lo
    prev_t = lo.copy(); prev_g = G(prev_t)
    for k in range(1, K):
        t = lo + span * k / (K - 1)
        g = G(t)
        cross = (np.sign(prev_g) != np.sign(g)) & (span > 0) & (best_t == np.inf)
        if cross.any():
            a = prev_t[cross]; b = t[cross]; ga = prev_g[cross]
            idx = np.where(cross)[0]
            sub = p[idx]; dd = d[idx]
            def Gs(tt):
                x = sub[:, 0] + tt * dd[:, 0]; y = sub[:, 1] + tt * dd[:, 1]; z = sub[:, 2] + tt * dd[:, 2]
                return np.hypot(np.hypot(x, y) - cr, z - cz) - rb
            for _ in range(40):
                m = 0.5 * (a + b)
                gm = Gs(m)
                same = np.sign(gm) == np.sign(ga)
                a = np.where(same, m, a); ga = np.where(same, gm, ga)
                b = np.where(same, b, m)
            root = 0.5 * (a + b)
            x = sub[:, 0] + root * dd[:, 0]; y = sub[:, 1] + root * dd[:, 1]; z = sub[:, 2] + root * dd[:, 2]
            r = np.hypot(x, y)
            ok = (r >= cr - 1e-12) & (z <= cz + 1e-12) & (root > 1e-7)
            best_t[idx[ok]] = root[ok]
        prev_t = t; prev_g = g
    Nn = np.zeros((n, 3))
    f = np.isfinite(best_t)
    if f.any():
        e = p[f] + best_t[f][:, None] * d[f]
        r = np.hypot(e[:, 0], e[:, 1])
        ur = np.stack([e[:, 0] / r, e[:, 1] / r, 0 * r], 1)
        nr = np.stack([ur[:, 0] * (r - cr) / rb, ur[:, 1] * (r - cr) / rb, (e[:, 2] - cz) / rb], 1)
        Nn[f] = nr
    return best_t, Nn


def trace(alt, fill, c, rb, n):
    idx = indices(c)
    a = np.radians(alt); d0 = np.array([-np.cos(a), 0, -np.sin(a)])
    u = rng.uniform(-Ro * 1.02, Ro * 1.02, n); X = H / np.tan(a)
    p = np.stack([rng.uniform(-Ro - .2, Ro + .2 + X, n), u, np.full(n, H + .01)], 1)
    d = np.tile(d0, (n, 1))
    out = []; hit = np.zeros(n, bool)
    for k in range(24):
        T = np.full(len(p), np.inf); Nn = np.zeros_like(p)
        for R in (Ro, Ri):
            A = d[:, 0] ** 2 + d[:, 1] ** 2; Bq = p[:, 0] * d[:, 0] + p[:, 1] * d[:, 1]
            C = p[:, 0] ** 2 + p[:, 1] ** 2 - R * R; D = Bq * Bq - A * C
            ok = (D > 0) & (A > 1e-14)
            for s in (-1, 1):
                t = np.where(ok, (-Bq + s * np.sqrt(np.maximum(D, 0))) / np.maximum(A, 1e-14), np.inf)
                q = p[:, 2] + np.where(np.isfinite(t), t, 0) * d[:, 2]
                lo = (rb if R == Ro else B)
                g = ok & (t > 1e-7) & (q > lo) & (q < H) & (t < T)
                T[g] = t[g]
                e = p[g] + t[g][:, None] * d[g]
                Nn[g] = np.stack([e[:, 0] / R, e[:, 1] / R, 0 * e[:, 0]], 1)
        if rb > 0:
            tf, nf = hit_arc(p, d, rb)
            g = tf < T
            T[g] = tf[g]; Nn[g] = nf[g]
        for z, rl, rh in ((0, 0, Ro - rb), (H, Ri, Ro), (B, 0, Ri), (fill, 0, Ri)):
            with np.errstate(divide='ignore', invalid='ignore'):
                t = (z - p[:, 2]) / d[:, 2]
            t = np.where(np.isfinite(t), t, np.inf)
            tt = np.where(np.isfinite(t), t, 0)
            r = np.hypot(p[:, 0] + tt * d[:, 0], p[:, 1] + tt * d[:, 1])
            g = (t > 1e-7) & (r < rh) & (r > rl) & (t < T)
            T[g] = t[g]; Nn[g] = (0, 0, 1)
        miss = ~np.isfinite(T)
        down = miss & (d[:, 2] < 0)
        t = -p[down, 2] / d[down, 2]; e = p[down] + t[:, None] * d[down]
        out.append(np.concatenate([e[:, :2], np.where(hit[down], 1, 0)[:, None]], 1))
        k2 = ~miss
        q = p[:, 2] + np.where(k2, T, 0) * d[:, 2]
        k2 &= ~((np.abs(q) < 1e-9) & (d[:, 2] < 0) & (np.hypot(p[:, 0], p[:, 1]) < Ro - rb + 1e-6))
        p, d, T, Nn, hit = p[k2], d[k2], T[k2], Nn[k2], hit[k2]
        if len(p) == 0:
            break
        q = p + T[:, None] * d
        n1 = idx[med(q - 1e-6 * d, fill, rb)]; n2 = idx[med(q + 1e-6 * d, fill, rb)]
        c1 = -(d * Nn).sum(1); fl = c1 < 0; Nn[fl] *= -1; c1 = np.abs(c1)
        e = n1 / n2; s2 = e * e * (1 - c1 * c1); tir = s2 >= 1; c2 = np.sqrt(np.maximum(1 - s2, 0))
        rs = (n1 * c1 - n2 * c2) / (n1 * c1 + n2 * c2); rp = (n2 * c1 - n1 * c2) / (n2 * c1 + n1 * c2)
        F = np.where(tir, 1, .5 * (rs * rs + rp * rp))
        ref = rng.random(len(p)) < F
        d = np.where(ref[:, None], d + 2 * c1[:, None] * Nn, e[:, None] * d + (e * c1 - c2)[:, None] * Nn)
        d /= np.linalg.norm(d, axis=1)[:, None]
        p = q; hit = hit | (n1 != n2)
    return np.concatenate(out), n / ((2 * Ro * 1.02) * (2 * (Ro + .2) + X))


def grid(e, dens, dx=0.08):
    h, _, _ = np.histogram2d(e[:, 1], e[:, 0], bins=[np.arange(-6, 6.01, dx), np.arange(-20, 4.01, dx)])
    return h / (dens * dx * dx)


def png(f, im):
    h, w, _ = im.shape
    raw = b''.join(b'\0' + im[i].tobytes() for i in range(h))
    c = lambda t, d: struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d))
    open(f, 'wb').write(b'\x89PNG\r\n\x1a\n' + c(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0))
                        + c(b'IDAT', zlib.compress(raw)) + c(b'IEND', b''))


if __name__ == '__main__':
    outdir = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 400000
    grids = {}
    arrivals = {}
    for rb in (0.0, 0.2):
        for c in 'rgb':
            e, dens = trace(ALT, FILL, c, rb, n)
            grids[(rb, c)] = grid(e, dens)
            # Fraction of all start rays that reach the desk (no window), for the total flux.
            arrivals[(rb, c)] = len(e) / n
    for c in 'rgb':
        print(f'{c}: arrivals per start ray, sharp {arrivals[(0.0, c)]:.5f}, rounded {arrivals[(0.2, c)]:.5f}, '
              f'ratio {arrivals[(0.2, c)] / arrivals[(0.0, c)]:.5f}')
    np.savez(f'{outdir}/round_grids.npz', **{f'rb{rb}_{c}': g for (rb, c), g in grids.items()})
    # Side-by-side image (rb 0 | rb 2 mm), RGB from the three wavelengths, same scale.
    scale = max(np.percentile(g, 99.5) for g in grids.values())
    rows = []
    for rb in (0.0, 0.2):
        im = np.stack([grids[(rb, c)] for c in 'rgb'], -1)
        rows.append((np.clip(im / scale, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)[::-1])
    png(f'{outdir}/round_compare.png', np.concatenate(rows, 1))
    print('done', n, 'paths per run')
