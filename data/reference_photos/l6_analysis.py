#!/usr/bin/env python3
"""L6 measurement protocol v2 (reports/l6/L6-0002.md): real photographs vs echo renders.

Scope: the four comparisons of T-0206 follow-up (Earth disc, sky horizon path, glass shadow
ratios, full Moon limb). Every measurement here uses a pre-declared region or a fitted geometry,
never a region picked after looking at the numbers. Regions are listed in the constants below.

Inputs are read with Pillow and converted to linear light with the sRGB inverse. Both the real
photographs and the echo PNGs are treated as sRGB-encoded developed images (see the report for
why this is an assumption for the echo side).

Usage: python3 -I data/reference_photos/l6_analysis.py selftest
       python3 -I data/reference_photos/l6_analysis.py run <photo_dir> <echo_root> <out_dir>

Terms: PH-30-015
"""

import math
import site
import sys

sys.path.append(site.getusersitepackages())

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

# Relative photo paths (under photo_dir), echo paths (under echo_root).
REAL = {
    "earth": "earth_apollo17_3000.jpg",
    "sunset": "sky_sunset_patil.jpg",
    "glass": "glass_sun_hollos_20201128.jpg",
    "moon": "fullmoon_revera.jpg",
}
ECHO = {
    "planet": "planet/planet_1520utc.png",
    "glass": "d1/d1_hi.png",
    "moon": "moon/full_and_crescent.png",
    # (file, UTC of the render as named in scenes/sky_dome.echo.toml; lat 40, lon 0)
    "sky": [
        ("sky_dome/t03.png", "2026-04-20T05:36:00"),
        ("sky_dome/t20.png", "2026-04-20T07:06:00"),
        ("sky_dome/t60.png", "2026-04-20T11:15:00"),
        ("sky_dome/tm04.png", "2026-04-20T04:58:00"),
    ],
}

# Declared ROIs, half-open [x0, x1) x [y0, y1), in pixels of each image.
ROI_ECHO_GLASS = {
    "desk_lit": (620, 800, 640, 780),
    "shadow_centre": (230, 300, 600, 640),
    "caustic": (300, 440, 530, 620),
}
ROI_REAL_GLASS = {
    "desk_lit": (0, 700, 1700, 2300),
    "shadow_centre": (2200, 2800, 2300, 2800),
    "caustic": (700, 1400, 1500, 1800),
}

XYZ_FROM_LINEAR = np.array(
    [[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]]
)


def srgb_to_linear(v):
    v = np.clip(v, 0.0, 1.0)
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def load_linear(path):
    a = np.asarray(Image.open(path).convert("RGB"), dtype=np.float64) / 255.0
    return srgb_to_linear(a)


def luminance(lin):
    return 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]


def chroma_xy(rgb):
    xyz = np.asarray(rgb) @ XYZ_FROM_LINEAR.T
    s = xyz.sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return xyz[..., 0] / s, xyz[..., 1] / s


def fit_circle(x, y):
    """Algebraic (Kasa) least-squares circle. Returns (cx, cy, r)."""
    a = np.column_stack([x, y, np.ones_like(x)])
    b = x * x + y * y
    c = np.linalg.lstsq(a, b, rcond=None)[0]
    cx, cy = c[0] / 2.0, c[1] / 2.0
    return cx, cy, math.sqrt(c[2] + cx * cx + cy * cy)


def find_disc(y_img, thr, iterations=3):
    """Fits a circle to the outermost mask pixel along each ray from the current centre.

    Interior dark regions (dark sea) must not be treated as the limb, so only the outermost
    pixel of Y > thr on each ray counts. Returns (cx, cy, R) in pixels.
    """
    m = y_img > thr
    h, w = m.shape
    ys0, xs0 = np.nonzero(m)
    cx, cy = xs0.mean(), ys0.mean()
    rad = math.sqrt(m.sum() / math.pi)
    angles = np.linspace(0.0, 2.0 * math.pi, 720, endpoint=False)
    for _ in range(iterations):
        rs = np.arange(0.0, 1.3 * rad, 0.5)
        pts_x, pts_y = [], []
        for a in angles:
            xs = np.round(cx + rs * math.cos(a)).astype(int)
            ys = np.round(cy + rs * math.sin(a)).astype(int)
            ok = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
            hit = np.zeros(rs.shape, dtype=bool)
            hit[ok] = m[ys[ok], xs[ok]]
            idx = np.nonzero(hit)[0]
            if idx.size:
                pts_x.append(xs[idx.max()])
                pts_y.append(ys[idx.max()])
        cx, cy, rad = fit_circle(np.array(pts_x, dtype=float), np.array(pts_y, dtype=float))
    return cx, cy, rad


def radial_bins(y_img, rgb, cx, cy, R, edges):
    h, w = y_img.shape
    yy, xx = np.mgrid[0:h, 0:w]
    rr = np.hypot(xx - cx, yy - cy) / R
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (rr >= lo) & (rr < hi)
        if not sel.any():
            rows.append((lo, hi, float("nan"), float("nan"), float("nan")))
            continue
        mean_rgb = rgb[sel].mean(axis=0)
        x, y = chroma_xy(mean_rgb)
        rows.append((lo, hi, float(y_img[sel].mean()), float(x), float(y)))
    return rows


def sun_direction_from_centroid(y_img, cx, cy, R):
    h, w = y_img.shape
    yy, xx = np.mgrid[0:h, 0:w]
    dx, dy = xx - cx, yy - cy
    sel = np.hypot(dx, dy) < 0.95 * R
    wgt = y_img[sel]
    gx = (wgt * dx[sel]).sum() / wgt.sum()
    gy = (wgt * dy[sel]).sum() / wgt.sum()
    n = math.hypot(gx, gy)
    return gx / n, gy / n


def quantiles(vals, qs=(10, 50, 90, 99)):
    return {q: float(np.percentile(vals, q)) for q in qs}


def earth_metrics(rgb, cx, cy, R, label):
    y_img = luminance(rgb)
    edges = np.round(np.arange(0.0, 1.0001, 0.1), 2)
    out = {"label": label, "cx": cx, "cy": cy, "R": R}
    out["radial"] = radial_bins(y_img, rgb, cx, cy, R, edges)
    h, w = y_img.shape
    yy, xx = np.mgrid[0:h, 0:w]
    rr = np.hypot(xx - cx, yy - cy) / R
    disc = rr < 0.95
    yd = y_img[disc]
    rd = rgb[disc]
    q50 = np.percentile(yd, 50)
    q75 = np.percentile(yd, 75)
    red, blue = rd[:, 0], rd[:, 2]
    classes = {
        "sea": (blue > 1.1 * red) & (yd < q50),
        "land": (red > 1.1 * blue) & (yd >= q50),
        "cloud": (yd >= q75) & (np.abs(red - blue) <= 0.1 * np.maximum(red, blue)),
    }
    out["class_quantiles"] = {}
    for name, sel in classes.items():
        vals = yd[sel]
        if vals.size < 100:
            out["class_quantiles"][name] = None
            continue
        q = quantiles(vals)
        med = q[50]
        out["class_quantiles"][name] = {"n": int(vals.size), **{f"q{k}/med": v / med for k, v in q.items()}, "median": med}
    sea = classes["sea"]
    if sea.any():
        sea_y = yd[sea]
        dark = sea_y <= np.percentile(sea_y, 10)
        sea_rgb = rd[sea][dark].mean(axis=0)
        out["sea_dark10_xy"] = tuple(float(v) for v in chroma_xy(sea_rgb))
    # Blue rim: (B - R)/(B + R) per radial bin in [0.8, 1.0], width where it falls to half its maximum.
    rim_edges = np.round(np.arange(0.80, 1.0001, 0.01), 3)
    blueness = []
    for lo, hi in zip(rim_edges[:-1], rim_edges[1:]):
        sel = (rr >= lo) & (rr < hi) & (rgb[..., 0] + rgb[..., 2] > 0)
        if not sel.any():
            blueness.append(float("nan"))
            continue
        r_mean = rgb[sel][:, 0].mean()
        b_mean = rgb[sel][:, 2].mean()
        blueness.append((b_mean - r_mean) / (b_mean + r_mean))
    blueness = np.array(blueness)
    qmax = np.nanmax(blueness)
    out["rim_peak_blueness"] = float(qmax)
    out["rim_peak_r_over_R"] = float(rim_edges[int(np.nanargmax(blueness))])
    inside = np.nonzero(blueness >= 0.5 * qmax)[0]
    out["rim_half_width_R"] = float(1.0 - rim_edges[inside.min()]) if inside.size else float("nan")
    sun = sun_direction_from_centroid(y_img, cx, cy, R)
    out["sun_dir"] = tuple(float(v) for v in sun)
    return out


def sky_path_real(rgb, horizon_y, n=10):
    """xy and luminance above the horizon, sampled at normalised height h (0 horizon, 1 top)."""
    h_top = horizon_y
    cols = slice(rgb.shape[1] // 3, 2 * rgb.shape[1] // 3)
    path = []
    for k in range(n + 1):
        h = k / n
        yc = int(round(horizon_y - h * (h_top - 3))) if h_top > 3 else int(horizon_y)
        y0, y1 = max(0, yc - 3), min(rgb.shape[0], yc + 4)
        mean_rgb = rgb[y0:y1, cols].reshape(-1, 3).mean(axis=0)
        x, y = chroma_xy(mean_rgb)
        path.append((h, float(luminance(mean_rgb)), float(x), float(y)))
    return path


def horizon_row(rgb, frac=0.35):
    """Row of the steepest downward drop of the row-median luminance, in the lower fraction."""
    y_img = luminance(rgb)
    med = np.median(y_img, axis=1)
    start = int(y_img.shape[0] * (1 - frac))
    d = np.diff(med)
    idx = start + int(np.argmin(d[start:]))
    return idx


def sun_altaz(utc_iso, lat_deg, lon_deg, delta_t_s=69.2):
    """Low-precision solar altitude and azimuth (from north, eastward), independent of echo.

    Low-precision series (mean longitude, anomaly, equation of centre, obliquity), accurate to
    about 0.01 deg, much finer than the 1 deg pixel scale of the dome images.
    """
    import datetime

    t = datetime.datetime.fromisoformat(utc_iso).replace(tzinfo=datetime.timezone.utc)
    j2000 = datetime.datetime(2000, 1, 1, 12, tzinfo=datetime.timezone.utc)
    d = (t - j2000).total_seconds() / 86400.0 + delta_t_s / 86400.0
    lon_sun = math.radians((280.460 + 0.9856474 * d) % 360)
    g = math.radians((357.528 + 0.9856003 * d) % 360)
    lam = lon_sun + math.radians(1.915 * math.sin(g) + 0.020 * math.sin(2 * g))
    eps = math.radians(23.439 - 0.0000004 * d)
    ra = math.atan2(math.cos(eps) * math.sin(lam), math.cos(lam))
    dec = math.asin(math.sin(eps) * math.sin(lam))
    gmst = math.radians((280.46061837 + 360.98564736629 * d) % 360)
    hour_angle = gmst + math.radians(lon_deg) - ra
    la = math.radians(lat_deg)
    alt = math.asin(math.sin(la) * math.sin(dec) + math.cos(la) * math.cos(dec) * math.cos(hour_angle))
    az_from_south = math.atan2(
        -math.sin(hour_angle), math.tan(dec) * math.cos(la) - math.sin(la) * math.cos(hour_angle)
    )
    return math.degrees(alt), (math.degrees(az_from_south) + 180.0) % 360.0


def sky_path_echo(rgb, azimuth_deg, n=10, sample_half=1):
    """Meridian at a given azimuth from north (towards the right), altitude 0..90 deg, sampled at
    the same normalised height as the photo (0 horizon, 1 zenith). Equidistant fisheye: the zenith
    angle is theta = 90 deg * rho, rho = radius / (w/2)."""
    h, w = rgb.shape[:2]
    cx = cy = (w - 1) / 2.0
    R = w / 2.0
    phi = math.radians(azimuth_deg)
    path = []
    for k in range(n + 1):
        h_norm = k / n
        rho = 1.0 - h_norm  # zenith at rho=0, horizon at rho=1
        x = cx + rho * R * math.sin(phi)
        y = cy - rho * R * math.cos(phi)
        xi, yi = int(round(x)), int(round(y))
        xs = slice(max(0, xi - sample_half), min(w, xi + sample_half + 1))
        ys = slice(max(0, yi - sample_half), min(h, yi + sample_half + 1))
        mean_rgb = rgb[ys, xs].reshape(-1, 3).mean(axis=0)
        cxy = chroma_xy(mean_rgb)
        path.append((h_norm, float(luminance(mean_rgb)), float(cxy[0]), float(cxy[1])))
    return path


def sun_blob_echo(rgb):
    y_img = luminance(rgb)
    sel = y_img >= 0.98 * y_img.max()
    yy, xx = np.nonzero(sel)
    sx, sy = xx.mean(), yy.mean()
    cx = cy = (rgb.shape[1] - 1) / 2.0
    R = rgb.shape[1] / 2.0
    dx, dy = sx - cx, sy - cy
    rho = math.hypot(dx, dy) / R
    az = math.degrees(math.atan2(dx, -dy)) % 360.0
    return {"x": float(sx), "y": float(sy), "altitude_deg": 90.0 * (1.0 - rho), "azimuth_deg": az}


def glass_metrics(rgb, rois, label):
    y_img = luminance(rgb)

    def roi(name):
        x0, x1, y0, y1 = rois[name]
        return y_img[y0:y1, x0:x1], rgb[y0:y1, x0:x1]

    desk_y, _ = roi("desk_lit")
    shadow_y, _ = roi("shadow_centre")
    caustic_y, caustic_rgb = roi("caustic")
    desk_med = float(np.median(desk_y))
    out = {"label": label, "desk_median": desk_med}
    out["shadow_centre_over_desk"] = float(np.mean(shadow_y)) / desk_med
    out["caustic_max_over_desk"] = float(caustic_y.max()) / desk_med
    out["caustic_p99_over_desk"] = float(np.percentile(caustic_y, 99)) / desk_med
    out["caustic_p999_over_desk"] = float(np.percentile(caustic_y, 99.9)) / desk_med
    # Colour fringe: spread of blueness in the caustic box, pixels above the 90th percentile.
    bl = (caustic_rgb[..., 2] - caustic_rgb[..., 0]) / (caustic_rgb[..., 2] + caustic_rgb[..., 0] + 1e-12)
    bright = caustic_y >= np.percentile(caustic_y, 90)
    out["caustic_bright_blueness_mean"] = float(bl[bright].mean())
    out["caustic_bright_redness_mean"] = float((-bl)[bright].mean())
    out["caustic_saturated_fraction"] = float((caustic_rgb.max(axis=-1) >= 0.999).mean())
    return out


def moon_profile(rgb, cx, cy, R, label):
    y_img = luminance(rgb)
    edges = np.round(np.arange(0.0, 1.0001, 0.1), 2)
    rows = radial_bins(y_img, rgb, cx, cy, R, edges)
    centre = np.mean([r[2] for r in rows[:5]])
    return {
        "label": label,
        "cx": cx,
        "cy": cy,
        "R": R,
        "profile_over_centre": [(r[0], r[2] / centre) for r in rows],
        "limb_over_centre_0.9_1.0": rows[-1][2] / centre,
    }


def selftest():
    # 1. sRGB inverse: encoded 0.5 -> 0.2140414 (7-digit value).
    assert abs(float(srgb_to_linear(np.array(0.5))) - 0.2140414) < 1e-6
    # 2. circle fit on exact points.
    t = np.linspace(0, 2 * math.pi, 200, endpoint=False)
    cx, cy, r = fit_circle(3.0 + 5.0 * np.cos(t), -2.0 + 5.0 * np.sin(t))
    assert abs(cx - 3) < 1e-9 and abs(cy + 2) < 1e-9 and abs(r - 5) < 1e-9
    # 3. disc finder on a synthetic disc (centre (60, 70), radius 50): within 0.7 px.
    yy, xx = np.mgrid[0:140, 0:120]
    disc = (np.hypot(xx - 60, yy - 70) < 50).astype(float) * 0.5
    cx, cy, r = find_disc(disc, 0.01)
    assert abs(cx - 60) < 0.7 and abs(cy - 70) < 0.7 and abs(r - 50) < 0.7, (cx, cy, r)
    # 4. chromaticity of D65 white and of sRGB red.
    white = chroma_xy(np.array([[1.0, 1.0, 1.0]]))
    assert abs(float(white[0][0]) - 0.3127) < 1e-3 and abs(float(white[1][0]) - 0.3290) < 1e-3
    red = chroma_xy(np.array([[1.0, 0.0, 0.0]]))
    assert abs(float(red[0][0]) - 0.640) < 1e-3
    # 5. sun blob and azimuth on a synthetic equidistant dome: sun at altitude 30 deg, azimuth 90 deg.
    w = 256
    img = np.zeros((w, w, 3))
    rho = (90 - 30) / 90.0
    sx = (w - 1) / 2 + rho * (w / 2) * math.sin(math.radians(90))
    sy = (w - 1) / 2 - rho * (w / 2) * math.cos(math.radians(90))
    img[int(round(sy)), int(round(sx))] = 1.0
    blob = sun_blob_echo(img)
    assert abs(blob["altitude_deg"] - 30) < 1.0 and abs(blob["azimuth_deg"] - 90) < 1.0, blob
    # 6. horizon row on a synthetic sky: orange above row 60, dark below.
    syn = np.zeros((100, 20, 3))
    syn[:60] = 0.5
    syn[60:] = 0.01
    assert abs(horizon_row(syn, frac=0.5) - 59) <= 1
    print("selftest OK")


def write_png_plot(path, series, width=520, height=300, title=""):
    im = Image.new("RGB", (width, height), (255, 255, 255))
    d = ImageDraw.Draw(im)
    d.text((8, 6), title, fill=(0, 0, 0))
    x0, y0, x1, y1 = 40, 30, width - 10, height - 30
    d.rectangle([x0, y0, x1, y1], outline=(120, 120, 120))
    colours = [(200, 60, 40), (40, 90, 200), (60, 160, 60), (120, 60, 160)]
    for k, (name, pts) in enumerate(series):
        c = colours[k % len(colours)]
        xy = [(x0 + (x1 - x0) * px, y1 - (y1 - y0) * py) for px, py in pts if np.isfinite(py)]
        if len(xy) > 1:
            d.line(xy, fill=c, width=2)
        d.text((x0 + 6, y0 + 4 + 14 * k), name, fill=c)
    if path:
        im.save(path)
    return im


def run(photo_dir, echo_root, out_dir):
    import os

    os.makedirs(out_dir, exist_ok=True)
    rep = {}

    # --- Earth disc: Apollo 17 photo vs echo planet render.
    ap = load_linear(os.path.join(photo_dir, REAL["earth"]))
    ap_y = luminance(ap)
    cx, cy, R = find_disc(ap_y, 0.02)
    rep["earth_photo"] = earth_metrics(ap, cx, cy, R, "Apollo17")
    pl = load_linear(os.path.join(echo_root, ECHO["planet"]))
    cx, cy, R = find_disc(luminance(pl), 0.02)
    rep["earth_echo"] = earth_metrics(pl, cx, cy, R, "planet_1520utc")

    # --- Sky: sunset photo horizon and echo dome meridians.
    sun_img = load_linear(os.path.join(photo_dir, REAL["sunset"]))
    hrow = horizon_row(sun_img)
    rep["sky_photo"] = {"horizon_row": int(hrow), "height_px": int(sun_img.shape[0]), "path": sky_path_real(sun_img, hrow)}
    rep["sky_echo"] = {}
    for rel, utc in ECHO["sky"]:
        dome = load_linear(os.path.join(echo_root, rel))
        alt, az_east = sun_altaz(utc, 40.0, 0.0)
        # Dome convention (scenes/sky_dome.echo.toml, dome.rs): top = north, right = west,
        # so the azimuth measured from north towards the right is 360 - east azimuth.
        phi = (360.0 - az_east) % 360.0
        rep["sky_echo"][rel] = {
            "utc": utc,
            "sun_altitude_deg": alt,
            "sun_azimuth_from_north_east_deg": az_east,
            "phi_right_deg": phi,
            "blob_brightest": sun_blob_echo(dome),
            "sun_side": sky_path_echo(dome, phi),
            "anti_side": sky_path_echo(dome, (phi + 180.0) % 360.0),
        }

    # --- Glass: echo d1_hi vs real glass photo.
    d1 = load_linear(os.path.join(echo_root, ECHO["glass"]))
    rep["glass_echo"] = glass_metrics(d1, ROI_ECHO_GLASS, "d1_hi")
    gl = load_linear(os.path.join(photo_dir, REAL["glass"]))
    rep["glass_photo"] = glass_metrics(gl, ROI_REAL_GLASS, "glass_sun_hollos_20201128")

    # --- Moon: full disc photo vs echo full-moon panel (left panel only).
    mo = load_linear(os.path.join(photo_dir, REAL["moon"]))
    cx, cy, R = find_disc(luminance(mo), 0.02)
    rep["moon_photo"] = moon_profile(mo, cx, cy, R, "FullMoon2010")
    me = load_linear(os.path.join(echo_root, ECHO["moon"]))
    left = me[:, : me.shape[1] // 2]
    cx, cy, R = find_disc(luminance(left), 0.02)
    rep["moon_echo"] = moon_profile(left, cx, cy, R, "full_and_crescent(left)")

    return rep


def _crop_square(img, cx, cy, R, size):
    box = (int(round(cx - R)), int(round(cy - R)), int(round(cx + R)), int(round(cy + R)))
    return img.crop(box).resize((size, size), Image.LANCZOS)


def _xy_plot(series, width=420, height=420):
    """CIE xy chart, x in [0.20, 0.45], y in [0.20, 0.42]; series is [(name, [(x, y), ...])]."""
    im = Image.new("RGB", (width, height), (255, 255, 255))
    d = ImageDraw.Draw(im)
    x0, y0, x1, y1 = 40, 20, width - 10, height - 30
    d.rectangle([x0, y0, x1, y1], outline=(120, 120, 120))
    d.text((x0, y1 + 6), "x 0.20..0.45", fill=(0, 0, 0))
    colours = [(200, 60, 40), (40, 90, 200), (60, 160, 60), (120, 60, 160), (0, 0, 0)]
    for k, (name, pts) in enumerate(series):
        c = colours[k % len(colours)]
        xy = [(x0 + (x1 - x0) * (x - 0.20) / 0.25, y1 - (y1 - y0) * (y - 0.20) / 0.22) for x, y in pts]
        if len(xy) > 1:
            d.line(xy, fill=c, width=2)
        for p in xy:
            d.ellipse([p[0] - 2, p[1] - 2, p[0] + 2, p[1] + 2], fill=c)
        d.text((x0 + 6, y0 + 4 + 14 * k), name, fill=c)
    return im


def make_compare(photo_dir, echo_root, out_dir, rep):
    import os

    os.makedirs(out_dir, exist_ok=True)
    srgb = lambda p: Image.open(p).convert("RGB")  # noqa: E731

    # Earth: disc crops (same size) and the limb profile normalised to the inner disc.
    e_p, e_e = rep["earth_photo"], rep["earth_echo"]
    a = _crop_square(srgb(os.path.join(photo_dir, REAL["earth"])), e_p["cx"], e_p["cy"], e_p["R"], 360)
    b = _crop_square(srgb(os.path.join(echo_root, ECHO["planet"])), e_e["cx"], e_e["cy"], e_e["R"], 360)
    canvas = Image.new("RGB", (820, 560), (255, 255, 255))
    canvas.paste(a, (0, 0))
    canvas.paste(b, (400, 0))
    d = ImageDraw.Draw(canvas)
    d.text((0, 366), "Apollo 17 (photo), disc fit R = %.0f px" % e_p["R"], fill=(0, 0, 0))
    d.text((400, 366), "planet_1520utc (echo), disc fit R = %.0f px" % e_e["R"], fill=(0, 0, 0))

    def limb_series(e):
        pts = [((lo + hi) / 2, y) for lo, hi, y, _, _ in e["radial"] if np.isfinite(y)]
        inner = np.mean([y for x, y in pts if x < 0.5])
        return [(x, y / inner / 2.0) for x, y in pts]  # ymax 2.0 mapped to 1

    prof = write_png_plot(None, [("photo", limb_series(e_p)), ("echo", limb_series(e_e))], width=800, height=180, title="Y(r/R) / mean(Y, r<0.5 R)")
    canvas.paste(prof, (0, 380))
    canvas.save(os.path.join(out_dir, "compare_earth.png"))

    # Moon: full disc crops and profiles normalised to the centre.
    m_p, m_e = rep["moon_photo"], rep["moon_echo"]
    a = _crop_square(srgb(os.path.join(photo_dir, REAL["moon"])), m_p["cx"], m_p["cy"], m_p["R"], 360)
    b = _crop_square(srgb(os.path.join(echo_root, ECHO["moon"])), m_e["cx"], m_e["cy"], m_e["R"], 360)
    canvas = Image.new("RGB", (820, 560), (255, 255, 255))
    canvas.paste(a, (0, 0))
    canvas.paste(b, (400, 0))
    d = ImageDraw.Draw(canvas)
    d.text((0, 366), "FullMoon2010 (photo), disc fit R = %.0f px" % m_p["R"], fill=(0, 0, 0))
    d.text((400, 366), "full_and_crescent left panel (echo), R = %.0f px" % m_e["R"], fill=(0, 0, 0))

    def moon_series(e):
        # Plot window 0.0 .. 1.2 of Y / Y(centre), so values near 1 are not squashed.
        return [(x, min(max(y / 1.2, 0.0), 1.0)) for x, y in e["profile_over_centre"]]

    prof = write_png_plot(None, [("photo", moon_series(m_p)), ("echo", moon_series(m_e))], width=800, height=180, title="Y(r/R) / Y(centre); axis 0 to 1.2 (top = 1.2)")
    canvas.paste(prof, (0, 380))
    canvas.save(os.path.join(out_dir, "compare_moon.png"))

    # Sky: photo, echo dome (t03, t60), and the xy path along the sun-side meridian.
    sky_ph = srgb(os.path.join(photo_dir, REAL["sunset"])).resize((360, 270), Image.LANCZOS)
    t03 = srgb(os.path.join(echo_root, "sky_dome/t03.png")).resize((270, 270), Image.LANCZOS)
    t60 = srgb(os.path.join(echo_root, "sky_dome/t60.png")).resize((270, 270), Image.LANCZOS)
    canvas = Image.new("RGB", (900, 560), (255, 255, 255))
    canvas.paste(sky_ph, (0, 0))
    canvas.paste(t03, (370, 0))
    canvas.paste(t60, (630, 0))
    d = ImageDraw.Draw(canvas)
    d.text((0, 276), "sunset photo (horizon row %d)" % rep["sky_photo"]["horizon_row"], fill=(0, 0, 0))
    d.text((370, 276), "t03 (sun %.1f deg)" % rep["sky_echo"]["sky_dome/t03.png"]["sun_altitude_deg"], fill=(0, 0, 0))
    d.text((630, 276), "t60 (sun %.1f deg)" % rep["sky_echo"]["sky_dome/t60.png"]["sun_altitude_deg"], fill=(0, 0, 0))
    series = [("photo h0->1", [(x, y) for _, _, x, y in rep["sky_photo"]["path"]])]
    for key, tag in [("sky_dome/t03.png", "t03 sun-side"), ("sky_dome/t60.png", "t60 sun-side")]:
        series.append((tag, [(x, y) for _, _, x, y in rep["sky_echo"][key]["sun_side"]]))
    chart = _xy_plot(series, width=520, height=420)
    canvas2 = Image.new("RGB", (900, 720), (255, 255, 255))
    canvas2.paste(canvas, (0, 0))
    canvas2.paste(chart, (0, 290))
    canvas2.save(os.path.join(out_dir, "compare_sky.png"))

    # Glass: d1_hi and the real photo, with the declared ROI boxes drawn.
    d1 = srgb(os.path.join(echo_root, ECHO["glass"]))
    gl = srgb(os.path.join(photo_dir, REAL["glass"]))
    canvas = Image.new("RGB", (900, 460), (255, 255, 255))
    left = d1.resize((440, 440), Image.LANCZOS)
    right = gl.resize((440, 330), Image.LANCZOS)
    canvas.paste(left, (0, 0))
    canvas.paste(right, (460, 0))
    dd = ImageDraw.Draw(canvas)
    for name, (x0, x1, y0, y1), colour in [
        ("desk", ROI_ECHO_GLASS["desk_lit"], (0, 200, 0)),
        ("shadow", ROI_ECHO_GLASS["shadow_centre"], (0, 0, 255)),
        ("caustic", ROI_ECHO_GLASS["caustic"], (255, 0, 0)),
    ]:
        dd.rectangle([x0 * 440 / 900, y0 * 440 / 900, x1 * 440 / 900, y1 * 440 / 900], outline=colour)
        dd.text((x0 * 440 / 900, y0 * 440 / 900 - 12), name, fill=colour)
    for name, (x0, x1, y0, y1), colour in [
        ("desk", ROI_REAL_GLASS["desk_lit"], (0, 200, 0)),
        ("shadow", ROI_REAL_GLASS["shadow_centre"], (0, 0, 255)),
        ("caustic", ROI_REAL_GLASS["caustic"], (255, 0, 0)),
    ]:
        sx, sy = 440 / 5184, 330 / 3456
        dd.rectangle([460 + x0 * sx, y0 * sy, 460 + x1 * sx, y1 * sy], outline=colour)
        dd.text((460 + x0 * sx, y0 * sy - 12), name, fill=colour)
    dd.text((0, 446), "d1_hi (echo) with declared ROIs", fill=(0, 0, 0))
    dd.text((460, 336), "glass_sun_hollos_20201128 (photo)", fill=(0, 0, 0))
    canvas.save(os.path.join(out_dir, "compare_glass.png"))
    return ["compare_earth.png", "compare_moon.png", "compare_sky.png", "compare_glass.png"]


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "selftest":
        selftest()
    elif len(sys.argv) == 5 and sys.argv[1] == "run":
        import json

        result = run(sys.argv[2], sys.argv[3], sys.argv[4])
        with open(sys.argv[4] + "/l6v2.json", "w") as f:
            json.dump(result, f, indent=1, default=float)
        print("wrote", sys.argv[4] + "/l6v2.json")
        print("wrote", make_compare(sys.argv[2], sys.argv[3], sys.argv[4], result))
    else:
        sys.exit(__doc__)
