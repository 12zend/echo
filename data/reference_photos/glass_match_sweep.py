#!/usr/bin/env python3
"""Generate and render L6 glass-match scene variants (T-0228).

Only the configuration varies: sun altitude, glass size, water depth, camera distance and
sampling. Physical inputs (N-BK7 dispersion, water optics, solar radius and temperature) are the
repository values and are never changed here.

Usage: python3 -I data/reference_photos/glass_match_sweep.py <cli> <repo_root> <out_dir> <name>
       <alt_deg> <outer_r_m> <fill_m> <cam_dist_m> <width> <height> <spp> [sun_az_deg cam_az_deg cam_el_deg tx]

Writes <out_dir>/<name>/scene.toml, renders it with echo-cli into <out_dir>/<name>/, and writes
preview.png (4x nearest-neighbour) next to the preview.ppm.

Terms: PH-08-087, PH-28-004
"""

import math
import os
import site
import subprocess
import sys

sys.path.append(site.getusersitepackages())
from PIL import Image  # noqa: E402

TEMPLATE = """\
[meta]
title = "L6 glass match sweep {name}"
note = "config only: alt {alt} deg, outer radius {outer} m, fill {fill} m, camera distance {dist} m"

[render]
width = {width}
height = {height}
spp = {spp}
seed = {seed}
caustics = "light_tracer"
caustic_map = {{ cell_mm = 0.2 }}

[camera]
eye = [{ex}, {ey}, {ez}]
target = [{tx}, 0.0, 0.0]
up = [0.0, 1.0, 0.0]
model = "thin_lens"
focal_length_m = 0.044
f_number = 5.0
focus_distance_m = {dist}
sensor_width_m = 0.0223
sensor_height_m = 0.0149

[sun]
zenith_deg = {zenith}
azimuth_deg = {az}

[ground]
albedo = 0.5

[[cup]]
base = [0.0, 0.0001, 0.0]
outer_radius_m = {outer}
inner_radius_m = {inner}
height_m = {height_cup}
bottom_thickness_m = 0.006
rim_radius_m = 0.0015
glass_file = "{glass}"

[cup.water]
fill_m = {fill}
temperature_c = 1.0
density_kg_m3 = 999.90

[exposure]
rule = "sunny16"
iso = 100.0

[sensor]
qe = 0.5
gain_e_per_dn = 1000.0
full_well_e = 6.5e7
read_noise_e_rms = 10.0
dark_rate_e_per_s = 0.0
black_level_dn = 64
adc_bits = 16

[output]
spectral_exr = true
bin_width_nm = 5.0
"""


def main(argv):
    cli, repo, out_dir, name = argv[0], argv[1], argv[2], argv[3]
    alt, outer, fill, dist = map(float, argv[4:8])
    width, height, spp = int(argv[8]), int(argv[9]), int(argv[10])
    az = float(argv[11]) if len(argv) > 11 else 0.0
    cam_az, cam_el, tx = (float(v) for v in (argv[12:15] if len(argv) > 14 else ("225", "35", "-0.03")))
    target_dir = os.path.join(out_dir, name)
    os.makedirs(target_dir, exist_ok=True)
    glass = os.path.join(repo, "data/optics/glass/N-BK7.toml")
    # Camera: higher than the glass (elevation about 35 deg), on the sun-opposite side, aimed at
    # the desk to the left of the glass where the light pattern falls (the photo's framing).
    ca, ce = math.radians(cam_az), math.radians(cam_el)
    eye = (tx + dist * math.cos(ce) * math.cos(ca), dist * math.sin(ce), dist * math.cos(ce) * math.sin(ca))
    text = TEMPLATE.format(
        name=name,
        alt=alt,
        outer=outer,
        fill=fill,
        dist=dist,
        width=width,
        height=height,
        spp=spp,
        seed=228,
        ex=f"{eye[0]:.4f}",
        ey=f"{eye[1]:.4f}",
        ez=f"{eye[2]:.4f}",
        tx=tx,
        zenith=f"{90.0 - alt:.4f}",
        az=f"{az:.4f}",
        inner=f"{outer - 0.003:.4f}",
        height_cup=f"{max(0.09, fill + 0.03):.4f}",
        glass=glass,
    )
    scene = os.path.join(target_dir, "scene.toml")
    with open(scene, "w") as f:
        f.write(text)
    subprocess.run([cli, "render", scene, "--out", target_dir], check=True, capture_output=True)
    ppm = os.path.join(target_dir, "preview.ppm")
    im = Image.open(ppm).convert("RGB")
    im.resize((im.width * 4, im.height * 4), Image.NEAREST).save(os.path.join(target_dir, "preview.png"))
    print(name, "rendered", im.size, "->", target_dir)


if __name__ == "__main__":
    main(sys.argv[1:])
