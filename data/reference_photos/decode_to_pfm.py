#!/usr/bin/env python3
"""Decode an 8-bit RGB image (JPEG, PNG, ...) to a little-endian PFM of transfer-encoded values in [0, 1].

The output keeps the file's encoding (no sRGB inverse here). The Rust side applies the inverse
(`echo_validate::photo_compare::srgb_to_linear`), so the transfer function is applied once and
tested in one place. Run as: python3 -I decode_to_pfm.py <input> <output.pfm>

Terms: PH-30-015
"""

import site
import sys

# `python3 -I` skips the user site-packages, where Pillow is often installed. Add it back
# explicitly; the interpreter's own packages are still the only ones loaded from the system.
sys.path.append(site.getusersitepackages())

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402


def decode(src: str, dst: str) -> None:
    im = Image.open(src)
    if im.mode != "RGB":
        im = im.convert("RGB")
    a = np.asarray(im, dtype=np.float32) / 255.0
    h, w, _ = a.shape
    with open(dst, "wb") as f:
        f.write(f"PF\n{w} {h}\n-1.0\n".encode("ascii"))
        # PFM stores the bottom row first.
        np.ascontiguousarray(a[::-1]).astype("<f4").tofile(f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: decode_to_pfm.py <input> <output.pfm>")
    decode(sys.argv[1], sys.argv[2])
