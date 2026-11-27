"""Render a saved simulation state as a hillshaded terrain image.

The in-app colormaps are built for live inspection: they map elevation
straight onto a LUT, which dithers badly once a heightfield has been eroded
into thousands of narrow channels. This renderer shades by slope instead, so
drainage networks read as landforms rather than as noise.

    python tools/render_showcase.py outputs_showcase/final_state.npz out.png

Options: --scale N upsamples, --no-water omits the water overlay.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

# Elevation ramp, as (stop, RGB). Stops are fractions of the elevation range.
RAMP = [
    (0.00, (58, 76, 62)),
    (0.18, (84, 104, 68)),
    (0.38, (122, 134, 82)),
    (0.58, (150, 140, 102)),
    (0.76, (168, 158, 140)),
    (0.90, (198, 196, 192)),
    (1.00, (246, 248, 250)),
]


def ramp_lut(n: int = 256) -> np.ndarray:
    lut = np.zeros((n, 3), dtype=np.float32)
    xs = np.linspace(0.0, 1.0, n)
    stops = np.array([s for s, _ in RAMP], dtype=np.float32)
    cols = np.array([c for _, c in RAMP], dtype=np.float32)
    for i in range(3):
        lut[:, i] = np.interp(xs, stops, cols[:, i])
    return lut


def hillshade(z: np.ndarray, azimuth: float = 315.0, altitude: float = 45.0,
              exaggeration: float = 3.0) -> np.ndarray:
    """Standard Horn hillshade, returned in 0..1.

    `exaggeration` is applied to a field already scaled to its own relief, so
    the same value works whether elevations run 0..1 or 0..4000.
    """
    dy, dx = np.gradient(z.astype(np.float64) * exaggeration)
    slope = np.arctan(np.hypot(dx, dy))
    aspect = np.arctan2(-dx, dy)
    az = np.deg2rad(360.0 - azimuth + 90.0)
    alt = np.deg2rad(altitude)
    shade = (np.sin(alt) * np.cos(slope)
             + np.cos(alt) * np.sin(slope) * np.cos(az - aspect))
    return np.clip(shade, 0.0, 1.0)


def render(state_path: Path, out_path: Path, scale: int = 1, water: bool = True) -> None:
    data = np.load(state_path, allow_pickle=True)
    elev = np.asarray(data["elevation"], dtype=np.float32)
    depth = np.asarray(data["water"], dtype=np.float32) if "water" in data.files else None

    # Robust range. A deposition spike in a single boundary cell can sit orders
    # of magnitude above the rest of the field; normalising on min/max would
    # then flatten the entire map to one colour.
    lo, hi = (float(v) for v in np.percentile(elev, (0.5, 99.5)))
    if hi - lo < 1e-6:
        lo, hi = float(elev.min()), float(elev.max())
    norm = np.clip((elev - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    lut = ramp_lut()
    rgb = lut[np.clip((norm * 255).astype(np.int32), 0, 255)]

    # Shade the normalised field so relief reads the same at any elevation unit.
    shade = hillshade(norm * 40.0)[..., None]
    rgb = rgb * (0.45 + 0.75 * shade)

    if water and depth is not None:
        # Only draw water that has actually pooled; a film one cell deep is noise.
        d = np.clip((depth - 0.35) / 6.0, 0.0, 1.0)[..., None]
        deep = np.array([18.0, 52.0, 92.0], dtype=np.float32)
        shallow = np.array([86.0, 150.0, 186.0], dtype=np.float32)
        water_rgb = shallow + (deep - shallow) * d
        rgb = rgb * (1.0 - d) + water_rgb * d

    img = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB")
    if scale > 1:
        img = img.resize((img.width * scale, img.height * scale), Image.LANCZOS)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    print(f"wrote {out_path}  {img.width}x{img.height}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("state", type=Path, help="a *_state.npz saved by --headless")
    ap.add_argument("out", type=Path, help="output PNG")
    ap.add_argument("--scale", type=int, default=1)
    ap.add_argument("--no-water", action="store_true")
    args = ap.parse_args()
    render(args.state, args.out, scale=args.scale, water=not args.no_water)


if __name__ == "__main__":
    main()
