"""Fit the texture lookup table that makes the rendered backdrop reproduce the photo's pixel values.

The renderer maps an emissive texture value t to a pixel value f(t) along an S-curve (tone mapping): darks come out
darker, mid-tones brighter. preview_backdrop.py measures f with the "ramp" variant (stats.json, "ramp_response");
this script makes f monotone, inverts it, and writes lut[p] = the texture value that renders as p. Pixel values above
f(255) cannot be reached and map to 255.
Run on the host:  /usr/bin/python3 real2sim/assets/surroundings/fit_tone_lut.py
then re-bake with  --lut real2sim/assets/surroundings/tone_lut.json  and re-run the preview to check.
"""
import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--stats", default=str(HERE / "preview" / "stats.json"))
    parser.add_argument("--out", default=str(HERE / "tone_lut.json"))
    args = parser.parse_args()

    response = np.asarray(json.loads(Path(args.stats).read_text())["ramp_response"], float)
    t = response[:, 0] + 3.5                     # bin centres (8-wide bins starting at the listed value)
    f = np.maximum.accumulate(response[:, 1])    # monotone non-decreasing
    t = np.concatenate([[0.0], t, [255.0]])
    f = np.concatenate([[0.0], f, [f[-1]]])
    grid = np.arange(256, dtype=float)
    f_grid = np.interp(grid, t, f)               # rendered value for every texture value
    f_grid += np.arange(256) * 1e-6              # strictly increasing for the inversion
    lut = np.clip(np.round(np.interp(grid, f_grid, grid)), 0, 255).astype(int)
    Path(args.out).write_text(json.dumps({"lut": lut.tolist(), "response_t": t.tolist(), "response_f": f.tolist(),
                                          "source": str(Path(args.stats).resolve().relative_to(HERE.parents[1]))}, indent=1))
    print("photo value -> texture value:", {p: int(lut[p]) for p in (0, 16, 32, 64, 96, 128, 160, 192, 224, 255)})
    print(f"max renderable pixel value: {f[-1]:.0f}; wrote {args.out}")


if __name__ == "__main__":
    main()
