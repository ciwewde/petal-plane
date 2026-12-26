"""Synthetic flat targets with a known continuous area. No camera needed."""
from itertools import product
from math import cos, sin, sqrt, radians

import numpy as np

from petal import boundary_check, measure


K = (710., 705., 319.5, 239.5)
ROW, COL = np.indices((480, 640))


def scene(diameter=64, depth=620, tilt=45, azimuth=25, wave=.10, seed=5):
    """Render by ray/plane intersection. Wavy radius has the area of a disk
    whose diameter is the input diameter. Coordinates and depths are in mm.
    """
    fx, fy, cx, cy = K
    ang, az = radians(tilt), radians(azimuth)
    a, b, c, s = cos(ang), sin(ang), cos(az), sin(az)
    # Local in-plane basis (a*c, a*s, -b), (-s, c, 0).
    rx, ry = (COL-cx)/fx, (ROW-cy)/fy
    nz = a + b * (c*rx + s*ry)
    z = np.where(nz > .001, depth*a / np.maximum(nz, .001), 0.)
    u = a*(c*rx+s*ry)*z - b*(z-depth)
    v = (c*ry-s*rx)*z
    radius = diameter / (2*sqrt(1 + wave**2/2))
    rim = radius * (1 + wave*np.cos(8*np.arctan2(v, u)))
    mask = (u*u + v*v <= rim*rim) & (z > 0)
    z[~mask] = 0
    rng = np.random.default_rng(seed)
    observed = z[mask] + rng.normal(0, .65, mask.sum())
    p = rng.random(mask.sum())
    observed[p < .08] = 0
    observed[p > .97] += 35
    z[mask] = observed
    return mask, z


def negative_tests():
    m, z = scene()
    cases = []

    def add(name, mask, depths):
        out = measure(mask, depths, K)
        if out != {"status": "review", "reason": name}:
            raise AssertionError((name, out))
        cases.append(name)

    add("small_mask", m & (abs(COL-320) < 1), z)
    empty = z.copy()
    empty[m & (ROW < 245)] = np.nan
    add("missing_depth", m, empty)
    add("clipped", np.roll(m, 319, axis=1), np.roll(z, 319, axis=1))
    add("rectangle_only", (abs(ROW-240) < 45) & (abs(COL-320) < 55), z)
    add("split_mask", m & (COL != 320), z)
    add("unstable_plane", m, z + 28*(ROW % 2))
    add("grazing_view", *scene(tilt=71))
    for bad_depth, intr in [(z[:-1], K), (z, (0, *K[1:]))]:
        try:
            measure(m, bad_depth, intr)
        except ValueError:
            continue
        raise AssertionError("invalid input accepted")
    print("review", len(cases), ", invalid input tests 2")


def exercise():
    for t in (0, 30, 45, 55):
        result = measure(*scene(tilt=t), K)
        print("tilt %2d deg  flat %5.2f  fitted %5.2f mm" %
              (t, result["front_view_mm"], result["equivalent_mm"]))
    grid = product((44, 64, 90), (450, 620, 880), (0, 15, 30, 45, 55),
                   (0, 25, 70), (0., .1))
    errors = []
    rejected = 0
    for seed, args in enumerate(grid, 101):
        d, distance, tilt, az, amplitude = args
        x = measure(*scene(d, distance, tilt, az, amplitude, seed), K)
        if x["status"] != "measured":
            rejected += 1
            continue
        errors.append([tilt, abs(x["front_view_mm"]-d), abs(x["equivalent_mm"]-d)])
    print("measured", len(errors), "review", rejected)
    a = np.asarray(errors)
    for angle in (0, 45):
        part = a[a[:, 0] >= angle, 1:]
        print("tilt >=", angle, "deg, n =", len(part), "(flat, fitted)")
        for name, row in (("mean", part.mean(axis=0)),
                          ("p95", np.percentile(part, 95, axis=0)),
                          ("max", part.max(axis=0))):
            print("  %s abs mm  %.3f  %.3f" % (name, *row))
    mask, zmap = scene()
    for threshold, expect in [(56, "at_or_above"), (63, "review"), (69, "below")]:
        check = boundary_check(mask, zmap, K, threshold)
        if check["status"] != expect:
            raise AssertionError(check)
        print("cutoff", threshold, "(inner / original / outer) mm",
              " / ".join("%.2f" % d for d in check["sizes_mm"]), check["status"])
    negative_tests()
    if rejected or a[:, 2].max() > 1.5:
        raise AssertionError("recheck the synthetic fit")


if __name__ == "__main__":
    exercise()
