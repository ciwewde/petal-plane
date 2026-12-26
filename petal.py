"""Planar equivalent diameter from one aligned mask and a depth map in mm.
The input must have been calibrated, undistorted and registered upstream.
A failed fit carries no diameter. A threshold review lists all three trial sizes.
"""
import math

import numpy as np


def _review(reason):
    return {"status": "review", "reason": reason}


def _one_component(mask):
    """Connected foreground under 8-neighbour adjacency, traversed by row runs."""
    run_id = 0
    previous = []
    parent = []

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for row in mask:
        changes = np.flatnonzero(np.diff(np.r_[False, row, False]))
        active = []
        start = 0
        for lo, hi in changes.reshape(-1, 2):
            parent.append(run_id)
            while start < len(previous) and previous[start][1] < lo:
                start += 1
            for k in range(start, len(previous)):
                left, right, ident = previous[k]
                if left > hi:
                    break
                if right >= lo:
                    parent[root(ident)] = root(run_id)
            active.append((lo, hi, run_id))
            run_id += 1
        previous = active
    return run_id > 0 and len({root(i) for i in range(run_id)}) == 1


def _normal_and_offset(xyz):
    # Repeatable plane hypotheses. No pixels from outside the requested mask.
    rng = np.random.default_rng(1701)
    test = xyz[rng.choice(len(xyz), min(len(xyz), 1024), replace=False)]
    picks = rng.integers(0, len(xyz), (72, 3))
    p, q, r = (xyz[picks[:, k]] for k in range(3))
    normals = np.cross(q - p, r - p)
    sizes = np.linalg.norm(normals, axis=1)
    good = sizes > 1e-6
    if not good.any():
        return None
    normals = normals[good] / sizes[good, None]
    offsets = np.sum(normals * p[good], axis=1)
    dist = np.abs(np.einsum("ij,kj->ik", test, normals) - offsets)
    winner = np.argmin(np.minimum(dist, 2.5).sum(axis=0))
    n, d = normals[winner], offsets[winner]
    for _ in range(3):
        keep = np.abs(xyz @ n - d) <= 2.5
        if keep.mean() < 0.84:
            return None
        part = xyz[keep]
        centre = part.mean(axis=0)
        u = part - centre
        vals, vec = np.linalg.eigh(u.T @ u / len(part))
        if vals[1] < 1.0:
            return None
        n = vec[:, 0]
        if n[2] < 0:
            n = -n
        d = float(centre @ n)
    dist = np.abs(xyz @ n - d)
    return n, d, float((dist <= 2.5).mean())


def measure(mask, depth_mm, intrinsics):
    """Use a Boolean instance mask and optical-axis Z. Intrinsics = fx, fy, cx, cy.
    Integer (column, row) pairs are pixel centres. The gate values are examples
    for the included synthetic rig, not a production quality specification.
    """
    mask, zmap = np.asarray(mask), np.asarray(depth_mm)
    if mask.ndim != 2 or mask.dtype != np.bool_ or zmap.shape != mask.shape:
        raise ValueError("one Boolean mask and one registered 2D depth map required")
    if zmap.dtype.kind not in "iuf":
        raise ValueError("numeric millimetres required")
    fx, fy, cx, cy = map(float, intrinsics)
    if not np.isfinite([fx, fy, cx, cy]).all() or min(fx, fy) <= 0:
        raise ValueError("invalid intrinsics")
    y, x = np.nonzero(mask)
    if len(x) < 200:
        return _review("small_mask")
    left, right, top, bottom = x.min(), x.max(), y.min(), y.max()
    if left < 1 or top < 1 or right >= mask.shape[1]-1 or bottom >= mask.shape[0]-1:
        return _review("clipped")
    if len(x) == (right-left+1)*(bottom-top+1):
        return _review("rectangle_only")
    if not _one_component(mask[top:bottom+1, left:right+1]):
        return _review("split_mask")
    z = zmap[y, x].astype(float)
    valid = np.isfinite(z) & (z >= 150.0) & (z <= 2500.0)
    if valid.mean() < 0.7:
        return _review("missing_depth")
    # Fit to measured 3D points, then intersect the rays of ALL mask pixels.
    rays = np.column_stack(((x-cx)/fx, (y-cy)/fy, np.ones(len(x))))
    fit = _normal_and_offset(rays[valid] * z[valid, None])
    if fit is None or fit[2] < 0.84:
        return _review("unstable_plane")
    n, d, support = fit
    cosines = rays @ n
    if n[2] < 0.5 or d <= 0 or cosines.min() < 0.35:
        return _review("grazing_view")
    # p(u,v)=d*r/(n.r). The area Jacobian is d^2/(fx*fy*(n.r)^3).
    # Midpoint quadrature over the mask sums only foreground pixel centres.
    area = float((cosines**-3).sum()) * d*d / (fx*fy)
    flat = len(x) * float(np.median(z[valid]))**2 / (fx*fy)
    return {"status": "measured",
            "equivalent_mm": 2 * math.sqrt(area / math.pi),
            "front_view_mm": 2 * math.sqrt(flat / math.pi),
            "area_mm2": area,
            "tilt_deg": math.degrees(math.acos(np.clip(n[2], 0, 1))),
            "depth_fraction": float(valid.mean()), "plane_fraction": support}


def boundary_check(mask, depth_mm, intrinsics, cutoff_mm):
    """Perturb the segmentation by one 4-neighbour pixel each way. This
    sensitivity check is neither a confidence interval nor an error bound.
    """
    cutoff_mm = float(cutoff_mm)
    if not (math.isfinite(cutoff_mm) and cutoff_mm > 0):
        raise ValueError("invalid example cutoff")
    middle = measure(mask, depth_mm, intrinsics)
    if middle["status"] != "measured":
        return middle
    mask = np.asarray(mask)
    # A measured mask does not touch an image boundary, hence no wrap-around.
    shifted = [np.roll(mask, k, axis=axis) for k in (-1, 1) for axis in (0, 1)]
    inner = mask & np.logical_and.reduce(shifted)
    outer = mask | np.logical_or.reduce(shifted)
    low, high = (measure(v, depth_mm, intrinsics) for v in (inner, outer))
    if low["status"] != "measured" or high["status"] != "measured":
        return _review("boundary_fit_failed")
    sizes = [q["equivalent_mm"] for q in (low, middle, high)]
    side = "review"
    if max(sizes) < cutoff_mm:
        side = "below"
    elif min(sizes) >= cutoff_mm:
        side = "at_or_above"
    return {"status": side, "cutoff_mm": cutoff_mm, "sizes_mm": sizes,
            "reason": "boundary_sensitive" if side == "review" else "same_side"}
