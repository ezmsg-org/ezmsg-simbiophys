"""Read a caller-supplied v1 population archive. No weights ship with this library."""

import hashlib
from io import BytesIO
from pathlib import Path
from types import MappingProxyType

import numpy as np

VARIABLE = ("loc", "quant", "rho", "quiet", "field", "params", "speed_gain", "flow_b0")


def load_population(source):
    """Load a path or immutable archive bytes. Validate before drawing any participants."""
    raw = source if isinstance(source, bytes) else Path(source).expanduser().read_bytes()
    with np.load(BytesIO(raw), allow_pickle=False) as z:
        if "version" not in z or z["version"].shape or z["version"].item() != 1:
            raise ValueError("Expected a version 1 population model")
        model = dict(z)
    grid = model.get("grid", np.empty(0))
    probes = model.get("probe", np.empty(0))
    if grid.ndim != 1 or len(grid) < 2 or probes.ndim != 2 or not len(probes):
        raise ValueError("Invalid population grid or movement probes")
    shapes = {
        "scale": (),
        "zero": (24,),
        "w0": (48, 33),
        "b0": (48,),
        "w1": (24, 48),
        "b1": (24,),
        "grid": grid.shape,
        "probe": (len(probes), 24),
        "flow_basis": (40, 138),
        "flow_w0": (128, 51),
        "flow_w1": (128, 128),
        "flow_w2": (128, 128),
        "flow_w3": (40, 128),
        "flow_b1": (128,),
        "flow_b2": (128,),
        "flow_b3": (40,),
        "flow_b0": (4, 128),
        "loc": (4, 2, 46),
        "cov": (4, 2, 46, 46),
        "quant": (4, 2, 6, len(grid)),
        "rho": (4, 4),
        "quiet": (4, 2),
        "field": (4, 3, 4),
        "params": (4, 3),
        "speed_gain": (4, 4),
    }
    for mode, width in (("pulse", 16), ("hold", 15)):
        shapes[mode + "_root"] = (4, width, 8)
        shapes[mode + "_center"] = (4, width)
        shapes[mode + "_lognorm"] = (4, 2)
    for key, shape in shapes.items():
        a = model.get(key)
        if a is None or a.shape != shape or a.dtype.kind != "f" or not np.isfinite(a).all():
            raise ValueError(f"Missing or invalid population parameter {key}")
    if np.any(np.diff(grid) <= 0) or model["scale"] <= 0:
        raise ValueError("Invalid population quantile grid or scale")
    for value in model.values():
        value.setflags(write=False)
    return MappingProxyType(model), hashlib.sha256(raw).hexdigest()


def draw_reach(rng, population):
    """Couple planning, noise, field and tuning via three participant factors."""
    model, digest = population
    weights = np.r_[1.0, np.clip(rng.standard_normal(3), -2.0, 2.0)]
    b = model.copy()
    for key in (*VARIABLE, "cov"):
        b[key] = np.tensordot(weights, model[key], axes=1)
    # Project negative eigenvalues to zero. Use the symmetric root to keep
    # seeded channels independent of arbitrary eigenvector sign choices.
    values, axes = np.linalg.eigh(b.pop("cov"))
    b["root"] = (axes * np.sqrt(values.clip(0))[:, None, :]) @ axes.swapaxes(-1, -2)
    # Project extrapolated values back onto the sampler's valid domain.
    b["quiet"] = b["quiet"].clip(0, 1)
    b["rho"] = b["rho"].clip(-0.99, 0.99)
    q = b["quant"]
    q.sort(axis=-1)
    q[:, 3] = q[:, 3].clip(0, 0.45)
    q[:, 4] = q[:, 4].clip(-0.99, 0.99)
    q[:, 5] = q[:, 5].clip(0, 1)
    return b, digest
