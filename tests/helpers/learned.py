"""Small artificial model for the stream tests."""

import numpy as np


def make_model(path):
    rng = np.random.default_rng(18)
    d = dict(
        format_version=1,
        ar=np.array([0.2, 0.8]),
        threshold=0.1,
        individual=np.ones(8) * 0.05,
        loadings=rng.normal(0, 0.2, (5, 8, 2)),
    )
    for i, a, b in [(0, 39, 64), (2, 64, 64), (4, 64, 8)]:
        d[f"layers.{i}.weight"] = rng.normal(0, 0.1, (b, a))
        d[f"layers.{i}.bias"] = np.full(b, 1.5 if i == 4 else 0.0)
    np.savez(path, **d)
    return str(path)
