"""Illustrative tuning and timing defaults, independent of any fitted archive."""

import numpy as np
from ezmsg.kinematics import min_jerk
from ezmsg.kinematics.trajectory import DT, Plan


class MinimumJerkPlanner:
    """Sample straight reaches with a randomized movement duration in seconds."""

    task = "centerout"

    def __init__(self, pin, qc, seed):
        self.pin, self.qc = pin, qc
        self.rng = np.random.default_rng(seed)

    def sample(self, delay, *, delta, home=False, cue=None, origin=None):
        d = np.asarray(delta, dtype=float)
        if d.shape != (2,) or not np.isfinite(d).all() or not np.isfinite(delay) or delay < 0:
            raise ValueError("Expected a finite XY displacement and nonnegative delay")
        distance = float(np.linalg.norm(d))
        if not distance:
            return Plan(np.zeros((1, 2)))
        duration = (0.25 + 2.5 * distance) * self.rng.uniform(0.85, 1.15)
        bins = int(np.clip(round(duration / DT), 5, 200))
        state = min_jerk.MinJerkReach()
        min_jerk.begin_reach(state, 0, 0, 0, *d, peak_speed=1.875 * distance / (bins * DT))
        positions = np.array([min_jerk.plan_position(state, k * DT) for k in range(bins + 1)])
        return Plan(np.diff(positions, axis=0) / DT)


def profiles(person):
    """Draw one stable channel layout. The stream seed only affects noise and movements."""
    rng = np.random.default_rng(person.seed)
    n = person.channels
    fraction = person.silent_fraction if person.silent_fraction is not None else 0.0
    meta = dict(
        version=2,
        task="centerout",
        dt=DT,
        qc="procedural-v1",
        pin=f"procedural-{person.seed}-{n}-{person.modulation}-{fraction}",
        electrode=np.arange(n),
    )
    groups = np.repeat([0, 1], [n // 2, n - n // 2])
    angle = rng.uniform(-np.pi, np.pi, n)
    direction = np.column_stack((np.cos(angle), np.sin(angle)))
    baseline = rng.lognormal(np.log(10), 0.6, n).clip(0.5, 60)
    factor = np.full(n, float(person.modulation))
    quiet = rng.permutation(n)[: round(n * fraction)]
    baseline[quiet] = 0.01
    factor[quiet] = 0
    tuning = np.column_stack((direction * rng.uniform(1, 3, (n, 1)), rng.uniform(-0.25, 1.25, n)))
    tuning *= factor[:, None]
    head = rng.normal(0, 0.08, (6, n))
    head[1:3] += 0.3 * direction.T
    weights = rng.normal(0, 0.13, (n, 4))
    weights[np.arange(n), groups] += 0.2
    weights[quiet] = 0
    neural = dict(
        **meta,
        encoding="cosine",
        log_rest=np.log(baseline * DT),
        tuning=tuning,
        head=head * factor,
        second=rng.normal(0, 0.12, (6, n)) * factor,
        params=np.zeros(3),
        speed_gain=np.zeros(4),
        w=weights,
        rho=np.array([0.92, 0.92, 0.7, 0.4]),
        v=rng.uniform(0.02, 0.18, n),
        decay=rng.uniform(0.2, 0.85, n),
        alpha=rng.uniform(0.0, 0.4, n),
    )
    field = dict(
        meta,
        version=1,
        array=groups,
        gains=np.array([[16.0, 16.0, 8.0, 8.0], [8.0, 8.0, 4.0, 4.0], [4.0, 4.0, 2.0, 2.0]]),
    )
    return neural, None, field


def button(mode, hz, rng, knots):
    """Smooth cue responses and a signed sustained step with two edge transients."""
    t = knots[:-1, None]
    cue, action, edge = rng.normal(0, 0.35, (3, len(hz)))

    def bump(tau):
        return (t / tau) * np.exp(1 - t / tau)

    if mode == "pulse":
        beta = np.vstack((0.35 * cue * bump(0.16), action * bump(0.30)))
    else:
        settle = np.exp(-t / 0.12)
        beta = np.vstack((action, -action * settle + edge * bump(0.2), action * settle - edge * bump(0.2)))
    beta[:, hz < 0.5] = 0
    return beta
