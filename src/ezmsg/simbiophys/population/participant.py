"""Draw one reproducible between-channel distribution and independent streams."""

import tempfile
from dataclasses import dataclass, field
from functools import cached_property
from io import BytesIO
from pathlib import Path

import numpy as np

from . import procedural
from .encoder import PopulationEncoder
from .gesture import ClickSettings
from .profiles import draw_reach, load_population


def _archive(values):
    stream = BytesIO()
    np.savez(stream, **values)
    return stream.getvalue()


@dataclass(frozen=True)
class SyntheticParticipant:
    """One reproducible virtual participant. Only the stream seed changes between runs.

    Omit model for procedural tuning or supply a v1 population archive. Each participant samples
    two electrode groups. Modulation scales log-rate changes around rest.
    Silent fraction overrides sampled coverage.
    """

    seed: int = 42
    channels: int = 192
    modulation: float = 1.0
    silent_fraction: float | None = None
    model: str | Path | None = field(default=None, kw_only=True)
    encoder_type = PopulationEncoder
    movement_gain = 1.0

    def __post_init__(self):
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("Expected a nonnegative integer participant seed")
        if type(self.channels) is not int or self.channels < 2:
            raise ValueError("Synthetic participants need at least two channels")
        if not 0 <= self.modulation <= 1.25:
            raise ValueError("Modulation must lie in [0, 1.25]")
        if self.silent_fraction is not None and not 0 <= self.silent_fraction <= 1:
            raise ValueError("Silent fraction must lie in [0, 1]")

    @cached_property
    def _population(self):
        return None if self.model is None else load_population(self.model)

    def _generate(self):
        if self._population is None:
            return procedural.profiles(self)
        rng = np.random.default_rng(self.seed)
        b, digest = draw_reach(rng, self._population)
        return sample_profiles(self, rng, b, digest, "population-v1", movement_gain=self.movement_gain)

    @cached_property
    def _profiles(self):
        return tuple(_archive(x) if x is not None else None for x in self._generate())

    def encoder(self, seed=0, *, click: ClickSettings | None = None) -> PopulationEncoder:
        """Create a fresh encoder with this participant's native electrode order."""
        model = self._population[0] if click is not None and self._population is not None else None
        return self.encoder_type(
            BytesIO(self._profiles[0]), seed=seed, click=click, click_seed=self.seed, click_model=model
        )

    def planner(self, seed=0):
        """Create a matching movement planner with an independent RNG."""
        from ezmsg.kinematics.reach_flow import ReachFlow

        if self._profiles[1] is None:
            with np.load(BytesIO(self._profiles[0]), allow_pickle=False) as z:
                return procedural.MinimumJerkPlanner(str(z["pin"].item()), str(z["qc"].item()), seed)
        return ReachFlow(BytesIO(self._profiles[1]), seed=seed)

    def field_profile(self):
        """Return a fresh file-like object for the simulator's optional field mixer."""
        return BytesIO(self._profiles[2])

    def export(self, destination: str | Path) -> Path:
        """Export the sampled neural, movement and field profiles of a learned participant."""
        if self._profiles[1] is None:
            raise ValueError("Procedural participants are recreated from settings and have no flow to export")
        dest = Path(destination)
        if dest.exists():
            raise FileExistsError(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            stage = Path(tmp) / "profiles"
            stage.mkdir(mode=0o700)
            for suffix, data in zip((".npz", ".flow.npz", ".field.npz"), self._profiles, strict=True):
                (stage / ("synthetic" + suffix)).write_bytes(data)
            stage.rename(dest)
        return dest / "synthetic.npz"


def sample_profiles(participant, rng, b, digest, identity, *, movement_gain=1.0, channel_draw=None):
    """Sample coupled tuning, cue, noise, movement and field parameters."""
    seed = participant.seed
    channels = participant.channels
    silent = None if participant.silent_fraction is None else float(participant.silent_fraction)
    amplitude = float(participant.modulation)
    neural = {key: b[key] for key in ("w0", "b0", "w1", "b1", "scale", "speed_gain", "rho", "params")}
    flow = {key: b[f"flow_{key}"] for key in ("basis", "w0", "w1", "b1", "w2", "b2", "w3", "b3")}
    flow["b0"] = b["flow_b0"]
    meta = {
        "task": "centerout",
        "dt": 0.02,
        "qc": f"synthetic-bank-{digest}",
        "pin": f"synthetic-{seed}-{identity}-{channels}-{silent}-{amplitude}",
    }
    neural.update(**meta, version=2, electrode=np.arange(channels))
    flow.update(**meta, version=1, kind="sqrt_velocity_flow")
    rest_hidden = b["zero"]
    probes = b["probe"]
    sizes = [channels // 2, channels - channels // 2]
    nquiet = np.rint(b["quiet"] * sizes).astype(int)
    natural = nquiet.copy()
    if silent is not None:
        # Add to or remove from the same quiet subset, keeping the active tunings fixed.
        total = round(channels * silent)
        delta = total - int(natural.sum())
        available = sizes - natural if delta >= 0 else natural
        first = round(delta * available[0] / max(1, available.sum()))
        nquiet += np.array([first, delta - first])
    chunks = []
    for side, size in enumerate(sizes):
        loc = b["loc"][side]
        if channel_draw is not None:
            centered, sd = channel_draw(rng, side, size)
        else:
            root = b["root"][side]
            centered = rng.standard_normal((size, len(loc))) @ root.T
            sd = np.linalg.norm(root, axis=1)
        # Each sampled row has three rate statistics, 24 movement weights,
        # two six-term cue responses, four shared loadings and three private terms.
        a = loc + centered
        # Quantile maps for rest rate, modulation norm, peak excursion and bounded private terms.
        for pos, col in enumerate([0, 1, 2, -3, -2, -1]):
            val = centered[:, col] / max(sd[col], 1e-10)
            a[:, col] = np.interp(val, b["grid"], b["quant"][side, pos])
        readout = a[:, 3:27]
        rest = a[:, 0]
        change = probes @ readout.T
        strength = np.exp(a[:, 1]) / np.maximum(0.0001, change.std(0))
        # Bound the positive excursion on the calibration probes before applying
        # the requested modulation. This is not a hard rate cap on new inputs.
        top = np.maximum(1e-7, change.max(0))
        strength = np.minimum(np.maximum(0.1, a[:, 2] - rest) / top, strength)
        strength *= movement_gain
        readout *= strength[:, None] * amplitude
        a[:, 27:39] *= amplitude
        # Limit unusual shared loadings in the tails of the fitted distribution.
        shared = a[:, 39:43]
        shared *= np.minimum(1, 0.85 / np.maximum(1e-6, np.linalg.norm(shared, axis=1)))[:, None]
        quiet = rng.permutation(size)[: nquiet[side]]
        a[quiet] = 0
        values = rng.uniform(-9.6, -8.0, natural[side])
        if len(quiet) > len(values):
            extra = np.random.default_rng([seed, side, 2197])
            values = np.r_[values, extra.uniform(-9.6, -8.0, len(quiet) - len(values))]
        rest[quiet] = values[: len(quiet)]
        chunks.append(a)
    a = np.concatenate(chunks)
    neural.update(
        w2=a[:, 3:27],
        b2=a[:, 0] - a[:, 3:27] @ rest_hidden,
        head=a[:, 27:33].T,
        second=a[:, 33:39].T,
        w=a[:, 39:43],
        v=a[:, -3],
        decay=a[:, -2],
        alpha=a[:, -1],
    )
    field = {
        "version": 1,
        "pin": meta["pin"],
        "qc": meta["qc"],
        "electrode": neural["electrode"],
        "array": np.repeat([0, 1], sizes),
        "gains": np.exp(b["field"]),
    }
    for profile in (neural, flow, field):
        for name, value in profile.items():
            if not isinstance(value, str) and not np.isfinite(value).all():
                raise ValueError(f"Nonfinite sampled parameter {name}")
    return neural, flow, field
