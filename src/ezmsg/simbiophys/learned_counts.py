"""Rolling and planned velocity-to-count models exported as numeric NumPy archives."""

import ezmsg.core as ez
import numpy as np
import sparse
from ezmsg.baseproc import BaseStatefulTransformer, BaseTransformerUnit, processor_state
from ezmsg.sigproc.util.segment import ConfigChain
from ezmsg.util.messages.axisarray import AxisArray
from ezmsg.util.messages.util import replace

BIN = 0.060


def _check(msg, width=2):
    if list(msg.dims) != ["time", "ch"] or msg.data.ndim != 2 or msg.data.shape[1] != width:
        raise ValueError(f"Expected (time, ch) with {width} channels")
    dt = msg.axes["time"].gain
    if not np.isfinite(dt) or dt <= 0 or not np.isfinite(msg.data).all():
        raise ValueError("Expected finite values and a positive sample interval")
    return dt


def with_preview(message: AxisArray, future_mps: np.ndarray) -> AxisArray:
    """Attach three known bins after the message. Input and future are 60 ms averages in m/s."""
    if not np.isclose(_check(message), BIN, rtol=1e-7, atol=1e-12):
        raise ValueError("Preview requires 60 ms bins")
    future = np.asarray(future_mps, dtype=np.float32)
    if future.shape != (3, 2) or not np.isfinite(future).all():
        raise ValueError("Provide three finite future velocity pairs in m/s")
    return replace(message, attrs={**message.attrs, "preview_mps": future.tolist()})


class VelocityBinsSettings(ez.Settings):
    meters_per_unit: float = 1.0


@processor_state
class VelocityBinsState:
    pending: np.ndarray | None = None
    configs: ConfigChain | None = None


class VelocityBinsTransformer(BaseStatefulTransformer[VelocityBinsSettings, AxisArray, AxisArray, VelocityBinsState]):
    """Integrate equal-duration Cartesian velocities over full 60 ms bins only."""

    def _reset_state(self, message):
        self.state.pending = np.empty((0, 2), dtype=np.float64)
        self.state.configs = ConfigChain("velocity_mps", BIN)

    def _process(self, message):
        dt = _check(message)
        n = round(BIN / dt)
        if n < 1 or not np.isclose(n * dt, BIN, rtol=1e-7, atol=1e-12):
            raise ValueError("Input sample period must divide 60 ms exactly")
        if "preview_mps" in message.attrs and n != 1:
            raise ValueError("Preview requires pre-binned 60 ms input")
        scale = self.settings.meters_per_unit
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("meters_per_unit must be positive and finite")
        past = self.state.pending
        data = np.concatenate([past, message.data], axis=0)
        end = len(data) // n * n
        self.state.pending = data[end:].copy()
        vel = data[:end].reshape(-1, n, 2).mean(1) * scale
        axis = message.axes["time"]
        return replace(
            message,
            data=vel,
            axes={**message.axes, "time": replace(axis, gain=BIN, offset=axis.offset - len(past) * dt)},
            attrs={**message.attrs, "unit": "m/s"},
            config_id=self.state.configs.update(message.config_id),
        )


class VelocityBinsUnit(BaseTransformerUnit[VelocityBinsSettings, AxisArray, AxisArray, VelocityBinsTransformer]):
    SETTINGS = VelocityBinsSettings


def _design(window):
    """Five velocities, oldest first. Current bin is row 4 (rolling) or 1 (preview)."""
    speed = np.linalg.norm(window, axis=1)
    s = speed[1:-1]
    ds = (speed[2:] - speed[:-2]) * 0.5
    f = np.clip(s / 1.2, 0, 1)
    phase = np.column_stack((2 * f - 1, 0.65 * np.sign(ds) * np.sqrt(4 * f * (1 - f))))
    ring = window[1:-1] / np.maximum(0.05, s[:, None]) * np.array([1.35, 1], dtype=np.float32)
    taps = np.column_stack((window[1:-1], s, ds, phase + 0.3 * ring, np.float32(np.sqrt(0.91)) * ring))
    return np.concatenate((np.zeros(15, dtype=np.float32), taps.ravel()))


class CountModel:
    """Session-specific rates and AR log gains, optionally paired with preview weights."""

    def __init__(self, path, *, preview=False):
        with np.load(path, allow_pickle=False) as data:
            version = data["format_version"].item()
            if version not in (1, 2) or (preview and version != 2):
                raise ValueError("Expected v1 rolling or v2 paired count model")
            self.has_preview = version == 2
            prefix = "preview." if preview else ""
            if prefix + "individual" not in data or prefix + "ar" not in data:
                raise ValueError("Missing count model parameters")
            self._load(data, prefix)

    def _load(self, data, prefix):
        def get(name, shape):
            x = data[prefix + name].astype(np.float32)
            if x.shape != shape or not np.isfinite(x).all():
                raise ValueError(f"Invalid {name}, expected {shape} finite values")
            return x

        self.channels = data[prefix + "individual"].size
        rank = data[prefix + "ar"].size
        if not self.channels or not rank:
            raise ValueError("Model requires channels and factors")
        self.threshold = get("threshold", ()).item()
        self.w = get("loadings", (5, self.channels, rank))
        self.private = get("individual", (self.channels,))
        self.ar = get("ar", (rank,))
        if (np.abs(self.ar) > 1).any() or self.threshold < 0 or (self.private < 0).any():
            raise ValueError("Invalid noise dynamics or speed threshold")
        self.innov = np.sqrt(1 - self.ar**2)
        self.fix = 0.5 * ((self.w**2).sum(-1) + self.private**2)
        self.layers = [
            (get(f"layers.{i}.weight", (b, a)), get(f"layers.{i}.bias", (b,)))
            for i, a, b in ((0, 39, 64), (2, 64, 64), (4, 64, self.channels))
        ]

    def rates(self, window):
        x = _design(window)
        for w, b in self.layers[:-1]:
            x = w @ x + b
            x = x / (1 + np.exp(-np.clip(x, -80, 80)))
        w, b = self.layers[-1]
        return np.exp(np.clip(w @ x + b, -9, 4))

    def sector(self, window):
        x, y = window[2]
        if np.hypot(x, y) <= self.threshold:
            return 0
        return 1 + int(np.floor(np.arctan2(y, x) * (2 / np.pi) + 0.5)) % 4


class LearnedCountsSettings(ez.Settings):
    model_file: str
    seed: int = 6767
    expected_channels: int | None = None


@processor_state
class LearnedCountsState:
    model: CountModel | None = None
    preview: CountModel | None = None
    using_preview: bool = False
    history: np.ndarray | None = None
    z: np.ndarray | None = None
    e: np.ndarray | None = None
    rng: np.random.Generator | None = None
    axis: AxisArray.CoordinateAxis | None = None
    configs: ConfigChain | None = None


class LearnedCountsTransformer(
    BaseStatefulTransformer[LearnedCountsSettings, AxisArray, AxisArray, LearnedCountsState]
):
    """Generate sampled counts directly from 60 ms Cartesian velocity bins in m/s."""

    def _reset_state(self, message):
        s = self.state
        s.model = CountModel(self.settings.model_file)
        n = s.model.channels
        s.preview = CountModel(self.settings.model_file, preview=True) if s.model.has_preview else None
        if s.preview is not None and s.preview.channels != n:
            raise ValueError("Rolling and preview channel counts must match")
        if self.settings.expected_channels not in (None, n):
            raise ValueError(f"Model has {n} output channels")
        s.axis = AxisArray.CoordinateAxis(data=np.array([f"ch{i}" for i in range(n)]), dims=["ch"])
        s.axis.fingerprint
        s.configs = ConfigChain("learned_counts", n)
        s.rng = np.random.default_rng(self.settings.seed)
        self._reset_segment(message)

    def _reset_segment(self, message):
        self.state.history = np.zeros((5, 2), dtype=np.float32)
        self.state.z = self.state.e = None

    def _process(self, message):
        if not np.isclose(_check(message), BIN, rtol=1e-7, atol=1e-12):
            raise ValueError("LearnedCounts requires 60 ms bins")
        s = self.state
        attrs = dict(message.attrs)
        planned = "preview_mps" in attrs
        m = s.preview if planned else s.model
        if planned:
            if m is None:
                raise ValueError("Preview requires a paired model")
            future = np.asarray(attrs.pop("preview_mps"), dtype=np.float32)
            if future.shape != (3, 2) or not np.isfinite(future).all():
                raise ValueError("Invalid preview_mps")
            timeline = np.concatenate((s.history[-1:], message.data, future)).astype(np.float32)
        if len(message.data) and planned != s.using_preview:
            # Independently fitted factors have no shared basis across models.
            s.z = s.e = None
            s.using_preview = planned
        out = np.empty((len(message.data), m.channels), dtype=np.int32)
        for i, row in enumerate(message.data):
            s.history[:-1] = s.history[1:]
            s.history[-1] = row
            z = s.rng.standard_normal(m.ar.shape)
            e = s.rng.standard_normal(m.channels)
            s.z = z if s.z is None else m.ar * s.z + m.innov * z
            s.e = e if s.e is None else 0.75 * s.e + np.sqrt(0.4375) * e
            window = timeline[i : i + 5] if planned else s.history
            j = m.sector(window)
            gain = m.w[j] @ s.z + m.private * s.e - m.fix[j]
            out[i] = s.rng.poisson(m.rates(window) * np.exp(gain))
        return replace(
            message,
            data=out,
            axes={**message.axes, "ch": s.axis},
            attrs={**attrs, "unit": "count", "preview_bins": 3 if planned else 0},
            config_id=s.configs.update(message.config_id),
        )


class LearnedCountsUnit(BaseTransformerUnit[LearnedCountsSettings, AxisArray, AxisArray, LearnedCountsTransformer]):
    SETTINGS = LearnedCountsSettings


class CountEventsSettings(ez.Settings):
    output_fs: float = 30000.0
    seed: int = 6768
    min_interval: float = 0.0
    """Minimum seconds between events on the same channel. Zero retains the original placement."""


def _gap(settings, dt):
    interval = settings.min_interval
    fs = settings.output_fs
    if not np.isfinite(interval) or interval < 0 or interval > dt or not np.isfinite(fs) or fs <= 0:
        raise ValueError("Expected a positive output rate and a minimum interval within one bin")
    return max(1, int(np.ceil(interval * fs - 1e-10)))


@processor_state
class CountEventsState:
    first: np.ndarray | None = None
    spacing: np.random.Generator | None = None
    rng: np.random.Generator | None = None
    configs: ConfigChain | None = None


class CountEventsTransformer(BaseStatefulTransformer[CountEventsSettings, AxisArray, AxisArray, CountEventsState]):
    """Scatter each channel's sampled count into distinct timestamps inside the bin."""

    def _reset_state(self, message):
        self.state.rng = np.random.default_rng(self.settings.seed)
        self.state.configs = ConfigChain("count_events", self.settings.output_fs, self.settings.min_interval)
        self.state.first = np.zeros(message.data.shape[1], dtype=int)
        self.state.spacing = self.state.rng.spawn(1)[0]

    def _space(self, ch, offsets, n, gap):
        """Redraw only affected channels, carrying the last event across time bins."""
        first = self.state.first
        # ch is grouped by construction. The order within a channel is immaterial.
        t = np.sort(ch * n + offsets) % n
        hit = t < first[ch]
        hit[1:] |= (ch[1:] == ch[:-1]) & (np.diff(t) < gap)
        for c in np.unique(ch[hit]):
            start, end = np.searchsorted(ch, [c, c + 1])
            count = end - start
            # Uniform combinations on a shorter timeline, then insert gap-1
            # blank samples between neighbours. A separate RNG leaves future
            # unconstrained placements and count draws unchanged.
            available = n - first[c] - (gap - 1) * (count - 1)
            draws = self.state.spacing.choice(available, count, replace=False)
            t[start:end] = first[c] + np.sort(draws) + (gap - 1) * np.arange(count)
        first.fill(0)
        np.maximum.at(first, ch, t + gap - n)
        return t

    def _process(self, message):
        counts = message.data
        if counts.ndim != 2:
            raise ValueError("Expected a matrix of counts")
        ratio = _check(message, counts.shape[1]) * self.settings.output_fs
        if not np.isfinite(ratio) or ratio < 1 or not np.isclose(ratio, round(ratio), rtol=1e-7):
            raise ValueError("Output rate must yield a whole number of samples per bin")
        n = round(ratio)
        if counts.dtype.kind not in "iu" or np.any(counts < 0) or np.any(counts > n):
            raise ValueError("Counts must be integers between zero and the number of output samples per bin")
        gap = _gap(self.settings, message.axes["time"].gain)
        if gap > 1 and np.any(counts > n // gap):
            raise ValueError("Explicit counts exceed the sustainable capacity of the minimum event interval")
        ts = []
        chs = []
        for i, row in enumerate(counts):
            # Independent event RNG. Resolve same-channel ties by redrawing collisions.
            ch = np.repeat(np.arange(len(row)), row.astype(np.int64))
            offsets = self.state.rng.integers(n, size=len(ch))
            while True:
                _, first = np.unique(ch * n + offsets, return_index=True)
                if len(first) == len(ch):
                    break
                mask = np.ones(len(ch), bool)
                mask[first] = False
                offsets[mask] = self.state.rng.integers(n, size=mask.sum())
            if gap > 1:
                offsets = self._space(ch, offsets, n, gap)
            ts.append(i * n + offsets)
            chs.append(ch)
        coords = np.stack([np.concatenate(v) for v in (ts, chs)]) if ts else np.zeros((2, 0), dtype=np.int64)
        events = sparse.COO(coords, np.ones(coords.shape[1], dtype=np.int8), shape=(len(counts) * n, counts.shape[1]))
        return replace(
            message,
            data=events,
            axes={**message.axes, "time": replace(message.axes["time"], gain=1 / self.settings.output_fs)},
            attrs={**message.attrs, "unit": "event"},
            config_id=self.state.configs.update(message.config_id),
        )


class CountEventsUnit(BaseTransformerUnit[CountEventsSettings, AxisArray, AxisArray, CountEventsTransformer]):
    SETTINGS = CountEventsSettings


class RateEventsSettings(CountEventsSettings):
    alpha: tuple[float, ...] = ()


@processor_state
class RateEventsState:
    clipped_events: int = 0
    sampler: object | None = None
    scatter: CountEventsTransformer | None = None


class RateEventsTransformer(BaseStatefulTransformer[RateEventsSettings, AxisArray, AxisArray, RateEventsState]):
    """Convert conditional Hz to mixed counts once, then place those events in time."""

    def _reset_state(self, message):
        from .population_dynamics import CountSampler

        draw, place = np.random.SeedSequence(self.settings.seed).spawn(2)
        self.state.sampler = CountSampler(self.settings.alpha, seed=draw)
        self.state.scatter = CountEventsTransformer(
            CountEventsSettings(
                output_fs=self.settings.output_fs,
                seed=int(place.generate_state(1)[0]),
                min_interval=self.settings.min_interval,
            )
        )

    def _process(self, message):
        dt = _check(message, len(self.settings.alpha))
        counts = np.empty(message.data.shape, dtype=np.int64)
        for i, row in enumerate(message.data):
            counts[i] = self.state.sampler.step(row * dt)
        gap = _gap(self.settings, dt)
        if gap > 1:
            # Bound only sampled events. The sustainable capacity works even
            # when the previous bin emitted an event in its last sample.
            capacity = round(dt * self.settings.output_fs) // gap
            excess = int(np.maximum(counts - capacity, 0).sum())
            if excess and not self.state.clipped_events:
                ez.logger.warning(
                    "Sampled spikes exceeded the minimum interval capacity (%d per bin). Extra events are clipped.",
                    capacity,
                )
            self.state.clipped_events += excess
            np.minimum(counts, capacity, out=counts)
        return self.state.scatter(replace(message, data=counts))
