import numpy as np
import pytest
from ezmsg.util.messages.axisarray import AxisArray
from ezmsg.util.messages.util import replace

from ezmsg.simbiophys.learned_counts import (
    CountEventsSettings,
    CountEventsTransformer,
    CountModel,
    LearnedCountsSettings,
    LearnedCountsTransformer,
    VelocityBinsSettings,
    VelocityBinsTransformer,
)
from tests.helpers.learned import make_model


def msg(x, offset=0.0, dt=0.06, segment=0):
    return AxisArray(
        x,
        dims=["time", "ch"],
        stream_dim="time",
        axes={"time": AxisArray.TimeAxis(fs=1 / dt, offset=offset)},
        key="cursor",
        segment=segment,
        config_id=136,
    )


def test_split_stream_preserves_timing_and_samples(tmp_path):
    path = make_model(tmp_path / "model.npz")
    x = np.random.default_rng(29).normal(size=(37, 2)) * 100

    def run(boundaries):
        bins = VelocityBinsTransformer(VelocityBinsSettings(meters_per_unit=0.001))
        draw = LearnedCountsTransformer(LearnedCountsSettings(model_file=path, seed=19))
        events = CountEventsTransformer(CountEventsSettings(output_fs=3000, seed=20))
        a = []
        b = []
        c = []
        emitted = 0
        for start, stop in zip(boundaries, boundaries[1:]):
            vel = bins(msg(x[start:stop], 0.02 * start + 1.0, 0.02))
            counts = draw(vel)
            spikes = events(counts)
            assert counts.key == "cursor" and counts.attrs["unit"] == "count"
            assert len(counts.axes["ch"].data) == 8
            assert spikes.axes["time"].offset == pytest.approx(1.0 + 0.06 * emitted)
            assert spikes.axes["time"].gain == pytest.approx(1 / 3000)
            a.append(vel.data)
            b.append(counts.data)
            c.append(spikes.data.todense())
            emitted += len(counts.data)
        return tuple(np.concatenate(t) for t in (a, b, c))

    v, y, z = run([0, len(x)])
    np.testing.assert_allclose(v, x[:36].reshape(12, 3, 2).mean(1) * 0.001)
    assert z.max() == 1
    np.testing.assert_array_equal(y, z.reshape(12, 180, 8).sum(1))
    for expected, actual in zip((v, y, z), run([0, 1, 1, 2, 11, 12, 25, 37])):
        np.testing.assert_array_equal(expected, actual)


def test_segment_discards_incomplete_velocity_and_model_history(tmp_path):
    bins = VelocityBinsTransformer(VelocityBinsSettings())
    assert len(bins(msg(np.ones((2, 2)), dt=0.02)).data) == 0
    v = bins(msg(np.zeros((3, 2)), offset=10.0, dt=0.02, segment=1))
    assert not v.data.any() and v.axes["time"].offset == 10.0
    enc = LearnedCountsTransformer(LearnedCountsSettings(model_file=make_model(tmp_path / "m.npz")))
    enc(msg(np.ones((8, 2))))
    enc(v)
    assert not enc.state.history.any()


def test_exact_event_counts_and_invalid_inputs(tmp_path):
    tr = CountEventsTransformer(CountEventsSettings(output_fs=100))
    d = tr(msg(np.array([[6, 2], [3, 0]], dtype=np.int32))).data.todense()
    np.testing.assert_array_equal(d.reshape(2, 6, 2).sum(1), [[6, 2], [3, 0]])
    for value in (7, -1, 0.5):
        with pytest.raises(ValueError):
            tr(msg(np.array([[value, 0]])))
    with pytest.raises(ValueError):
        VelocityBinsTransformer(VelocityBinsSettings())(msg(np.ones((4, 2)), dt=0.04))
    path = make_model(tmp_path / "x.npz")
    enc = LearnedCountsTransformer(LearnedCountsSettings(model_file=path))
    with pytest.raises(ValueError):
        enc(msg(np.array([[np.nan, 0]])))
    with pytest.raises(ValueError):
        enc(msg(np.ones((2, 2)), dt=0.02))
    with pytest.raises(ValueError):
        enc(replace(msg(np.ones((2, 2))), data=np.ones((2, 3))))
    with pytest.raises(ValueError):
        LearnedCountsTransformer(LearnedCountsSettings(model_file=path, expected_channels=3))(msg(np.zeros((3, 2))))
    np.savez(path, format_version=2)
    with pytest.raises(ValueError):
        CountModel(path)


def test_preview_alignment_and_fallback(tmp_path, monkeypatch):
    from ezmsg.simbiophys.learned_counts import with_preview

    path = make_model(tmp_path / "single.npz")
    with np.load(path) as file:
        weights = {n: file[n] for n in file if n != "format_version"}
    pair = tmp_path / "pair.npz"
    np.savez(pair, format_version=2, **weights, **{"preview." + k: v for k, v in weights.items()})
    x = np.arange(24).reshape(12, 2).astype(float) / 100
    windows = []
    original = CountModel.rates

    def record(self, window):
        windows.append(window.copy())
        return original(self, window)

    monkeypatch.setattr(CountModel, "rates", record)

    def run(split):
        tr = LearnedCountsTransformer(LearnedCountsSettings(model_file=str(pair)))
        y = []
        for a, b in zip(split, split[1:]):
            m = with_preview(msg(x[a:b], offset=a * 0.06), x[b : b + 3])
            counts = tr(m)
            assert counts.attrs["preview_bins"] == 3 and "preview_mps" not in counts.attrs
            y.append(counts.data)
        # Cancel the announced future. Only velocities actually submitted belong to history.
        z = tr(msg(np.zeros((1, 2)), offset=0.36))
        assert z.attrs["preview_bins"] == 0
        np.testing.assert_allclose(windows[-1], np.vstack([x[2:6], [0, 0]]))
        return np.concatenate(y)

    y = run([0, 6])
    np.testing.assert_allclose(windows[0], np.vstack([[0, 0], x[:4]]))
    np.testing.assert_allclose(windows[5], x[4:9])
    np.testing.assert_array_equal(y, run([0, 1, 3, 6]))
    with pytest.raises(ValueError, match="paired"):
        LearnedCountsTransformer(LearnedCountsSettings(model_file=path))(with_preview(msg(x[:1]), x[1:4]))
    with pytest.raises(ValueError):
        with_preview(msg(x[:1]), x[1:3])
    with pytest.raises(ValueError):
        with_preview(msg(x[:1]), np.full((3, 2), np.nan))


def test_spacing_counts_across_bins_and_segments():
    settings = CountEventsSettings(min_interval=0.001)
    x = np.array([[20, 2], [20, 19], [0, 0], [17, 14], [20, 20]])
    p = CountEventsTransformer(settings)
    expected = p(msg(x, dt=0.02)).data.todense()
    np.testing.assert_array_equal(expected.reshape(-1, 600, 2).sum(1), x)
    for column in expected.T:
        assert np.min(np.diff(np.flatnonzero(column))) >= 30
    split = CountEventsTransformer(settings)
    chunks = [split(msg(x[a:b], dt=0.02, offset=a * 0.02)).data.todense() for a, b in [(0, 1), (1, 1), (1, 4), (4, 5)]]
    np.testing.assert_array_equal(np.vstack(chunks), expected)
    np.testing.assert_array_equal(p(msg(x, dt=0.02, segment=1)).data.todense(), expected)
    with pytest.raises(ValueError, match="capacity"):
        p(msg(np.array([[21, 0]]), dt=0.02))
    for value in [-1, np.inf, np.nan, 0.021]:
        with pytest.raises(ValueError, match="interval"):
            CountEventsTransformer(CountEventsSettings(min_interval=value))(msg(x, dt=0.02))


def test_spacing_clips_only_sampled_excess():
    from ezmsg.simbiophys.learned_counts import RateEventsSettings, RateEventsTransformer

    rate = msg(np.array([[1300.0, 100.0], [1050.0, 0.0]]), dt=0.02)
    for interval, expected, clipped in [(0.0, [[26, 2], [21, 0]], 0), (0.001, [[20, 2], [20, 0]], 7)]:
        p = RateEventsTransformer(RateEventsSettings(alpha=(1.0, 1.0), min_interval=interval))
        y = p(rate).data.todense()
        np.testing.assert_array_equal(y.reshape(2, 600, 2).sum(1), expected)
        assert p.state.clipped_events == clipped
