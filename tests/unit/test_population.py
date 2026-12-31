"""All fixtures are procedural. No fitted parameters or external data are used."""

import numpy as np
import pytest
from ezmsg.kinematics.schedule import ReachSchedule

from ezmsg.simbiophys.population import ClickSettings, SyntheticParticipant
from ezmsg.simbiophys.population.encoder import DT, PopulationEncoder


@pytest.fixture
def model_file(tmp_path):
    # A tiny hand-constructed test network with one responsive path.
    rng = np.random.default_rng(202)
    data = dict(
        version=1,
        scale=1.0,
        grid=np.array([-1.0, 0.0, 1.0]),
        zero=np.zeros(24),
        w0=np.zeros((48, 33)),
        b0=np.zeros(48),
        w1=np.zeros((24, 48)),
        b1=np.zeros(24),
        probe=rng.normal(size=(12, 24)),
        flow_basis=rng.normal(scale=0.01, size=(40, 138)),
        flow_w0=np.zeros((128, 51)),
        flow_w1=np.zeros((128, 128)),
        flow_w2=np.zeros((128, 128)),
        flow_w3=np.zeros((40, 128)),
        flow_b1=np.zeros(128),
        flow_b2=np.zeros(128),
        flow_b3=np.zeros(40),
        flow_b0=np.zeros((4, 128)),
        cov=np.zeros((4, 2, 46, 46)),
        quant=np.zeros((4, 2, 6, 3)),
        loc=np.zeros((4, 2, 46)),
        rho=np.zeros((4, 4)),
        quiet=np.zeros((4, 2)),
        params=np.zeros((4, 3)),
        field=np.zeros((4, 3, 4)),
        speed_gain=np.zeros((4, 4)),
    )
    data["w0"][0, 10] = data["w1"][0, 0] = 1
    data["cov"][0] = np.eye(46) * 0.01
    data["quant"][0, :, 0] = -1
    for mode, n in (("pulse", 16), ("hold", 15)):
        data[mode + "_center"] = np.full((4, n), 0.1)
        data[mode + "_root"] = np.zeros((4, n, 8))
        data[mode + "_lognorm"] = np.zeros((4, 2))
    path = tmp_path / "generated.npz"
    np.savez(path, **data)
    return path


@pytest.mark.parametrize("channels", [2, 63, 192, 512])
def test_no_model_or_private_configuration(tmp_path, monkeypatch, channels):
    monkeypatch.setenv("HOME", str(tmp_path))
    p = SyntheticParticipant(channels=channels, seed=21, silent_fraction=0.25)
    a = p.encoder(seed=7)
    b = p.encoder(seed=9)
    assert np.sum(a.rest_hz < 0.5) == round(channels * 0.25)
    assert a.n_channels == channels
    np.testing.assert_array_equal(a.rest_hz, b.rest_hz)
    assert not np.array_equal(a.step(output="hz"), b.step(output="hz"))
    with np.load(p.field_profile()) as field:
        assert field["array"].shape == (channels,)
        assert field["gains"].shape == (3, 4)
    assert not list(tmp_path.iterdir())


def test_minimum_jerk_plan_preparation_and_tuning():
    p = SyntheticParticipant(seed=7)
    a = p.encoder()
    rest = a.step(output="mean")
    plan = a.start_reach(p.planner(), 10, delta=[0.06, -0.04])
    np.testing.assert_allclose(plan.position(3), [0.06, -0.04], atol=1e-12)
    np.testing.assert_allclose(plan.velocity, plan.velocity[::-1], atol=1e-10)
    assert not np.allclose(rest, [a.step(output="mean") for _ in range(9)][-1])
    a.cancel()
    pos = a.step([0.3, 0], output="mean")
    neg = a.step([-0.3, 0], output="mean")
    assert (pos > neg).any() and (pos < neg).any()
    np.testing.assert_array_equal(a.step([0, 0], output="mean"), rest)
    flat = SyntheticParticipant(seed=7, modulation=0).encoder()
    np.testing.assert_array_equal(flat.step([0.3, 0], output="mean"), rest)


@pytest.mark.parametrize("mode", ["pulse", "hold"])
def test_action_and_return(mode):
    p = SyntheticParticipant(channels=64)
    a, b = [p.encoder(seed=8, click=ClickSettings(mode)) for _ in range(2)]
    a.click.onset()
    b.click.onset(False)
    x, y = [np.stack([m.step(output="mean") for _ in range(80)]) for m in (a, b)]
    assert not np.allclose(x, y)
    assert np.allclose(x[-1], y[-1]) == (mode == "pulse")
    a.click.offset()
    for _ in range(111):
        last = a.step(output="mean")
    np.testing.assert_allclose(last, DT * a.rest_hz)


def test_learned_model_preview_and_export(model_file, tmp_path):
    p = SyntheticParticipant(model=model_file, channels=11)
    enc = p.encoder()
    live = p.encoder()
    exported = PopulationEncoder(p.export(tmp_path / "export"), seed=0)
    plan = p.planner(seed=2).sample(0.2, delta=[0.07, 0])
    enc.schedule(plan)
    for i in range(50):
        xy = plan.preview(np.arange(i, i + 19))
        expected = enc.step(output="hz")
        np.testing.assert_allclose(live.step(xy[0], preview=xy[1:], output="hz"), expected)
        np.testing.assert_allclose(exported.step(xy[0], preview=xy[1:], output="hz"), expected)
    a = p.encoder(click=ClickSettings())
    a.click.onset()
    assert not np.allclose(a.step(output="mean"), a.rest_hz * DT)
    with pytest.raises(ValueError, match="active plan"):
        enc.step([0, 0])


def test_bad_model_never_becomes_procedural(tmp_path):
    path = tmp_path / "bad.npz"
    with pytest.raises(FileNotFoundError):
        SyntheticParticipant(model=path).encoder()
    np.savez(path, version=1)
    with pytest.raises(ValueError, match="grid"):
        SyntheticParticipant(model=path).planner()
    np.savez(path, format_version=2)
    with pytest.raises(ValueError, match="version"):
        SyntheticParticipant(model=path).encoder()


def test_shared_schedule_and_revisions():
    p = SyntheticParticipant()
    s = ReachSchedule(library=p.planner())
    a = p.encoder()
    cue = s.cue(0, [0, 0], [0.08, 0])
    plan = p.planner().sample(0.2, delta=[0.08, 0])
    s.start(cue.plan_id, 0, plan, go_at=0.2)
    for i in range(25):
        a.step_scheduled(s, i * DT)
    assert np.any(a.history)
    with pytest.raises(ValueError, match="consecutive"):
        a.step_scheduled(s, 2)
    with pytest.raises(ValueError, match="step_scheduled"):
        a.step()


def test_stream_preview_uses_the_right_future_across_chunk_boundaries(model_file):
    from ezmsg.util.messages.axisarray import AxisArray

    from ezmsg.simbiophys.learned_counts import PopulationCountsSettings, PopulationCountsTransformer, with_preview

    v = np.random.default_rng(14).normal(size=(58, 2))
    settings = PopulationCountsSettings(output_ch=32, seed=9, model_file=str(model_file))
    results = []
    for future in (False, True):
        enc = SyntheticParticipant(channels=32, model=model_file).encoder(seed=9)
        expected = np.stack([enc.step(v[i], preview=v[i + 1 : i + 19] if future else None) for i in range(40)])
        for chunks in ([(0, 40)], [(0, 1), (1, 12), (12, 12), (12, 40)]):
            draw = PopulationCountsTransformer(settings)
            blocks = []
            for start, end in chunks:
                m = AxisArray(
                    v[start:end],
                    dims=["time", "ch"],
                    stream_dim="time",
                    axes={"time": AxisArray.TimeAxis(fs=1 / DT, offset=start * DT)},
                )
                blocks.append(draw(with_preview(m, v[end : end + 18]) if future else m).data)
            np.testing.assert_array_equal(np.concatenate(blocks), expected)
        results.append(expected)
    assert not np.array_equal(*results)
