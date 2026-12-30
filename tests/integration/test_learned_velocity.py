import ezmsg.core as ez
import numpy as np
from ezmsg.util.messagecodec import message_log
from ezmsg.util.messagelogger import MessageLoggerSettings
from ezmsg.util.terminate import TerminateOnTotalSettings

from ezmsg.simbiophys.system.learned_velocity import LearnedVelocityEncoder, LearnedVelocitySettings
from tests.helpers.learned import make_model
from tests.integration.test_velocity_encoder_unit import EncoderUnitTest, EncoderUnitTestSettings


class LearnedRun(EncoderUnitTest):
    ENCODER = LearnedVelocityEncoder()


def test_learned_ecephys(tmp_path):
    path = tmp_path / "log.jsonl"
    settings = EncoderUnitTestSettings(
        encoder_settings=LearnedVelocitySettings(
            model_file=make_model(tmp_path / "model.npz"), meters_per_unit=0.001, output_fs=3000.0, n_sources=3
        ),
        log_settings=MessageLoggerSettings(output=path),
        term_settings=TerminateOnTotalSettings(total=12),
    )
    system = LearnedRun(settings)
    assert isinstance(system.ENCODER, LearnedVelocityEncoder)
    ez.run(SYSTEM=system)
    messages = [m for m in message_log(path) if len(m.data)]
    assert len(messages) >= 2
    np.testing.assert_allclose(np.diff([m.axes["time"].offset for m in messages]), 0.06, atol=1e-6)
    for m in messages:
        assert m.data.shape == (180, 8) and np.isfinite(m.data).all()
        assert m.attrs["unit"] == "microvolts"
        assert np.isclose(m.axes["time"].gain, 1 / 3000)
