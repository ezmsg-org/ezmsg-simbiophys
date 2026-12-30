"""Cartesian velocity to learned spike counts and optional synthetic ecephys."""

import ezmsg.core as ez
import numpy as np
from ezmsg.event.kernel import ArrayKernel, MultiKernel
from ezmsg.event.kernel_insert import SparseKernelInserterSettings, SparseKernelInserterUnit
from ezmsg.sigproc.coordinatespaces import CoordinateMode, CoordinateSpaces, CoordinateSpacesSettings
from ezmsg.sigproc.math.add import Add
from ezmsg.util.messages.axisarray import AxisArray

from ..dnss.wfs import WF_UNIT, wf_orig
from ..learned_counts import (
    CountEventsSettings,
    CountEventsUnit,
    CountModel,
    LearnedCountsSettings,
    LearnedCountsUnit,
    VelocityBinsSettings,
    VelocityBinsUnit,
)
from ..line_noise import LineNoiseSettings, LineNoiseUnit
from ._signal_unit import SignalUnit, SignalUnitSettings
from .velocity2lfp import Velocity2LFP, Velocity2LFPSettings


class LearnedVelocitySettings(ez.Settings):
    """All velocities are converted to m/s before they reach either branch."""

    model_file: str
    meters_per_unit: float = 1.0
    output_fs: float = 30000.0
    max_velocity: float = 0.315
    """Speed in m/s at full LFP modulation."""
    n_sources: int = 8
    drift_scale: float = 4.0
    line_noise_freq: float | None = None
    line_noise_amp: float = 10.0
    seed: int = 6767


class LearnedVelocityEncoder(ez.Collection):
    """Learned count dynamics with the existing waveform and colored LFP synthesis."""

    SETTINGS = LearnedVelocitySettings
    INPUT_SIGNAL = ez.InputTopic(AxisArray)
    BINS = VelocityBinsUnit()
    COUNTS = LearnedCountsUnit()
    EVENTS = CountEventsUnit()
    WAVEFORMS = SparseKernelInserterUnit()
    UNIT = SignalUnit()
    COORDS = CoordinateSpaces()
    LFP = Velocity2LFP()
    ADD = Add()
    LINE_NOISE = LineNoiseUnit()
    OUTPUT_COUNTS = ez.OutputTopic(AxisArray)
    OUTPUT_SIGNAL = ez.OutputTopic(AxisArray)

    def configure(self):
        s = self.SETTINGS
        n = CountModel(s.model_file).channels
        self.BINS.apply_settings(VelocityBinsSettings(meters_per_unit=s.meters_per_unit))
        self.COUNTS.apply_settings(LearnedCountsSettings(model_file=s.model_file, seed=s.seed, expected_channels=n))
        self.EVENTS.apply_settings(CountEventsSettings(output_fs=s.output_fs, seed=s.seed + 1))
        self.WAVEFORMS.apply_settings(
            SparseKernelInserterSettings(
                kernel=MultiKernel({i + 1: ArrayKernel(wf.astype(np.float32)) for i, wf in enumerate(wf_orig)})
            )
        )
        self.UNIT.apply_settings(SignalUnitSettings(unit=WF_UNIT))
        self.COORDS.apply_settings(CoordinateSpacesSettings(mode=CoordinateMode.CART2POL, axis="ch"))
        self.LFP.apply_settings(
            Velocity2LFPSettings(
                output_fs=s.output_fs,
                output_ch=n,
                n_lfp_sources=s.n_sources,
                max_velocity=s.max_velocity,
                drift_scale=s.drift_scale,
                seed=s.seed + 2,
            )
        )
        self.LINE_NOISE.apply_settings(LineNoiseSettings(freq=s.line_noise_freq, amp=s.line_noise_amp, seed=s.seed + 3))

    def network(self):
        return (
            (self.INPUT_SIGNAL, self.BINS.INPUT_SIGNAL),
            (self.BINS.OUTPUT_SIGNAL, self.COUNTS.INPUT_SIGNAL),
            (self.COUNTS.OUTPUT_SIGNAL, self.OUTPUT_COUNTS),
            (self.COUNTS.OUTPUT_SIGNAL, self.EVENTS.INPUT_SIGNAL),
            (self.EVENTS.OUTPUT_SIGNAL, self.WAVEFORMS.INPUT_SIGNAL),
            (self.WAVEFORMS.OUTPUT_SIGNAL, self.UNIT.INPUT_SIGNAL),
            (self.UNIT.OUTPUT_SIGNAL, self.ADD.INPUT_SIGNAL_A),
            (self.BINS.OUTPUT_SIGNAL, self.COORDS.INPUT_SIGNAL),
            (self.COORDS.OUTPUT_SIGNAL, self.LFP.INPUT_SIGNAL),
            (self.LFP.OUTPUT_SIGNAL, self.ADD.INPUT_SIGNAL_B),
            (self.ADD.OUTPUT_SIGNAL, self.LINE_NOISE.INPUT_SIGNAL),
            (self.LINE_NOISE.OUTPUT_SIGNAL, self.OUTPUT_SIGNAL),
        )
