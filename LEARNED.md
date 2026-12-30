# Learned velocity simulation

The optional rolling model generates a vector of spike counts once every 60 ms. Supply a compatible session-specific numeric archive. No weights ship with this package. The existing VelocityEncoder stays available.

## Counts only

Keep both transformers alive across calls. For example, six velocity samples at 50 Hz give two count vectors.

```python
import numpy as np
from ezmsg.util.messages.axisarray import AxisArray
from ezmsg.simbiophys.learned_counts import (
    VelocityBinsSettings, VelocityBinsTransformer,
    LearnedCountsSettings, LearnedCountsTransformer,
)

bins = VelocityBinsTransformer(VelocityBinsSettings(meters_per_unit=0.001))
sample = LearnedCountsTransformer(LearnedCountsSettings(model_file="rolling.npz"))
velocity = AxisArray(
    np.tile([150.0, 0.0], (6, 1)),  # mm/s
    dims=["time", "ch"],
    axes={"time": AxisArray.TimeAxis(fs=50.0)},
    stream_dim="time", config_id=1,  # fixed input layout
)
counts = sample(bins(velocity))
assert counts.data.shape[0] == 2
```

Pass Cartesian x,y velocities with a uniform sample period dividing 60 ms exactly. A 60 Hz stream needs resampling. For pixels/s, calibrate meters_per_unit to the display. Bins average the samples and retain incomplete tails across calls. A message may yield zero rows. Mark discontinuities with a new AxisArray segment to clear partial bins and history. The first four bins use zero padding for missing history. Outputs carry bin start timestamps and become available after the bin closes. For pre-binned m/s input, call sample directly.

## Combined signal

```python
from ezmsg.simbiophys.system.learned_velocity import LearnedVelocityEncoder, LearnedVelocitySettings

encoder = LearnedVelocityEncoder(LearnedVelocitySettings(
    model_file="rolling.npz", meters_per_unit=0.001, output_fs=30_000.0
))
```

Connect Cartesian velocity to INPUT_SIGNAL. OUTPUT_COUNTS exposes the sampled integers. OUTPUT_SIGNAL emits microvolts with one synthetic channel per model output. CountEventsUnit places the sampled events uniformly without replacement within each channel and bin, preserving totals without another Poisson draw. The output rate must give an integer number of samples per bin with room for all events. Event ID 1 uses the first stock waveform at its original sample length. Changing the output rate changes its physical duration.

Velocity2LFP uses the same binned velocity, converted to polar coordinates, to modulate the spectral exponent of dynamic colored noise. Its max_velocity setting is in m/s. LFP, drift, waveform shape, spatial layout and within-bin timing are synthetic. The model learns count statistics only. A channel can represent a sorted unit, so the combined signal does not establish a physical electrode mapping.

## Rolling archive v1

Use a numeric NPZ readable with allow_pickle=False. C is the number of outputs and R the shared factor count.

| Key | Shape or value |
|---|---|
| format_version | scalar 1 |
| threshold | scalar speed in m/s |
| ar | R shared AR coefficients |
| individual | C private log-gain standard deviations |
| loadings | 5 × C × R for slow, +x, +y, −x, −y |
| layers.0.weight, layers.2.weight, layers.4.weight | 64 × 39, 64 × 64, C × 64 |
| layers.0.bias, layers.2.bias, layers.4.bias | 64, 64, C |

The feature definition is in learned_counts._design. Five completed velocities supply three interior taps with centered speed differences and geometric features. The first 15 inputs are zero. Two SiLU layers predict log expected counts. The middle velocity selects the loadings. Independent stationary Gaussian AR(1) factors and private terms (coefficient 0.75) modulate the Poisson mean with a log-normal mean correction. Use distinct seeds for count generation and event placement.

## Scheduled trajectories and switching

A version 2 archive bundles the v1 rolling parameters with a second set of identically named arrays prefixed by `preview.`. Both fits must use the same channel order from the same recording. Attach the next three 60 ms average velocities **after** the submitted message. Submit only the bins to emit. The helper accepts m/s, so use meters_per_unit=1 when routing these messages through the combined encoder.

```python
from ezmsg.simbiophys.learned_counts import with_preview

sample = LearnedCountsTransformer(LearnedCountsSettings(model_file="paired.npz"))
current = bins(velocity)
# Example with a known 180 ms hold after the two moving bins
result = sample(with_preview(current, np.zeros((3, 2))))
```

For each emitted bin i, the preview model uses i−1 through i+3. Only submitted bins enter persistent history. A plan may be revised on the next call. Omit the preview when future commands are unknown and the same transformer uses the rolling model. Split messages at changes of mode. Preview must cover the whole message and the following three bins. Never supply future observations that were unavailable when simulating a live decision.

The count output reports preview_bins (3 or 0). Switching models preserves velocity history and redraws residual states because the fitted factor bases differ. This can introduce a transient. With a precomputed plan the caller can generate before playback. The caller remains responsible for pacing outputs. The LFP branch sees only the current bins.

## Population dynamics for the 20 ms simulator

For 20 ms bins, supply the expected rates from your own movement model. The population and event components below work independently of the 60 ms archive format above.

`population_dynamics.PopulationDynamics` supplies stationary shared and private AR(1) multipliers. Keep one instance alive across trials. Call `step(gain)` once per bin. The scalar gain scales only the shared modes. Subtracting half the instantaneous log variance keeps the multiplier's expectation at one.

Use `population_dynamics.CountSampler.step(mean)` for expected counts per bin. Each channel mixes unbiased stochastic rounding and Poisson sampling according to its fitted probability. When starting from conditional rates in Hz, `learned_counts.RateEventsTransformer` performs that conversion and scatters the sampled counts at distinct within-bin timestamps. Supply one probability per channel, including zero for pure Poisson channels. The output sample rate must be an integer multiple of the bin rate. If counts are already sampled, use `CountEventsTransformer` directly.

### Spike spacing and calibrated background

The following example generates a 600-row sparse event block from one bin of conditional rates. Keep the processor alive across blocks.

```python
import numpy as np
from ezmsg.util.messages.axisarray import AxisArray
from ezmsg.simbiophys.learned_counts import RateEventsSettings, RateEventsTransformer

events = RateEventsTransformer(
    RateEventsSettings(output_fs=30000, alpha=(0.0, 0.5), min_interval=0.001, seed=7)
)
rates = AxisArray(
    np.array([[25.0, 80.0]]),
    dims=["time", "ch"],
    axes={"time": AxisArray.TimeAxis(fs=50)},
    stream_dim="time",
    config_id=1,
)
assert events(rates).data.shape == (600, 2)
```

Set `min_interval` in seconds on `CountEventsSettings` or `RateEventsSettings` to enforce a per-channel gap at the output sample rate. Both default to zero. A 1 ms gap at 30 kHz requires 30 samples between events, including across messages. The placement step redraws only affected channels using a separate random stream. Segment breaks reset the history.

The sustainable count per bin is the number of rows divided by the gap in samples, rounded down. With 20 ms bins and a 1 ms gap the limit is 20. Explicit counts above this limit raise an error. For internally sampled counts the rate transformer drops the excess, logs the first occurrence and tracks the number dropped in `state.clipped_events`. This choice depends on the timestamp resolution and detector. Multiunit electrodes can record genuine close events.

`array_field.ArrayField` holds continuous filter and interpolation state. Supply three rows of nonnegative gains. The first half of each row contains one private gain per array, the second half one shared gain per array. An integer vector maps output electrodes to arrays. At 30 kHz call `highpass(sources)` before the background mixing matrix and add `low(rows)` to its output in electrode order before adding waveforms. Blocks must span whole 2 kHz intervals. The low component is independent of task phase. The fitted amplitudes alone cannot establish the timing of task-related LFP changes.
