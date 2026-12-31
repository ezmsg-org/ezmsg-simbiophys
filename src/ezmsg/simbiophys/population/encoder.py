"""Streaming reach encoder. Velocities are in m/s and outputs are counts per 20 ms."""

from __future__ import annotations

import math

import numpy as np

from .gesture import ClickOverlay, ClickSettings

DT = 0.02
TAPS = np.arange(-12, 19, 3)


class PopulationEncoder:
    """One population, with persistent noise and a replaceable local future plan."""

    click_type = ClickOverlay

    def __init__(
        self,
        path,
        *,
        channels=None,
        seed=0,
        tuning_seed=None,
        click: ClickSettings | None = None,
        click_seed=None,
        click_model=None,
    ):
        from ezmsg.simbiophys.population_dynamics import (
            CountSampler,
            PopulationDynamics,
        )

        choose, noise, counts = np.random.SeedSequence(seed).spawn(3)
        if tuning_seed is not None:
            choose = np.random.SeedSequence(tuning_seed).spawn(1)[0]
        with np.load(path, allow_pickle=False) as f:

            def get(name, shape):
                a = np.asarray(f[name], dtype=float)
                if a.shape != shape or not np.isfinite(a).all():
                    raise ValueError(f"Invalid {name}, expected {shape}")
                return a

            self.task = str(f["task"].item())
            self.pin = str(f["pin"].item())
            self.qc = str(f["qc"].item())
            version = f["version"].item()
            if (
                version not in (1, 2)
                or (version == 2 and self.task != "centerout")
                or f["dt"].item() != DT
                or not self.pin
                or not self.qc
                or self.task not in ("velocity", "centerout", "maze")
            ):
                raise ValueError("Unsupported neural profile")
            n = len(f["electrode"])
            self.n_channels = m = n if channels is None else channels
            if not n or type(m) is not int or m < 1:
                raise ValueError("Expected a positive channel count")
            # Preserve native order when possible. Repeat tunings with new private noise.
            rng = np.random.default_rng(choose)
            idx = np.arange(n) if m == n else np.concatenate([rng.permutation(n) for _ in range((m + n - 1) // n)])[:m]
            self.electrodes = get("electrode", (n,))[idx].astype(int)
            self.tuning = None
            if "encoding" in f and f["encoding"].item() == "cosine":
                self.tuning = get("tuning", (n, 3))[idx]
                self.log_rest = get("log_rest", (n,))[idx]
            else:
                self.scale = get("scale", ()).item()
                self.layers = [
                    (get("w0", (48, 33)), get("b0", (48,))),
                    (get("w1", (24, 48)), get("b1", (24,))),
                    (get("w2", (n, 24))[idx], get("b2", (n,))[idx]),
                ]
                if self.scale <= 0:
                    raise ValueError("Nonpositive normalization scale")
            self.speed_gain = None
            if version == 2:
                self.speed_gain = get("speed_gain", (4,))
            else:
                self.mean, self.std, self.coeff = (get(k, (7,)) for k in ("mean", "std", "coeff"))
                self.offset = get("offset", ()).item()
                if (self.std <= 0).any():
                    raise ValueError("Nonpositive normalization scale")
            self.dynamics = PopulationDynamics(
                get("w", (n, 4))[idx],
                get("rho", (4,)),
                get("v", (n,))[idx],
                get("decay", (n,))[idx],
                seed=noise,
            )
            self.alpha = get("alpha", (n,))[idx]
            self.sampler = CountSampler(self.alpha, seed=counts)
            if self.task != "velocity":
                self.head = get("head", (6, n))[:, idx]
                self.second = get("second", (6, n))[:, idx]
                self.params = get("params", (3,))
        self.tick = 0
        self._scheduled_event = None
        self._epoch = None
        self.history = np.zeros((12, 2))
        self.cancel()
        self.rest_hz = self.predict(np.zeros((11, 2)))[0] / DT
        self.click = None
        if click is not None:
            if self.task != "centerout":
                raise ValueError("A click overlay requires a center-out encoder")
            if click_seed is None:
                click_seed = seed if tuning_seed is None else tuning_seed
            self.click = self.click_type(self.rest_hz, click, seed=click_seed, model=click_model)

    def cancel(self):
        """Clear the cue and future movement. Preserve history and ongoing residuals."""
        self.plan = None
        self.go_tick = None
        self.shown_tick = None
        self.context = None

    def prepare(self, delta):
        """Begin target display. For maze use integrated plan displacement from 200 to 500 ms."""
        d = np.asarray(delta, dtype=float)
        if d.shape != (2,) or not np.isfinite(d).all():
            raise ValueError("Expected a finite displacement in metres")
        self.cancel()
        self.shown_tick = self.tick
        if self.task != "velocity":
            mag = np.linalg.norm(d)
            x, y = d / max(0.025, mag)
            c = np.array([1, x, y, min(mag / 0.1, 2.0), x * x - y * y, 2 * x * y])
            self.context = (c @ self.head, c @ self.second)

    def check_library(self, library):
        if (self.task, self.pin, self.qc) != (library.task, library.pin, library.qc):
            raise ValueError("Reach library and model must describe the same recording and QC")

    def start_reach(self, library, delay_bins, *, delta=None, home=False, cue=None, origin=None):
        """Display the target now and schedule a known go. Return the same plan for playback."""
        self.check_library(library)
        if type(delay_bins) is not int or delay_bins < 0:
            raise ValueError("Expected a nonnegative number of delay bins")
        plan = library.sample(delay_bins * DT, delta=delta, home=home, cue=cue, origin=origin)
        self.prepare(delta if self.task == "centerout" else DT * plan.velocity[10:25].sum(0))
        self.schedule(plan, in_bins=delay_bins)
        return plan

    def schedule(self, plan, *, in_bins=0):
        """Install a plan starting at go. Only known, scheduled motion can affect pre-go bins."""
        if not isinstance(in_bins, int) or in_bins < 0:
            raise ValueError("Go must be now or in the future")
        if self.go_tick is not None and self.tick > self.go_tick:
            raise ValueError("Use revise for a reach already in progress")
        self.plan = plan
        self.go_tick = self.tick + in_bins
        self.plan_start = self.go_tick

    def revise(self, plan):
        """Replace motion from the next unrendered bin without restarting release."""
        if self.go_tick is None or self.tick < self.go_tick:
            raise ValueError("No active reach")
        self.plan = plan
        self.plan_start = self.tick

    def predict(self, v):
        """Conditional mean counts and shared gain at the current clock, without sampling."""
        speed = np.linalg.norm(v, axis=1)
        if self.tuning is not None:
            # A preferred-direction projection and an independent speed term.
            # Bound the log-rate change for inputs outside the intended range.
            motion = self.tuning @ np.array([*v[4], speed[4]])
            mu = np.exp(self.log_rest + np.clip(motion, -2, 2))
        else:
            x = np.concatenate((v[:, 0], v[:, 1], speed)) / self.scale
            for w, b in self.layers[:2]:
                x = w @ x + b
                x = x / (1 + np.exp(-np.clip(x, -80, 80)))
            w, b = self.layers[2]
            mu = np.exp(np.clip(w @ x + b, -10, 4))
        if self.context is not None:
            t = 0.0 if self.go_tick is None else max(0.0, (self.tick - self.go_tick + 0.5) * DT)
            if t < 0.28:
                age = (self.tick - self.shown_tick + 0.5) * DT
                gate = min(1.0, max(0.0, (age - 0.03) / 0.10))
                h = min(1.0, max(0.0, (t - 0.16) / 0.12))
                duration = min(1.0, max(-1.0, (age - t - 0.2) / 0.2))
                tau = 0.02 + 0.23 / (1 + math.exp(-self.params[0]))
                s = t / (tau * math.exp(0.8 * math.tanh(self.params[1]) * duration))
                a, b = self.context
                log_rate = gate * (1 - h * h * (3 - 2 * h)) * math.exp(-s) * (a + math.e * s * b)
                mu *= np.exp(np.clip(log_rate, -1.5, 1.5))
        if self.speed_gain is not None:
            # Reuse the network's current and +/-120 ms speed samples.
            bias, now, past, future = self.speed_gain
            log_gain = bias + now * speed[4] + past * speed[2] + future * speed[6]
            return mu, math.exp(max(-0.7, min(0.7, log_gain)))
        acc = np.linalg.norm(v[[5, 3, 7]] - v[[3, 1, 5]], axis=1) / 0.12
        z = np.concatenate((speed[[4, 2, 6]], acc, [(speed[5] - speed[3]) / 0.12]))
        r = np.clip((z - self.mean) / self.std, -5, 5) @ self.coeff
        gain = math.exp(0.5 * (np.clip(r, -math.log(2), math.log(2)) - self.offset))
        return mu, gain

    def step(self, velocity=None, *, preview=None, output="counts"):
        """Advance 20 ms, returning counts, deterministic mean counts or conditional Hz.

        Without velocity, use the active plan or rest. A live XY pair in m/s
        is held constant over missing future bins. Optional preview is the
        next 18 consecutive pairs, excluding the current bin.
        """
        if self._epoch is not None:
            raise ValueError("Keep using step_scheduled for this stream")
        if velocity is not None:
            if self.plan is not None:
                raise ValueError("Cancel the active plan before supplying live velocity")
            current = np.asarray(velocity, dtype=float)
            if current.shape != (2,) or not np.isfinite(current).all():
                raise ValueError("Expected finite XY velocity in m/s")
            if preview is None:
                return self._draw(current, output)
            future = np.asarray(preview, dtype=float)
            if future.shape != (18, 2) or not np.isfinite(future).all():
                raise ValueError("Expected 18 finite future velocity pairs in m/s")
            return self._draw(np.vstack((current, future[2::3])), output)
        if preview is not None:
            raise ValueError("Preview requires a current velocity")
        future = None if self.plan is None else self.plan.preview(self.tick - self.plan_start + TAPS[4:])
        return self._draw(future, output)

    def step_scheduled(self, schedule, at, *, output="counts"):
        """Render [at, at + 20 ms) on the scene clock, one consecutive bin per call."""
        if self._epoch is not None and not math.isclose(at, self._epoch + self.tick * DT, abs_tol=1e-7, rel_tol=0):
            raise ValueError("Expected consecutive 20 ms bins on the schedule clock")
        if schedule.source is not None and schedule.source != (
            self.task,
            self.pin,
            self.qc,
        ):
            raise ValueError("Schedule and model must describe the same recording and QC")
        if self.task == "maze":
            raise ValueError("Use start_reach with a layout ID for maze profiles")
        event = schedule.at(at)
        epoch = at - self.tick * DT if self._epoch is None else self._epoch
        if event is not self._scheduled_event or self._epoch is None:
            if event is None or event.cancelled:
                self.cancel()
            else:
                self.prepare(event.cue_delta)
                # Keep sub-bin offsets for target recruitment and release. A splice
                # changes the movement while retaining the original cue and go.
                self.shown_tick = (event.shown_at - epoch) / DT
                if event.go_at is not None:
                    self.go_tick = (event.go_at - epoch) / DT
            self._scheduled_event = event
        future = schedule.preview(at, TAPS[4:])
        result = self._draw(future, output)
        self._epoch = epoch
        return result

    def _draw(self, future, output):
        if output not in ("counts", "mean", "hz"):
            raise ValueError("Unknown output")
        v = np.zeros((11, 2))
        v[:4] = self.history[::3]
        if future is not None:
            v[4:] = future
        mu, gain = self.predict(v)
        self.history[:-1] = self.history[1:]
        self.history[-1] = v[4]
        self.tick += 1
        conditional = mu * self.dynamics.step(gain)
        if self.click is not None:
            # Apply one gain to the full conditional rate before the only count draw.
            # The rest intercept, reach plan and feedback history stay unchanged.
            overlay = self.click.step()
            if output == "mean":
                return mu * overlay
            conditional *= overlay
        if output == "mean":
            return mu
        if output == "hz":
            return conditional / DT
        return self.sampler.step(conditional)
