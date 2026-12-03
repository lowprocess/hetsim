"""Phase-locked loops: finding them in a circuit, where they lock, and how they behave.

A loop is found from each VCO: its `tune` port is followed back through the loop filter to a phase
detector, and the detector's two inputs are followed back to their origins. One must be the VCO
itself (the feedback path, through dividers or multipliers) and the other a source or another VCO
(the reference path). That gives the lock frequency

    f_vco = f_ref * (reference path ratio) / (feedback path ratio)        e.g. f_ref / R * N

Circuit.simulate() calls resolve() first, which puts each VCO on its lock frequency (or at the edge of
its range, with a warning) and gives its tone the loop's phase noise. The solvers then see the VCO as
an oscillator at that frequency; the loop's own dynamics are analysed here, on the linear model

    L(s) = Kd * H(s) * 2 pi Kvco / (N s)        open loop

with Kd the detector gain, H the loop filter and N = f_vco / f_pd:

    PLL.bandwidth, phase_margin      where |L| = 1, and 180 degrees + its phase there
    PLL.closed_loop(f), error(f)     L / (1 + L): what reference noise sees;  1 / (1 + L): VCO noise
    PLL.sampled                      a charge-pump detector compares once a cycle: L then has its images at every
                                     multiple of the comparison frequency added to it wherever it closes the loop
    PLL.noise                        each contribution to the output phase noise, and the total: the reference,
                                     the detector, the dividers, the VCO and the loop filter's resistors
    PLL.spurs()                      reference spurs, from the detector's ripple through the filter
    PLL.transient()                  lock acquisition: frequency, tuning voltage and phase error against time
    PLL.summary()                    all of it as text

The transient is a behavioural, phase-domain model: the detector's output averaged over each time
step, exact for the loop filter. It shows pull-in, cycle slipping, overshoot and settling, but not
the ripple inside one reference cycle, so it holds while the loop bandwidth is well below the
comparison frequency (the usual tenth). The linear model above has no such limit.
"""
from __future__ import annotations

import cmath
import math
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np

from .blocks.base import TwoPort, flicker_factor
from .units import fmt_freq, fmt_si

BW_LIMIT = 0.1          # loop bandwidth over comparison frequency above which the averaged model is doubtful
PM_WARN = 30.0          # degrees
POINTS_PER_DECADE = 10  # of the phase-noise profile a loop gives its VCO


class PLLError(ValueError):
    """The wiring around a VCO isn't a loop this model can solve."""


# ---------------------------------------------------------------- a detector that samples
# A phase-frequency detector compares once per cycle of the comparison frequency f_pd, so what it passes on
# is the phase error sampled at that rate. Round the loop that makes the gain L(s) plus its images:
#
#     lambda(s) = sum over m of L(s + j m 2 pi f_pd)
#
# and the loop's stability, bandwidth and margin are those of lambda. With L in partial fractions each
# term's sum has a closed form: sum of 1 / (z + j m w)^k = h^k F_k(h z), h = pi / w, F_1 = coth and
# F_(k+1) = -F_k' / k. What follows works with G_k = F_k - u^-k, the images without L itself, which is
# what is left of them well inside the loop where L is very large.
_COTH_SERIES = np.array([0.0, 1 / 3, 0.0, -1 / 45, 0.0, 2 / 945, 0.0, -1 / 4725, 0.0, 2 / 93555, 0.0, -1382 / 638512875])


def _kernel_series() -> dict:
    out, series = {}, np.polynomial.Polynomial(_COTH_SERIES)         # coth u - 1/u
    for k in range(1, 5):
        out[k] = series
        series = -series.deriv() / k
    return out


_KERNEL_SERIES = _kernel_series()


def _image_kernel(k: int, u):
    """G_k(u): the images' share of the sum for a pole of multiplicity term k, per h^k."""
    u = np.asarray(u, complex)
    small = np.abs(u) < 0.3
    some = small.any()
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        us = np.where(small, 1.0, u) if some else u
        c = 1.0 / np.tanh(us)
        d = c * c - 1
        direct = (c if k == 1 else d if k == 2 else c * d if k == 3 else d * (3 * c * c - 1) / 3) - us ** -k
    if not some:
        return direct
    return np.where(small, _KERNEL_SERIES[k](np.where(small, u, 0.0)), direct)


def _partial_fractions(zeros, poles, gain) -> list[tuple[complex, list[complex]]] | None:
    """gain prod(s - z) / prod(s - p) as [(pole, [r_1 .. r_m])], the terms r_k / (s - pole)^k. Poles within a
    millionth of each other count as one repeated. None if one repeats more than four times."""
    groups = []                                              # [pole, multiplicity]
    for p in sorted(poles, key=abs):
        for g in groups:
            if abs(p - g[0]) <= 1e-6 * max(abs(p), abs(g[0])) or p == g[0]:
                g[0] = (g[0] * g[1] + p) / (g[1] + 1)
                g[1] += 1
                break
        else:
            groups.append([complex(p), 1])
    out = []
    for p, m in groups:
        if m > 4:
            return None
        num = np.array([1.0 + 0j])                           # in t = s - p, ascending powers
        for z in zeros:
            num = np.convolve(num, [p - z, 1.0])
        den = np.array([1.0 + 0j])
        for q, mq in groups:
            if q != p:
                for _ in range(mq):
                    den = np.convolve(den, [p - q, 1.0])
        c = []                                               # the series of num / den, to t^(m-1)
        for n in range(m):
            acc = num[n] if n < len(num) else 0.0
            for k in range(1, min(n, len(den) - 1) + 1):
                acc -= den[k] * c[n - k]
            c.append(acc / den[0])
        out.append((p, [gain * c[m - k] for k in range(1, m + 1)]))
    return out


def _ref(port) -> str:
    return f"{port[0]}.{port[1]}"


MAX_PATHS = 32      # lock points considered when mixers on the way branch into sums and differences


def trace_paths(circuit, port, _seen=frozenset()) -> list[tuple[dict, tuple]]:
    """Follow the signal arriving at an input port back to the sources and VCOs that make it.

    Each answer is ({origin block: coefficient}, blocks passed): the frequency arriving is the sum of
    coefficient x that origin's frequency. Dividers and multipliers scale the coefficients. A mixer on
    the way has two origins, and its output may be either difference or the sum, so it gives one
    answer for each (an iq_mixer only the sideband it keeps)."""
    drv = circuit.wires.get(port)
    if drv is None:
        raise PLLError(f"{_ref(port)} isn't connected")
    if drv in _seen:
        raise PLLError(f"the path into {_ref(port)} goes round in a circle")
    seen = _seen | {drv}
    name, p = drv
    b = circuit.blocks[name]
    if b.kind in ("source", "vco"):
        if p != "out":
            raise PLLError(f"{_ref(drv)} isn't an output")
        return [({name: Fraction(1)}, ())]
    if b.kind == "splitter":
        if p == "sum":
            raise PLLError(f"{name} combines two signals; which one the loop follows isn't defined")
        return [(form, passed + (name,)) for form, passed in trace_paths(circuit, (name, "sum"), seen)]
    if "lo" in b.ports and "rf" in b.ports:           # a mixer: the offset in an offset loop
        if p != "if":
            raise PLLError(f"can't follow a signal back through {_ref(drv)}: only a mixer's if port, as an output")
        signs = {"upper": [(-1, 1)], "lower": [(1, -1)]}.get(getattr(b, "sideband", None), [(1, -1), (-1, 1), (1, 1)])
        out = []
        for lo_form, lo_passed in trace_paths(circuit, (name, "lo"), seen):
            for rf_form, rf_passed in trace_paths(circuit, (name, "rf"), seen):
                for k_lo, k_rf in signs:
                    form = {o: k_lo * c for o, c in lo_form.items()}
                    for o, c in rf_form.items():
                        form[o] = form.get(o, 0) + k_rf * c
                    form = {o: c for o, c in form.items() if c}
                    if form and all(form != f for f, _ in out):
                        out.append((form, lo_passed + rf_passed + (name,)))
        if len(out) > MAX_PATHS:
            raise PLLError(f"too many mixers on the way into {_ref(port)} to tell which product the loop follows")
        return out
    if p != "out" or "in" not in b.ports:
        raise PLLError(f"can't follow a signal back through {_ref(drv)} ({b.kind})")
    if b.kind == "divider":
        scale = 1 / b.n
    elif b.kind == "multiplier":
        scale = Fraction(b.n)
    elif (b.kind == "amplifier" or isinstance(b, TwoPort)) and b.kind != "loop_filter":
        scale = Fraction(1)
    else:
        raise PLLError(f"can't follow a signal back through {name} ({b.kind}): the loop model knows wires, filters, "
                       "amplifiers, attenuators, splitters, dividers, multipliers and mixers")
    return [({o: c * scale for o, c in form.items()}, passed + (name,))
            for form, passed in trace_paths(circuit, (name, "in"), seen)]


def _stage_forms(circuit, port, vco: str, _seen=frozenset()) -> list[tuple[dict, list]]:
    """As trace_paths, for the paths that carry `vco`: each with [(two-port, form of the frequency through it)],
    the filters, amplifiers and pads the signal passes, to see what they do to it as its frequency moves."""
    drv = circuit.wires.get(port)
    if drv is None or drv in _seen:
        return []
    seen = _seen | {drv}
    name, p = drv
    b = circuit.blocks[name]
    if b.kind in ("source", "vco"):
        return [({name: Fraction(1)}, [])]
    if b.kind == "splitter":
        return _stage_forms(circuit, (name, "sum"), vco, seen)
    if "lo" in b.ports and "rf" in b.ports:
        signs = {"upper": [(-1, 1)], "lower": [(1, -1)]}.get(getattr(b, "sideband", None), [(1, -1), (-1, 1), (1, 1)])
        out = []
        for lo_form, lo_st in _stage_forms(circuit, (name, "lo"), vco, seen):
            for rf_form, rf_st in _stage_forms(circuit, (name, "rf"), vco, seen):
                for k_lo, k_rf in signs:
                    form = {o: k_lo * c for o, c in lo_form.items()}
                    for o, c in rf_form.items():
                        form[o] = form.get(o, 0) + k_rf * c
                    out.append(({o: c for o, c in form.items() if c}, lo_st + rf_st))
        return out
    if "in" not in b.ports:
        return []
    scale = 1 / b.n if b.kind == "divider" else Fraction(b.n) if b.kind == "multiplier" else Fraction(1)
    out = []
    for form, st in _stage_forms(circuit, (name, "in"), vco, seen):
        if isinstance(b, TwoPort) and b.kind != "loop_filter" and vco in form:
            st = st + [(b, form)]
        out.append(({o: c * scale for o, c in form.items()}, st))
    return out


def _divider_noise(circuit, port, gain: float = 1.0, _seen=frozenset()) -> list:
    """The phase noise the dividers behind an input port add of their own (their floor_dbc_hz), as it arrives
    at the port: [(rad^2/Hz against the carrier there, flicker corner or None)], one for each. Each is
    scaled by what follows it, as any phase is: a later divide-by-n lowers it by n, a multiplier raises it."""
    drv = circuit.wires.get(port)
    if drv is None or drv in _seen:
        return []
    seen = _seen | {drv}
    name, _ = drv
    b = circuit.blocks[name]
    if b.kind in ("source", "vco"):
        return []
    if b.kind == "splitter":
        return _divider_noise(circuit, (name, "sum"), gain, seen)
    if "lo" in b.ports and "rf" in b.ports:                  # a mixer passes the phase of both inputs as it is
        return _divider_noise(circuit, (name, "lo"), gain, seen) + _divider_noise(circuit, (name, "rf"), gain, seen)
    if "in" not in b.ports:
        return []
    own = []
    if b.kind == "divider":
        if b.floor is not None:
            own = [(10 ** (b.floor / 10) * gain * gain, b.pn_corner)]
        gain = gain / float(b.n)
    elif b.kind == "multiplier":
        gain = gain * float(b.n)
    return own + _divider_noise(circuit, (name, "in"), gain, seen)


def trace_origin(circuit, port) -> tuple[str, Fraction, list[str]]:
    """The single source or VCO behind an input port: (block name, frequency here / frequency there, blocks
    passed through). Raises PLLError where a mixer makes that more than one."""
    paths = trace_paths(circuit, port)
    if len(paths) != 1 or len(paths[0][0]) != 1:
        raise PLLError(f"the signal into {_ref(port)} comes through a mixer: it has more than one origin")
    (origin, ratio), = paths[0][0].items()
    return origin, ratio, list(paths[0][1])


def trace_tune(circuit, vco: str):
    """From a VCO's tune port back to a phase detector. Returns (detector name, loop filter block or None,
    voltage gain of pads and splitters on the way), or None when no detector drives it."""
    def walk(port, gain, lf, seen):
        drv = circuit.wires.get(port)
        if drv is None or drv in seen:
            return None
        seen = seen | {drv}
        name, p = drv
        b = circuit.blocks[name]
        if b.kind == "phase_detector":
            return (name, lf, gain) if p == "out" else None
        if b.kind == "loop_filter" and p == "out":
            if lf is not None:
                raise PLLError(f"two loop filters ({lf.name}, {name}) in one tuning line: use one, of a higher order")
            return walk((name, "in"), gain, b, seen)
        if b.kind == "attenuator" and p == "out":
            return walk((name, "in"), gain * 10 ** (-b.loss_db / 20), lf, seen)
        if b.kind == "splitter":
            g = gain * 10 ** (-b.loss / 20)
            if p in ("a", "b"):
                return walk((name, "sum"), g, lf, seen)
            for leg in ("a", "b"):          # a combiner adding modulation to the tuning line
                hit = walk((name, leg), g, lf, seen)
                if hit:
                    return hit
        return None
    return walk((vco, "tune"), 1.0, None, frozenset())


@dataclass
class Transient:
    """Lock acquisition from PLL.transient(): arrays against time t (seconds)."""
    t: np.ndarray
    freq: np.ndarray          # VCO frequency, Hz
    vtune: np.ndarray         # tuning voltage
    phase_error: np.ndarray   # at the phase detector, radians; a phase-frequency detector's stays within a cycle
    target: float             # the lock frequency
    start: float
    cycle_slips: int = 0      # whole cycles of phase the loop lost on the way in
    dropouts: int = 0         # times the feedback signal fell below the detector's sensitivity
    lost: np.ndarray | None = None   # ...and when: True where the detector had no feedback signal

    def lock_time(self, tol=None) -> float | None:
        """Time after which the frequency stays within `tol` Hz of the lock frequency (default: 1 ppm
        of it); None if it hasn't by the end."""
        tol = 1e-6 * self.target if tol is None else float(tol)
        out = np.nonzero(np.abs(self.freq - self.target) > tol)[0]
        if not len(out):
            return 0.0
        return float(self.t[out[-1] + 1]) if out[-1] + 1 < len(self.t) else None

    @property
    def locked(self) -> bool:
        return self.lock_time() is not None

    @property
    def overshoot(self) -> float:
        """How far the frequency goes past the lock frequency on its way in, Hz (0: it never passes it)."""
        err = (self.freq - self.target) * (1 if self.start < self.target else -1)
        return float(max(err.max(), 0.0)) if len(err) else 0.0


@dataclass
class PLL:
    vco: str
    locked: bool = False
    reason: str = ""                 # why not, when it isn't
    freq: float = 0.0                # where the VCO sits
    target: float | None = None      # where the loop wants it
    detector: str | None = None
    loop_filter: str | None = None
    reference: str | None = None     # block the reference comes from
    ref_tone: str | None = None      # ...and its tone
    f_ref: float = 0.0
    f_pd: float = 0.0                # comparison frequency
    n: float = 1.0                   # VCO Hz per Hz at the detector: f_vco / f_pd, but for an offset loop
    r: float = 1.0                   # f_ref / f_pd
    offset: float = 0.0              # what the feedback path adds besides the VCO, at the detector, Hz (a mixer's other input)
    inverted: bool = False           # the feedback frequency falls as the VCO rises (a high-side offset)
    feedback: dict = field(default_factory=dict)   # {origin block: coefficient} of the frequency fed back
    modulator: str = ""              # the fractional-N divider's modulator, in words
    kappa: float = 1.0               # the detector's gain at its operating point, against the ideal
    tau0: float = 0.0                # static phase offset at the detector, seconds
    pump: tuple = (0.0, 0.0, 0.0)    # the charge pump as it is: (mismatch, dead zone s, standing current A)
    v_pump: float | None = None      # volts on the charge pump's output where the loop sits
    pump_share: tuple = (1.0, 1.0)   # the up and down pumps' shares of their current there (compliance)
    compliance: tuple | None = None  # the pump's output range, volts
    pump_now: object = field(default=None, repr=False, compare=False)   # v -> (current, mismatch, standing): the transient's pump
    network: tuple | None = None     # (order, components) of a passive loop filter, for the pump's own node in the transient
    sensitivity: float | None = None # dBm: below this the detector sees no feedback signal
    fb_stages: list = field(default_factory=list, repr=False, compare=False)   # [(two-port, form)] in the feedback path
    fb_level: object = field(default=None, repr=False, compare=False)          # () -> dBm at the detector's feedback input, locked
    feedback_text: str = ""          # an offset loop's feedback, in words
    mode: str = "pfd"
    sampled: bool = False            # the detector compares once a cycle, so the loop gain has images (a pfd)
    out_of_reach: bool = False       # a designed filter's bandwidth and margin can't be had from a loop sampled this slowly
    kd: float = 0.0                  # A/rad (pfd) or V/rad (mixer), at the detector's operating point
    kd0: float = 0.0                 # ...of the ideal detector
    kv: float = 0.0                  # Hz/V
    path_gain: float = 1.0
    zpk: tuple | None = None         # the loop filter: zeros, poles (rad/s), gain; None: a plain wire
    f0: float = 0.0                  # the VCO's free-running frequency and range
    fmin: float | None = None
    fmax: float | None = None
    v0: float = 0.0
    vtune: float = 0.0
    bandwidth: float | None = None   # open-loop unity-gain frequency, Hz
    phase_margin: float | None = None
    ripple: list = field(default_factory=list)     # [(Hz, peak amps or volts)] from the detector
    noise: dict = field(default_factory=dict)      # contribution -> dBc/Hz at self.offsets ('total' included)
    offsets: np.ndarray | None = None
    filter_text: str = ""
    warnings: list = field(default_factory=list)

    # -- the linear loop ----------------------------------------------------
    @property
    def loop_gain(self) -> float:
        """K in L(s) = K H(s) / s."""
        return self.kd * self.path_gain * 2 * math.pi * self.kv / self.n

    def filter_response(self, f):
        f = np.atleast_1d(np.asarray(f, float))
        s = 2j * math.pi * f
        if self.zpk is None:
            return np.ones(f.shape, complex)
        z, p, k = self.zpk
        h = np.full(f.shape, k, complex)
        for zi in z:
            h = h * (s - zi)
        for pi in p:
            h = h / (s - pi)
        return h

    def open_loop(self, f, sampled: bool | None = None):
        """The gain round the loop at f > 0, from the detector's output back to it.

        A phase-frequency detector compares once per cycle, so what goes round is L and its images at every
        multiple of the comparison frequency: lambda(f) = sum of L(f + m f_pd). That is what the loop's
        stability, bandwidth and phase margin are read from, and it repeats every f_pd, so it means something
        up to half of that. Well below f_pd it is L. sampled=False gives L alone; a mixer-type detector
        doesn't sample, and its loop gain is L."""
        f = np.atleast_1d(np.asarray(f, float))
        gain = self.loop_gain * self.filter_response(f) / (2j * math.pi * f)
        if sampled is None:
            sampled = self.sampled
        return gain + self._images(f) if sampled and self.f_pd > 0 else gain

    def _images(self, f):
        """lambda - L: the loop gain's images, infinite at a multiple of the comparison frequency."""
        key = (self.zpk and (tuple(self.zpk[0]), tuple(self.zpk[1]), self.zpk[2]), self.loop_gain, self.f_pd)
        if getattr(self, "_terms_key", None) != key:
            z, p, k = self.zpk if self.zpk is not None else ((), (), 1.0)
            self._terms = _partial_fractions(list(z), list(p) + [0.0], self.loop_gain * k)
            self._terms_key = key
        h = 0.5 / self.f_pd
        s = 2j * math.pi * f
        if self._terms is None:                              # a pole repeated too often for the closed forms: add them up
            m = np.arange(1, 2001) * self.f_pd
            up = np.abs(f[:, None] + m)
            dn = f[:, None] - m
            both = lambda x: self.loop_gain * self.filter_response(x) / (2j * math.pi * x)  # noqa: E731
            with np.errstate(divide="ignore", invalid="ignore"):
                low = both(np.abs(dn).ravel()).reshape(dn.shape)
                return (both(up.ravel()).reshape(up.shape) + np.where(dn < 0, np.conj(low), low)).sum(axis=1)
        total = np.zeros(f.shape, complex)
        for pole, res in self._terms:
            for k, r in enumerate(res, start=1):
                total = total + r * h ** k * _image_kernel(k, h * (s - pole))
        return total

    def closed_loop(self, f):
        """L / (1 + lambda): the loop's lowpass, seen by reference and detector noise (times N). lambda is L
        with a detector that doesn't sample, and L with its images with one that does (see open_loop)."""
        f = np.atleast_1d(np.asarray(f, float))
        gain = self.open_loop(f, sampled=False)
        if not (self.sampled and self.f_pd > 0):
            return gain / (1 + gain)
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            out = gain / (1 + gain + self._images(f))
        return np.where(np.isfinite(out), out, 0.0)          # at a multiple of f_pd the sampled error is a DC one: held

    def error(self, f):
        """1 - closed_loop: the loop's highpass, seen by VCO noise and by anything on the tuning line. One at DC
        and below is meaningless, so f <= 0 gives 0."""
        f = np.asarray(f, float)
        safe = np.atleast_1d(np.where(f > 0, f, 1.0))
        gain = self.open_loop(safe, sampled=False)
        if self.sampled and self.f_pd > 0:
            with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
                im = self._images(safe)
                out = (1 + im) / (1 + gain + im)
            out = np.where(np.isfinite(out), out, 1.0)
        else:
            out = 1.0 / (1 + gain)
        return np.where(f > 0, out.reshape(np.shape(f)), 0.0)

    def line_gain(self, f):
        """What the loop leaves of a line that its own detector puts on the tuning line: one born there once a
        cycle, as the charge pump's ripple and a fractional-N divider's pattern are. With a detector that doesn't
        sample this is the error response. With one that does, the line is a train of pulses, and the loop
        answers the train: 1 / (1 + lambda) of it is left, and at a multiple of the comparison frequency all
        of it, since that is the steady pulse the lock itself settles on."""
        f = np.atleast_1d(np.asarray(f, float))
        if not (self.sampled and self.f_pd > 0):
            return np.atleast_1d(self.error(f))
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            out = 1.0 / (1 + self.open_loop(np.where(f > 0, f, 1.0)))
        k = f / self.f_pd
        steady = (np.abs(k - np.round(k)) < 1e-9) & (np.round(k) >= 1)
        return np.where(steady, 1.0, np.where(np.isfinite(out) & (f > 0), out, 0.0))

    def _margins(self, known: tuple | None = None) -> bool:
        """Bandwidth and phase margin: where the gain round the loop falls through one, and how far its phase is
        from a half turn there. With a sampling detector the gain is periodic, and is looked at up to half the
        comparison frequency; still above one there, the loop is unstable however its filter is set.

        known: (bandwidth, margin) already solved for; taken if that is where the gain last falls through one.
        Returns whether it was."""
        from scipy.optimize import brentq
        if self.sampled and self.f_pd > 0:
            f = np.geomspace(min(1e-3, self.f_pd * 1e-9), self.f_pd / 2, 1600)
        else:
            top = max(self.f_pd, self.bandwidth or 0.0, 1.0)
            f = np.logspace(-3, math.log10(top) + 2, 1600)
        mag = np.abs(self.open_loop(f))
        down = np.nonzero((mag[:-1] >= 1) & (mag[1:] < 1))[0]
        if not len(down):
            if self.sampled and self.f_pd > 0 and mag[-1] >= 1:
                self.bandwidth, self.phase_margin = self.f_pd / 2, 0.0       # past the sampled loop's limit
            else:
                self.bandwidth = self.phase_margin = None
            return False
        i = down[-1]
        if known is not None and f[max(i - 1, 0)] <= known[0] <= f[min(i + 2, len(f) - 1)]:
            self.bandwidth, self.phase_margin = known
            return True
        # bracketed a grid point wider than the crossing: rounding can put it exactly on one
        fc = brentq(lambda x: abs(self.open_loop(10 ** x)[0]) - 1, math.log10(f[max(i - 1, 0)]),
                    math.log10(f[min(i + 2, len(f) - 1)]), xtol=1e-13)
        self.bandwidth = 10 ** fc
        ph = math.degrees(cmath.phase(self.open_loop(self.bandwidth)[0]))
        self.phase_margin = (ph + 360.0) % 360.0 - 180.0
        return False

    def gain_span(self, points: int = 300) -> np.ndarray:
        """Frequencies to draw the loop gain over: two decades either side of the bandwidth, and with a detector
        that samples no further than half the comparison frequency, past which the gain only repeats."""
        top = self.bandwidth * 100
        if self.sampled and self.f_pd > 0:
            top = min(top, self.f_pd / 2)
        return np.geomspace(min(self.bandwidth / 100, top / 1e3), top, points)

    @property
    def peaking(self) -> tuple[float, float] | None:
        """How far the loop's two responses rise above one near its bandwidth, in dB: (closed loop, error).
        The first lifts the reference's and detector's noise there and the second the VCO's: together they
        are the bump in the phase noise at the loop's corner, and the overshoot in its lock transient.
        More phase margin lowers both."""
        if not self.bandwidth:
            return None
        top = self.bandwidth * 30
        if self.sampled and self.f_pd > 0:
            top = min(top, self.f_pd / 2)
        f = np.geomspace(self.bandwidth / 100, top, 500)
        return (float(20 * np.log10(np.abs(self.closed_loop(f)).max())),
                float(20 * np.log10(np.abs(self.error(f)).max())))

    @property
    def noise_hump(self) -> float:
        """How far the phase noise climbs back up as the offset grows, in dB: 0 for a profile that only falls.
        A loop too narrow to hold its VCO down to its own floor has a hump of VCO noise at its corner; a wide
        one with little phase margin has a smaller one, from its peaking."""
        y = self.noise.get("total")
        return float(np.max(y - np.minimum.accumulate(y))) if y is not None and len(y) else 0.0

    # -- spurs and noise ----------------------------------------------------
    def spurs(self) -> list[tuple[float, float]]:
        """Reference spurs on the VCO output, [(offset Hz, dBc)]: the detector's ripple through the loop
        filter, as frequency modulation, less what the loop takes back."""
        out = []
        for f, a in self.ripple:
            v = a * self.path_gain * abs(self.filter_response(f)[0])
            beta = v * self.kv / f * (abs(self.line_gain(f)[0]) if self.locked else 1.0)
            if beta > 0:
                out.append((f, 20 * math.log10(abs(_j1(beta)) / max(abs(_j0(beta)), 1e-9) + 1e-30)))   # against the carrier left
        return out

    def phase_noise(self, offset: float, part: str = "total") -> float | None:
        """Output phase noise (dBc/Hz) at an offset, log-interpolated; None outside the profile."""
        y = self.noise.get(part)
        if y is None or self.offsets is None or not self.offsets[0] <= offset <= self.offsets[-1]:
            return None
        return float(np.interp(math.log10(offset), np.log10(self.offsets), y))

    def integrated_noise(self, fmin=None, fmax=None) -> tuple[float, float] | None:
        """(rms phase error in degrees, rms jitter in seconds) of the output, both sidebands, over the
        profile or the part of it between fmin and fmax."""
        y = self.noise.get("total")
        if y is None:
            return None
        lo = max(fmin or 0.0, self.offsets[0])
        hi = min(fmax or math.inf, self.offsets[-1])
        if hi <= lo:
            return None
        x = np.geomspace(lo, hi, 400)
        lin = 10 ** (np.interp(np.log10(x), np.log10(self.offsets), y) / 10)
        rad = math.sqrt(2 * float(np.sum((lin[1:] + lin[:-1]) / 2 * np.diff(x))))
        return math.degrees(rad), rad / (2 * math.pi * self.freq)

    # -- acquisition --------------------------------------------------------
    def transient(self, start=None, duration=None, points: int = 2000, phase: float = 0.0) -> Transient:
        """Lock acquisition from the VCO sitting at `start` Hz (default: its free-running frequency), with
        the loop filter settled there, to the lock frequency. duration defaults to 30 / loop bandwidth;
        phase is the detector's phase error at t = 0, radians, beyond the standing error a leaking or
        mismatched pump holds. The pump's mismatch and dead zone are in the detector's characteristic."""
        from scipy.linalg import expm
        from scipy.signal import zpk2ss
        if self.target is None or self.detector is None:
            raise PLLError(f"{self.vco} isn't in a phase-locked loop: {self.reason or 'nothing to acquire'}")
        from .units import parse_freq
        f_start = self.f0 if start is None else parse_freq(start)
        bw = self.bandwidth or self.f_pd / 20
        t_end = float(duration) if duration is not None else 30.0 / bw
        steps = max(int(points), 2)
        sub = max(1, int(math.ceil(t_end / steps * bw * 200)))      # at least 200 steps per 1 / bandwidth
        sub = min(sub, max(1, 400000 // steps))
        h = t_end / (steps * sub)
        pump_now = self.pump_now if self.mode == "pfd" else None   # a pump whose current follows its output voltage
        ladder = None
        if pump_now is not None and self.network:      # the network itself, so the pump sees its own node's voltage
            from .blocks.pll import ladder_state_space
            ladder = ladder_state_space(*self.network)
        if self.zpk is None:       # no loop filter: the detector's voltage is the tuning voltage
            a, b, c, d = np.zeros((0, 0)), np.zeros((0, 1)), np.zeros((1, 0)), np.ones((1, 1))
        elif ladder is not None:
            a, b, c, d = ladder[0], ladder[1][:, None], ladder[2][None, :], np.array([[ladder[3]]])
        else:
            z, p, k = self.zpk
            a, b, c, d = (np.real(np.atleast_2d(m)) for m in zpk2ss(np.asarray(z, complex), np.asarray(p, complex), k))
        ns = a.shape[0]
        g = self.path_gain
        v_start = self.v0 + (f_start - self.f0) / self.kv
        x = np.zeros(ns)
        if ladder is not None:     # at rest every capacitor holds the starting voltage
            x = np.full(ns, v_start / g)
        if ns and ladder is None:
            # the filter at rest with its output at the starting voltage: its integrator holds it
            w, vecs = np.linalg.eig(a)
            null = np.real(vecs[:, np.argmin(np.abs(w))])
            gain = float(g * (c @ null)[0])
            if abs(gain) < 1e-300:
                raise PLLError("the loop filter can't hold a tuning voltage (no integrator)")
            x = null * (v_start / gain)
        if ns:
            m = np.zeros((ns + 1, ns + 1))
            m[:ns, :ns], m[:ns, ns] = a * h, b[:, 0] * h
            e = expm(m)
            ad, bd = e[:ns, :ns], e[:ns, ns]
        c0, d0 = (c[0] if ns else np.zeros(0)), float(d[0, 0])
        two_pi = 2 * math.pi
        pfd = self.mode == "pfd"
        kd_full = self.kd0 * two_pi if pfd else self.kd      # pump current, or volts at 90 degrees of error
        n, kv, f0, v0, target = self.n, self.kv, self.f0, self.v0, self.target
        mismatch, dz, standing = self.pump
        dz *= self.f_pd                 # the dead zone, in cycles
        c_in, d_in = (ladder[4], ladder[5]) if ladder is not None else (None, None)
        rails = self.compliance if ladder is not None else None
        u = 0.0

        def v_pump(x_, u_):
            """Volts on the pump's own node: the network's first capacitor, or the output without the network."""
            return float(c_in @ x_) + d_in * u_ if c_in is not None else v_now / g
        lo = -math.inf if self.fmin is None else self.fmin
        hi = math.inf if self.fmax is None else self.fmax

        def mean_drive(e0, e1):
            """The detector's output averaged while the error moves from e0 to e1, where it leaves the error, and
            the cycles slipped on the way.

            A phase-frequency detector has no memory of whole cycles. Once the error passes a full cycle it
            starts again from zero on the same side, so its output keeps the sign of the frequency error, and
            when that error turns round, the output turns with it at once. The error is therefore kept within
            one cycle either way, and each wrap is a cycle slipped."""
            if not pfd:
                mean = math.sin(e0) if abs(e1 - e0) < 1e-9 else (math.cos(e0) - math.cos(e1)) / (e1 - e0)
                return kd_full * mean, e1, 0
            x0, x1 = e0 / two_pi, e1 / two_pi
            dx = x1 - x0
            if abs(dx) < 1e-9:
                return kd_full * _pump(x0, dz, mismatch) + standing, e1, 0
            area, slipped = 0.0, 0
            if dx > 0:
                if x0 < 0:                       # up through the early side to zero...
                    area += _pump_int(min(x1, 0.0), dz, mismatch) - _pump_int(x0, dz, mismatch)
                if x1 > 0:                       # ...then the late side's sawtooth, as many teeth as it takes
                    area += _pump_int(x1, dz, mismatch) - _pump_int(max(x0, 0.0), dz, mismatch)
                if x1 >= 1:
                    slipped = int(x1)
                    x1 -= slipped
            else:
                if x0 > 0:
                    area += _pump_int(max(x1, 0.0), dz, mismatch) - _pump_int(x0, dz, mismatch)
                if x1 < 0:
                    area += _pump_int(x1, dz, mismatch) - _pump_int(min(x0, 0.0), dz, mismatch)
                if x1 <= -1:
                    slipped = int(-x1)
                    x1 += slipped
            return kd_full * area / dx + standing, x1 * two_pi, slipped

        def vco_freq(x_, u):
            v = g * (float(c0 @ x_) + d0 * u) if ns else g * d0 * u
            return min(max(f0 + kv * (v - v0), lo), hi), v

        # the feedback signal's frequency, and the loop's sense: c_v f + offset reaches the detector, which counts
        # its size; the wiring is taken to put the VCO's side where the loop pulls the right way at the lock
        c_v = (-1.0 if self.inverted else 1.0) / n
        sense = -1.0 if self.inverted else 1.0
        rest, f_pd = self.offset, self.f_pd
        gate = None
        if self.sensitivity is not None and self.fb_stages:
            if "_fb_dbm" not in self.__dict__:
                self.__dict__["_fb_dbm"] = self.fb_level() if self.fb_level else None
            at_lock = self.__dict__["_fb_dbm"]
            if at_lock is not None and math.isfinite(at_lock):
                def through(f_):
                    """dB the feedback path's two-ports pass with the VCO at f_ (an array)."""
                    return sum(np.asarray(b.s21_db(np.abs(cv * f_ + r)), float).reshape(np.shape(f_))
                               for b, cv, r in self.fb_stages)
                span = abs(f_start - target) + 1e-3 * target
                grid = np.linspace(max(min(f_start, target) - span, lo), min(max(f_start, target) + span, hi), 8001)
                loss = through(grid) - through(np.array([target]))[0]
                margin = at_lock - self.sensitivity

                def sees(f_):
                    """Whether the detector still sees the feedback with the VCO at f_."""
                    return float(np.interp(f_, grid, loss)) > -margin
                gate = sees
                if margin <= 0:
                    raise PLLError(f"the feedback signal at {self.detector}, {at_lock:.1f} dBm, is below its "
                                   f"sensitivity of {self.sensitivity:g} dBm even in lock")

        err = float(phase)
        if pfd and standing:      # start where the settled loop sits: the pump making up its standing current
            need = -standing / kd_full
            err += two_pi * math.copysign(dz + abs(need) / (1 + math.copysign(mismatch / 2, need)), need)
        ts = np.linspace(0.0, t_end, steps + 1)
        fs, vs, es = np.empty(steps + 1), np.empty(steps + 1), np.empty(steps + 1)
        if ns:
            f_now, v_now = min(max(f_start, lo), hi), v_start
        else:               # a wire: the tuning voltage is the detector's output, at once
            f_now, v_now = vco_freq(x, mean_drive(err, err)[0])
        fs[0], vs[0], es[0] = f_now, v_now, err
        slips = 0
        lost = np.zeros(steps + 1, bool)
        for i in range(1, steps + 1):
            for _ in range(sub):
                if gate is not None:
                    now = gate(f_now)
                    if not now:          # no feedback: a pfd drives flat out towards a faster one, a mixer not at all
                        if pump_now is not None:
                            kd_full, mismatch, standing = pump_now(v_pump(x, u))
                        u = sense * kd_full * (1 + sense * mismatch / 2) if pfd else 0.0
                        xn = ad @ x + bd * u if ns else x
                        if rails is not None:
                            vp = float(c_in @ xn) + d_in * u
                            if vp > rails[1] or vp < rails[0]:
                                edge = rails[1] if vp > rails[1] else rails[0]
                                per = float(c_in @ bd) + d_in
                                u = (edge - float(c_in @ (ad @ x))) / per if per else 0.0
                                xn = ad @ x + bd * u
                        x = xn
                        f_now, v_now = vco_freq(x, u)
                        err = 0.0           # it starts afresh when the signal comes back
                        lost[i] = True
                        continue
                if pump_now is not None:
                    kd_full, mismatch, standing = pump_now(v_pump(x, u))
                w0 = two_pi * sense * (f_pd - abs(c_v * f_now + rest))
                # predictor: the error's rate from where the VCO is; corrector: the mean of that and where it gets to
                u, _, _ = mean_drive(err, err + w0 * h)
                xp = ad @ x + bd * u if ns else x
                fp, _ = vco_freq(xp, u)
                u, err, slipped = mean_drive(err, err + (w0 + two_pi * sense * (f_pd - abs(c_v * fp + rest))) * h / 2)
                slips += slipped
                if ns:
                    xn = ad @ x + bd * u
                    if rails is not None:      # the pump can't take its own node past the ends of its range
                        vp = float(c_in @ xn) + d_in * u
                        if (vp > rails[1] and u > 0) or (vp < rails[0] and u < 0):
                            free = float(c_in @ (ad @ x))
                            per = float(c_in @ bd) + d_in
                            edge = rails[1] if vp > rails[1] else rails[0]
                            u = min(max((edge - free) / per, min(u, 0.0)), max(u, 0.0)) if per else 0.0
                            xn = ad @ x + bd * u
                    x = xn
                f_now, v_now = vco_freq(x, u)
            fs[i], vs[i], es[i] = f_now, v_now, err
        if not pfd:         # a mixer-type detector's error runs on: every turn of it is a cycle slipped
            slips = int(np.abs(es).max() // two_pi) if len(es) else 0
        dropouts = int(np.count_nonzero(lost[1:] & ~lost[:-1]))     # spells without the feedback, a step apart
        return Transient(ts, fs, vs, es, self.target, f_start, slips, dropouts, lost if gate is not None else None)

    # -- text ---------------------------------------------------------------
    def summary(self) -> str:
        head = f"PLL around {self.vco}: " + (f"locked at {fmt_freq(self.freq, 10)}" if self.locked
                                             else f"NOT locked ({self.reason}); VCO at {fmt_freq(self.freq, 10)}")
        rows = []
        if self.reference:
            rdiv = "" if abs(self.r - 1) < 1e-12 else f" / {self.r:.10g}" if self.r > 1 else f" x {1 / self.r:.10g}"
            rows.append(("reference", f"{self.ref_tone} {fmt_freq(self.f_ref, 10)} from {self.reference}{rdiv}: "
                                      f"{fmt_freq(self.f_pd, 10)} at {self.detector}"))
            wants = f", so the loop wants {fmt_freq(self.target, 10)}" if not self.locked and self.target else ""
            if self.feedback_text:     # an offset loop: the VCO is mixed with another oscillator on the way back
                rows.append(("feedback", f"{self.feedback_text} at {self.detector}: an offset loop, N = {self.n:.10g}" +
                             (", the VCO on the low side (the detector's sense is reversed)" if self.inverted else "") + wants))
            else:
                rows.append(("feedback", f"N = {self.n:.10g}{wants}"))
            if self.modulator:
                rows.append(("", self.modulator))
        rng = "" if self.fmin is None and self.fmax is None else \
            f", range {fmt_freq(self.fmin) if self.fmin else '…'} to {fmt_freq(self.fmax) if self.fmax else '…'}"
        rows.append(("VCO", f"{fmt_freq(self.kv)}/V, free-running {fmt_freq(self.f0, 10)}{rng}; "
                            f"tuning voltage {self.vtune:.3f} V"))
        if self.detector:
            rows.append(("detector", f"charge pump {fmt_si(self.kd0 * 2 * math.pi, 'A')} ({fmt_si(self.kd0, 'A')}/rad)"
                         if self.mode == "pfd" else f"mixer type, {self.kd:.4g} V/rad"))
            mismatch, dz, _ = self.pump
            if self.compliance is not None and self.v_pump is not None:
                su, sd = self.pump_share
                weak = [f"{side} pump at {100 * x:.0f} % of its current" for side, x in (("up", su), ("down", sd)) if x < 1]
                rows.append(("", f"{self.v_pump:.3f} V on the pump, which works from {self.compliance[0]:g} to "
                                 f"{self.compliance[1]:g} V" + (": " + ", ".join(weak) if weak else "")))
            if mismatch or dz or abs(self.kappa - 1) > 1e-6 or abs(self.tau0) > 1e-15:
                parts = [f"mismatch {100 * mismatch:.3g} %" if mismatch else "", f"dead zone {dz * 1e12:.4g} ps" if dz else ""]
                rows.append(("", ", ".join(x for x in parts if x) + (": " if mismatch or dz else "") +
                             f"gain x {self.kappa:.3g} where it sits, {fmt_si(self.tau0, 's', 3)} off zero phase"))
        if self.filter_text:
            rows.append(("loop filter", self.filter_text))
        if self.bandwidth:
            rows.append(("loop", f"bandwidth {fmt_freq(self.bandwidth, 4)}, phase margin {self.phase_margin:.1f}°, "
                                 f"peaking {self.peaking[0]:.1f} dB"))
        elif self.detector:
            rows.append(("loop", "the open-loop gain never crosses one"))
        sp = self.spurs() if self.locked else []
        show = lambda xs: ", ".join(f"{dbc:.1f} dBc at ±{fmt_freq(f, 4)}" for f, dbc in xs)  # noqa: E731
        ref = [x for x in sp if x[0] >= 0.999 * self.f_pd]
        frac = sorted((x for x in sp if x[0] < 0.999 * self.f_pd), key=lambda x: -x[1])
        if ref:
            rows.append(("reference spurs", show(ref[:3])))
        if frac:
            rows.append(("fractional spurs", show(frac[:4]) + (f" and {len(frac) - 4} more" if len(frac) > 4 else "")))
        if self.noise.get("total") is not None:
            pts = [f for f in (1e2, 1e3, 1e4, 1e5, 1e6, 1e7) if self.phase_noise(f) is not None]
            rows.append(("phase noise", ", ".join(f"{self.phase_noise(f):.1f} at {fmt_freq(f)}" for f in pts) + " (dBc/Hz)"))
            rms = self.integrated_noise()
            if rms:
                rows.append(("", f"{rms[0]:.3g}° rms, {fmt_si(rms[1], 's', 3)} rms jitter, "
                                 f"{fmt_freq(self.offsets[0])} to {fmt_freq(self.offsets[-1])}" +
                             (f"; a hump of {self.noise_hump:.1f} dB" if self.noise_hump >= 0.5 else "; no hump")))
        w = max(len(k) for k, _ in rows)
        gap = "\n" + " " * (w + 4)             # a value's further lines sit under its first
        text = head + "\n" + "\n".join(f"  {k:<{w}}  {gap.join(x.strip() for x in v.split(chr(10)))}" for k, v in rows)
        return text + "".join(f"\n  note: {m}" for m in self.warnings)

    def noise_table(self) -> str:
        if self.noise.get("total") is None:
            return "no phase noise: neither the reference, the detector nor the VCO has any"
        parts = [k for k in self.noise if k != "total"] + ["total"]
        lines = [f"{'offset':>12}  " + "  ".join(f"{k:>10}" for k in parts) + "   dBc/Hz"]
        for i, f in enumerate(self.offsets):
            cells = ["         -" if not math.isfinite(self.noise[k][i]) else f"{self.noise[k][i]:10.1f}" for k in parts]
            lines.append(f"{fmt_freq(f, 4):>12}  " + "  ".join(cells))
        return "\n".join(lines)


def _j0(x: float) -> float:
    from scipy.special import jv
    return float(jv(0, x))


def _j1(x: float) -> float:
    from scipy.special import jv
    return float(jv(1, x))


def _pump(x: float, dz: float = 0.0, mismatch: float = 0.0) -> float:
    """A phase-frequency detector's mean output for a phase error of x cycles, as a fraction of the pump
    current: a sawtooth through the origin that keeps its sign after a cycle slip. dz is the dead zone in
    cycles, and mismatch raises the up pump (late edges, x > 0) and lowers the down pump by half of it each."""
    if not x:
        return 0.0
    return math.copysign(max(abs(x) % 1.0 - dz, 0.0) * (1 + math.copysign(mismatch / 2, x)), x)


def _pump_int(x: float, dz: float = 0.0, mismatch: float = 0.0) -> float:
    """Integral of _pump from 0 to x."""
    q, r = divmod(abs(x), 1.0)
    return (q * (1 - dz) ** 2 / 2 + max(r - dz, 0.0) ** 2 / 2) * (1 + math.copysign(mismatch / 2, x))


def _extended(profile):
    """A phase-noise profile as a function of offset, carried past its ends on its end slopes. A loop needs
    this: the VCO's noise below its first point is what the loop removes, and leaving it out would put a
    step in the result there."""
    lf = np.log10([p[0] for p in profile])
    lv = np.array([p[1] for p in profile], float)

    def at(f):
        x = np.log10(f)
        if len(lf) == 1:
            return np.full(np.shape(x), lv[0])
        y = np.interp(x, lf, lv)
        lo, hi = x < lf[0], x > lf[-1]
        y = np.where(lo, lv[0] + (x - lf[0]) * (lv[1] - lv[0]) / (lf[1] - lf[0]), y)
        return np.where(hi, lv[-1] + (x - lf[-1]) * (lv[-1] - lv[-2]) / (lf[-1] - lf[-2]), y)
    return at


def _loop_noise(pll: PLL, sources, pd_floor, vco_free, modulator=None, lf=None, dividers=(),
                pd_corner=None) -> tuple | None:
    """The VCO's phase noise in the loop. Fills pll.offsets and pll.noise; returns the profile for its tone,
    over the offsets the profiles span between them.

    sources: [(label, profile, dB)] for each oscillator the loop follows: its profile raised by dB (its
    frequency's share in the VCO's), through the loop's lowpass. modulator: (Hz, A^2/Hz), the
    fractional-N divider's noise as current on the tuning line (hetsim.fracn). lf: the loop filter, for its
    resistors' noise on the tuning line. dividers: the dividers' own phase noise as it reaches the detector,
    [(rad^2/Hz against the carrier, flicker corner)] (see _divider_noise). pd_corner: the detector's
    flicker corner, below which its floor rises 10 dB a decade."""
    ends = [(p[0][0], p[-1][0]) for p in [x[1] for x in sources] + [vco_free] if p]
    if modulator is not None:
        ends.append((max(float(modulator[0][0]), 10.0), float(modulator[0][-1])))
    if not ends and pd_floor is None and not dividers:
        return None
    lo, hi = (min(a for a, _ in ends), max(b for _, b in ends)) if ends else (100.0, 1e7)
    if hi <= lo:
        lo, hi = lo / 10, hi * 10
    count = max(int(round(math.log10(hi / lo) * POINTS_PER_DECADE)) + 1, 2)
    offs = np.geomspace(lo, hi, count)
    if pll.bandwidth and lo < pll.bandwidth < hi:     # the corner itself, so the bump isn't stepped over
        extra = pll.bandwidth * np.array([0.5, 0.7, 1.0, 1.4, 2.0])
        extra = [f for f in extra if lo < f < hi and np.min(np.abs(np.log10(offs / f))) > 0.02]
        offs = np.sort(np.concatenate([offs, extra]))
    cl = 20 * np.log10(np.abs(pll.closed_loop(offs)) + 1e-300)
    er = 20 * np.log10(np.abs(pll.error(offs)) + 1e-300)
    parts = {}
    for label, profile, up in sources:
        if profile:
            y = _extended(profile)(offs) + up + cl
            parts[label] = 10 * np.log10(10 ** (parts[label] / 10) + 10 ** (y / 10)) if label in parts else y
    if pd_floor is not None:
        parts["detector"] = (pd_floor + 10 * math.log10(pll.f_pd) + 20 * math.log10(pll.n)
                             + 10 * np.log10(flicker_factor(pd_corner, offs)) + cl)
    if modulator is not None:
        from .fracn import smooth_psd
        # current on the tuning line -> phase at the VCO: i / Kd * N through the loop's lowpass; half is one sideband
        psd = smooth_psd(modulator[0], modulator[1], offs) * (pll.n / pll.kd) ** 2 / 2
        with np.errstate(divide="ignore"):
            parts["modulator"] = 10 * np.log10(psd) + cl
    if dividers:                                             # at the detector's input, like the reference: times N
        own = sum(a * flicker_factor(fc, offs) for a, fc in dividers)
        parts["divider"] = 10 * np.log10(own) + 20 * math.log10(pll.n) + cl
    if vco_free:
        parts["vco"] = _extended(vco_free)(offs) + er
    sv = lf.noise_voltage(offs) if lf is not None and parts else None
    if sv is not None:
        # volts on the tuning line are frequency at the VCO: phase kv v / (j f), half of it in one sideband,
        # and held down by the loop as the VCO's own noise is
        with np.errstate(divide="ignore"):
            parts["filter"] = 10 * np.log10(sv * (pll.kv / offs) ** 2 / 2) + er
    total = 10 * np.log10(sum(10 ** (y / 10) for y in parts.values()))
    keep = np.isfinite(total)
    if not keep.any():
        return None
    pll.offsets = offs[keep]
    pll.noise = {**{k: y[keep] for k, y in parts.items()}, "total": total[keep]}
    return tuple((float(f), float(v)) for f, v in zip(pll.offsets, pll.noise["total"]))


def _detector_jitter(pll: PLL) -> float:
    """rms timing error at the detector from the loop's own noise, seconds: what smooths a dead zone."""
    if pll.offsets is None or len(pll.offsets) < 2:
        return 0.0
    f = pll.offsets
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = np.abs(pll.error(f) / pll.closed_loop(f)) ** 2     # the loop's lowpass back to its highpass
    inv = np.where(np.isfinite(inv), inv, 0.0)
    lin = np.zeros(len(f))
    for k, y in pll.noise.items():
        if k not in ("total", "modulator"):              # the modulator's pattern is already in the sequence
            lin += 10 ** (y / 10) * (1.0 if k in ("vco", "filter") else inv)
    rad = math.sqrt(2 * float(np.sum((lin[1:] + lin[:-1]) / 2 * np.diff(f)))) / pll.n
    return rad / (2 * math.pi * pll.f_pd)


_AIMS: dict = {}


def _aim_sampled(pll: PLL, lf, current: bool) -> None:
    """A designed filter gives its bandwidth and phase margin to the loop as it is, and with a detector that
    samples the loop gain is L and its images. So L is aimed a little narrower and with a little more margin,
    until the sampled gain at the bandwidth asked for is one, at the margin asked for. Past what any filter
    of this form can do (the bandwidth too large a part of the comparison frequency, or too much margin for
    it), the plain design stays and the loop reports what it gets."""
    from scipy.optimize import root
    want = -cmath.exp(1j * math.radians(lf.pm))              # the loop gain at the crossover

    def miss(x):
        pm = x[1]
        if not 0.5 < pm < 89.95:
            raise ValueError
        lf.configure(pll.loop_gain, current, bw=lf.bw * math.exp(x[0]), pm=pm)
        pll.zpk = lf.zpk
        d = pll.open_loop(lf.bw)[0] / want
        return [math.log(abs(d)), math.degrees(cmath.phase(d))]

    # the aim depends on the filter's shape and on how wide the loop is against the comparison frequency, not
    # on the loop's gain, so it is found once for each
    key = (lf.order, lf.pm, lf.pole_ratio, float(f"{lf.bw / pll.f_pd:.12g}"))
    aim = _AIMS.get(key)
    try:
        if aim is None:
            aim = tuple(root(miss, [0.0, lf.pm], method="hybr", tol=1e-12).x)   # judged by what it leaves, below
        ok = bool(aim) and max(abs(v) for v in miss(aim)) < 1e-8
    except (ValueError, FloatingPointError, ZeroDivisionError):
        ok, aim = False, ()
    if len(_AIMS) > 4096:
        _AIMS.clear()
    _AIMS[key] = aim
    if ok:
        ok = pll._margins(known=(lf.bw, lf.pm))              # ...and that is where its gain last falls through one
    pll.out_of_reach = not ok
    if ok:
        return
    lf.configure(pll.loop_gain, current)                     # out of reach: the plain design, and what it gives
    pll.zpk = lf.zpk
    pll._margins()
    if pll.bandwidth is not None:
        note = (f"{lf.name} can't give {fmt_freq(lf.bw, 4)} with {lf.pm:g}° of margin to a loop comparing at "
                f"{fmt_freq(pll.f_pd, 4)}: with the detector comparing once a cycle it comes to "
                f"{fmt_freq(pll.bandwidth, 4)} and {pll.phase_margin:.0f}°")
        pll.warnings[:] = [w for w in pll.warnings if not w.startswith(f"{lf.name} can't give")] + [note]


def _filter_text(lf) -> str:
    if lf is None:
        return "none: the detector drives the VCO directly (a first-order loop)"
    t2, poles = lf.time_constants()
    if t2 is None:
        return f"{lf.name}: order {lf.order}"
    txt = f"{lf.name}: order {lf.order}, zero at {fmt_freq(1 / (2 * math.pi * t2), 4)}"
    if poles:
        txt += ", poles at " + ", ".join(fmt_freq(1 / (2 * math.pi * t), 4) for t in poles)
    parts = lf.components()
    if parts:
        unit = lambda k: "F" if k[0] == "c" else "Ω"  # noqa: E731
        txt += "\n" + ("as built: " if not lf.designed else "passive network: ") + \
               ", ".join(f"{k.upper()} {fmt_si(v, unit(k))}" for k, v in parts.items())
    elif lf.designed and lf.current and lf.zpk is not None:
        txt += "\n" + (f"no passive network: resistors and capacitors can't put its poles this close together "
                                  f"(pole_ratio {lf.pole_ratio:g}); 0.2 to 0.6 gives a practical one. Its resistors' "
                                  "noise isn't counted")
    return txt


def _solve(circuit, name: str, done: dict, busy: set) -> PLL | None:
    if name in done:
        return done[name]
    if name in busy:
        raise PLLError(f"{name} is its own reference through another loop")
    vco = circuit.blocks[name]
    busy.add(name)
    pll = None
    try:
        pll = _solve_vco(circuit, name, vco, done, busy)
    finally:
        busy.discard(name)
    done[name] = pll
    return pll


def _free(vco, pll) -> None:
    vco.tone.freq = vco.clamp(vco.f0) if pll is None else pll.freq
    vco.tone.phase_noise = vco.pn_free
    vco.pll = pll


def _origin_tone(circuit, origin, done, busy):
    """The tone a loop follows from a source or another loop's VCO."""
    src = circuit.blocks[origin]
    if src.kind == "vco":
        _solve(circuit, origin, done, busy)
        return src.tone
    if not src.tones:
        raise PLLError(f"{origin} emits nothing")
    return max(src.tones, key=lambda t: t.power)


def _form_text(form: dict, tones: dict) -> str:
    """'LO/10 - LO2/10' for a feedback path's coefficients."""
    out = []
    for o, c in sorted(form.items(), key=lambda oc: oc[1] < 0):     # what adds, then what subtracts
        mag = abs(Fraction(c))
        term = tones[o].name if mag == 1 else f"{tones[o].name}/{mag.denominator}" if mag.numerator == 1 else \
            f"{float(mag):.6g} x {tones[o].name}"
        out.append(("- " if c < 0 else "+ " if out else "") + term)
    return " ".join(out)


def _solve_vco(circuit, name, vco, done, busy) -> PLL | None:
    try:
        hit = trace_tune(circuit, name)
    except PLLError as e:
        hit, problem = None, str(e)
    else:
        problem = None
    base = dict(vco=name, kv=vco.kv, f0=vco.f0, fmin=vco.fmin, fmax=vco.fmax, v0=vco.v0)
    if hit is None:
        if problem:
            pll = PLL(**base, freq=vco.clamp(vco.f0), reason=problem, warnings=[f"free-running: {problem}"])
            pll.vtune = vco.v0 + (pll.freq - vco.f0) / vco.kv
            _free(vco, pll)
            return pll
        _free(vco, None)     # no loop: an oscillator at f0, or one modulated through its tune port
        return None
    pd_name, lf, gain = hit
    pd = circuit.blocks[pd_name]
    pll = PLL(**base, detector=pd_name, loop_filter=lf.name if lf else None, mode=pd.mode, kd=pd.gain, kd0=pd.gain,
              path_gain=gain, freq=vco.clamp(vco.f0), sampled=pd.mode == "pfd")

    def fail(msg):
        pll.reason = msg
        pll.warnings.append(f"not locked: {msg}; the VCO free-runs at {fmt_freq(pll.freq, 10)}")
        pll.vtune = vco.v0 + (pll.freq - vco.f0) / vco.kv
        if lf is not None:
            lf.configure(None, True)
        _free(vco, pll)
        return pll

    # where the detector's two inputs come from: one side from this VCO (the feedback), the other not
    sides = {}
    for port in ("ref", "fb"):
        try:
            sides[port] = trace_paths(circuit, (pd_name, port))
        except PLLError as e:
            return fail(str(e))
    fb = [p for p, paths in sides.items() if any(name in form for form, _ in paths)]
    if len(fb) != 1:
        return fail(f"neither input of {pd_name} comes from {name}: the feedback path is missing" if not fb
                    else f"both inputs of {pd_name} come from {name}: there is no reference")
    ref_paths = sides["ref" if fb[0] == "fb" else "fb"]
    fb_paths = [x for x in sides[fb[0]] if name in x[0]]
    tones = {name: vco.tone}
    try:
        for form, _ in ref_paths + fb_paths:
            for o in form:
                if o not in tones:
                    tones[o] = _origin_tone(circuit, o, done, busy)
    except PLLError as e:
        return fail(str(e))

    # every lock point the wiring allows: a mixer gives one for each of its products
    found = []
    for ref_form, _ in ref_paths:
        f_pd = sum(float(c) * tones[o].freq for o, c in ref_form.items())
        if f_pd <= 0:
            continue
        for fb_form, passed in fb_paths:
            c_v = float(fb_form[name])
            rest = sum(float(c) * tones[o].freq for o, c in fb_form.items() if o != name)
            f_v = (f_pd - rest) / c_v
            if f_v > 0:
                found.append((f_v, f_pd, ref_form, fb_form, passed, rest))
    if not found:
        return fail(f"no VCO frequency puts the two inputs of {pd_name} on one frequency")
    inside = [x for x in found if (vco.fmin is None or x[0] >= vco.fmin) and (vco.fmax is None or x[0] <= vco.fmax)]
    target, f_pd, ref_form, fb_form, passed, rest = min(inside or found, key=lambda x: abs(x[0] - vco.f0))
    if len({round(x[0], 3) for x in inside}) > 1:
        pll.warnings.append(f"the loop could lock at {' or '.join(fmt_freq(x[0], 10) for x in sorted(inside))}: a mixer in "
                            f"it makes a sum and two differences. Taken: {fmt_freq(target, 10)}, nearest the VCO's "
                            "free-running frequency; narrow its range to choose")
    origin = max(ref_form, key=lambda o: abs(ref_form[o]))
    ref_spec = tones[origin]
    c_v = float(fb_form[name])
    pll.reference, pll.ref_tone, pll.f_ref = origin, ref_spec.name, ref_spec.freq
    pll.f_pd, pll.target = f_pd, target
    pll.r, pll.n = ref_spec.freq / f_pd, 1 / abs(c_v)
    pll.offset, pll.inverted, pll.feedback = rest, c_v < 0, {o: float(c) for o, c in fb_form.items()}
    if pd.sensitivity is not None:      # what the feedback path's filters do to the signal as the VCO moves
        pll.sensitivity = pd.sensitivity
        for form, stages in _stage_forms(circuit, (pd_name, fb[0]), name):
            if form == fb_form:
                pll.fb_stages = [(b, float(f[name]), sum(float(c) * tones[o].freq for o, c in f.items() if o != name))
                                 for b, f in stages]
                break

        def fb_level(circuit=circuit, port=(pd_name, fb[0]), f_pd=f_pd):
            """The feedback signal's level at the detector with the loop locked, from a solve of the circuit."""
            sp = circuit.simulate().incident(port)
            return sp.total_dbm(f_pd * (1 - 1e-6), f_pd * (1 + 1e-6))
        pll.fb_level = fb_level
    offset_loop = len(fb_form) > 1

    # the loop filter, for this loop
    current = pd.mode == "pfd"
    if lf is None:
        if current:
            return fail(f"a charge pump ({pd_name}) needs a loop filter between it and {name}")
    elif not lf.designed and lf.current != current:
        return fail(f"{lf.name} is a {'passive charge-pump' if lf.current else 'voltage-driven (r1)'} filter, but "
                    f"{pd_name} gives a {'current' if current else 'voltage'}" +
                    ("" if current else ": give it r1, or bw and a phase margin"))

    # the charge pump where the loop needs it: its current can fall near the ends of its output range
    v_pump = (vco.v0 + (target - vco.f0) / vco.kv) / gain if current and gain else None
    icp_op, m_op, su, sd = pd.pump_at(v_pump) if current else (pd.icp, 0.0, 1.0, 1.0)
    railed = current and pd.compliance is not None and min(su, sd) <= 1e-6
    if railed:                  # it can't hold there: analyse the loop as it would be inside the range
        icp_op, m_op = pd.icp, pd.mismatch
    pump_scale = icp_op / pd.icp if current else 1.0
    pll.kd = pd.gain * pump_scale
    if current and pd.compliance is not None:
        pll.v_pump, pll.pump_share, pll.compliance = v_pump, (su, sd), pd.compliance
    if current and pd.varies:
        def pump_now(v, pd=pd, f_pd=f_pd):
            i, m, _, _ = pd.pump_at(v)
            return i, m, i * m * pd.on_time * f_pd - pd.leak
        pll.pump_now = pump_now

    def close_loop():
        held = pll.kd
        pll.kd = held / pump_scale       # a designed filter is designed for the pump's full current
        if lf is not None:
            lf.configure(pll.loop_gain, current)
            pll.zpk = lf.zpk
        if lf is not None and lf.designed and pll.sampled and lf.bw > 1e-4 * f_pd:
            _aim_sampled(pll, lf, current)
        else:
            pll._margins()
        pll.kd = held
        if pump_scale != 1.0:            # ...and runs with the current there is where the loop sits
            pll._margins()

    close_loop()
    # each oscillator the loop follows: its noise reaches the VCO by its frequency's share in the VCO's
    sources = [("reference", tones[o].phase_noise, 20 * math.log10(abs(float(c)) * pll.n)) for o, c in ref_form.items()]
    sources += [(o, tones[o].phase_noise, 20 * math.log10(abs(float(c)) * pll.n)) for o, c in fb_form.items() if o != name]

    div_noise = [x for port in ("ref", "fb") for x in _divider_noise(circuit, (pd_name, port))]

    # a fractional-N divider's pattern and the charge pump as it is (hetsim.fracn)
    drive = None
    frac = [circuit.blocks[b] for b in passed if circuit.blocks[b].kind == "divider" and circuit.blocks[b].timing_error()]
    if current and (frac or pd.real or pd.leak or m_op):
        from .fracn import detector_drive
        error, repeats, f_in = np.zeros(1), True, f_pd
        if frac:
            div = frac[0]
            after = passed[passed.index(div.name) + 1:]
            if len(frac) > 1 or any(circuit.blocks[b].kind in ("divider", "multiplier") or "lo" in circuit.blocks[b].ports
                                    for b in after):
                pll.warnings.append(f"{div.name}'s modulator isn't modelled here: only one fractional divider, with "
                                    "nothing changing its frequency before the detector")
            else:
                error, repeats = div.timing_error()
                f_in = f_pd * float(div.n)
                pll.modulator = (f"{div.name}: " + {1: "accumulator", 2: "MASH 1-1", 3: "MASH 1-1-1"}[div.sd_order] +
                                 f", fraction {div.n % 1}" + (f" of modulus {div.modulus}" if div.modulus else "") +
                                 (f", seeded {', '.join(map(str, div.seed))}" if div.seed else "") +
                                 (", dithered" if div.dither else "") +
                                 (f", repeating every {len(error)} cycles" if repeats else ", not repeating"))
        jitter = 0.0
        for _ in range(3 if pd.dead_zone or m_op else 1):
            # kept on the detector, which the viewers keep between updates: a long pattern takes a few ms each time
            key = (icp_op, f_pd, f_in, id(error), repeats, m_op, pd.on_time, pd.dead_zone, pd.leak,
                   float(f"{jitter:.4g}"), pll.zpk and (tuple(pll.zpk[0]), tuple(pll.zpk[1])), pll.bandwidth)
            cache = pd.__dict__.setdefault("_drives", {})
            drive = cache.get(key)
            if drive is None:
                if len(cache) > 16:
                    cache.clear()
                reach = (lambda f: pll.closed_loop(f)) if pll.bandwidth else None     # which lines get to the VCO
                drive = cache[key] = detector_drive(icp_op, f_pd, f_in, error, repeats, m_op, pd.on_time,
                                                    pd.dead_zone, pd.leak, jitter, reach)
            pll.kappa, pll.tau0 = drive.kappa, drive.tau0
            pll.kd = pd.gain * pump_scale * max(drive.kappa, 1e-12)
            close_loop()
            if not (pd.dead_zone or m_op) or pll.bandwidth is None:
                break
            _loop_noise(pll, sources, pd.pn_floor, vco.pn_free, lf=lf, dividers=div_noise, pd_corner=pd.pn_corner)   # the loop's own noise smooths the pump's bend
            jitter = _detector_jitter(pll)
        pll.pump = (m_op, pd.dead_zone, (icp_op * m_op) * pd.on_time * f_pd - pd.leak)
    pll.filter_text = _filter_text(lf)
    if pll.pump_now is not None and lf is not None:
        parts = lf.components()
        if parts and all(k in parts for k in ("r2", "c2")) and "r1" not in parts:
            pll.network = (lf.order, parts)
    if lf is not None and lf.designed:
        tiny = [k.upper() for k, v in lf.components().items() if k[0] == "c" and v < 1e-12]
        if tiny:
            pll.warnings.append(f"{lf.name}'s passive network needs {' and '.join(tiny)} below 1 pF, less than the stray "
                                "capacitance around them: more pump current, less phase margin or a lower order raises them")
    pll.ripple = pd.ripple(f_pd, icp_op, m_op) + ([(float(part) * f_pd, a) for part, a in drive.lines] if drive else [])

    in_range = (vco.fmin is None or target >= vco.fmin) and (vco.fmax is None or target <= vco.fmax)
    if not in_range:
        pll.freq = vco.clamp(target)
        edge = "top" if target > pll.freq else "bottom"
        pll.reason = f"the loop wants {fmt_freq(target, 10)}, outside the VCO's range"
        pll.warnings.append(f"not locked: {pll.reason}; it sits at the {edge} of it, {fmt_freq(pll.freq, 10)}")
    elif railed:
        lo, hi = pd.compliance
        rail = hi if v_pump >= hi - pd.headroom else lo
        pll.freq = vco.clamp(vco.f0 + vco.kv * (rail * gain - vco.v0))
        pll.reason = (f"the loop needs {v_pump:.3f} V from {pd_name}'s charge pump, and its "
                      f"{'up' if rail == hi else 'down'} pump has no current left there: it drives {lo:g} to {hi:g} V")
        pll.warnings.append(f"not locked: {pll.reason}; the VCO sits where the pump runs out, {fmt_freq(pll.freq, 10)}")
    elif pll.kappa < 1e-3:
        pll.freq = target
        pll.reason = (f"the detector's dead zone of {pd.dead_zone * 1e12:.4g} ps swallows the loop: nothing here moves "
                      "the phase error out of it (no leakage, noise or fractional divider), so the loop has no gain "
                      "and the phase wanders across it")
        pll.warnings.append(f"not locked: {pll.reason}")
    elif pll.bandwidth is None:
        pll.freq = target
        pll.reason = "the loop gain never reaches one"
        pll.warnings.append(f"not locked: {pll.reason} (more detector gain, kvco or filter gain is needed)")
    elif pll.phase_margin <= 0:
        pll.freq = target
        pll.reason = (f"the loop is unstable: its gain is still above one at half the comparison frequency "
                      f"{fmt_freq(f_pd, 4)}, and a detector that compares once a cycle can't hold a loop that wide"
                      if pll.sampled and pll.bandwidth >= f_pd / 2 * (1 - 1e-9)
                      else f"the loop is unstable (phase margin {pll.phase_margin:.0f}°)")
        pll.warnings.append(f"not locked: {pll.reason}")
    elif lf is None and abs(target - vco.f0) > pd.gain * gain * vco.kv:
        pll.freq = vco.clamp(vco.f0)
        pll.reason = (f"a first-order loop holds only ±{fmt_freq(pd.gain * gain * vco.kv, 4)} around the "
                      f"free-running frequency, and {fmt_freq(target, 10)} is further")
        pll.warnings.append(f"not locked: {pll.reason}")
    else:
        pll.freq, pll.locked = target, True
        if pll.phase_margin < PM_WARN:
            pll.warnings.append(f"phase margin is only {pll.phase_margin:.0f}°: the loop rings, and its noise peaks "
                                f"near {fmt_freq(pll.bandwidth, 3)}")
        if pll.bandwidth > BW_LIMIT * pll.f_pd * (1 + 1e-6):
            pll.warnings.append(f"loop bandwidth {fmt_freq(pll.bandwidth, 3)} is over a tenth of the comparison "
                                f"frequency {fmt_freq(pll.f_pd, 4)}: " +
                                ("the bandwidth, margin and noise here allow for the detector comparing once a cycle, "
                                 "but the lock transient is averaged over cycles and is smoother than the real one"
                                 if pll.sampled else "the lock transient's averaged model is doubtful there"))
        if min(su, sd) < 1:
            side = "up" if su < sd else "down"
            pll.warnings.append(f"the charge pump is {v_pump:.3f} V, near the {'top' if side == 'up' else 'bottom'} of its "
                                f"range: its {side} pump has {100 * min(su, sd):.0f} % of its current, and the loop is "
                                f"{fmt_freq(pll.bandwidth, 3)} wide with {pll.phase_margin:.0f}° of margin" +
                                (f" where the filter was designed for {fmt_freq(lf.bw, 3)}" if lf is not None and lf.designed else ""))
        if pll.kappa < 0.5 and pd.dead_zone:
            pll.warnings.append(f"the detector's dead zone leaves it {-20 * math.log10(pll.kappa):.0f} dB short of its "
                                "gain: the phase error sits inside it most of the time")
    if offset_loop:
        pll.feedback_text = _form_text(fb_form, tones)
    pll.vtune = vco.v0 + (pll.freq - vco.f0) / vco.kv
    vco.tone.freq = pll.freq
    vco.pll = pll
    pd.drive = list(drive.lines) if drive and pll.locked else []
    # a short pattern's lines belong on the time-domain grid; a long one's would make it too fine to use
    pd.grid_lines = [float(part) * f_pd for part, _ in pd.drive] if drive and drive.cycles <= 64 else []
    modulator = (drive.noise_f, drive.noise_psd) if drive and drive.noise_f is not None else None
    profile = (_loop_noise(pll, sources, pd.pn_floor, vco.pn_free, modulator, lf, div_noise, pd.pn_corner)
               if pll.locked else None)
    vco.tone.phase_noise = profile if pll.locked else vco.pn_free
    return pll


def resolve(circuit) -> dict[str, PLL]:
    """Find every loop, put each VCO where it locks and give it the loop's noise. Returns {VCO name: PLL}
    for the VCOs with a phase detector behind their tune port; the others free-run at f0."""
    vcos = [n for n, b in circuit.blocks.items() if b.kind == "vco"]
    if not vcos:
        return {}
    if any(circuit.blocks[n].hold for n in vcos):       # detuned on purpose: leave everything as it is
        return {n: circuit.blocks[n].pll for n in vcos if circuit.blocks[n].pll is not None}
    for b in circuit.blocks.values():
        if b.kind == "loop_filter":
            b.configure(None, True)
        elif b.kind == "phase_detector":
            b.drive, b.grid_lines = [], []
    done: dict = {}
    for n in vcos:
        try:
            _solve(circuit, n, done, set())
        except PLLError as e:      # a circle of loops
            vco = circuit.blocks[n]
            pll = PLL(vco=n, kv=vco.kv, f0=vco.f0, fmin=vco.fmin, fmax=vco.fmax, v0=vco.v0, freq=vco.clamp(vco.f0),
                      reason=str(e), warnings=[f"not locked: {e}"])
            _free(vco, pll)
            done[n] = pll
    return {n: p for n, p in done.items() if p is not None}


# ---------------------------------------------------------------- choosing a loop filter
@dataclass
class LoopChoice:
    """A loop filter chosen by optimise_loop_filter(), with what was tried on the way.

    rows: one per (bandwidth, phase margin) tried: {bw, phase_margin, rms_deg, peaking_db, spur_dbc, ok,
    why}, where `ok` says it met the limits and `why` names the one it didn't. The lock time is on the chosen
    row and on those near enough in noise to have been timed."""
    vco: str
    loop_filter: str
    order: int
    pole_ratio: float
    bw: float
    phase_margin: float
    rms_deg: float
    peaking_db: float
    spur_dbc: float | None
    lock_time: float | None
    cycle_slips: int
    overshoot: float             # how far the frequency passes the lock frequency on the way in, Hz
    before: dict
    rows: list
    limits: dict
    hump_db: float = 0.0         # how far its phase noise climbs back up with offset (PLL.noise_hump)

    def block(self):
        """The loop filter chosen, as a block."""
        from .blocks.pll import LoopFilter
        return LoopFilter(order=self.order, bw=self.bw, phase_margin_deg=self.phase_margin, pole_ratio=self.pole_ratio)

    def apply(self, circuit) -> None:
        """Put the chosen filter into the circuit, in place of the loop's own."""
        circuit.replace(self.loop_filter, self.block())

    # a filter given by components has its bandwidth and margin from them: they give way to the design
    COMPONENTS = ("c1", "r2", "c2", "r3", "c3", "r4", "c4")

    def edit(self) -> dict:
        """The change to the loop filter's netlist entry, as the viewers apply it: {"op": "set", "block", "params",
        "drop"}. Other settings on the filter, such as r1 or resistor_noise, stay as they are."""
        from .units import fmt_freq
        whole = lambda x: int(x) if float(x).is_integer() else float(f"{x:g}")  # noqa: E731
        params = {"order": self.order, "bw": fmt_freq(self.bw, 6).replace(" ", ""),
                  "phase_margin_deg": whole(self.phase_margin)}
        drop = list(self.COMPONENTS)
        if self.order >= 3 and self.pole_ratio != 0.3:
            params["pole_ratio"] = whole(self.pole_ratio)
        else:
            drop.append("pole_ratio")      # the default
        return {"op": "set", "block": self.loop_filter, "params": params, "drop": drop}

    def netlist_line(self) -> str:
        ratio = "" if self.order < 3 or self.pole_ratio == 0.3 else f", pole_ratio: {self.pole_ratio:g}"
        return (f"{self.loop_filter}: {{type: loop_filter, order: {self.order}, bw: {self.bw:.6g}, "
                f"phase_margin_deg: {self.phase_margin:g}{ratio}}}")

    def table(self) -> str:
        def line(tag, r):
            lock = "" if "lock_time" not in r else "not locked" if r["lock_time"] is None else \
                f"{r['lock_time'] * 1e6:.1f} µs" + (f", {r['cycle_slips']} cycle slip{'s' if r['cycle_slips'] > 1 else ''}" if r.get("cycle_slips") else "") + \
                (f", overshoot {fmt_freq(r['overshoot'], 3)}" if r.get("overshoot") else "")
            spur = "none" if r.get("spur_dbc") is None else f"{r['spur_dbc']:.1f} dBc"
            return (f"  {tag:<8}{fmt_freq(r['bw'], 4):>10}  {r['phase_margin']:>6.0f}°  {r['rms_deg']:>9.4f}°  "
                    f"{r['peaking_db']:>7.1f} dB  {r.get('hump_db', float('nan')):>6.1f} dB  {spur:>12}  {lock}")
        now = dict(bw=self.bw, phase_margin=self.phase_margin, rms_deg=self.rms_deg, peaking_db=self.peaking_db,
                   spur_dbc=self.spur_dbc, lock_time=self.lock_time, cycle_slips=self.cycle_slips,
                   overshoot=self.overshoot, hump_db=self.hump_db)
        lim = self.limits
        text = [f"loop filter for {self.vco}: order {self.order}, loop bandwidth {fmt_freq(self.bw, 4)}, "
                f"phase margin {self.phase_margin:g}°",
                f"  limits: bandwidth up to {fmt_freq(lim['bw_max'], 4)} ({lim['bw_limit']:g} of the comparison "
                f"frequency), peaking up to {lim['max_peaking_db']:g} dB" +
                (f", reference spur below {lim['max_spur_dbc']:g} dBc" if lim["max_spur_dbc"] is not None else "") +
                (f", noise hump up to {lim['max_hump_db']:g} dB" if lim.get("max_hump_db") is not None else ""),
                f"  {'':<8}{'bandwidth':>10}  {'margin':>7}  {'rms phase':>10}  {'peaking':>10}  {'hump':>9}  "
                f"{'worst spur':>12}  lock",
                line("before", self.before), line("chosen", now), "",
                "  the least rms phase error at each phase margin tried (* within the limits):"]
        for pm in sorted({r["phase_margin"] for r in self.rows}):
            rs = [r for r in self.rows if r["phase_margin"] == pm]
            ok = [r for r in rs if r["ok"]]
            best = min(ok or rs, key=lambda r: r["rms_deg"])
            text.append(line("*" if best["ok"] else best["why"][:8], best))
        cut = []                                # margins the detector's sampling allows only in a narrower loop
        for pm in sorted({r["phase_margin"] for r in self.rows if r["why"] == "sampling"}):
            wide = max((r["bw"] for r in self.rows if r["phase_margin"] == pm and r.get("reached", True)), default=None)
            cut.append(f"{pm:g}° " + ("not at all" if wide is None else f"up to {fmt_freq(wide, 3)}"))
        if cut:
            text += ["", "  sampling at the comparison frequency limits the margin a wide loop can have: " + ", ".join(cut)]
        cost = self.hump_cost()
        if cost is not None:
            text += ["", f"  the hump limit costs noise here: {fmt_freq(cost['bw'], 4)} at {cost['phase_margin']:g}° has "
                         f"{cost['rms_deg']:.4f}° rms, with a hump of {cost['hump_db']:.1f} dB. A flat profile with the "
                         f"lower noise needs a wider loop than {fmt_freq(lim['bw_max'], 4)}: compare at a higher frequency"]
        text += ["", "  netlist:  " + self.netlist_line()]
        return "\n".join(text)

    def hump_cost(self) -> dict | None:
        """The quietest filter tried that only the hump limit ruled out, when it has under 0.8 of the chosen one's
        rms phase error: a profile can be made to fall all the way by narrowing the loop until it follows the
        VCO's own, which is flat and far from quiet."""
        humped = [r for r in self.rows if r["why"] == "hump"]
        quiet = min(humped, key=lambda r: r["rms_deg"], default=None)
        return quiet if quiet is not None and quiet["rms_deg"] < 0.8 * self.rms_deg else None


def _loop_figures(circuit, vco: str, start=None, timed: bool = False) -> dict | None:
    """One loop as the optimiser sees it; None when it doesn't lock."""
    p = circuit.resolve().get(vco)
    if p is None or not p.locked or not p.bandwidth:
        return None
    noise = p.integrated_noise()
    sp = p.spurs()
    r = dict(bw=p.bandwidth, phase_margin=p.phase_margin, rms_deg=noise[0] if noise else 0.0,
             peaking_db=max(p.peaking), spur_dbc=max((d for _, d in sp), default=None), f_pd=p.f_pd,
             hump_db=p.noise_hump, reached=not p.out_of_reach)
    if timed:
        hop = start if start is not None else (p.f0 if abs(p.f0 - p.target) > 1e-6 * p.target else p.target - p.f_pd * p.n)
        tr = p.transient(start=hop, duration=60.0 / p.bandwidth, points=600)
        r.update(lock_time=tr.lock_time(), cycle_slips=tr.cycle_slips, overshoot=tr.overshoot)
    return r


def optimise_loop_filter(circuit, vco: str | None = None, order: int | None = None, pole_ratio: float | None = None,
                         bw_limit: float = BW_LIMIT, max_peaking_db: float = 1.5, max_spur_dbc: float | None = None,
                         max_hump_db: float | None = None, margins=(45, 50, 55, 60, 65, 70, 75, 80, 85), start=None,
                         noise_slack: float = 0.03, apply: bool = False) -> LoopChoice:
    """Choose a loop's bandwidth and phase margin for the least phase noise and the quickest lock.

    Every bandwidth up to bw_limit x the comparison frequency is tried with each phase margin, as a loop
    filter designed for the loop (order and pole_ratio default to those of the filter that is there). A
    candidate must lock with the bandwidth and margin it was designed for (a detector comparing once a cycle
    puts much margin out of reach of a wide loop), keep its peaking (see PLL.peaking) within max_peaking_db, and when they are given
    keep its worst spur below max_spur_dbc and the hump in its phase noise (see PLL.noise_hump) within
    max_hump_db: that last is the limit to set for a noise profile that falls away flat. Among
    those, the least rms phase error wins; candidates within noise_slack (3 %) of it are then timed locking
    from `start` (default: the VCO's free-running frequency), and the quickest is chosen.

    Without any phase noise in the circuit there is nothing to weigh, and the widest loop allowed is the
    quickest. The circuit is left as it was unless apply is set. Returns a LoopChoice; print(choice.table()).
    """
    from .blocks.pll import LoopFilter
    plls = circuit.resolve()
    if vco is None:
        if len(plls) != 1:
            raise PLLError(f"name the loop to optimise by its VCO; loops: {', '.join(plls) or 'none'}")
        vco = next(iter(plls))
    p = plls.get(vco)
    if p is None or p.detector is None or p.target is None:
        raise PLLError(f"no phase-locked loop around {vco!r}")
    if p.loop_filter is None:
        raise PLLError(f"the loop around {vco} has no loop filter block to choose values for")
    was = circuit.blocks[p.loop_filter]
    order = was.order if order is None else int(order)
    pole_ratio = was.pole_ratio if pole_ratio is None else float(pole_ratio)
    before = _loop_figures(circuit, vco, start, timed=True) or dict(
        bw=p.bandwidth or 0.0, phase_margin=p.phase_margin or 0.0, rms_deg=float("nan"), peaking_db=float("nan"),
        spur_dbc=None, lock_time=None, cycle_slips=0, overshoot=0.0, hump_db=float("nan"))
    bw_max = bw_limit * p.f_pd
    limits = dict(bw_limit=bw_limit, bw_max=bw_max, max_peaking_db=max_peaking_db, max_spur_dbc=max_spur_dbc,
                  max_hump_db=max_hump_db)

    def trial(bw, pm, timed=False):
        circuit.replace(p.loop_filter, LoopFilter(order=order, bw=bw, phase_margin_deg=pm, pole_ratio=pole_ratio))
        r = _loop_figures(circuit, vco, start, timed)
        if r is None:
            return dict(bw=bw, phase_margin=pm, rms_deg=float("inf"), peaking_db=float("inf"), spur_dbc=None, ok=False,
                        why="no lock", hump_db=float("inf"))
        r.update(bw=bw, phase_margin=pm, ok=True, why="")
        if not r["reached"]:                                 # the sampled loop can't have this bandwidth with this margin
            r.update(ok=False, why="sampling")
        elif r["peaking_db"] > max_peaking_db + 1e-9:
            r.update(ok=False, why="peaking")
        elif max_spur_dbc is not None and r["spur_dbc"] is not None and r["spur_dbc"] > max_spur_dbc:
            r.update(ok=False, why="spur")
        elif max_hump_db is not None and r["hump_db"] > max_hump_db + 1e-9:
            r.update(ok=False, why="hump")
        return r

    try:
        import time
        t0 = time.perf_counter()
        trial(bw_max / 3, margins[len(margins) // 2])
        slow = time.perf_counter() - t0 > 0.02          # a long fractional-N pattern: fewer trials
        bws = sorted({float(f"{b:.3g}") for b in np.geomspace(bw_max / 300, bw_max, 13 if slow else 26)})
        pms = margins[::2] if slow and len(margins) > 4 else margins
        rows = [trial(float(bw), float(pm)) for pm in pms for bw in bws]
        ok = [r for r in rows if r["ok"]]
        if not ok:
            # what stands in the way of a flat profile: the hump left by the quietest filter the other limits allow
            others = [r for r in rows if math.isfinite(r["rms_deg"]) and r["why"] in ("", "hump")]   # not "sampling": those aren't to be had
            quiet = min(others, key=lambda r: r["rms_deg"], default=None)
            hint = "" if max_hump_db is None or quiet is None else (
                f". The quietest filter the other limits allow, {fmt_freq(quiet['bw'], 3)} at {quiet['phase_margin']:g}°, "
                f"still has a hump of {quiet['hump_db']:.1f} dB. A loop flattens its noise only if it is wide enough "
                f"to hold the VCO down to the loop's own floor, and this one may be no wider than {fmt_freq(bw_max, 3)}, "
                f"{bw_limit:g} of its comparison frequency: compare at a higher frequency, or allow more spur")
            raise PLLError(f"no loop filter of order {order} keeps {vco} locked within the limits: "
                           f"peaking up to {max_peaking_db:g} dB" +
                           (f", spurs below {max_spur_dbc:g} dBc" if max_spur_dbc is not None else "") +
                           (f", a noise hump up to {max_hump_db:g} dB" if max_hump_db is not None else "") +
                           (hint or ". Loosen one, or try another order"))
        least = min(r["rms_deg"] for r in ok)
        # those close enough in noise are timed; a wider loop with less margin locks sooner, so start from those
        near = sorted((r for r in ok if r["rms_deg"] <= least * (1 + noise_slack) + 1e-12),
                      key=lambda r: (-r["bw"], r["phase_margin"]))
        timed = []
        for r in near[:16 if slow else 48]:
            t = trial(r["bw"], r["phase_margin"], timed=True)
            r.update(lock_time=t.get("lock_time"), cycle_slips=t.get("cycle_slips", 0), overshoot=t.get("overshoot", 0.0))
            timed.append(r)
        best = min(timed, key=lambda r: (r["lock_time"] is None, r["lock_time"] or 0.0, r["rms_deg"]))
    finally:
        circuit.replace(p.loop_filter, was)
        circuit.resolve()
    choice = LoopChoice(vco, p.loop_filter, order, pole_ratio, best["bw"], best["phase_margin"], best["rms_deg"],
                        best["peaking_db"], best["spur_dbc"], best.get("lock_time"), best.get("cycle_slips", 0),
                        best.get("overshoot", 0.0), before, rows, limits, best["hump_db"])
    if apply:
        choice.apply(circuit)
        circuit.resolve()
    return choice


__all__ = ["PLL", "PLLError", "Transient", "LoopChoice", "optimise_loop_filter", "resolve", "trace_origin", "trace_tune",
           "trace_paths"]
