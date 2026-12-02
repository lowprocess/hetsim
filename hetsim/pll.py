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
    PLL.noise                        each contribution to the output phase noise, and the total
    PLL.spurs()                      reference spurs, from the detector's ripple through the filter
    PLL.transient()                  lock acquisition: frequency, tuning voltage and phase error against time
    PLL.summary()                    all of it as text

The transient is a behavioural, phase-domain model: the detector's output averaged over each time
step, exact for the loop filter. It shows pull-in, cycle slipping, overshoot and settling, but not
the ripple inside one reference cycle, so it holds while the loop bandwidth is well below the
comparison frequency (the usual tenth).
"""
from __future__ import annotations

import cmath
import math
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np

from .blocks.base import TwoPort
from .units import fmt_freq, fmt_si

BW_LIMIT = 0.1          # loop bandwidth over comparison frequency above which the averaged model is doubtful
PM_WARN = 30.0          # degrees
POINTS_PER_DECADE = 10  # of the phase-noise profile a loop gives its VCO


class PLLError(ValueError):
    """The wiring around a VCO isn't a loop this model can solve."""


def _ref(port) -> str:
    return f"{port[0]}.{port[1]}"


def trace_origin(circuit, port) -> tuple[str, Fraction, list[str]]:
    """Follow the signal arriving at an input port back to the source or VCO that makes it.
    Returns (block name, frequency here / frequency there, blocks passed through)."""
    ratio, passed, seen = Fraction(1), [], set()
    while True:
        drv = circuit.wires.get(port)
        if drv is None:
            raise PLLError(f"{_ref(port)} isn't connected")
        if drv in seen:
            raise PLLError(f"the path into {_ref(port)} goes round in a circle")
        seen.add(drv)
        name, p = drv
        b = circuit.blocks[name]
        if b.kind in ("source", "vco"):
            if p != "out":
                raise PLLError(f"{_ref(drv)} isn't an output")
            return name, ratio, passed
        passed.append(name)
        if b.kind == "splitter":
            if p == "sum":
                raise PLLError(f"{name} combines two signals; which one the loop follows isn't defined")
            port = (name, "sum")
            continue
        if p != "out" or "in" not in b.ports:
            raise PLLError(f"can't follow a signal back through {_ref(drv)} ({b.kind})")
        if b.kind == "divider":
            ratio /= b.n
        elif b.kind == "multiplier":
            ratio *= b.n
        elif not (b.kind == "amplifier" or isinstance(b, TwoPort)) or b.kind == "loop_filter":
            raise PLLError(f"can't follow a signal back through {name} ({b.kind}): the loop model knows wires, "
                           "filters, amplifiers, attenuators, splitters, dividers and multipliers")
        port = (name, "in")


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
    phase_error: np.ndarray   # at the phase detector, radians
    target: float             # the lock frequency
    start: float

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
    def cycle_slips(self) -> int:
        e = self.phase_error
        return int(round((abs(e).max() if len(e) else 0.0) // (2 * math.pi)))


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
    n: float = 1.0                   # f_vco / f_pd
    r: float = 1.0                   # f_ref / f_pd
    mode: str = "pfd"
    kd: float = 0.0                  # A/rad (pfd) or V/rad (mixer)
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

    def open_loop(self, f):
        """L(j 2 pi f); f > 0."""
        f = np.atleast_1d(np.asarray(f, float))
        return self.loop_gain * self.filter_response(f) / (2j * math.pi * f)

    def closed_loop(self, f):
        """L / (1 + L): the loop's lowpass, seen by reference and detector noise (times N)."""
        g = self.open_loop(f)
        return g / (1 + g)

    def error(self, f):
        """1 / (1 + L): the loop's highpass, seen by VCO noise and by anything on the tuning line. One at DC
        and below is meaningless, so f <= 0 gives 0."""
        f = np.asarray(f, float)
        safe = np.where(f > 0, f, 1.0)
        return np.where(f > 0, 1.0 / (1 + self.open_loop(safe).reshape(np.shape(safe))), 0.0)

    def _margins(self) -> None:
        from scipy.optimize import brentq
        top = max(self.f_pd, self.bandwidth or 0.0, 1.0)
        f = np.logspace(-3, math.log10(top) + 2, 1600)
        mag = np.abs(self.open_loop(f))
        down = np.nonzero((mag[:-1] >= 1) & (mag[1:] < 1))[0]
        if not len(down):
            self.bandwidth = self.phase_margin = None
            return
        i = down[-1]
        fc = brentq(lambda x: abs(self.open_loop(10 ** x)[0]) - 1, math.log10(f[i]), math.log10(f[i + 1]))
        self.bandwidth = 10 ** fc
        ph = math.degrees(cmath.phase(self.open_loop(self.bandwidth)[0]))
        self.phase_margin = (ph + 360.0) % 360.0 - 180.0

    # -- spurs and noise ----------------------------------------------------
    def spurs(self) -> list[tuple[float, float]]:
        """Reference spurs on the VCO output, [(offset Hz, dBc)]: the detector's ripple through the loop
        filter, as frequency modulation, less what the loop takes back."""
        out = []
        for f, a in self.ripple:
            v = a * self.path_gain * abs(self.filter_response(f)[0])
            beta = v * self.kv / f * (abs(self.error(f)) if self.locked else 1.0)
            if beta > 0:
                out.append((f, 20 * math.log10(beta / 2) if beta < 0.5 else 20 * math.log10(abs(_j1(beta)) + 1e-30)))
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
        phase is the detector's phase error at t = 0, radians."""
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
        if self.zpk is None:       # no loop filter: the detector's voltage is the tuning voltage
            a, b, c, d = np.zeros((0, 0)), np.zeros((0, 1)), np.zeros((1, 0)), np.ones((1, 1))
        else:
            z, p, k = self.zpk
            a, b, c, d = (np.real(np.atleast_2d(m)) for m in zpk2ss(np.asarray(z, complex), np.asarray(p, complex), k))
        ns = a.shape[0]
        g = self.path_gain
        v_start = self.v0 + (f_start - self.f0) / self.kv
        x = np.zeros(ns)
        if ns:
            # the filter at rest with its output at the starting voltage: its integrator holds it
            w, vecs = np.linalg.eig(a)
            null = np.real(vecs[:, np.argmin(np.abs(w))])
            gain = float(g * (c @ null)[0])
            if abs(gain) < 1e-300:
                raise PLLError("the loop filter can't hold a tuning voltage (no integrator)")
            x = null * (v_start / gain)
            m = np.zeros((ns + 1, ns + 1))
            m[:ns, :ns], m[:ns, ns] = a * h, b[:, 0] * h
            e = expm(m)
            ad, bd = e[:ns, :ns], e[:ns, ns]
        c0, d0 = (c[0] if ns else np.zeros(0)), float(d[0, 0])
        two_pi = 2 * math.pi
        pfd = self.mode == "pfd"
        kd_full = self.kd * two_pi if pfd else self.kd       # pump current, or volts at 90 degrees of error
        f_pd, n, kv, f0, v0 = self.f_pd, self.n, self.kv, self.f0, self.v0
        lo = -math.inf if self.fmin is None else self.fmin
        hi = math.inf if self.fmax is None else self.fmax

        def mean_drive(e0, e1):
            """The detector's output averaged while the error moves from e0 to e1."""
            if abs(e1 - e0) < 1e-9:
                return kd_full * (_saw(e0) if pfd else math.sin(e0))
            if pfd:
                return kd_full * (_saw_int(e1) - _saw_int(e0)) / (e1 - e0)
            return kd_full * (math.cos(e0) - math.cos(e1)) / (e1 - e0)

        def vco_freq(x_, u):
            v = g * (float(c0 @ x_) + d0 * u) if ns else g * d0 * u
            return min(max(f0 + kv * (v - v0), lo), hi), v

        err = float(phase)
        ts = np.linspace(0.0, t_end, steps + 1)
        fs, vs, es = np.empty(steps + 1), np.empty(steps + 1), np.empty(steps + 1)
        if ns:
            f_now, v_now = min(max(f_start, lo), hi), v_start
        else:               # a wire: the tuning voltage is the detector's output, at once
            f_now, v_now = vco_freq(x, mean_drive(err, err))
        fs[0], vs[0], es[0] = f_now, v_now, err
        for i in range(1, steps + 1):
            for _ in range(sub):
                w0 = two_pi * (f_pd - f_now / n)
                # predictor: the error's rate from where the VCO is; corrector: the mean of that and where it gets to
                e1 = err + w0 * h
                u = mean_drive(err, e1)
                xp = ad @ x + bd * u if ns else x
                fp, _ = vco_freq(xp, u)
                e1 = err + (w0 + two_pi * (f_pd - fp / n)) * h / 2
                u = mean_drive(err, e1)
                if ns:
                    x = ad @ x + bd * u
                f_now, v_now = vco_freq(x, u)
                err = e1
            fs[i], vs[i], es[i] = f_now, v_now, err
        return Transient(ts, fs, vs, es, self.target, f_start)

    # -- text ---------------------------------------------------------------
    def summary(self) -> str:
        head = f"PLL around {self.vco}: " + (f"locked at {fmt_freq(self.freq, 10)}" if self.locked
                                             else f"NOT locked ({self.reason}); VCO at {fmt_freq(self.freq, 10)}")
        rows = []
        if self.reference:
            rdiv = f" / {self.r:.10g}" if abs(self.r - 1) > 1e-12 else ""
            rows.append(("reference", f"{self.ref_tone} {fmt_freq(self.f_ref, 10)} from {self.reference}{rdiv}: "
                                      f"{fmt_freq(self.f_pd, 10)} at {self.detector}"))
            rows.append(("feedback", f"N = {self.n:.10g}" + (f", so the loop wants {fmt_freq(self.target, 10)}"
                                                             if not self.locked and self.target else "")))
        rng = "" if self.fmin is None and self.fmax is None else \
            f", range {fmt_freq(self.fmin) if self.fmin else '…'} to {fmt_freq(self.fmax) if self.fmax else '…'}"
        rows.append(("VCO", f"{fmt_freq(self.kv)}/V, free-running {fmt_freq(self.f0, 10)}{rng}; "
                            f"tuning voltage {self.vtune:.3f} V"))
        if self.detector:
            rows.append(("detector", f"charge pump {fmt_si(self.kd * 2 * math.pi, 'A')} ({fmt_si(self.kd, 'A')}/rad)"
                         if self.mode == "pfd" else f"mixer type, {self.kd:.4g} V/rad"))
        if self.filter_text:
            rows.append(("loop filter", self.filter_text))
        if self.bandwidth:
            rows.append(("loop", f"bandwidth {fmt_freq(self.bandwidth, 4)}, phase margin {self.phase_margin:.1f}°"))
        elif self.detector:
            rows.append(("loop", "the open-loop gain never crosses one"))
        sp = self.spurs() if self.locked else []
        if sp:
            rows.append(("reference spurs", ", ".join(f"{dbc:.1f} dBc at ±{fmt_freq(f, 4)}" for f, dbc in sp[:3])))
        if self.noise.get("total") is not None:
            pts = [f for f in (1e2, 1e3, 1e4, 1e5, 1e6, 1e7) if self.phase_noise(f) is not None]
            rows.append(("phase noise", ", ".join(f"{self.phase_noise(f):.1f} at {fmt_freq(f)}" for f in pts) + " (dBc/Hz)"))
            rms = self.integrated_noise()
            if rms:
                rows.append(("", f"{rms[0]:.3g}° rms, {fmt_si(rms[1], 's', 3)} rms jitter, "
                                 f"{fmt_freq(self.offsets[0])} to {fmt_freq(self.offsets[-1])}"))
        w = max(len(k) for k, _ in rows)
        text = head + "\n" + "\n".join(f"  {k:<{w}}  {v}" for k, v in rows)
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


def _j1(x: float) -> float:
    from scipy.special import jv
    return float(jv(1, x))


def _saw(e: float) -> float:
    """A phase-frequency detector's mean output against phase error, as a fraction of the pump current: a
    sawtooth through the origin that keeps its sign after a cycle slip."""
    return math.copysign((abs(e) % (2 * math.pi)) / (2 * math.pi), e) if e else 0.0


def _saw_int(e: float) -> float:
    """Integral of _saw from 0 to e."""
    a = abs(e)
    q, r = divmod(a, 2 * math.pi)
    return q * math.pi + r * r / (4 * math.pi)


# ---------------------------------------------------------------- finding and solving the loops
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


def _loop_noise(pll: PLL, ref_profile, pd_floor, vco_free) -> tuple | None:
    """The VCO's phase noise in the loop. Fills pll.offsets and pll.noise; returns the profile for its tone,
    over the offsets the reference's and the VCO's own profiles span between them."""
    ends = [p for p in (ref_profile, vco_free) if p]
    if not ends and pd_floor is None:
        return None
    lo, hi = (min(p[0][0] for p in ends), max(p[-1][0] for p in ends)) if ends else (100.0, 1e7)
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
    if ref_profile:
        parts["reference"] = _extended(ref_profile)(offs) + 20 * math.log10(pll.n / pll.r) + cl   # by f_vco / f_ref
    if pd_floor is not None:
        parts["detector"] = pd_floor + 10 * math.log10(pll.f_pd) + 20 * math.log10(pll.n) + cl
    if vco_free:
        parts["vco"] = _extended(vco_free)(offs) + er
    total = 10 * np.log10(sum(10 ** (y / 10) for y in parts.values()))
    pll.offsets = offs
    pll.noise = {**parts, "total": total}
    return tuple((float(f), float(v)) for f, v in zip(offs, total))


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
        txt += "\n" + " " * 15 + ("as built: " if not lf.designed else "passive network: ") + \
               ", ".join(f"{k.upper()} {fmt_si(v, unit(k))}" for k, v in parts.items())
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
    pll = PLL(**base, detector=pd_name, loop_filter=lf.name if lf else None, mode=pd.mode, kd=pd.gain,
              path_gain=gain, freq=vco.clamp(vco.f0))

    def fail(msg):
        pll.reason = msg
        pll.warnings.append(f"not locked: {msg}; the VCO free-runs at {fmt_freq(pll.freq, 10)}")
        pll.vtune = vco.v0 + (pll.freq - vco.f0) / vco.kv
        if lf is not None:
            lf.configure(None, True)
        _free(vco, pll)
        return pll

    sides = {}
    for port in ("ref", "fb"):
        try:
            sides[port] = trace_origin(circuit, (pd_name, port))
        except PLLError as e:
            return fail(str(e))
    fb = [p for p, (origin, _, _) in sides.items() if origin == name]
    if len(fb) != 1:
        return fail(f"neither input of {pd_name} comes from {name}: the feedback path is missing" if not fb
                    else f"both inputs of {pd_name} come from {name}: there is no reference")
    ref_port = "ref" if fb[0] == "fb" else "fb"
    origin, r_ref, _ = sides[ref_port]
    r_fb = sides[fb[0]][1]
    src = circuit.blocks[origin]
    if src.kind == "vco":
        try:
            _solve(circuit, origin, done, busy)
        except PLLError as e:
            return fail(str(e))
        ref_spec = src.tone
    else:
        if not src.tones:
            return fail(f"the reference {origin} emits nothing")
        ref_spec = max(src.tones, key=lambda t: t.power)
    pll.reference, pll.ref_tone, pll.f_ref = origin, ref_spec.name, ref_spec.freq
    pll.f_pd = ref_spec.freq * float(r_ref)
    pll.r, pll.n = float(1 / r_ref), float(1 / r_fb)
    pll.target = pll.f_pd * pll.n

    # the loop filter, for this loop
    current = pd.mode == "pfd"
    if lf is None:
        if current:
            return fail(f"a charge pump ({pd_name}) needs a loop filter between it and {name}")
    else:
        lf.configure(pll.loop_gain, current)
        if not lf.designed and lf.current != current:
            return fail(f"{lf.name} is a {'passive charge-pump' if lf.current else 'voltage-driven (r1)'} filter, but "
                        f"{pd_name} gives a {'current' if current else 'voltage'}" +
                        ("" if current else ": give it r1, or bw and a phase margin"))
        pll.zpk = lf.zpk
    pll.filter_text = _filter_text(lf)
    pll._margins()
    pll.ripple = pd.ripple(pll.f_pd)

    in_range = (vco.fmin is None or pll.target >= vco.fmin) and (vco.fmax is None or pll.target <= vco.fmax)
    if not in_range:
        pll.freq = vco.clamp(pll.target)
        edge = "top" if pll.target > pll.freq else "bottom"
        pll.reason = f"the loop wants {fmt_freq(pll.target, 10)}, outside the VCO's range"
        pll.warnings.append(f"not locked: {pll.reason}; it sits at the {edge} of it, {fmt_freq(pll.freq, 10)}")
    elif pll.bandwidth is None:
        pll.freq = pll.target
        pll.reason = "the loop gain never reaches one"
        pll.warnings.append(f"not locked: {pll.reason} (more detector gain, kvco or filter gain is needed)")
    elif pll.phase_margin <= 0:
        pll.freq = pll.target
        pll.reason = f"the loop is unstable (phase margin {pll.phase_margin:.0f}°)"
        pll.warnings.append(f"not locked: {pll.reason}")
    elif lf is None and abs(pll.target - vco.f0) > pd.gain * gain * vco.kv:
        pll.freq = vco.clamp(vco.f0)
        pll.reason = (f"a first-order loop holds only ±{fmt_freq(pd.gain * gain * vco.kv, 4)} around the "
                      f"free-running frequency, and {fmt_freq(pll.target, 10)} is further")
        pll.warnings.append(f"not locked: {pll.reason}")
    else:
        pll.freq, pll.locked = pll.target, True
        if pll.phase_margin < PM_WARN:
            pll.warnings.append(f"phase margin is only {pll.phase_margin:.0f}°: the loop rings, and its noise peaks "
                                f"near {fmt_freq(pll.bandwidth, 3)}")
        if pll.bandwidth > BW_LIMIT * pll.f_pd:
            pll.warnings.append(f"loop bandwidth {fmt_freq(pll.bandwidth, 3)} is over a tenth of the comparison "
                                f"frequency {fmt_freq(pll.f_pd, 4)}: a real loop samples once a cycle and is less "
                                "stable than this continuous model says")
    pll.vtune = vco.v0 + (pll.freq - vco.f0) / vco.kv
    vco.tone.freq = pll.freq
    vco.pll = pll
    profile = _loop_noise(pll, ref_spec.phase_noise, pd.pn_floor, vco.pn_free) if pll.locked else None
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


__all__ = ["PLL", "PLLError", "Transient", "resolve", "trace_origin", "trace_tune"]
