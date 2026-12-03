"""Frequency generation: VCO, phase detector, loop filter, divider, multiplier and comb generator.

Wired as reference -> phase detector -> loop filter -> VCO -> divider -> phase detector, they make a
phase-locked loop. hetsim.pll finds each loop before a solve, works out where it locks, its dynamics
and its noise, and sets the VCO there; these blocks then behave as ordinary RF blocks around that
operating point.

The tuning line (phase detector -> loop filter -> VCO `tune`) carries a wave like any other wire: its
voltage across the 50 ohm reference. A charge pump's current i appears as i * 50 ohm, and the loop
filter's gain is its transimpedance over 50 ohm, so what reaches the VCO is the tuning voltage. Only
the ripple travels there (reference feedthrough); the steady tuning voltage is the lock itself.

A tone's frequency scaled by a divider is a fraction of its symbol: VCO / 8 is 'VCO/8' (see
hetsim.spectrum).
"""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
from scipy.special import jv

from ..spectrum import Spectrum, vec_comb, vec_of, vec_scale
from ..units import parse_db, parse_freq, parse_si
from .base import Block, TwoPort, parse_corner, register
from .sources import ToneSpec, parse_phase_noise, tone_phase

Z0 = 50.0            # ohms: tuning-line waves are volts across this
FM_SIDEBANDS = 20    # at most this many sideband pairs per modulating tone (tone solvers)
OFF_DB = -400.0


def wave_volts(p_dbm: float) -> float:
    """Peak volts of a tone of p_dbm across Z0."""
    return math.sqrt(2 * Z0 * 10 ** ((p_dbm - 30) / 10))


def wave_dbm(v_peak: float) -> float:
    return 10 * math.log10(v_peak * v_peak / (2 * Z0)) + 30 if v_peak > 0 else -math.inf


def _whole(x, what: str, least: int = 1) -> int:
    if x is None or int(x) != x or x < least:
        raise ValueError(f"{what} must be a whole number of at least {least}, not {x!r}")
    return int(x)


# ---------------------------------------------------------------- VCO
@register("vco")
class VCO(Block):
    """Voltage-controlled oscillator: one tone whose frequency follows its `tune` port.

        f0             free-running frequency, at tuning voltage v0
        kvco           tuning gain in Hz per volt, e.g. 25MHz
        fmin, fmax     tuning range; a loop can't lock outside it
        power_dbm      output level
        v0             tuning voltage at f0 (only shifts the voltages reported)
        name           the tone's symbol in product labels (default: the block's name)
        harmonics_dbc  levels of 2f, 3f...
        phase_noise    free-running profile [[offset, dBc/Hz], ...], as for a source tone

    In a phase-locked loop (see hetsim.pll) the VCO sits where the loop puts it and its phase noise
    becomes the loop's: the reference's inside the loop bandwidth, its own outside. Left alone it
    free-runs at f0.

    A tone arriving at `tune` frequency-modulates the output: volts * kvco / its frequency is the
    modulation index, giving sidebands J_n(index). That is how reference ripple becomes reference
    spurs, and a source wired to `tune` makes an FM signal. In a locked loop the loop itself opposes
    slow modulation, by 1 / (1 + loop gain). In a loop that can't lock, the VCO is shown free-running,
    without the beat note that would pull it about; PLL.transient() shows that.
    """
    ports = ("tune", "out")
    default_in = "tune"
    default_out = "out"

    def __init__(self, f0, kvco="10MHz", fmin=None, fmax=None, power_dbm=0.0, v0=0.0, name=None,
                 harmonics_dbc=None, phase_noise=None, vswr=None):
        super().__init__(f0=f0, kvco=kvco, fmin=fmin, fmax=fmax, power_dbm=power_dbm, v0=v0, name=name,
                         harmonics_dbc=harmonics_dbc, phase_noise=phase_noise, vswr=vswr)
        self.f0 = parse_freq(f0)
        self.kv = parse_freq(kvco)
        if not self.f0 > 0 or not self.kv > 0:
            raise ValueError("a VCO needs f0 > 0 and kvco > 0 (Hz per volt)")
        self.fmin, self.fmax = parse_freq(fmin), parse_freq(fmax)
        if self.fmin is not None and self.fmax is not None and self.fmax <= self.fmin:
            raise ValueError("VCO tuning range: fmax must be above fmin")
        self.v0 = float(v0)
        self.harmonics_dbc = [parse_db(h) for h in (harmonics_dbc or [])]
        self.pn_free = parse_phase_noise(phase_noise)
        self.tone = ToneSpec(self.f0, parse_db(power_dbm), name, phase_noise=self.pn_free)
        self.specs = self.tones = [self.tone]
        self.pll = None       # hetsim.pll.PLL once a loop is found around this VCO
        self.hold = False     # keep the present frequency and ignore `tune` (phase-noise detuning)

    def bind(self, name):
        super().bind(name)
        if self.tone.name is None:
            self.tone.name = name

    def symbols(self):
        return [self.tone.name]

    def to_params(self):
        p = dict(self.params)
        if self.pn_free:
            p["phase_noise"] = [list(x) for x in self.pn_free]
        return p

    def clamp(self, f: float) -> float:
        """f kept inside the tuning range."""
        if self.fmin is not None:
            f = max(f, self.fmin)
        if self.fmax is not None:
            f = min(f, self.fmax)
        return f

    def vtune(self, f: float | None = None) -> float:
        """Tuning voltage for frequency f (default: where it sits now)."""
        return self.v0 + ((self.tone.freq if f is None else f) - self.f0) / self.kv

    @property
    def modulated(self) -> bool:
        """Whether the tuning line modulates the output: not while held, nor in a loop that hasn't locked,
        where the beat note would pull the VCO about in a way only a transient can follow."""
        return not self.hold and (self.pll is None or self.pll.locked)

    def fm_gain(self, f):
        """Phase deviation (rad, complex) per volt at `tune`, at modulating frequencies f: kvco / (j f),
        less what a locked loop takes back. In a loop the tones on the tuning line are taken to be the
        detector's own (its ripple, a fractional-N pattern): see PLL.line_gain."""
        f = np.asarray(f, float)
        with np.errstate(divide="ignore", invalid="ignore"):
            g = np.where(f > 0, self.kv / (1j * f), 0.0)
        if self.pll is not None and self.pll.locked:
            g = g * self.pll.line_gain(f).reshape(np.shape(f))
        return g

    def _emit(self, incident, ctx, phase0: float) -> Spectrum:
        t = self.tone
        s = Spectrum()
        mods = []
        if self.modulated:
            for m in incident["tune"]:
                beta = wave_volts(m.power_dbm) * abs(complex(self.fm_gain(m.freq)))
                if beta > 1e-12:
                    mods.append((m, beta))
        if any(beta > 2.0 for _, beta in mods):
            ctx.warn(f"modulation index {max(b for _, b in mods):.1f} at the tune port: the tone solver keeps "
                     f"{FM_SIDEBANDS} sideband pairs and no cross products; the time-domain solver has them all")
        floor = ctx.floor_dbm
        for k, dbc in [(1, 0.0)] + list(enumerate(self.harmonics_dbc, start=2)):
            p = t.power + dbc
            cv, cf = vec_of(t.name, k), k * t.freq
            j0 = 1.0
            for _, beta in mods:
                j0 *= abs(jv(0, k * beta))
            s.add(cv, cf, p + 20 * math.log10(max(j0, 1e-12)), phase=k * phase0)
            for m, beta in mods:
                others = j0 / max(abs(jv(0, k * beta)), 1e-12)     # the other tones' modulation takes from this one's too
                for n in range(1, min(int(k * beta) + 4, FM_SIDEBANDS) + 1):
                    a = abs(jv(n, k * beta)) * others
                    if a <= 0 or p + 20 * math.log10(a) < floor:
                        continue
                    lvl = p + 20 * math.log10(a)
                    # cos(wc t + b sin(wm t)): upper sidebands J_n, lower (-1)^n J_n
                    s.add(vec_comb(cv, 1, m.vec, n), cf + n * m.freq, lvl, phase=k * phase0 + n * (m.phase - math.pi / 2))
                    s.add(vec_comb(cv, 1, m.vec, -n), cf - n * m.freq, lvl, scale=cf,
                          phase=k * phase0 - n * (m.phase - math.pi / 2) + (math.pi if n % 2 else 0.0))
        return s

    def respond(self, incident, ctx):
        return {"out": self._emit(incident, ctx, 0.0)}

    def generate(self, incident, op, ctx):
        return {"out": self._emit(incident, ctx, tone_phase(ctx.seed, self.tone.name, None))}


# ---------------------------------------------------------------- phase detector
PD_MODES = ("pfd", "mixer")


@register("phase_detector")
class PhaseDetector(Block):
    """Compares the phase at `ref` with that at `fb` (the divided VCO) and drives the loop filter.

        mode: pfd    phase-frequency detector with a charge pump: a current of icp_ma per cycle of
                     error. It locks from any frequency offset.
              mixer  a multiplier: kd volts per radian around quadrature, a sine characteristic.
                     It only pulls in from nearby.
        icp_ma               charge-pump current (pfd)
        kd                   gain in volts per radian (mixer)
        leakage_na           (pfd) leakage current on the tuning line. The pump makes it up once per
                             reference cycle, and that ripple is the reference spur
        noise_floor_dbc_hz   the detector's phase-noise floor normalised to 1 Hz (a synthesiser chip's
                             'figure of merit', around -220). In the loop bandwidth the output has this
                             + 10 log(comparison frequency) + 20 log(N)
        flicker_corner       where the detector's 1/f noise meets that floor: below it the floor rises by
                             1 + corner / offset, 10 dB per decade (a chip's '1/f noise' figure)
        mismatch_pct         (pfd) how far the up pump's current is above the down pump's. It bends the
                             detector's characteristic at zero, which folds a fractional-N divider's
                             noise into spurs, and with on_time_ns makes a reference spur
        on_time_ns           (pfd) how long both pumps conduct every cycle: the anti-backlash pulse
        dead_zone_ps         (pfd) timing errors smaller than this make no pulse. Without something to
                             hold the error outside it (leakage, a fractional divider, noise) the
                             loop has no gain
        compliance_v         (pfd) [low, high]: the pump's output voltage range. A loop that needs a
                             tuning voltage outside it can't lock, and the VCO sits where the pump runs out
        headroom_v           (pfd) inside each end of the compliance range, the pump that drives towards
                             that end loses its current, linearly to none at the end: the up pump near the
                             top, the down pump near the bottom. 0 (the default) is a hard edge
        sensitivity_dbm      the weakest input it counts edges from. In the lock transient, a filter in the
                             feedback path (an offset loop's IF filter) that takes the signal below it
                             leaves the detector with no feedback: a phase-frequency detector then drives
                             as hard as it can towards a faster feedback, a mixer type not at all
        mismatch_pct may also be a table [[volts, percent], ...] against the pump's output voltage, as a
        data sheet plots it; it is interpolated, and held flat past its ends.

    At `out`: for pfd, the ripple at the comparison frequency and its harmonics (leakage, and mismatch
    over the on time), and below it the lines a fractional-N divider makes (see hetsim.fracn); for
    mixer, the sum frequency at kd volts, and the beat note while the loop is out of lock.
    """
    ports = ("ref", "fb", "out")
    default_in = "ref"
    default_out = "out"
    ripple_harmonics = 3

    def __init__(self, mode="pfd", icp_ma=1.0, kd=0.5, leakage_na=None, noise_floor_dbc_hz=None, mismatch_pct=None,
                 on_time_ns=None, dead_zone_ps=None, compliance_v=None, headroom_v=None, sensitivity_dbm=None,
                 flicker_corner=None, vswr=None):
        super().__init__(mode=mode, icp_ma=icp_ma, kd=kd, leakage_na=leakage_na,
                         noise_floor_dbc_hz=noise_floor_dbc_hz, mismatch_pct=mismatch_pct, on_time_ns=on_time_ns,
                         dead_zone_ps=dead_zone_ps, compliance_v=compliance_v, headroom_v=headroom_v,
                         sensitivity_dbm=sensitivity_dbm, flicker_corner=flicker_corner, vswr=vswr)
        if mode not in PD_MODES:
            raise ValueError(f"phase detector mode must be one of {PD_MODES}, not {mode!r}")
        self.mode = mode
        self.icp = float(icp_ma) * 1e-3
        self.kd_v = float(kd)
        if self.icp <= 0 or self.kd_v <= 0:
            raise ValueError("icp_ma and kd must be positive")
        self.leak = float(leakage_na) * 1e-9 if leakage_na is not None else 0.0
        self.pn_floor = parse_db(noise_floor_dbc_hz) if noise_floor_dbc_hz is not None else None
        self.pn_corner = parse_corner(flicker_corner)
        self.mismatch_table = None
        if isinstance(mismatch_pct, (list, tuple)):
            pts = sorted((float(parse_si(v)), float(m) / 100) for v, m in mismatch_pct)
            if not pts:
                raise ValueError("mismatch_pct as a table needs at least one [volts, percent] point")
            self.mismatch_table = (np.array([v for v, _ in pts]), np.array([m for _, m in pts]))
            mismatch_pct = 100 * float(np.interp(np.mean(self.mismatch_table[0]), *self.mismatch_table))
        self.mismatch = float(mismatch_pct) / 100 if mismatch_pct is not None else 0.0
        self.compliance = None
        if compliance_v is not None:
            lo, hi = (float(parse_si(v)) for v in compliance_v)
            if not hi > lo:
                raise ValueError(f"compliance_v must be [low, high] volts with high above low, not {compliance_v!r}")
            self.compliance = (lo, hi)
        self.headroom = float(parse_si(headroom_v)) if headroom_v is not None else 0.0
        self.sensitivity = parse_db(sensitivity_dbm) if sensitivity_dbm is not None else None
        if self.headroom < 0 or (self.compliance and 2 * self.headroom > self.compliance[1] - self.compliance[0]):
            raise ValueError("headroom_v can't be negative, or more than half the compliance range")
        self.on_time = float(on_time_ns) * 1e-9 if on_time_ns is not None else 0.0
        self.dead_zone = float(dead_zone_ps) * 1e-12 if dead_zone_ps is not None else 0.0
        if self.mismatch_table is not None and np.any(np.abs(self.mismatch_table[1]) >= 2):
            raise ValueError("mismatch_pct must be under 200")
        if abs(self.mismatch) >= 2 or self.on_time < 0 or self.dead_zone < 0:
            raise ValueError("mismatch_pct must be under 200, and on_time_ns and dead_zone_ps can't be negative")
        self.drive = []       # [(fraction of the comparison frequency, peak amps)]: set by hetsim.pll for a locked loop
        self.grid_lines = []  # ...their frequencies, where few enough to put on the time-domain grid

    @property
    def real(self) -> bool:
        """Whether the pump is anything but ideal: mismatched, with a dead zone or an on time."""
        return self.mode == "pfd" and bool(self.mismatch or self.dead_zone or self.on_time)

    def pump_at(self, v: float | None) -> tuple[float, float, float, float]:
        """The charge pump with v volts on its output: (mean current A, mismatch, up pump's share of its
        current, down pump's share). Without a compliance range or a mismatch table it is the same everywhere."""
        m = self.mismatch if self.mismatch_table is None or v is None else float(np.interp(v, *self.mismatch_table))
        su = sd = 1.0
        if self.compliance is not None and v is not None:
            lo, hi = self.compliance
            if self.headroom > 0:
                su = min(max((hi - v) / self.headroom, 0.0), 1.0)
                sd = min(max((v - lo) / self.headroom, 0.0), 1.0)
            else:
                su, sd = float(v < hi), float(v > lo)
        up, dn = self.icp * (1 + m / 2) * su, self.icp * (1 - m / 2) * sd
        mean = (up + dn) / 2
        return mean, ((up - dn) / mean if mean > 0 else 0.0), su, sd

    @property
    def varies(self) -> bool:
        """Whether the pump changes with its output voltage."""
        return self.mode == "pfd" and (self.compliance is not None or self.mismatch_table is not None)

    @property
    def gain(self) -> float:
        """Detector gain: amps per radian (pfd) or volts per radian (mixer)."""
        return self.icp / (2 * math.pi) if self.mode == "pfd" else self.kd_v

    def ripple(self, f_pd: float, icp: float | None = None, mismatch: float | None = None) -> list[tuple[float, float]]:
        """What a locked detector puts on the tuning line besides DC: [(frequency, peak amps or volts)].
        icp and mismatch are the pump where it sits, if not its nominal ones."""
        if self.mode != "pfd":
            return [(2 * f_pd, self.kd_v)]
        icp = self.icp if icp is None else icp
        mismatch = self.mismatch if mismatch is None else mismatch
        # The pump makes up the leakage with a narrow pulse each cycle: every harmonic has twice the mean.
        # Mismatch over the on time puts in a charge the loop cancels with an opposite pulse right beside it:
        # a doublet, whose harmonic k is 2 pi k * mismatch * icp * (on time * f_pd)^2, in quadrature with the first
        doublet = 2 * math.pi * abs(mismatch) * icp * (self.on_time * f_pd) ** 2
        out = [(k * f_pd, math.hypot(2 * self.leak, k * doublet)) for k in range(1, self.ripple_harmonics + 1)]
        return [(f, a) for f, a in out if a > 0]

    def respond(self, incident, ctx):
        out = Spectrum()
        r, f = incident["ref"].strongest(1), incident["fb"].strongest(1)
        if self.mode == "pfd":
            if r:
                for k, (fk, a) in enumerate(self.ripple(r[0].freq), start=1):
                    out.add(vec_comb(r[0].vec, round(fk / r[0].freq), (), 0), fk, wave_dbm(a * Z0), phase=k * r[0].phase)
                for part, a in self.drive:       # a fractional-N divider's lines, below the comparison frequency
                    out.add(vec_scale(r[0].vec, part), r[0].freq * float(part), wave_dbm(a * Z0))
        elif r and f:
            r, f = r[0], f[0]
            p = wave_dbm(self.kd_v)
            out.add(vec_comb(r.vec, 1, f.vec, 1), r.freq + f.freq, p, phase=r.phase + f.phase)
            out.add(vec_comb(r.vec, 1, f.vec, -1), r.freq - f.freq, p, scale=r.freq, phase=r.phase - f.phase)
        return {"out": out}

    def generate(self, incident, op, ctx):
        return self.respond(incident, ctx)


# ---------------------------------------------------------------- loop filter
COMPONENTS = ("c1", "r2", "c2", "r3", "c3", "r4", "c4")
_NEEDS = {1: ("r2", "c2"), 2: ("c1", "r2", "c2"), 3: ("c1", "r2", "c2", "r3", "c3"),
          4: ("c1", "r2", "c2", "r3", "c3", "r4", "c4")}


def design_time_constants(order: int, phase_margin_deg: float, pole_ratio: float = 1.0) -> tuple[float, list[float]]:
    """Zero and pole time constants, times the crossover (rad/s), of k (1 + s T2) / (s prod(1 + s Ti))
    that give `phase_margin_deg` at the crossover and put the phase peak there. Returns (wc T2, [wc Ti])."""
    from scipy.optimize import brentq
    pm = math.radians(phase_margin_deg)
    m = order - 1
    if m == 0:
        return math.tan(pm), []
    ratios = [pole_ratio ** i for i in range(m)]

    def lag(x):
        return sum(math.atan(r * x) for r in ratios)

    top = brentq(lambda x: pm + lag(x) - (math.pi / 2 - 1e-9), 0.0, 1e9)   # where no zero could restore the margin

    def peak(x):   # derivative of the phase at the crossover: zero's lead against the poles' lag
        x2 = math.tan(pm + lag(x))
        return x2 / (1 + x2 * x2) - sum(r * x / (1 + (r * x) ** 2) for r in ratios)

    x1 = brentq(peak, top * 1e-9, top * (1 - 1e-12))
    return math.tan(pm + lag(x1)), [r * x1 for r in ratios]


def ladder_zpk(order: int, c: dict) -> tuple[np.ndarray, np.ndarray, float]:
    """Zeros, poles (rad/s) and gain of the passive charge-pump filter's transimpedance V(out) / I(in):
    C1 across the input, R2 + C2 in series across it, then R3-C3 and R4-C4 lowpass sections."""
    w0 = 1.0 / (c["r2"] * c["c2"])          # work in p = s / w0 so the coefficients stay near one
    P = np.poly1d
    d1 = P([1.0, 1.0])                                        # 1 + s R2 C2
    n1 = P([c["c2"] * w0, 0.0])                               # s C2
    if order >= 2:
        n1 = n1 + P([c["c1"] * w0, 0.0]) * d1                 # + s C1 (1 + s R2 C2)
    a, b, cc, d = d1, P([0.0]), n1, d1                        # ABCD of the shunt branch, times d1
    for r, cap in (("r3", "c3"), ("r4", "c4"))[:max(order - 2, 0)]:
        z, y = P([c[r]]), P([c[cap] * w0, 0.0])
        b, d = a * z + b, cc * z + d                          # series R: [[1, R], [0, 1]]
        a, cc = a + b * y, cc + d * y                         # shunt C:  [[1, 0], [sC, 1]]
    den = cc                                                  # V(out) / I(in) = d1 / C
    poles = np.roots(den.coeffs) * w0
    poles[np.argmin(np.abs(poles))] = 0.0                     # the integrator, exactly
    lead = den.coeffs[0]
    k = (1.0 / lead) * w0 ** (len(den.coeffs) - 2)            # d1's leading coefficient is 1
    return np.array([-w0]), poles, float(k)


def ladder_state_space(order: int, c: dict):
    """The passive charge-pump filter as a state-space model with its capacitor voltages as the states, driven
    by the pump's current: (A, B, C_out, D_out, C_in, D_in), where the C and D rows give the output voltage and
    the voltage on the pump's own node, which is what its compliance limits."""
    caps = ["c2"] + (["c1"] if order >= 2 else []) + [k for k in ("c3", "c4")[:max(order - 2, 0)]]
    ix = {k: i for i, k in enumerate(caps)}
    n = len(caps)
    a, b = np.zeros((n, n)), np.zeros(n)
    c_in, d_in = np.zeros(n), 0.0
    if order == 1:                    # the pump's node is C2 plus R2 times its current, and that is the output
        b[ix["c2"]] = 1.0 / c["c2"]
        c_in[ix["c2"]], d_in = 1.0, c["r2"]
        return a, b, c_in.copy(), d_in, c_in, d_in

    def flow(x, y, r):                # a resistor r from capacitor x's node to capacitor y's
        i, j = ix[x], ix[y]
        a[i, i] -= 1 / (r * c[x])
        a[i, j] += 1 / (r * c[x])
        a[j, j] -= 1 / (r * c[y])
        a[j, i] += 1 / (r * c[y])
    b[ix["c1"]] = 1.0 / c["c1"]
    flow("c1", "c2", c["r2"])
    if order >= 3:
        flow("c1", "c3", c["r3"])
    if order >= 4:
        flow("c3", "c4", c["r4"])
    c_in[ix["c1"]] = 1.0
    c_out = np.zeros(n)
    c_out[ix[{2: "c1", 3: "c3", 4: "c4"}[order]]] = 1.0
    return a, b, c_out, 0.0, c_in, 0.0


def passive_network(order: int, k: float, t2: float, poles: list[float]) -> dict | None:
    """The passive charge-pump filter with the transimpedance k (1 + s T2) / (s prod(1 + s Ti)): C1 across the
    input, R2 + C2 across it, then the R3-C3 and R4-C4 sections. None when there isn't one.

    Orders 1 and 2 have one answer. Orders 3 and 4 have a family of them, one and two parameters wide, and the
    one given has the largest last capacitor, the one the VCO's own input capacitance adds to. A network of
    resistors and capacitors can't put two poles on the same frequency: as the poles close up the last sections
    turn into megohms and femtofarads, and equal poles have no network at all."""
    q0 = 1.0 / k                                             # the total capacitance
    ts = sorted(poles, reverse=True)
    if order == 1:                                           # k T2 (s + 1/T2) / s = R2 + 1 / (s C2)
        return {"r2": k * t2, "c2": q0}
    if order == 2:                                           # (1 + s T2) / (s Ctot (1 + s T1))
        c1 = q0 * ts[0] / t2
        return {"c1": c1, "r2": t2 / (q0 - c1), "c2": q0 - c1} if c1 < q0 else None
    if min(ts) <= 0 or max(a / b for a, b in zip(ts, ts[1:])) < 1 + 1e-9:
        return None
    if order == 3:
        # the denominator s (A0 + A1 s + A2 s^2); the root of dC3/dC1 = 0 gives the largest C3
        a1, a2 = q0 * (ts[0] + ts[1]), q0 * ts[0] * ts[1]
        disc = 1 + (t2 / a2) * (t2 * q0 - a1)
        if disc < 0:
            return None
        c1 = (a2 / t2 ** 2) * (1 + math.sqrt(disc))
        c3 = (-t2 ** 2 * c1 ** 2 + t2 * a1 * c1 - a2 * q0) / (t2 ** 2 * c1 - a2)
        c2 = q0 - c1 - c3
        out = {"c1": c1, "r2": t2 / c2, "c2": c2, "r3": a2 / (c1 * c3 * t2), "c3": c3}
        return out if all(v > 0 and math.isfinite(v) for v in out.values()) else None
    # order 4. With g0 = C3 + C4 and a2 = R3 C3 R4 C4 chosen, the rest follows in closed form: the denominator
    #   s Q(s),  Q = (C1 + C2 + C1 T2 s)(1 + a1 s + a2 s^2) + (g0 + g1 s)(1 + T2 s),  a1 = R3 g0 + R4 C4,  g1 = C3 R4 C4
    # matched to q0 (1 + s T1)(1 + s T3)(1 + s T4), is linear in a1 and g1. The two are then searched for the
    # largest C4 among the networks whose every part is positive.
    q1 = q0 * (ts[0] + ts[1] + ts[2])
    q2 = q0 * (ts[0] * ts[1] + ts[0] * ts[2] + ts[1] * ts[2])
    q3 = q0 * ts[0] * ts[1] * ts[2]

    def family(g0, a2):
        with np.errstate(all="ignore"):
            c1 = q3 / (t2 * a2)
            tot = q0 - g0
            b1, b2 = q1 - c1 * t2 - g0 * t2, q2 - tot * a2
            det = (tot - c1) * t2
            a1, g1 = (b1 * t2 - b2) / det, (tot * b2 - c1 * t2 * b1) / det
            r3 = a2 / g1
            tau4 = a1 - r3 * g0
            c3 = g1 / tau4
            c4 = g0 - c3
            c2 = tot - c1
            parts = {"c1": c1, "r2": t2 / c2, "c2": c2, "r3": r3, "c3": c3, "r4": tau4 / c4, "c4": c4}
            good = np.all([np.isfinite(v) & (v > 0) for v in np.broadcast_arrays(*parts.values())], axis=0)
        return parts, good

    lo_g, hi_g, lo_a, hi_a = math.log(q0 * 1e-9), math.log(q0), math.log(ts[1] * ts[2] * 1e-6), math.log(ts[0] ** 2 * 1e3)
    best = None
    for _ in range(6):                                       # a coarse search, then closer in around the best
        g = np.exp(np.linspace(lo_g, hi_g, 121))[:, None]
        a = np.exp(np.linspace(lo_a, hi_a, 121))[None, :]
        parts, good = family(g, a)
        if not good.any():
            break
        score = np.where(good, np.broadcast_to(parts["c4"], good.shape), -1.0)
        i, j = np.unravel_index(int(np.argmax(score)), score.shape)
        best = {name: float(np.broadcast_to(v, good.shape)[i, j]) for name, v in parts.items()}
        dg, da = (hi_g - lo_g) / 12, (hi_a - lo_a) / 12
        lo_g, hi_g = math.log(g[i, 0]) - dg, min(math.log(g[i, 0]) + dg, math.log(q0))
        lo_a, hi_a = math.log(a[0, j]) - da, math.log(a[0, j]) + da
    return best


K_BOLTZMANN = 1.380649e-23
T0_KELVIN = 290.0


@register("loop_filter")
class LoopFilter(TwoPort):
    """A PLL's loop filter: an integrator, a zero for stability, and `order` - 1 further poles.

        H(s) = k (1 + s T2) / (s (1 + s T1) (1 + s T3) (1 + s T4))        order 1, 2, 3 or 4

    Give it either way:

        bw, phase_margin_deg   the loop it should make: the open-loop bandwidth (unity-gain frequency)
                               and phase margin. The filter is designed for the loop it sits in, with
                               the phase peak at the crossover, and follows when the loop's gain
                               changes (another divide ratio, pump current or kvco). With a detector
                               that compares once a cycle the loop is the sampled one, so the
                               bandwidth and margin asked for are what that loop has.
                               pole_ratio spaces the extra poles of orders 3 and 4: T3 = pole_ratio * T1
                               (default 0.3). Behind a charge pump the filter has a passive network,
                               which components() gives; equal poles (pole_ratio 1) have none.
        c1, r2, c2, r3, c3, r4, c4   a real passive charge-pump filter: C1 across the input, R2 + C2
                               across it, then the R3-C3 and R4-C4 sections ('4.7nF', '1.2k'). Order 1
                               is R2 + C2 alone. The bandwidth and margin are then whatever these give.
                               With r1 it is an active filter driven by a voltage: H(s) / r1.

    A charge pump drives it with a current, so H is a transimpedance; a mixer-type detector drives it
    with a voltage.

    Its resistors' thermal noise goes onto the tuning line and from there to the VCO, as the loop's 'filter'
    noise, wherever the network is known: components given, or a designed filter behind a charge pump.
    resistor_noise: false leaves it out.
    """
    td_linear = True

    def __init__(self, order=2, bw=None, phase_margin_deg=50.0, pole_ratio=0.3, c1=None, r2=None, c2=None,
                 r3=None, c3=None, r4=None, c4=None, r1=None, resistor_noise=True, vswr=None):
        super().__init__(order=order, bw=bw, phase_margin_deg=phase_margin_deg, pole_ratio=pole_ratio, c1=c1, r2=r2,
                         c2=c2, r3=r3, c3=c3, r4=r4, c4=c4, r1=r1, resistor_noise=resistor_noise, vswr=vswr)
        self.resistor_noise = bool(resistor_noise)
        self.order = _whole(order, "loop filter order")
        if self.order > 4:
            raise ValueError("loop filter order is 1 to 4")
        self.bw = parse_freq(bw)
        self.pm = float(phase_margin_deg)
        self.pole_ratio = float(pole_ratio)
        if self.bw is not None and not self.bw > 0:
            raise ValueError("loop bandwidth must be positive")
        if not 0 < self.pm < 90:
            raise ValueError("phase margin must be between 0 and 90 degrees")
        if not 0 < self.pole_ratio <= 1:
            raise ValueError("pole_ratio must be above 0 and at most 1")
        raw = {"c1": c1, "r2": r2, "c2": c2, "r3": r3, "c3": c3, "r4": r4, "c4": c4}
        self.parts = {k: parse_si(v) for k, v in raw.items() if v is not None}
        self.r1 = parse_si(r1)
        if any(v <= 0 for v in self.parts.values()) or (self.r1 is not None and self.r1 <= 0):
            raise ValueError("component values must be positive")
        self.designed = self.bw is not None      # from bw and phase margin, for the loop it is in
        if self.designed:
            self.zpk, self.current = None, True  # set by configure()
        else:
            missing = [k for k in _NEEDS[self.order] if k not in self.parts]
            if missing:
                raise ValueError(f"an order {self.order} loop filter needs bw (to be designed), or the components "
                                 f"{', '.join(_NEEDS[self.order])}; missing {', '.join(missing)}")
            z, p, k = ladder_zpk(self.order, self.parts)
            self.zpk = (z, p, k / self.r1 if self.r1 else k)
            self.current = self.r1 is None       # driven by a current: H is a transimpedance
        self.signature = None

    def configure(self, loop_gain: float | None, current: bool, bw: float | None = None, pm: float | None = None) -> None:
        """Design for the loop: loop_gain is K in L(s) = K H(s) / s (detector gain x 2 pi kvco / N).
        None undoes it (the filter isn't in a loop). bw and pm stand in for the filter's own when the loop
        needs L aimed a little off them to land on them (a detector that samples; see hetsim.pll)."""
        if not self.designed:
            return
        if loop_gain is None:
            self.zpk = None
        else:
            wc = 2 * math.pi * (self.bw if bw is None else bw)
            x2, xs = design_time_constants(self.order, self.pm if pm is None else pm, self.pole_ratio)
            mag = math.hypot(1.0, x2) / math.prod(math.hypot(1.0, x) for x in xs)   # |H| k^-1 wc at the crossover
            k = wc * wc / (loop_gain * mag)
            # k (1 + s T2) / (s prod(1 + s Ti))  ->  zpk gain k T2 / prod(Ti)
            self.zpk = (np.array([-wc / x2]), np.array([0.0] + [-wc / x for x in xs]),
                        k * (x2 / wc) / math.prod(x / wc for x in xs))
            self.current = current
        self.signature = None

    def sig(self):
        """Identifies the present response (for caches)."""
        if self.signature is None and self.zpk is not None:
            z, p, k = self.zpk
            self.signature = (tuple(z), tuple(p), k, self.current)
        return self.signature

    def response(self, f):
        """H(j 2 pi f): ohms when driven by a current, volts per volt otherwise. Zero at DC, where the
        integrator has no finite answer: the steady tuning voltage is the loop's lock, found separately."""
        f = np.atleast_1d(np.asarray(f, float))
        if self.zpk is None:
            return np.zeros(f.shape, complex)
        z, p, k = self.zpk
        s = 2j * math.pi * np.where(f > 0, f, 1.0)
        h = np.full(f.shape, k, complex)
        for zi in z:
            h = h * (s - zi)
        for pi in p:
            h = h / (s - pi)
        return np.where(f > 0, h, 0.0)

    def time_constants(self) -> tuple[float | None, list[float]]:
        """(T2 of the zero, [T of each pole besides the integrator]) in seconds."""
        if self.zpk is None:
            return None, []
        z, p, _ = self.zpk
        return (-1.0 / z[0].real if len(z) else None), sorted((-1.0 / x.real for x in p if abs(x) > 0), reverse=True)

    def components(self) -> dict:
        """Component values: as given, or for a designed filter driven by a charge pump, the passive network
        that realises it (see passive_network). Empty when there is none: a designed filter driven by a
        voltage, whose active network depends on a resistor of the designer's choosing, or one with equal
        poles."""
        if not self.designed:
            return {**self.parts, **({"r1": self.r1} if self.r1 else {})}
        if self.zpk is None or not self.current:
            return {}
        key = self.sig()
        if getattr(self, "_network_key", None) != key:
            t2, poles = self.time_constants()
            # zpk gain k T2 / prod(Ti)  ->  k
            self._network = passive_network(self.order, self.zpk[2] * math.prod(poles or [1.0]) / t2, t2, poles) or {}
            self._network_key = key
        return dict(self._network)

    def output_impedance(self, f):
        """Impedance looking back into the filter's output with its input open, as a charge pump leaves it; None
        when the network isn't known."""
        c = self.components() if self.designed else self.parts
        if not c or "r2" not in c or "c2" not in c:
            return None
        s = 2j * math.pi * np.atleast_1d(np.asarray(f, float))
        z = c["r2"] + 1.0 / (s * c["c2"])
        if self.order >= 2:
            z = 1.0 / (s * c["c1"] + 1.0 / z)
        for r, cap in (("r3", "c3"), ("r4", "c4"))[:max(self.order - 2, 0)]:
            z = 1.0 / (s * c[cap] + 1.0 / (c[r] + z))
        return z

    def noise_voltage(self, f):
        """Thermal noise of the filter's resistors at its output, V^2/Hz, at 290 K: 4 k T times the real part of
        the output impedance, which is all of them at once, each through the network to the output. An active
        filter's input resistor r1 adds its noise current through the filter. None when the network isn't
        known or resistor_noise is off."""
        if not self.resistor_noise:
            return None
        z = self.output_impedance(f)
        if z is None:
            return None
        sv = 4 * K_BOLTZMANN * T0_KELVIN * z.real
        if self.r1:
            sv = sv + 4 * K_BOLTZMANN * T0_KELVIN * self.r1 * np.abs(self.response(f)) ** 2
        return sv

    def s21_c(self, f):
        return self.response(f) / (Z0 if self.current else 1.0)

    def s21_db(self, f):
        with np.errstate(divide="ignore"):
            return np.maximum(20 * np.log10(np.abs(self.s21_c(f))), OFF_DB)

    def s12_c(self, f):
        return np.zeros(np.shape(np.atleast_1d(f)), complex)

    def s12_db(self, f):
        return np.full(np.shape(np.atleast_1d(f)), OFF_DB)

    def linear_c(self, port, f, op):
        return [("in", self.s21_c(f))] if port == "out" else []

    def transfers(self, port, f, op):
        return []          # a tuning line: not a path for RF noise or match

    def respond(self, incident, ctx):
        self.generate(incident, None, ctx)
        if self.zpk is None:
            return {}
        return {"out": incident["in"].shaped(self.s21_db)}

    def generate(self, incident, op, ctx):
        """Nothing: the filter is linear (linear_c). Only its warning, when it has no network to pass a signal."""
        if self.zpk is None and len(incident["in"]):
            ctx.warn("this loop filter is given by bw and phase margin, which only mean something inside a "
                     "phase-locked loop; here it passes nothing. Give it components (c1, r2, c2...) to use it alone")
        return {}


# ---------------------------------------------------------------- divider, multiplier, comb
def phase_scaled(inp: Spectrum, ratio, lines, side_lines, ctx) -> tuple[Spectrum, object]:
    """Output of a block that scales the phase of its input's strongest tone (the carrier) by `ratio`.

    lines: [(k, dBm)], the output at k * ratio * carrier. Other input tones within half the carrier
    frequency of it are taken as modulation of it. Only the phase modulation survives (these blocks
    limit), so a pair of sidebands counts in full and a lone one by half, split between both sides:
    the phase part of a single-sideband spur. They stay at the same offset around each line k in
    side_lines, scaled by k * ratio (20 log of it in dB). Returns (spectrum, carrier or None).
    """
    out = Spectrum()
    top = inp.strongest(1)
    if not top:
        return out, None
    c = top[0]
    ratio = Fraction(ratio)
    base = vec_scale(c.vec, ratio)
    f1 = c.freq * float(ratio)
    sides = {}     # offset vector -> (offset Hz, amplitude against the carrier, phase against it)
    if side_lines:
        for t in inp:
            if t.vec != c.vec and abs(t.freq - c.freq) < c.freq / 2 and t.power_dbm > c.power_dbm - ctx.im_window_db:
                sides[vec_comb(t.vec, 1, c.vec, -1)] = (t.freq - c.freq, 10 ** ((t.power_dbm - c.power_dbm) / 20),
                                                        t.phase - c.phase)
    for k, lvl in lines:
        if lvl == -math.inf or lvl < ctx.floor_dbm:
            continue
        cv = vec_comb(base, k, (), 0)
        ph = k * float(ratio) * c.phase
        out.add(cv, k * f1, lvl, phase=ph)
        if k not in side_lines:
            continue
        up = k * float(ratio)
        for off, (df, a, dph) in sides.items():
            mirror = sides.get(vec_comb(off, -1, (), 0))
            pm = up * (a + (mirror[1] if mirror else 0.0)) / 2
            p = lvl + 20 * math.log10(pm)
            if p < ctx.floor_dbm:
                continue
            out.add(vec_comb(cv, 1, off, 1), k * f1 + df, p, phase=ph + dph)
            if mirror is None:      # the other half of a lone sideband's phase modulation
                out.add(vec_comb(cv, 1, off, -1), k * f1 - df, p, scale=k * f1, phase=ph - dph + math.pi)
    return out, c


class _PhaseScaler(Block):
    """Shared by the divider, multiplier and comb: everything at `out` is made from the input's carrier."""
    ports = ("in", "out")
    default_in = "in"
    default_out = "out"
    f_out: float | None = None     # the output's fundamental at the last solve, for the time-domain grid

    def lines(self, carrier_dbm: float) -> list[tuple[int, float]]:
        raise NotImplementedError

    ratio = Fraction(1)
    side_ks: tuple = ()

    def respond(self, incident, ctx):
        top = incident["in"].strongest(1)
        if not top:
            self.f_out = None
            return {}
        out, c = phase_scaled(incident["in"], self.ratio, self.lines(top[0].power_dbm), self.side_ks, ctx)
        self.f_out = c.freq * float(self.ratio)
        return {"out": out}

    def generate(self, incident, op, ctx):
        return self.respond(incident, ctx)


def square_harmonic_db(k: int, duty: float) -> float:
    """Level of harmonic k of a rectangular wave against its fundamental: sin(pi k d) / (k sin(pi d))."""
    a = abs(math.sin(math.pi * k * duty)) / (k * math.sin(math.pi * duty))
    return 20 * math.log10(a) if a > 1e-9 else -math.inf


@register("divider")
class Divider(_PhaseScaler):
    """Clock divider (prescaler, counter): the strongest tone at `in` comes out at 1/n of its frequency.

        n              divide ratio. A fraction (100.25) is a fractional-N divider's average
        sd_order       the sigma-delta modulator that makes the fraction: 1 for a plain accumulator,
                       2 or 3 for MASH 1-1 and 1-1-1. In a loop this gives the divider its spurs and
                       noise (see hetsim.fracn). Without it the fraction is ideal: the average alone
        modulus        the accumulators' size (default: the fraction's own denominator)
        seed           what the accumulators hold at the start: one number for the first, or a list, one
                       for each. With a modulus larger than the fraction needs, an odd seed in the first
                       makes the pattern longer, and its spurs weaker and closer together
        dither         true: a random least significant bit on the first accumulator's input each cycle,
                       zero on average. The pattern no longer repeats, and its spurs become noise
        power_dbm      output level of the fundamental
        duty           duty cycle of the output: 0.5 has odd harmonics only
        max_harmonic   highest output harmonic generated; 1 gives a sine
        floor_dbc_hz   the divider's own phase noise at its output, flat, dBc/Hz (-150 to -165 is usual).
                       Counted where the divider is in a loop's reference or feedback path, as the
                       loop's 'divider' noise; unset, the divider adds none
        flicker_corner where the divider's 1/f noise meets that floor: below it the floor rises by
                       1 + corner / offset

    The output is labelled as a fraction of the input: VCO through a divide-by-8 is 'VCO/8'. Other
    tones near the clock are its phase-modulation sidebands and are divided with it: they stay at the
    same offset, 20 log(n) lower.
    """

    def __init__(self, n=2, power_dbm=0.0, duty=0.5, max_harmonic=5, sd_order=None, modulus=None, seed=None,
                 dither=False, floor_dbc_hz=None, flicker_corner=None, vswr=None):
        super().__init__(n=n, power_dbm=power_dbm, duty=duty, max_harmonic=max_harmonic, sd_order=sd_order,
                         modulus=modulus, seed=seed, dither=dither, floor_dbc_hz=floor_dbc_hz,
                         flicker_corner=flicker_corner, vswr=vswr)
        self.floor = parse_db(floor_dbc_hz) if floor_dbc_hz is not None else None
        self.pn_corner = parse_corner(flicker_corner)
        try:
            self.n = Fraction(str(n)).limit_denominator(1 << 20)
        except (ValueError, ZeroDivisionError):
            raise ValueError(f"divide ratio {n!r} isn't a number") from None
        if self.n < 1:
            raise ValueError("divide ratio n must be at least 1")
        self.ratio = 1 / self.n
        self.power = parse_db(power_dbm)
        self.duty = float(duty)
        if not 0 < self.duty < 1:
            raise ValueError("duty must be between 0 and 1")
        self.max_harmonic = _whole(max_harmonic, "max_harmonic")
        self.side_ks = (1,)
        self.sd_order = _whole(sd_order, "sd_order") if sd_order is not None else None
        if self.sd_order is not None and self.sd_order > 3:
            raise ValueError("sd_order is 1, 2 or 3")
        self.modulus = _whole(modulus, "modulus", 2) if modulus is not None else None
        if self.modulus is not None and ((self.n % 1) * self.modulus).denominator != 1:
            raise ValueError(f"a modulus of {self.modulus} can't make the fraction {self.n % 1} of n = {n}")
        self.seed = tuple(int(x) for x in seed) if isinstance(seed, (list, tuple)) else (int(seed),) if seed else ()
        self.dither = bool(dither)
        if self.seed or self.dither:
            if self.sd_order is None:
                raise ValueError("seed and dither need a modulator: give sd_order")
            m = self.modulus or (self.n % 1).denominator
            if len(self.seed) > self.sd_order or any(not 0 <= x < m for x in self.seed):
                raise ValueError(f"seed must be up to {self.sd_order} whole number(s) from 0 to {m - 1}, not {seed!r}")

    def timing_error(self):
        """(error in input cycles of each output edge, whether the pattern repeats) from the modulator, or
        None for an integer ratio or an ideal fraction."""
        if self.sd_order is None or (self.n.denominator == 1 and not self.dither):
            return None
        from ..fracn import modulator_sequence
        key = (self.n, self.sd_order, self.modulus, self.seed, self.dither)
        if getattr(self, "_seq_key", None) != key:
            self._seq_key, self._seq = key, modulator_sequence(self.n % 1, self.sd_order, self.modulus,
                                                               list(self.seed) or 0, self.dither)
        return self._seq

    def lines(self, carrier_dbm):
        return [(k, self.power + square_harmonic_db(k, self.duty)) for k in range(1, self.max_harmonic + 1)]


@register("multiplier")
class Multiplier(_PhaseScaler):
    """Frequency multiplier: the strongest tone at `in` comes out at n times its frequency.

        n                   2 for a doubler, 3 for a tripler...
        conversion_loss_db  output at n*f against the input level
        power_dbm           a fixed (saturated) output level instead
        rejection_db        level of the other harmonics, 1 to 2n, below the wanted one. Without it
                            only n*f comes out

    Sidebands and phase noise on the input grow by 20 log(n), as its phase is multiplied.
    """

    def __init__(self, n=2, conversion_loss_db=0.0, power_dbm=None, rejection_db=None, vswr=None):
        super().__init__(n=n, conversion_loss_db=conversion_loss_db, power_dbm=power_dbm, rejection_db=rejection_db,
                         vswr=vswr)
        self.n = _whole(n, "multiplier n")
        self.ratio = Fraction(1)
        self.loss = parse_db(conversion_loss_db)
        self.power = parse_db(power_dbm) if power_dbm is not None else None
        self.rej = parse_db(rejection_db) if rejection_db is not None else None
        self.side_ks = (self.n,)

    def out_level(self, carrier_dbm: float) -> float:
        return self.power if self.power is not None else carrier_dbm - self.loss

    def lines(self, carrier_dbm):
        p = self.out_level(carrier_dbm)
        ks = range(1, 2 * self.n + 1) if self.rej is not None else (self.n,)
        return [(k, p if k == self.n else p - self.rej) for k in ks]


@register("comb")
class CombGenerator(_PhaseScaler):
    """Comb generator (step-recovery diode, pulse generator): every harmonic of the strongest input tone.

        max_harmonic     how many lines: 1 to max_harmonic times the input frequency
        power_dbm        level of the first line
        slope_db         each further line is this much lower than the one before
        pulse_width_ps   the pulse's width: the lines follow its sin(x)/x envelope, with the first null at
                         1 / width

    Follow it with a bandpass filter to pick a harmonic. Sidebands and phase noise on the input grow by
    20 log(k) on line k.
    """

    def __init__(self, max_harmonic=20, power_dbm=-20.0, slope_db=0.0, pulse_width_ps=None, vswr=None):
        super().__init__(max_harmonic=max_harmonic, power_dbm=power_dbm, slope_db=slope_db,
                         pulse_width_ps=pulse_width_ps, vswr=vswr)
        self.max_harmonic = _whole(max_harmonic, "max_harmonic")
        self.power = parse_db(power_dbm)
        self.slope = parse_db(slope_db)
        self.width = float(pulse_width_ps) * 1e-12 if pulse_width_ps is not None else None
        if self.width is not None and self.width <= 0:
            raise ValueError("pulse_width_ps must be positive")
        self.ratio = Fraction(1)
        self.side_ks = tuple(range(1, self.max_harmonic + 1))
        self._f_in = 0.0

    def envelope_db(self, k: int, f_in: float) -> float:
        """Line k against line 1."""
        db = -self.slope * (k - 1)
        if self.width:
            a = abs(np.sinc(k * f_in * self.width) / np.sinc(f_in * self.width))
            db += 20 * math.log10(a) if a > 1e-9 else -math.inf
        return db

    def lines(self, carrier_dbm):
        return [(k, self.power + self.envelope_db(k, self._f_in)) for k in range(1, self.max_harmonic + 1)]

    def respond(self, incident, ctx):
        top = incident["in"].strongest(1)
        self._f_in = top[0].freq if top else 0.0
        return super().respond(incident, ctx)
