"""Tones and spectra.

A tone's identity is its *mixing vector*: the integer combination of
fundamental source frequencies that produced it, e.g. {LO1: 1, RF: -1}. Its
frequency follows from that vector, so two different products that happen to
land on the same frequency stay separate (and labelled), while the same
product reached by two paths merges by power sum, or as phasors under coherent_mode().

A tone also carries its phase: the wave is cos(2*pi*f*t + phase). The power solver ignores it.
A spectrum from the coherent solver is `phased`: its phases are the waves' own, so combined() can add
different products on one frequency as phasors, as an analyser's bin or the time-domain solver does.

Signals are real, so frequencies are kept positive: a product computed as
negative is flipped (vector negated). Products at DC are dropped.

Coefficients are whole numbers. A frequency divider makes fractions of a symbol,
so the symbol itself carries the denominator: 'VCO/8' is one eighth of VCO, and
3 * 'VCO/8' reads '3*VCO/8'. vec_comb() keeps such symbols in lowest terms, so
8 * 'VCO/8' is 'VCO' again and the same product always has the same vector.
"""
from __future__ import annotations

import cmath
import math
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from fractions import Fraction
from typing import Callable, Iterable, Iterator

import numpy as np

from .units import dbm_to_mw, fmt_freq, mw_to_dbm

_COHERENT: ContextVar[bool] = ContextVar("hetsim_coherent", default=False)


@contextmanager
def coherent_mode():
    """Inside this, tones of one mixing vector merge as phasors rather than by power."""
    token = _COHERENT.set(True)
    try:
        yield
    finally:
        _COHERENT.reset(token)


def _merge(e: list, mw: float, phase: float) -> None:
    if _COHERENT.get():
        z = cmath.rect(math.sqrt(e[1]), e[2]) + cmath.rect(math.sqrt(mw), phase)
        e[1], e[2] = abs(z) ** 2, cmath.phase(z)
    else:
        e[1] += mw


Vec = tuple  # tuple of (symbol, int coefficient) pairs, sorted by symbol, no zeros


def vec(**coeffs: int) -> Vec:
    return tuple(sorted((k, int(v)) for k, v in coeffs.items() if v))


def vec_of(symbol: str, k: int = 1) -> Vec:
    return ((symbol, int(k)),) if k else ()


def vec_comb(a: Vec, ka: int, b: Vec, kb: int) -> Vec:
    """ka*a + kb*b."""
    d: dict[str, int] = {}
    for s, c in a:
        d[s] = d.get(s, 0) + ka * c
    for s, c in b:
        d[s] = d.get(s, 0) + kb * c
    for s in d:
        if "/" in s:
            d = _lowest_terms({s: Fraction(c) for s, c in d.items()})
            break
    return tuple(sorted((s, c) for s, c in d.items() if c))


def sym_split(symbol: str) -> tuple[str, int]:
    """'VCO/8' -> ('VCO', 8); a plain symbol -> (symbol, 1)."""
    base, sep, q = symbol.rpartition("/")
    return (base, int(q)) if sep and q.isdigit() and int(q) > 0 else (symbol, 1)


def _lowest_terms(d: dict) -> dict:
    """{symbol: Fraction} -> {symbol: int}, one entry per base symbol, the denominator in its name."""
    acc: dict[str, Fraction] = {}
    for s, c in d.items():
        base, q = sym_split(s)
        acc[base] = acc.get(base, 0) + Fraction(c) / q
    return {(base if fr.denominator == 1 else f"{base}/{fr.denominator}"): fr.numerator
            for base, fr in acc.items() if fr}


def vec_scale(a: Vec, ratio) -> Vec:
    """ratio * a for a whole or fractional ratio (a divider is 1/N): 'VCO' * 1/8 -> 'VCO/8'."""
    ratio = Fraction(ratio)
    d = _lowest_terms({s: c * ratio for s, c in a})
    return tuple(sorted(d.items()))


def vec_neg(a: Vec) -> Vec:
    return tuple((s, -c) for s, c in a)


def vec_order(a: Vec) -> int:
    return sum(abs(c) for _, c in a)


def vec_coeff(a: Vec, symbol: str) -> int:
    for s, c in a:
        if s == symbol:
            return c
    return 0


def vec_label(a: Vec) -> str:
    if not a:
        return "DC"
    terms = sorted(a, key=lambda t: (t[1] < 0, -abs(t[1]), t[0]))
    out = []
    for i, (s, c) in enumerate(terms):
        mag = abs(c)
        term = s if mag == 1 else f"{mag}*{s}"
        if i == 0:
            out.append(term if c > 0 else f"-{term}")
        else:
            out.append(f"{'+' if c > 0 else '-'} {term}")
    return " ".join(out)


def parse_label(label: str) -> Vec:
    """Inverse of vec_label for simple labels like 'LO1 - RF' or '2*LO - 3*RF'."""
    d: dict[str, int] = {}
    toks = label.replace("-", " - ").replace("+", " + ").split()
    sign = 1
    for t in toks:
        if t in "+-":
            sign = -1 if t == "-" else 1
            continue
        if "*" in t:
            k, s = t.split("*", 1)
            k = int(k)
        else:
            k, s = 1, t
        d[s] = d.get(s, 0) + sign * k
        sign = 1
    return tuple(sorted((s, c) for s, c in d.items() if c))


@dataclass(frozen=True)
class Tone:
    vec: Vec
    freq: float
    power_dbm: float
    phase: float = 0.0   # radians

    @property
    def label(self) -> str:
        return vec_label(self.vec)

    @property
    def order(self) -> int:
        return vec_order(self.vec)

    def __repr__(self) -> str:
        return f"Tone({self.label}, {fmt_freq(self.freq)}, {self.power_dbm:.2f} dBm)"


@dataclass(frozen=True)
class Line:
    """Everything on one frequency. power_dbm is what is there: the products added as phasors when the
    spectrum is phased, else in power. power_sum_dbm is their sum in power (the average over their relative
    phase), peak_dbm the most they could reach (all in phase)."""
    freq: float
    power_dbm: float
    power_sum_dbm: float
    peak_dbm: float
    tones: tuple            # the products, strongest first
    phased: bool

    @property
    def label(self) -> str:
        return " | ".join(t.label for t in self.tones)

    def __repr__(self) -> str:
        return f"Line({fmt_freq(self.freq)}, {self.power_dbm:.2f} dBm, {len(self.tones)} products)"


def canon(v: Vec, f: float, scale: float | None = None):
    """Make a product real-positive. Returns (vec, freq) or None for DC."""
    s = abs(scale) if scale else abs(f)
    if abs(f) <= 1e-9 * max(s, 1.0):
        return None
    if f < 0:
        return vec_neg(v), -f
    return v, f


class Spectrum:
    """A set of tones keyed by mixing vector. Power stored in mW internally."""

    __slots__ = ("_t", "phased")

    def __init__(self, tones: Iterable[Tone] = ()):
        self._t: dict[Vec, list] = {}
        self.phased = False     # phases are the waves' own (the coherent solver)
        for t in tones:
            self.add(t.vec, t.freq, t.power_dbm, phase=t.phase)

    # -- building ----------------------------------------------------------
    def add(self, v: Vec, f: float, p_dbm: float, scale: float | None = None, phase: float = 0.0) -> None:
        """Add a product; merges with an existing tone of the same vector. A frequency computed as
        negative flips the vector and the phase: cos(-wt + p) = cos(wt - p)."""
        if p_dbm == -math.inf:
            return
        c = canon(v, f, scale)
        if c is None:
            return
        if f < 0:
            phase = -phase
        v, f = c
        mw = dbm_to_mw(p_dbm)
        e = self._t.get(v)
        if e is None:
            self._t[v] = [f, mw, phase]
        else:
            _merge(e, mw, phase)

    def add_spectrum(self, other: "Spectrum", gain_db: float = 0.0, phase: float = 0.0) -> None:
        g = 10 ** (gain_db / 10)
        for v, (f, mw, ph) in other._t.items():
            e = self._t.get(v)
            if e is None:
                self._t[v] = [f, mw * g, ph + phase]
            elif g > 0:
                _merge(e, mw * g, ph + phase)

    def scaled(self, gain_db: float) -> "Spectrum":
        s = Spectrum()
        s.add_spectrum(self, gain_db)
        return s

    def shaped(self, gain_fn: Callable[[np.ndarray], np.ndarray]) -> "Spectrum":
        """Apply a frequency-dependent gain (dB) given as a vectorised function of Hz."""
        s = Spectrum()
        if not self._t:
            return s
        vs = list(self._t.keys())
        fs = np.array([self._t[v][0] for v in vs])
        mws = np.array([self._t[v][1] for v in vs])
        g = np.asarray(gain_fn(fs), dtype=float)
        out = mws * 10 ** (g / 10)
        for v, f, mw in zip(vs, fs, out):
            if mw > 0:
                s._t[v] = [float(f), float(mw), self._t[v][2]]
        return s

    def prune(self, floor_dbm: float, max_tones: int | None = None) -> "Spectrum":
        lim = dbm_to_mw(floor_dbm)
        items = [(v, e) for v, e in self._t.items() if e[1] >= lim]
        if max_tones and len(items) > max_tones:
            items.sort(key=lambda ve: -ve[1][1])
            items = items[:max_tones]
        self._t = dict(items)
        return self

    def copy(self) -> "Spectrum":
        s = Spectrum()
        s._t = {v: list(e) for v, e in self._t.items()}
        s.phased = self.phased
        return s

    # -- queries -----------------------------------------------------------
    def __len__(self) -> int:
        return len(self._t)

    def __iter__(self) -> Iterator[Tone]:
        for v, (f, mw, ph) in sorted(self._t.items(), key=lambda kv: kv[1][0]):
            yield Tone(v, f, mw_to_dbm(mw), ph)

    def __contains__(self, label_or_vec) -> bool:
        return self._key(label_or_vec) in self._t

    def _key(self, label_or_vec) -> Vec:
        return parse_label(label_or_vec) if isinstance(label_or_vec, str) else tuple(label_or_vec)

    def get(self, label_or_vec) -> Tone | None:
        v = self._key(label_or_vec)
        e = self._t.get(v)
        if e is None:
            # the same product may be stored with the opposite sign
            e = self._t.get(vec_neg(v))
            v = vec_neg(v)
        return Tone(v, e[0], mw_to_dbm(e[1]), e[2]) if e else None

    def power(self, label_or_vec) -> float:
        t = self.get(label_or_vec)
        return t.power_dbm if t else -math.inf

    def tones(self) -> list[Tone]:
        return list(self)

    def band(self, fmin: float | None = None, fmax: float | None = None) -> "Spectrum":
        s = Spectrum()
        s._t = {v: list(e) for v, e in self._t.items()
                if (fmin is None or e[0] >= fmin) and (fmax is None or e[0] <= fmax)}
        s.phased = self.phased
        return s

    def total_dbm(self, fmin: float | None = None, fmax: float | None = None) -> float:
        return mw_to_dbm(sum(e[1] for e in self._t.values()
                             if (fmin is None or e[0] >= fmin) and (fmax is None or e[0] <= fmax)))

    def strongest(self, n: int = 1) -> list[Tone]:
        return sorted(self, key=lambda t: -t.power_dbm)[:n]

    def involving(self, symbol: str) -> "Spectrum":
        s = Spectrum()
        s._t = {v: list(e) for v, e in self._t.items() if vec_coeff(v, symbol)}
        s.phased = self.phased
        return s

    def combined(self, fmin=None, fmax=None, rel_tol: float = 1e-9) -> list[Line]:
        """One Line per frequency, in frequency order: different products that land on the same frequency
        (within rel_tol) together. Phased spectra add them with their phases; others in power."""
        out, group = [], []

        def close():
            if not group:
                return
            ts = sorted(group, key=lambda t: -t.power_dbm)
            amps = [math.sqrt(dbm_to_mw(t.power_dbm)) for t in ts]
            psum = mw_to_dbm(sum(a * a for a in amps))
            peak = mw_to_dbm(sum(amps) ** 2)
            here = mw_to_dbm(abs(sum(cmath.rect(a, t.phase) for a, t in zip(amps, ts))) ** 2) if self.phased else psum
            out.append(Line(ts[0].freq, here, psum, peak, tuple(ts), self.phased))

        for t in self.band(fmin, fmax):
            if group and abs(t.freq - group[0].freq) > rel_tol * max(t.freq, 1.0):
                close()
                group = []
            group.append(t)
        close()
        return out

    def table(self, fmin=None, fmax=None, min_dbm: float = -math.inf, ref=None,
              limit: int | None = None, sort: str = "freq", combine: bool = False) -> str:
        """Human-readable table. `ref` (label/vec) adds a dBc column relative to that tone. `combine`: one
        row per frequency (combined()), with the products on it."""
        if combine:
            return self._line_table(fmin, fmax, min_dbm, ref, limit, sort)
        tones = [t for t in self.band(fmin, fmax) if t.power_dbm >= min_dbm]
        if sort == "power":
            tones.sort(key=lambda t: -t.power_dbm)
        if limit:
            tones = tones[:limit]
        ref_p = self.power(ref) if ref is not None else None
        lines = [f"{'frequency':>16}  {'dBm':>9}" + (f"  {'dBc':>8}" if ref_p is not None else "")
                 + f"  {'ord':>3}  product"]
        for t in tones:
            row = f"{fmt_freq(t.freq, 9):>16}  {t.power_dbm:9.2f}"
            if ref_p is not None:
                row += f"  {t.power_dbm - ref_p:8.2f}"
            lines.append(row + f"  {t.order:3d}  {t.label}")
        return "\n".join(lines)

    def _line_table(self, fmin, fmax, min_dbm, ref, limit, sort) -> str:
        lines = [x for x in self.combined(fmin, fmax) if x.power_dbm >= min_dbm]
        if sort == "power":
            lines.sort(key=lambda x: -x.power_dbm)
        if limit:
            lines = lines[:limit]
        ref_p = self.power(ref) if ref is not None else None
        how = "with phase" if self.phased else "in power"
        out = [f"{'frequency':>16}  {'dBm':>9}" + (f"  {'dBc':>8}" if ref_p is not None else "")
               + f"  {'in power':>9}  {'in phase':>9}  products (several on one frequency: added {how})"]
        for x in lines:
            row = f"{fmt_freq(x.freq, 9):>16}  {x.power_dbm:9.2f}"
            if ref_p is not None:
                row += f"  {x.power_dbm - ref_p:8.2f}"
            many = len(x.tones) > 1
            row += (f"  {x.power_sum_dbm:9.2f}  {x.peak_dbm:9.2f}" if many else f"  {'':>9}  {'':>9}")
            names = [t.label for t in x.tones]
            out.append(row + "  " + " | ".join(names[:4]) + (f" | ... ({len(names)})" if len(names) > 4 else ""))
        return "\n".join(out)

    def to_records(self) -> list[dict]:
        return [{"freq": t.freq, "power_dbm": t.power_dbm, "label": t.label, "order": t.order}
                for t in self]

    def approx_equal(self, other: "Spectrum", tol_db: float, floor_dbm: float, tol_phase: float | None = None,
                     settled_dbm: float | None = None) -> bool:
        """Same tones above floor_dbm, each within tol_db (and tol_phase). With settled_dbm, a tone whose change
        as a phasor is below that level counts as settled however small the tone."""
        lim = dbm_to_mw(floor_dbm)
        still = dbm_to_mw(settled_dbm) if settled_dbm is not None else None
        keys = {v for v, e in self._t.items() if e[1] >= lim} | \
               {v for v, e in other._t.items() if e[1] >= lim}
        for v in keys:
            a = self._t.get(v)
            b = other._t.get(v)
            if a is None or b is None:
                return False
            if still is not None and abs(cmath.rect(math.sqrt(a[1]), a[2]) - cmath.rect(math.sqrt(b[1]), b[2])) ** 2 < still:
                continue
            if abs(10 * math.log10(a[1] / b[1])) > tol_db:
                return False
            if tol_phase is not None and abs(cmath.phase(cmath.rect(1.0, a[2] - b[2]))) > tol_phase:
                return False
        return True

    def __repr__(self) -> str:
        return f"Spectrum({len(self)} tones)"
