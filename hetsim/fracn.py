"""What a fractional-N divider and a real charge pump put on a loop's tuning line.

A fractional-N divider reaches a ratio such as 1107.25 by dividing by 1107 and 1108 in turn, steered
by a sigma-delta modulator. On average the frequency is right; edge by edge it is early or late, and
that timing error is the fractional-N loop's own noise and spurs:

    order 1   a plain accumulator. The error is a sawtooth, repeating every `modulus` cycles: strong
              spurs at the fractional part of the comparison frequency and its multiples
    order 2, 3   MASH 1-1 and 1-1-1. The error is pushed up in frequency, where the loop filter
              removes it: 20 and 40 dB per decade of shaping

modulator_sequence() runs the modulator itself, cycle by cycle, so a short repeating pattern (a simple
fraction such as 1/4) comes out as the spurs it really makes, and a long one as shaped noise.

detector_drive() then puts that timing error through the phase-frequency detector and charge pump as
they are, which is where a real synthesiser's fractional spurs come from:

    mismatch   the up and down pumps differ, so early and late edges get different gain. That bend at
               zero folds the modulator's high-frequency noise back down, into the loop bandwidth
    dead zone  errors smaller than this make no pulse at all. With nothing to move the error out of
               it, the loop has no gain there
    on time    both pumps conduct for this long every cycle (the anti-backlash pulse that removes
               the dead zone). With mismatch it injects charge each cycle, which the loop cancels
               with an opposite pulse beside it: a reference spur that grows with the comparison
               frequency
    leakage    current drawn from the tuning line, made up by a pump pulse once a cycle

The pump's mean output is forced to zero by the loop's integrator, which fixes the static phase
offset the detector sits at; the bend, or the dead zone, is felt around that point. The result is
the current on the tuning line below the comparison frequency: discrete lines, a noise density, and
the detector's small-signal gain there against the ideal one.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np

MAX_CYCLES = 1 << 16      # comparison cycles simulated when the pattern doesn't repeat sooner
MAX_LINES = 24            # strongest lines kept as spurs; the rest count as noise


DITHER_SEED = 20260301    # the dither's random bits: fixed, so a result is the same every time


def modulator_sequence(frac, order: int = 1, modulus: int | None = None, seed=0,
                       dither: bool = False) -> tuple[np.ndarray, bool]:
    """Timing error of a fractional-N divider's output edges, in cycles of its input, for a MASH
    modulator of `order` (1, 2 or 3).

    frac is the fractional part of the divide ratio; modulus the accumulators' size (default: the
    fraction's own denominator). seed is what the accumulators hold at the start: one number for the
    first, or one for each. An odd seed in the first, with a modulus larger than the fraction needs, is
    the usual way to lengthen the pattern. dither adds a random least significant bit to the first
    accumulator's input each cycle, first-differenced so that it adds nothing on average and the fraction
    stays exact: the pattern no longer repeats, and its lines become noise.

    Returns (error, repeats): one whole period of the pattern when it repeats within MAX_CYCLES, else
    that many cycles of it.
    """
    if order not in (1, 2, 3):
        raise ValueError(f"modulator order is 1, 2 or 3, not {order!r}")
    frac = Fraction(frac) % 1
    if modulus is None:
        f_, m_ = frac.numerator, frac.denominator
    else:
        m_ = int(modulus)
        scaled = frac * m_
        if scaled.denominator != 1:
            raise ValueError(f"a modulus of {m_} can't make a fraction of {frac}")
        f_ = int(scaled)
    seeds = list(seed) if isinstance(seed, (list, tuple)) else [seed]
    seeds = [int(x) for x in seeds] + [0] * (order - len(seeds))
    if len(seeds) > order or any(not 0 <= x < m_ for x in seeds):
        raise ValueError(f"seed must be up to {order} whole number(s) from 0 to {m_ - 1}, not {seed!r}")
    if f_ == 0 and not dither:
        return np.zeros(1), True
    total = 2 * MAX_CYCLES + 16
    step = np.full(total, f_, dtype=np.int64)
    if dither:
        bits = np.random.default_rng(DITHER_SEED).integers(0, 2, total + 1)
        step = step + np.diff(bits)                # +-1 LSB, telescoping: no change to the average
    acc = seeds[0] + np.cumsum(step)               # stage 1 takes the fraction
    y = np.diff(acc // m_, prepend=seeds[0] // m_)  # its carries
    residue = acc % m_
    state = [residue]
    for stage in range(2, order + 1):              # each further stage takes the residue of the one before
        acc = seeds[stage - 1] + np.cumsum(residue)
        carry = np.diff(acc // m_, prepend=0)
        residue = acc % m_
        state.append(residue)
        for _ in range(stage - 1):                 # ...and its carries are differenced once per stage ahead of it
            carry = np.diff(carry, prepend=0)
        y = y + carry
    e = np.cumsum(m_ * y - f_) / m_                # edges late by this many input cycles
    j0 = 8                                         # past the start, where the differencing settles
    if not dither:
        st = np.vstack(state)
        # the accumulators come back to where they were: a period. One longer than half of MAX_CYCLES has lines so
        # close together that they are noise, and is taken as that
        back = np.nonzero(np.all(st[:, j0 + 1:j0 + 1 + MAX_CYCLES // 2] == st[:, [j0]], axis=0))[0]
        if len(back):
            p = int(back[0]) + 1
            i = p * -(-j0 // p)                    # a whole number of periods in, so it starts where the pattern does
            return e[i:i + p].astype(float), True
    return e[j0:j0 + MAX_CYCLES].astype(float), False


@dataclass
class Drive:
    """The charge pump's output for one loop, below the comparison frequency."""
    kappa: float = 1.0                    # detector gain at its operating point, against the ideal
    tau0: float = 0.0                     # static phase offset the detector sits at, seconds
    lines: list = field(default_factory=list)     # [(fraction of the comparison frequency, peak amps)]
    noise_f: np.ndarray | None = None     # Hz
    noise_psd: np.ndarray | None = None   # A^2/Hz, one-sided
    cycles: int = 1                       # length of the pattern analysed
    repeats: bool = True


def _charge(tau, up: float, dn: float, dz: float, jitter: float = 0.0):
    """Charge per cycle, and its slope, for a timing error tau (seconds): the up pump for late edges, the
    down pump for early ones, nothing inside the dead zone. With jitter (rms seconds of Gaussian noise
    on the error) both are the mean over it, in closed form."""
    tau = np.asarray(tau, float)
    if jitter <= 0:
        t = np.sign(tau) * np.maximum(np.abs(tau) - dz, 0.0)
        return np.where(t > 0, up, dn) * t, np.where(tau > dz, up, np.where(tau < -dz, dn, 0.0))
    from scipy.special import erfc
    a, b = (tau - dz) / jitter, (-tau - dz) / jitter
    cdf = lambda x: 0.5 * erfc(-x / math.sqrt(2))                      # noqa: E731
    pdf = lambda x: np.exp(-x * x / 2) / math.sqrt(2 * math.pi)        # noqa: E731
    late = jitter * pdf(a) + (tau - dz) * cdf(a)                       # E[max(x - dz, 0)]
    early = jitter * pdf(b) + (-tau - dz) * cdf(b)
    return up * late - dn * early, up * cdf(a) + dn * cdf(b)


def detector_drive(icp: float, f_pd: float, f_in: float, error: np.ndarray, repeats: bool = True,
                   mismatch: float = 0.0, on_time: float = 0.0, dead_zone: float = 0.0, leakage: float = 0.0,
                   jitter: float = 0.0, weight=None) -> Drive:
    """Run a timing-error pattern through the detector and charge pump.

    icp: pump current, A. f_pd: comparison frequency. f_in: frequency at the modulated divider's
    input, whose cycles `error` counts. mismatch: (up - down) / icp. on_time, dead_zone: seconds.
    leakage: A. jitter: rms random timing error at the detector (the loop's own noise), which
    smooths the bend and the dead zone as it does in the real thing. weight(f): how much of a line
    at f reaches the VCO (the loop's lowpass), to pick the lines that matter; of a pattern that repeats
    every bin is a line, and the MAX_LINES that count most are kept as spurs, the rest as noise.
    """
    from scipy.optimize import brentq
    up, dn = icp * (1 + mismatch / 2), icp * (1 - mismatch / 2)
    tau = -np.asarray(error, float) / f_in
    tau = tau - tau.mean()
    const = (up - dn) * on_time - leakage / f_pd          # charge per cycle that isn't the detector's doing

    def net(t0, pattern=tau):
        return float(_charge(pattern + t0, up, dn, dead_zone, jitter)[0].mean()) + const

    if net(0.0) == 0.0:
        tau0 = 0.0
    else:
        span = float(np.abs(tau).max()) + dead_zone + 8 * jitter + abs(const) / min(up, dn) + 1e-15
        sample = tau if len(tau) <= 4096 else tau[::len(tau) // 4096]      # close on a sample, then finish on it all
        tau0 = brentq(net, -2 * span, 2 * span, args=(sample,), xtol=1e-16, rtol=1e-12)
        for _ in range(3 if sample is not tau else 0):
            q, slope = _charge(tau + tau0, up, dn, dead_zone, jitter)
            if slope.mean() <= 0:
                break
            tau0 -= (float(q.mean()) + const) / float(slope.mean())
    q, slope = _charge(tau + tau0, up, dn, dead_zone, jitter)
    # small-signal gain: the share of the pattern (and jitter) outside the dead zone, each side at its pump's current
    drive = Drive(kappa=float(slope.mean()) / icp, tau0=tau0, cycles=len(tau), repeats=repeats)
    n = len(tau)
    if n < 2:
        return drive
    i = q * f_pd                                           # mean current in each cycle
    i = i - i.mean()
    if not np.any(np.abs(i) > 1e-15 * icp):
        return drive
    f = np.fft.rfftfreq(n, 1 / f_pd)[1:]
    if repeats:
        spec = np.fft.rfft(i)[1:] / n
        amp = 2 * np.abs(spec)
        if n % 2 == 0:
            amp[-1] /= 2                                   # the half-rate line has no mirror
        psd = amp ** 2 / 2 / (f_pd / n)
        seen = amp * (np.abs(weight(f)) if weight is not None else 1.0)     # as the VCO sees them
        lines = np.nonzero(seen > 1e-7 * seen.max())[0]
        if n > 64:                                         # too many to list: the strongest at the VCO
            from scipy.ndimage import median_filter
            lines = lines[np.argsort(-seen[lines])[:MAX_LINES]]
            floor = median_filter(amp ** 2, size=9, mode="nearest")
            psd = psd.copy()
            psd[lines] = floor[lines] / 2 / (f_pd / n)     # what is left there is the neighbourhood's level
        drive.lines = sorted((Fraction(int(k) + 1, n), float(amp[k])) for k in lines)
        if n > 64:
            drive.noise_f, drive.noise_psd = f, psd
    else:
        w = np.hanning(n)
        spec = np.fft.rfft(i * w)[1:]
        drive.noise_f, drive.noise_psd = f, 2 * np.abs(spec) ** 2 / (f_pd * np.sum(w * w))
    return drive


def smooth_psd(f: np.ndarray, psd: np.ndarray, at: np.ndarray, span: float = 1.12) -> np.ndarray:
    """A noisy density read at the frequencies `at`: the mean over a band of +-12 % around each, the
    nearest bin where the band holds none, and zero outside the range of f."""
    out = np.zeros(len(at))
    lo = np.searchsorted(f, np.asarray(at) / span, "left")
    hi = np.searchsorted(f, np.asarray(at) * span, "right")
    csum = np.concatenate([[0.0], np.cumsum(psd)])
    for k, x in enumerate(at):
        if x < f[0] / span or x > f[-1] * span:
            continue
        if hi[k] > lo[k]:
            out[k] = (csum[hi[k]] - csum[lo[k]]) / (hi[k] - lo[k])
        else:
            out[k] = psd[min(max(int(np.searchsorted(f, x)), 0), len(f) - 1)]
    return out


def mash_noise_dbc(f, f_pd: float, order: int):
    """Textbook phase noise of a MASH modulator of `order` at the VCO, before the loop filters it, dBc/Hz:
    (2 pi)^2 / (12 f_pd) * (2 sin(pi f / f_pd))^(2 (order - 1))."""
    f = np.asarray(f, float)
    return 10 * np.log10((2 * math.pi) ** 2 / (12 * f_pd) * (2 * np.sin(math.pi * f / f_pd)) ** (2 * (order - 1)))
