"""DC-3 GHz analyser, design questions after the first study (README.md "Design options"):

  1. input low-pass: LFCN-3000+, LFCG-3000+, a printed stepped-impedance filter, LFCG + printed
  2. ADC resolution: 8 / 10 / 12 / 14 bit parts in place of the AD9231
  3. a step attenuator at the input, then an LNA that can be bypassed
  4. gain control at baseband, ahead of the ADC: a step attenuator + fixed driver, or a differential VGA

Everything starts from sa_dc3g_improved.yaml; `variant()` inserts or swaps blocks. Writes
options.md (tables), three PNGs and the printed filter's .s2p files next to this file.

    python examples/sa_dc3g/explore_sa_dc3g.py
"""
from __future__ import annotations

import copy
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from hetsim import from_dict
from hetsim.analysis import find_responses
from hetsim.budget import receiver_budget
from hetsim.spectrum import parse_label, vec_coeff

from run_sa_dc3g import IF1, OFF, USABLE, md_table, mechanism, shown_offset

BASE = yaml.safe_load((HERE / "sa_dc3g_improved.yaml").read_text())
RBW = 1e3
F_REF = 1e9

# ---------------------------------------------------------------- 1. low-pass options
LPFS = {   # key -> (file, label)
    "lfcn": ("lfcn_3000_mask.s2p", "LFCN-3000+ (as built)"),
    "lfcg": ("lfcg_3000_mask.s2p", "LFCG-3000+"),
    "printed": ("printed_lpf.s2p", "printed, 9-section stepped impedance"),
    "cascade": ("lfcg_plus_printed.s2p", "LFCG-3000+ then printed 5 GHz"),
}

# LFCG-3000+ datasheet: 1.1 dB typ DC-3 GHz; 50 dB typ (38 min) 4.8-7 GHz; spot data 54.3 dB at 7 GHz,
# 40.7 at 9, 32.4 at 11; 25 dB typ 11-15 GHz. Cutoff points and everything above 15 GHz ASSUMED.
LFCG = [(1, 0.3), (1000, 0.5), (2000, 0.7), (3000, 1.1), (3400, 2.0), (3800, 6.0), (4200, 20), (4550, 40),
        (4800, 50), (6000, 55), (7000, 54.3), (9000, 40.7), (11000, 32.4), (13000, 28), (15000, 25),
        (20000, 20), (26500, 15)]
COUPLING_DB = 60     # printed filter: leakage round it (lid, vias, ground return), ASSUMED; |S21| can't go below


def _mask_s2p(path, pts, note):
    f = np.array([p[0] for p in pts], float)
    il = np.array([p[1] for p in pts], float)
    lines = [f"! {n}" for n in note] + ["# MHZ S DB R 50"]
    lines += [f"{a:.1f} -200 0 {-b:.2f} 0 {-b:.2f} 0 -200 0" for a, b in zip(f, il)]
    path.write_text("\n".join(lines) + "\n")


def stepped_impedance(f, fc, zh=120.0, zl=15.0, ripple_db=0.1, n=9, eh=2.55, el=3.25):
    """S21 and S11 of a Chebyshev stepped-impedance microstrip low-pass, from the ABCD product of its lines.

    Series L -> high-Z line, shunt C -> low-Z line, lengths from the prototype values at fc. Lines are
    TEM with the effective permittivities of 120 and 15 ohm microstrip on 0.508 mm RO4350B
    (eh, el), with dielectric (tan d 0.0037) and an estimated conductor loss. Exact for that structure,
    so the line lengths' own periodicity (the re-entry) is in it."""
    # Chebyshev prototype g-values
    b = math.log(1 / math.tanh(ripple_db / 17.37))
    g2 = math.sinh(b / (2 * n))
    a = [math.sin((2 * k - 1) * math.pi / (2 * n)) for k in range(1, n + 1)]
    bb = [g2 ** 2 + math.sin(k * math.pi / n) ** 2 for k in range(1, n + 1)]
    g = [2 * a[0] / g2]
    for k in range(1, n):
        g.append(4 * a[k - 1] * a[k] / (bb[k - 1] * g[k - 1]))
    c0 = 299792458.0
    lengths = []
    for k, gk in enumerate(g):
        if k % 2 == 0:   # series inductor
            theta = gk * 50 / zh
            lengths.append((zh, eh, theta * c0 / (2 * math.pi * fc * math.sqrt(eh))))
        else:
            theta = gk * zl / 50
            lengths.append((zl, el, theta * c0 / (2 * math.pi * fc * math.sqrt(el))))
    f = np.asarray(f, float)
    A = np.ones_like(f, complex); B = np.zeros_like(f, complex)
    C = np.zeros_like(f, complex); D = np.ones_like(f, complex)
    for z, e, length in lengths:
        bet = 2 * math.pi * f * math.sqrt(e) / c0
        a_d = math.pi * f * math.sqrt(e) * 0.0037 / c0                      # Np/m
        a_c = (0.30 if z > 50 else 0.08) * np.sqrt(f / 1e9) / 8.686 / 0.0254 * 0.2   # Np/m, estimated
        gam = (a_d + a_c) + 1j * bet
        ch, sh = np.cosh(gam * length), np.sinh(gam * length)
        A, B, C, D = (A * ch + B * sh / z, A * z * sh + B * ch, C * ch + D * sh / z, C * z * sh + D * ch)
    den = A + B / 50 + C * 50 + D
    s21 = 2 / den
    s11 = (A + B / 50 - C * 50 - D) / den
    return s21, s11, sum(x[2] for x in lengths)


def write_printed(fc, path, note):
    f = np.concatenate([np.linspace(1e6, 26.5e9, 2650)])
    s21, s11, total = stepped_impedance(f, fc)
    s21 = s21 + 10 ** (-COUPLING_DB / 20)       # leakage, in phase: the worst case
    lines = [f"! {x}" for x in note] + ["# HZ S RI R 50"]
    for fi, a, r in zip(f, s21, s11):
        lines.append(f"{fi:.0f} {r.real:.6e} {r.imag:.6e} {a.real:.6e} {a.imag:.6e} {a.real:.6e} {a.imag:.6e} "
                     f"{r.real:.6e} {r.imag:.6e}")
    path.write_text("\n".join(lines) + "\n")
    return f, 20 * np.log10(np.abs(s21)), total


def make_filters():
    _mask_s2p(HERE / "lfcg_3000_mask.s2p", LFCG, [
        "Mini-Circuits LFCG-3000+ (LTCC low-pass, DC-3000 MHz), |S21| mask from datasheet text:",
        "1.1 dB typ at 3 GHz; 50 dB typ 4.8-7 GHz; 54.3 dB at 7 GHz, 40.7 at 9, 32.4 at 11; 25 dB typ 11-15 GHz.",
        "Points 3.4-4.55 GHz and above 15 GHz are ASSUMED. Replace with the vendor .s2p when available."])
    note = ["Printed 9-section 0.1 dB Chebyshev stepped-impedance low-pass, 120/15 ohm lines on 0.508 mm RO4350B,",
            f"computed by explore_sa_dc3g.py (ABCD of lossy TEM lines) with a {COUPLING_DB} dB leakage floor (assumed)."]
    _, _, lp = write_printed(3.45e9, HERE / "printed_lpf.s2p", note + ["Design cutoff 3.45 GHz."])
    fq, sq, lq = write_printed(5.2e9, HERE / "printed_5g.tmp.s2p", note + ["Design cutoff 5.2 GHz."])
    (HERE / "printed_5g.tmp.s2p").unlink()
    # cascade: LFCG mask (dB) + printed 5 GHz (dB); matched ports assumed between them
    lfcg = np.interp(fq / 1e6, [p[0] for p in LFCG], [p[1] for p in LFCG])
    tot = lfcg - sq
    _mask_s2p(HERE / "lfcg_plus_printed.s2p", list(zip(fq[::10] / 1e6, tot[::10])), [
        "LFCG-3000+ mask followed by a printed 9-section stepped-impedance low-pass with a 5.2 GHz cutoff",
        "(explore_sa_dc3g.py). |S21| in dB added: interaction through the two filters' reflections is not modelled."])
    return {"printed": lp, "printed_5g": lq}


# ---------------------------------------------------------------- the parametric chain
ADCS = {   # bits -> (part, yaml). snr is per channel + 3 dB for the I/Q pair (README conventions)
    8: ("AD9288-40", dict(bits=8, full_scale_dbm=4.2, snr_db=47.5 + 3, hd2_dbc=-60, hd3_dbc=-60)),
    10: ("AD9204-40", dict(bits=10, full_scale_dbm=10, snr_db=61.3 + 3, hd2_dbc=-80, hd3_dbc=-80)),
    12: ("AD9231-40", dict(bits=12, full_scale_dbm=10, snr_db=71.3 + 3, hd2_dbc=-95, hd3_dbc=-94)),
    14: ("AD9251-40", dict(bits=14, full_scale_dbm=10, snr_db=74.3 + 3, hd2_dbc=-90, hd3_dbc=-90)),
}
DSA_IL = 2.0          # ADRF5720 at <= 3 GHz, estimated ("better than 4.5 dB" to 40 GHz)
LNA = dict(type="amplifier", gain_db=19.5, nf_db=1.3, oip3_dbm=33, op1db_dbm=20)   # HMC8410
BYPASS_IL = 1.0       # two SPDTs round the LNA, generic


def vga(gain_db):
    """LMH6401-like differential VGA, -6..26 dB: 7.7 dB NF at full gain, input attenuator ahead of a fixed
    amplifier so NF rises dB for dB as gain drops; OIP3 +43 dBm (200 MHz, datasheet), OP1dB +17 (assumed)."""
    return dict(type="amplifier", gain_db=gain_db, nf_db=7.7 + (26 - gain_db), oip3_dbm=43, op1db_dbm=17)


DRIVER = dict(type="amplifier", gain_db=14, nf_db=9.0, oip3_dbm=45, op1db_dbm=17)  # generic fully-differential driver
ROOF = dict(type="filter", response="lowpass", family="ellip", order=5, fc="18MHz", ripple_db=0.1, stop_db=40,
            insertion_loss_db=0.3)   # roofing filter ahead of the gain stage, generic


def variant(lpf="lfcn", bits=12, att=None, lna=None, ifamp=20.0, bb=None, aaf_after=True):
    """A chain dict. att: input DSA setting in dB (None: no DSA); lna: 'on', 'bypass' or None;
    ifamp: IF gain block gain (0 or None: removed); bb: None, ('vga', G, where) or ('dsa', A, where), where
    is 'before' the AAF (the usual place), 'after' it, or 'split' (roofing filter, gain, then AAF)."""
    d = copy.deepcopy(BASE)
    bl = d["blocks"]
    bl["lpf"]["file"] = LPFS[lpf][0]
    bl["adc"].update(ADCS[bits][1])
    chain = ["ant"]
    if att is not None:
        bl["att"] = dict(type="attenuator", loss_db=DSA_IL + att)
        chain.append("att")
    if lna == "on":
        bl["lna"] = dict(LNA)
        chain.append("lna")
    elif lna == "bypass":
        bl["lna"] = dict(type="attenuator", loss_db=BYPASS_IL)
        chain.append("lna")
    chain += ["lpf", "mix1", "bpf"]
    if ifamp:
        bl["ifamp"]["gain_db"] = ifamp
        chain.append("ifamp")
    else:
        del bl["ifamp"]
    chain += ["dem", "dbw"]
    if bb is None:
        chain += ["aaf"]
    else:
        kind, g, where = bb
        if kind == "vga":
            bl["bbg"] = vga(g)
            gain = ["bbg"]
        else:
            bl["bbatt"] = dict(type="attenuator", loss_db=1.0 + g)
            bl["bbg"] = dict(DRIVER)
            gain = ["bbatt", "bbg"]
        if where == "before":
            chain += gain + ["aaf"]
        elif where == "after":
            chain += ["aaf"] + gain
        else:
            bl["roof"] = dict(ROOF)
            chain += ["roof"] + gain + ["aaf"]
    chain.append("adc")
    d["chain"] = chain
    d.pop("layout", None)
    return d


def circuit(d, F=F_REF, sideband="upper"):
    d = copy.deepcopy(d)
    d["blocks"]["dem"]["sideband"] = sideband
    c, st = from_dict(d, HERE)
    c["lo1"].set(0, freq=IF1 - F)
    c["ant"].set(0, freq=F + OFF)
    return c, st


def budget(d, F=F_REF, offset=1e6):
    c, st = circuit(d, F)
    b = receiver_budget(c, "ant", "RF", "adc.out", bw=RBW, offset=offset, settings=st)
    danl = b.floor_dbm - 10 * math.log10(b.noise_bw_hz)
    return dict(gain=b.gain_db, nf=b.nf_db, danl=danl, iip3=b.iip3_dbm, ip1=b.ip1db_dbm, ip1_blk=b.blocking_ip1db_dbm,
                sfdr=b.sfdr_db, floor=b.floor_dbm, limits=dict(b.limits),
                stages={s.block: (s.cum_gain_db, s.cum_nf_db) for s in b.stages})


def _job(job):
    key, d, kw = job
    try:
        return key, budget(d, **kw)
    except Exception as e:
        return key, {"error": str(e)}


# ---------------------------------------------------------------- 1. responses through each low-pass
def intrinsic_responses(view):
    """Every response of the chain with an all-pass in place of the low-pass, tuned to F_REF: each one's
    level against the wanted one and its mixing vector, so it can be moved to any tuning."""
    d = variant()
    d["blocks"]["lpf"] = dict(type="attenuator", loss_db=0)
    c, st = circuit(d, F_REF, "upper" if view > 0 else "lower")
    tab = find_responses(c, "ant", "aaf.out", USABLE, 1e6, 60e9, settings=st)   # wide: they move with F
    out = []
    for r in tab.responses:
        v = parse_label(r.label)
        n, m, k = (vec_coeff(v, s) for s in ("RF", "LO1", "LO2"))
        shown = shown_offset(view, r.out_freq, r.label)
        out.append(dict(label=r.label, n=n, m=m, k=k, stim=r.freq, gain=r.gain_db,
                        val=n * r.freq + m * (IF1 - F_REF) + k * IF1,
                        mech=mechanism(r.label, F_REF, r.freq, shown)))
    return out


def lpf_db(key):
    c, _ = from_dict({"name": "x", "blocks": {"f": {"type": "sparam", "file": LPFS[key][0]}}, "chain": ["f"]}, HERE)
    return lambda f: -c["f"].s21_db(np.asarray(f, float))


def responses_at(resp, F, att):
    """(mechanism, stimulus, rejection dBc) at tuning F through a low-pass with loss att(f), from the
    intrinsic list: the stimulus moves with LO1 = IF1 - F, everything after the mixer is unchanged."""
    w = next(r for r in resp if r["mech"] == "wanted")
    rows = []
    for r in resp:
        if r["mech"] == "wanted":
            continue
        stim = (r["val"] - r["m"] * (IF1 - F) - r["k"] * IF1) / r["n"]
        if not 1e6 <= stim <= 26.5e9 or abs(stim - (F + OFF)) < 1e3:
            continue
        rej = (w["gain"] - att(F + OFF)) - (r["gain"] - att(stim))
        rows.append((r["mech"], stim, rej, r["label"]))
    return rows


def check_lpf(key, F):
    """The full search through the real low-pass at one tuning: the worst response, to check responses_at."""
    worst = None
    for view in (1, -1):
        d = variant(lpf=key)
        c, st = circuit(d, F, "upper" if view > 0 else "lower")
        tab = find_responses(c, "ant", "aaf.out", USABLE, 1e6, 26.5e9, settings=st)
        wanted = None
        rows = []
        for r in tab.responses:
            mech = mechanism(r.label, F, r.freq, shown_offset(view, r.out_freq, r.label))
            if mech == "wanted":
                wanted = r.gain_db
            else:
                rows.append((r.gain_db, mech, r.freq))
        if wanted is not None:
            for g, mech, f in rows:
                if worst is None or wanted - g < worst[0]:
                    worst = (wanted - g, mech, f)
    return key, F, worst


# ---------------------------------------------------------------- 2. ADC quantisation, time domain
def quantisation(bits, level_dbfs, f_tone=4.3e6):
    """Largest spur (dBFS) in the first Nyquist zone for one tone into the ADC alone, no analogue noise:
    the undithered worst case."""
    a = ADCS[bits][1]
    a = dict(a, snr_db=a["snr_db"] - 3)     # one channel: its own SNR (the +3 dB is the I/Q-pair convention)
    d = {"name": "q", "blocks": {
        "src": {"type": "source", "tones": [{"name": "T", "freq": f_tone, "power": a["full_scale_dbm"] + level_dbfs}]},
        "adc": dict(type="adc", sample_rate="40MHz", analog_bw="700MHz", **a)}, "chain": ["src", "adc"]}
    c, st = from_dict(d)
    td = c.simulate_td(st, resolution="10kHz", fmax="40MHz")["adc.out"]
    f = np.arange(0.05e6, 19.95e6, 10e3)
    p = np.array([td.power_at(x) for x in f])
    spur = max(pi for fi, pi in zip(f, p) if abs(fi - f_tone) > 50e3)
    return bits, level_dbfs, spur - a["full_scale_dbm"]


def lsb_noise(d, bits):
    """Analogue noise at the ADC input, rms, in LSB: above about 0.5 it dithers the quantiser."""
    b = budget(d)
    g, nf = b["stages"]["aaf"]
    dens = -174 + nf + g                                 # dBm/Hz at the AAF output (50-ohm equivalent)
    p = dens + 10 * math.log10(16e6)                     # one channel's 16 MHz
    fs = ADCS[bits][1]["full_scale_dbm"]
    v_fs = math.sqrt(2 * 50 * 1e-3 * 10 ** (fs / 10))    # peak of a full-scale sine
    lsb = 2 * v_fs / 2 ** bits
    v_n = math.sqrt(50 * 1e-3 * 10 ** (p / 10))
    return v_n / lsb


# ---------------------------------------------------------------- report
def fmt(x, nd=1):
    return "-" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{nd}f}"


def main():
    t0 = time.time()
    lengths = make_filters()
    md = ["# Design options: results", "", "Generated by `explore_sa_dc3g.py`. Tuned to 1 GHz, RBW 1 kHz, "
          "two-tone offset 1 MHz unless a table says otherwise. Read with README.md, \"Design options\".", ""]

    with ProcessPoolExecutor() as ex:
        # ---- 1. low-pass
        intr = {}
        for view, rows in zip((1, -1), ex.map(intrinsic_responses, (1, -1))):
            intr[view] = rows
        resp = intr[1] + intr[-1]
        checks = list(ex.map(check_lpf, *zip(*[(k, F) for k in LPFS for F in (1e9, 2.5e9)])))

        # ---- budgets
        jobs = []
        for bits in ADCS:
            jobs.append((("adc", "specified", bits), _specified(bits), {}))
            jobs.append((("adc", "improved", bits), variant(bits=bits), {}))
        for lna in ("bypass", "on"):
            for att in (0, 10, 20, 30):
                jobs.append((("front", lna, att), variant(lpf="lfcg", att=att, lna=lna), {}))
        # baseband: LNA in, IF gain reduced, gain control ahead of the ADC
        for g in (-6, 6, 16, 26):
            jobs.append((("bbvga", g), variant(lpf="lfcg", att=0, lna="on", ifamp=None, bb=("vga", g, "before")), {}))
        for a in (0, 10, 20):
            jobs.append((("bbdsa", a), variant(lpf="lfcg", att=0, lna="on", ifamp=None, bb=("dsa", a, "before")), {}))
        for where in ("before", "after", "split"):
            for off in (1e6, 30e6):
                jobs.append((("place", where, off), variant(lpf="lfcg", att=0, lna="on", ifamp=None,
                                                             bb=("vga", 16, where)), {"offset": off}))
        for off in (1e6, 30e6):
            jobs.append((("place", "fixed IF gain (no BB gain)", off), variant(lpf="lfcg", att=0, lna="on"),
                         {"offset": off}))
        res = dict(ex.map(_job, jobs))
        quant = list(ex.map(quantisation, *zip(*[(b, lv) for b in ADCS for lv in (-1, -20, -40)])))

    # ---- 1. low-pass tables
    att = {k: lpf_db(k) for k in LPFS}
    grid = np.linspace(1e6, 3e9, 600)
    worst = {}
    per_mech = {}
    for k in LPFS:
        w = []
        for F in grid:
            rows = [r for r in responses_at(resp, F, att[k]) if r[1] > 3.05e9]   # what the low-pass acts on
            r = min(rows, key=lambda x: x[2])
            w.append(r[2])
            for mech, stim, rej, _ in rows:
                cur = per_mech.setdefault((k, mech), (math.inf, None, None))
                if rej < cur[0]:
                    per_mech[(k, mech)] = (rej, F, stim)
        worst[k] = np.array(w)
    passes = []
    for F in grid:   # responses whose stimulus is inside the 3 GHz passband: no low-pass can touch them
        for mech, stim, rej, _ in responses_at(resp, F, att["lfcn"]):
            if stim <= 3.05e9:
                passes.append((rej, mech, F, stim))
    rows = []
    for k, (f, lab) in LPFS.items():
        il = att[k](np.array([1e9, 2e9, 3e9]))
        step = (grid[1] - grid[0]) / 1e6
        span40 = step * np.sum(worst[k] < 40)
        span60 = step * np.sum(worst[k] < 60)
        low = worst[k][grid <= 2.4e9].min()
        rows.append((lab, *(f"{x:.1f}" for x in il), *(f"{att[k](x):.0f}" for x in (4.8e9, 5.8e9, 8.6e9, 11.6e9, 15e9, 20e9)),
                     f"{low:.0f}", f"{span40:.0f}", f"{span60:.0f}"))
    md += ["## 1. Input low-pass", "", "Loss, dB; then, of the responses the low-pass acts on (stimulus above 3.05 GHz), the worst "
           "below 2.4 GHz tuning and how much of the 3 GHz tuning range has one stronger than -40 and -60 dBc "
           "(above 2.4 GHz the 3x1 response walks into the passband, see below):", "",
           md_table(["filter", "1 GHz", "2 GHz", "3 GHz", "4.8 GHz", "5.8 GHz (IF)", "8.6 GHz", "11.6 GHz", "15 GHz",
                     "20 GHz", "worst, tuned 1 MHz-2.4 GHz, dBc", "MHz of tuning worse than -40 dBc",
                     "MHz worse than -60 dBc"], rows), ""]
    mechs = sorted({m for (_, m) in per_mech}, key=lambda m: min(per_mech[(k, m)][0] for k in LPFS if (k, m) in per_mech))
    rows = []
    for m in mechs[:9]:
        cells = []
        for k in LPFS:
            v = per_mech.get((k, m))
            cells.append(f"{v[0]:.0f} ({v[1] / 1e9:.2f}, {v[2] / 1e9:.2f})" if v else "-")
        rows.append((m, *cells))
    md += ["Worst level of each mechanism over the tuning range, dBc (tuned to GHz, stimulus at GHz):", "",
           md_table(["mechanism"] + [LPFS[k][1] for k in LPFS], rows), ""]
    by = {}
    for rej, mech, F, stim in passes:
        if rej < by.get(mech, (math.inf,))[0]:
            by[mech] = (rej, F, stim)
    rows = [(m, f"{v[0]:.0f}", f"{v[1] / 1e9:.3f}", f"{v[2] / 1e9:.3f}") for m, v in sorted(by.items(), key=lambda x: x[1][0])[:6]]
    md += ["Responses whose stimulus is inside the passband (no low-pass helps): worst over tuning", "",
           md_table(["mechanism", "dBc", "tuned to GHz", "stimulus GHz"], rows), ""]
    rows = [(LPFS[k][1], f"{F / 1e9:.1f}", f"{w[0]:.1f}", w[1], f"{w[2] / 1e9:.3f}",
             f"{min((r[2] for r in responses_at(resp, F, att[k])), default=math.nan):.1f}") for k, F, w in checks if w]
    md += ["Check: full response search through the real low-pass vs the shifted intrinsic list (all responses):", "",
           md_table(["filter", "tuned GHz", "search: worst dBc", "mechanism", "at GHz", "shifted list: worst dBc"], rows), "",
           f"Printed filter, total length {lengths['printed'] * 1e3:.0f} mm (3.45 GHz design) and "
           f"{lengths['printed_5g'] * 1e3:.0f} mm (5.2 GHz design).", ""]

    # ---- 2. ADC
    rows = []
    for bits, (part, a) in ADCS.items():
        s, i = res[("adc", "specified", bits)], res[("adc", "improved", bits)]
        fs = a["full_scale_dbm"]
        rows.append((f"{bits}", part, f"{a['snr_db'] - 3:.1f}", f"{fs:.1f}",
                     fmt(s["nf"]), fmt(s["danl"]), fmt(i["nf"]), fmt(i["danl"]), fmt(i["ip1"]), fmt(i["ip1"] - i["floor"]),
                     f"{lsb_noise(variant(bits=bits), bits):.2f}"))
    md += ["## 2. ADC resolution", "",
           "Same 40 MSPS, I/Q pair. NF and DANL (dBm/Hz) of each chain; input at full scale and the range from it "
           "to the 1 kHz noise floor for the improved chain; the analogue noise at the ADC input in LSB rms.", "",
           md_table(["bits", "part", "SNR dBFS (1 ch)", "full scale dBm", "specified NF", "specified DANL",
                     "improved NF", "improved DANL", "improved input at FS", "FS to floor in 1 kHz, dB",
                     "analogue noise, LSB rms"], rows), ""]
    rows = [(f"{b}", f"{lv}", f"{sp:.1f}", f"{sp - lv:.1f}") for b, lv, sp in quant]
    md += ["Quantisation spurs, time domain, ADC alone with no analogue noise (undithered worst case):", "",
           md_table(["bits", "tone dBFS", "largest spur dBFS", "spur dBc"], rows), ""]

    # ---- 3. front end
    rows = []
    for lna in ("bypass", "on"):
        for a in (0, 10, 20, 30):
            r = res[("front", lna, a)]
            rows.append((f"LNA {lna}", f"{a}", fmt(r["gain"]), fmt(r["nf"]), fmt(r["danl"]), fmt(r["iip3"]),
                         fmt(r["ip1"]), r["limits"].get("input P1dB", "-"), fmt(r["sfdr"]), fmt(r["ip1"] - r["floor"])))
    md += ["## 3. Input step attenuator and bypassable LNA", "",
           "ADRF5720 (2 dB loss estimated) -> HMC8410 or bypass (1 dB) -> LFCG-3000+ -> the improved chain.", "",
           md_table(["LNA", "attenuation dB", "gain", "NF", "DANL dBm/Hz", "IIP3 dBm", "input P1dB / FS dBm",
                     "set by", "SFDR 1 kHz", "compression to floor, dB"], rows), ""]
    ref = res[("adc", "improved", 12)]
    md += [f"Reference, improved chain as built (no DSA, no LNA, LFCN): NF {ref['nf']:.1f} dB, DANL {ref['danl']:.1f} "
           f"dBm/Hz, IIP3 {ref['iip3']:.1f} dBm, input at FS {ref['ip1']:.1f} dBm.", ""]

    # ---- 4. baseband gain
    rows = []
    for g in (-6, 6, 16, 26):
        r = res[("bbvga", g)]
        rows.append(("VGA", f"{g}", fmt(r["gain"]), fmt(r["nf"]), fmt(r["danl"]), fmt(r["iip3"]), fmt(r["ip1"]),
                     fmt(r["ip1"] - r["floor"]), r["limits"].get("input P1dB", "-"), r["limits"].get("IIP3", "-")))
    for a in (0, 10, 20):
        r = res[("bbdsa", a)]
        rows.append(("DSA + 14 dB driver", f"{14 - 1 - a}", fmt(r["gain"]), fmt(r["nf"]), fmt(r["danl"]), fmt(r["iip3"]),
                     fmt(r["ip1"]), fmt(r["ip1"] - r["floor"]), r["limits"].get("input P1dB", "-"),
                     r["limits"].get("IIP3", "-")))
    md += ["## 4. Gain control ahead of the ADC", "",
           "DSA (0 dB) -> HMC8410 -> LFCG-3000+ -> ADL5801 -> BPF -> ADL5380 (no IF gain block) -> baseband gain "
           "-> AAF -> ADC.", "",
           md_table(["baseband gain", "setting dB", "chain gain", "NF", "DANL", "IIP3", "input at FS",
                     "FS to floor in 1 kHz", "FS set by", "IIP3 set by"], rows), ""]
    rows = []
    for where in ("fixed IF gain (no BB gain)", "before", "after", "split"):
        a, b = res[("place", where, 1e6)], res[("place", where, 30e6)]
        rows.append((where, fmt(a["nf"]), fmt(a["iip3"]), fmt(b["iip3"]), b["limits"].get("IIP3", "-"),
                     fmt(a["ip1"]), fmt(b["ip1_blk"]), b["limits"].get("blocking DR, compression", "-")))
    md += ["Where the VGA (16 dB) sits against the AAF. Two tones 1 MHz and 2 MHz away (in the capture) and "
           "30 / 60 MHz away (outside it, inside the 150 MHz IF filter):", "",
           md_table(["placement", "NF", "IIP3, in capture", "IIP3, tones 30/60 MHz out", "set by",
                     "P1dB in capture", "P1dB blocker 30 MHz out", "set by"], rows), ""]

    rows = []
    for dg in (0, 0.1, 0.25, 0.5):
        rows.append((f"{dg}", *(f"{iq_image(dg, dp):.1f}" for dp in (0, 0.5, 1, 2))))
    md += ["I/Q image rejection, dB, when the I and Q gain stages differ on top of the ADL5380's own 0.1 dB / "
           "1.25 deg (gain step mismatch down the rows, phase across):", "",
           md_table(["added gain mismatch dB", "+0 deg", "+0.5 deg", "+1 deg", "+2 deg"], rows), ""]

    (HERE / "options.md").write_text("\n".join(md))
    plots(att, grid, worst, res)
    print(f"wrote options.md in {time.time() - t0:.0f} s")


def iq_image(dg, dp):
    """Image rejection of the ADL5380 model with extra gain and phase mismatch after it (same arithmetic)."""
    d = variant()
    dem = d["blocks"]["dem"]
    dem["gain_imbalance_db"] += dg
    dem["phase_imbalance_deg"] += dp
    c, _ = from_dict(d, HERE)
    return c["dem"].image_rejection_db()


def _specified(bits):
    d = yaml.safe_load((HERE / "sa_dc3g.yaml").read_text())
    d["blocks"]["adc"].update(ADCS[bits][1])
    d.pop("layout", None)
    return d


def plots(att, grid, worst, res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from hetsim.plot import C1, C2, C3, INK, INK2, SURFACE, _ax
    cols = {"lfcn": C1, "lfcg": C2, "printed": C3, "cascade": "#6a4ce2"}

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.0), facecolor=SURFACE)
    f = np.linspace(1e6, 26.5e9, 2000)
    for ax in (a1, a2):
        _ax(ax)
    for k, (_, lab) in LPFS.items():
        a1.plot(f / 1e9, -att[k](f), color=cols[k], lw=2, label=lab)
        a2.plot(grid / 1e9, -worst[k], color=cols[k], lw=2, label=lab)
    a1.axvspan(8.6, 11.6, color=INK2, alpha=0.08, lw=0)
    a1.text(10.1, 1, "image band", color=INK2, fontsize=8, ha="center", va="bottom")
    a1.axvline(5.8, color=INK2, lw=0.8, ls=":")
    a1.text(5.8, 1, "IF", color=INK2, fontsize=8, ha="center", va="bottom")
    a1.set_xlim(0, 26.5)
    a1.set_ylim(-100, 6)
    a1.set_xlabel("frequency (GHz)", color=INK)
    a1.set_ylabel("|S21| (dB)", color=INK)
    a1.set_title("Input low-pass options", color=INK, loc="left")
    fig.legend(*a1.get_legend_handles_labels(), frameon=False, fontsize=9, loc="lower center", ncol=4)
    a2.set_xlabel("tuned frequency (GHz)", color=INK)
    a2.set_ylabel("worst response the low-pass acts on (dBc)", color=INK)
    a2.set_title("Worst out-of-band response over the tuning range", color=INK, loc="left")
    a2.set_ylim(-100, 0)
    a2.axhline(-60, color=INK2, lw=0.8, ls=":")
    a2.set_xlim(0, 3)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(HERE / "opt_lowpass.png", dpi=130, facecolor=SURFACE)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 5), facecolor=SURFACE)
    _ax(ax)
    for lna, col in (("bypass", C1), ("on", C2)):
        xs = [res[("front", lna, a)]["danl"] for a in (0, 10, 20, 30)]
        ys = [res[("front", lna, a)]["ip1"] for a in (0, 10, 20, 30)]
        ax.plot(xs, ys, "-o", color=col, lw=2, ms=8, label=f"LNA {lna}")
        for a, x, y in zip((0, 10, 20, 30), xs, ys):
            ax.annotate(f"{a} dB", (x, y), textcoords="offset points", xytext=(8, -12), fontsize=8, color=INK2)
    r = res[("adc", "improved", 12)]
    ax.plot([r["danl"]], [r["ip1"]], "s", color=C3, ms=9, label="improved chain as built")
    ax.set_xlabel("DANL (dBm/Hz)", color=INK)
    ax.set_ylabel("input at ADC full scale or 1 dB compression (dBm)", color=INK)
    ax.set_title("Input attenuator and LNA: each setting moves the window", color=INK, loc="left")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(HERE / "opt_frontend.png", dpi=130, facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    main()
