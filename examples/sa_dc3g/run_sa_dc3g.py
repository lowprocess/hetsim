"""DC-3 GHz spectrum analyser: LFCN-3000+ -> ADL5801 -> ZVBP-5800-S+ -> ADL5380 -> AD9231-40.

Runs the analyses behind README.md in this folder, for the specified chain (sa_dc3g.yaml) and for the
same chain with an IF gain block and a baseband anti-alias filter (sa_dc3g_improved.yaml):

  1. receiver budget across the tuning range: gain, noise figure / DANL, IIP3, compression, SFDR
  2. input-related spurious responses at three tunings, both halves of the complex capture
  3. residual responses (no input), found by stepping LO1 across its range
  4. a two-tone check of the budget's IIP3 with the tone solver
  5. a displayed capture for a test scene

Writes results.md (tables) and three PNGs next to this file.  python examples/sa_dc3g/run_sa_dc3g.py
"""
from __future__ import annotations

import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

from hetsim import from_dict
from hetsim.analysis import find_responses
from hetsim.budget import receiver_budget
from hetsim.spectrum import parse_label, vec_coeff
from hetsim.units import fmt_freq

HERE = Path(__file__).parent
IF1 = 5.8e9           # first IF = LO2
OFF = 5e6             # the test tone sits this far above the tuned frequency
FS = 40e6             # AD9231 sample rate (complex capture: -20..+20 MHz)
USABLE = (0.5e6, 16e6)   # each half of the capture that is displayed
VARIANTS = {"specified": ("sa_dc3g.yaml", "dbw.out"), "improved": ("sa_dc3g_improved.yaml", "aaf.out")}
TUNINGS = (100e6, 1e9, 2.9e9)
RBW = 1e3


def build(variant, sideband="upper", tones=None):
    d = yaml.safe_load((HERE / VARIANTS[variant][0]).read_text())
    if tones is not None:
        d["blocks"]["ant"]["tones"] = tones
    d["blocks"]["dem"]["sideband"] = sideband
    c, st = from_dict(d, HERE)
    return c, st


def tune(c, F, off=OFF):
    """Tuned (centre) frequency F: LO1 = IF1 - F, and the first input tone at F + off."""
    c["lo1"].set(0, freq=IF1 - F)
    c["ant"].set(0, freq=F + off)


# ---------------------------------------------------------------- classification
def mechanism(label: str, F: float | None = None, stim: float | None = None, shown: float | None = None) -> str:
    """What produced a response. For the 1x1 path through both conversions, wanted or I/Q image depends on
    which half of the capture it is shown in, so give F (tuned), stim (input) and shown (displayed offset)."""
    v = parse_label(label)
    rf, lo1, lo2, fs = (vec_coeff(v, s) for s in ("RF", "LO1", "LO2", "adc_FS"))
    if not rf:
        what = "LO1 feedthrough" if abs(lo1) == 1 else f"LO1 harmonic {abs(lo1)}"
        return what + (", ADC alias" if fs else "")
    if fs:
        return "ADC alias" if (abs(lo1), abs(rf)) == (1, 1) else f"ADC alias of a spur ({abs(lo1)}x{abs(rf)})"
    if lo1 == 0:
        return "IF feedthrough"
    if (abs(lo1), abs(rf)) == (1, 1):
        if lo1 * rf > 0 and lo2 * lo1 < 0:
            if shown is None:
                return "wanted"
            return "wanted" if abs(shown - (stim - F)) < 1e3 else "I/Q image (ADL5380 imbalance)"
        if lo1 * rf < 0 and lo2 * rf < 0:
            return "first-mixer image"
        return "demodulator sum product"
    if abs(lo1) == 1:
        return f"input harmonic ({abs(rf)}x RF, mixer 1x{abs(rf)})"
    return f"mixer {abs(lo1)}x{abs(rf)} spur"


def shown_offset(view: int, out_freq: float, label: str) -> float:
    """Signed offset from the tuned frequency at which the analyser displays a response.

    The model draws one half of the complex capture (view +1: upper, -1: lower) and its ADC folds into
    the first Nyquist zone. A complex I/Q pair instead aliases modulo fs, so a product whose canonical
    label carries +adc_FS lands on the other half: same level and |offset|, mirrored side."""
    k = vec_coeff(parse_label(label), "adc_FS")
    return view * out_freq * (-1 if k > 0 else 1)


# ---------------------------------------------------------------- worker tasks
def _responses(task):
    variant, kind, F, view = task
    c, st = build(variant, "upper" if view > 0 else "lower")
    tune(c, F)
    pre_port = VARIANTS[variant][1]
    if kind.startswith("resid"):
        port = "adc.out" if kind == "resid_alias" else pre_port
        tab = find_responses(c, "lo1", port, USABLE, 2.795e9, 5.799e9, mute=["ant"], settings=st)
    else:
        port = "adc.out" if kind == "alias" else pre_port
        tab = find_responses(c, "ant", port, USABLE, 1e6, 25e9, settings=st)
    rows = []
    for r in tab.responses:
        if kind in ("alias", "resid_alias") and "adc_FS" not in r.label:
            continue   # the pre-ADC search covers those exactly
        rows.append(dict(variant=variant, kind=kind, F=F, view=view, stim=r.freq, gain=r.gain_db,
                         label=r.label, out=r.out_freq, shown=shown_offset(view, r.out_freq, r.label)))
        rows[-1]["mech"] = mechanism(r.label, F, r.freq, rows[-1]["shown"])
    return rows


def _budget(task):
    variant, F = task
    c, st = build(variant)
    tune(c, F)
    b = receiver_budget(c, "ant", "RF", "adc.out", bw=RBW, offset=1e6, settings=st)
    return dict(variant=variant, F=F, gain=b.gain_db, nf=b.nf_db, danl=b.floor_dbm - 10 * math.log10(b.noise_bw_hz),
                iip3=b.iip3_dbm, iip3_by=_set_by(b, "iip3"), ip1db=b.ip1db_dbm, sfdr=b.sfdr_db,
                rej=b.rejection_db, rej_at=b.rejection_at, nf_by=_set_by(b, "nf"))


def _set_by(b, what):
    stages = b.stages
    if what == "nf":
        jumps = [(s.cum_nf_db - p.cum_nf_db, s.block) for p, s in zip(stages, stages[1:])]
    else:
        jumps = [(p.cum_iip3_dbm - s.cum_iip3_dbm if math.isfinite(p.cum_iip3_dbm) else 99, s.block)
                 for p, s in zip(stages, stages[1:]) if math.isfinite(s.cum_iip3_dbm)]
    return max(jumps)[1] if jumps else stages[0].block


# ---------------------------------------------------------------- single runs
def two_tone(variant, F=1e9, p=None):
    """IIP3 from a two-tone run of the tone solver at the ADC: tones at F+3 and F+4 MHz."""
    p = p if p is not None else (-10.0 if variant == "specified" else -24.0)
    tones = [{"name": "RF", "freq": F + 3e6, "power": p}, {"name": "RF2", "freq": F + 4e6, "power": p}]
    c, st = build(variant, tones=tones)
    c["lo1"].set(0, freq=IF1 - F)
    s = c.simulate(st)["adc.out"]
    fund = s.power("LO1 + RF - LO2")
    im3 = max(s.power("2*RF + LO1 - LO2 - RF2"), s.power("2*RF2 + LO1 - LO2 - RF"))
    return p, fund, im3, p + (fund - im3) / 2


def scene(variant, F=1e9):
    """A test scene at tuning F: wanted -30 dBm at F+5 MHz, a -30 dBm tone at F-7 MHz (shows the I/Q image),
    and a -30 dBm tone at F+30 MHz, outside the capture (shows aliasing)."""
    tones = [{"name": "RF", "freq": F + 5e6, "power": -30}, {"name": "RF2", "freq": F - 7e6, "power": -30},
             {"name": "RF3", "freq": F + 30e6, "power": -30}]
    lines = []
    for view, sb in ((1, "upper"), (-1, "lower")):
        c, st = build(variant, sb, tones)
        c["lo1"].set(0, freq=IF1 - F)
        fsdbm = c["adc"].fsdbm
        for t in c.simulate(st)["adc.out"]:
            if t.freq <= FS / 2 and t.power_dbm > fsdbm - 130:
                lines.append((shown_offset(view, t.freq, t.label), t.power_dbm - fsdbm, t.label))
    return lines


SCENE_IN = {"RF": 5e6, "RF2": -7e6, "RF3": 30e6}   # offsets of the scene's inputs from the tuned frequency


def describe(shown: float, label: str) -> str:
    """Plain words for a line in the scene's capture."""
    v = parse_label(label)
    ins = [s for s in SCENE_IN if vec_coeff(v, s)]
    if len(ins) != 1 or abs(vec_coeff(v, ins[0])) != 1:
        return " / ".join(f"{SCENE_IN[s] / 1e6:+.0f}" for s in ins) + " MHz inputs: intermod"
    off = SCENE_IN[ins[0]]
    what = f"{off / 1e6:+.0f} MHz input"
    if vec_coeff(v, "adc_FS"):
        what = "alias of " + what
    elif abs(shown + off) < 1e3:
        what = "I/Q image of " + what
    return what


# ---------------------------------------------------------------- report
def md_table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(out)


def main():
    t0 = time.time()
    grid = sorted(set(np.round(np.geomspace(1e6, 2.995e9, 22), -3)) | set(TUNINGS))
    btasks = [(v, F) for v in VARIANTS for F in grid]
    rtasks = [(v, k, F, view) for v in VARIANTS for F in TUNINGS for k in ("pre", "alias") for view in (1, -1)]
    rtasks += [(v, k, 1e9, view) for v in VARIANTS for k in ("resid_pre", "resid_alias") for view in (1, -1)]
    with ProcessPoolExecutor() as ex:
        rfut = ex.map(_responses, rtasks)
        budgets = list(ex.map(_budget, btasks))
        resp = [row for rows in rfut for row in rows]
    print(f"analyses done in {time.time() - t0:.0f} s")

    md = ["# Results: DC-3 GHz analyser (generated by run_sa_dc3g.py)", ""]

    # 1. budget across the band
    for v in VARIANTS:
        rows = [(fmt_freq(b["F"]), f"{b['gain']:.2f}", f"{b['nf']:.1f}", f"{b['danl']:.1f}",
                 f"{b['danl'] + 30:.1f}", f"{b['iip3']:.1f}", f"{b['ip1db']:.1f}", f"{b['sfdr']:.1f}",
                 f"{b['rej']:.1f} at {fmt_freq(b['rej_at'])}" if b["rej"] is not None else "-")
                for b in budgets if b["variant"] == v]
        md += [f"## Budget across the band: {v}", "",
               md_table(["tuned to", "gain dB", "NF dB", "DANL dBm/Hz", "DANL dBm (1 kHz)", "IIP3 dBm",
                         "IP1dB / clip dBm", "SFDR dB (1 kHz)", "worst m x 1 response (dB down)"], rows), ""]

    # 2. spurious responses
    for v in VARIANTS:
        for F in TUNINGS:
            rs = [r for r in resp if r["variant"] == v and r["F"] == F and not r["kind"].startswith("resid")]
            wanted = max(r["gain"] for r in rs if r["mech"] == "wanted")
            best = {}
            for r in rs:
                if r["mech"] == "wanted":
                    continue
                key = (r["mech"], round(r["stim"] / 20e6))
                if key not in best or best[key]["gain"] < r["gain"]:
                    best[key] = r
            rows = sorted(best.values(), key=lambda r: -r["gain"])
            rows = [(fmt_freq(r["stim"]), f"{r['shown'] / 1e6:+.2f}", f"{r['gain'] - wanted:.1f}", r["mech"], f"`{r['label']}`")
                    for r in rows if r["gain"] - wanted > -100][:14]
            md += [f"## Spurious responses: {v}, tuned to {fmt_freq(F)}", "",
                   f"Responses down to 100 dBc. 'shown at' is the displayed offset from {fmt_freq(F)}; the wanted "
                   f"response has {wanted:.2f} dB gain.", "",
                   md_table(["input at", "shown at MHz", "dBc", "mechanism", "product"], rows), ""]

    # 3. residuals
    for v in VARIANTS:
        rs = [r for r in resp if r["variant"] == v and r["kind"].startswith("resid")]
        g = next(b["gain"] for b in budgets if b["variant"] == v and b["F"] == 1e9)
        best = {}
        for r in rs:
            key = (r["label"], round(r["stim"] / 10e6))
            if key not in best or best[key]["gain"] < r["gain"]:
                best[key] = r
        rows = sorted(best.values(), key=lambda r: -r["gain"])
        rows = [(fmt_freq(IF1 - r["stim"]), f"{r['shown'] / 1e6:+.2f}", f"{r['gain'] - g:.1f}", r["mech"],
                 f"`{r['label']}`") for r in rows if r["gain"] - g > -140][:10]
        md += [f"## Residual responses (no input): {v}", "",
               "LO1 at 0 dBm; level referred to the input, dBm.", "",
               md_table(["tuned to", "shown at MHz", "dBm at input", "mechanism", "product"], rows), ""]

    # 4. two-tone check
    rows = []
    for v in VARIANTS:
        p, fund, im3, iip3 = two_tone(v)
        b = next(b for b in budgets if b["variant"] == v and b["F"] == 1e9)
        rows.append((v, f"{p:.0f}", f"{fund:.1f}", f"{im3:.1f}", f"{iip3:.1f}", f"{b['iip3']:.1f}"))
    md += ["## Two-tone check at 1 GHz (tone solver vs budget)", "",
           md_table(["variant", "each tone dBm", "fundamental at ADC dBm", "IM3 at ADC dBm", "IIP3 from run", "IIP3 budget"], rows), ""]

    # 5. time-domain cross-check: real I and Q branches, sampled and quantised by a 12-bit ADC
    F = 1e9
    tones = [{"name": "RF", "freq": F + 5e6, "power": -30}, {"name": "RF2", "freq": F - 7e6, "power": -30}]
    c, st = build("improved", "upper", tones)
    c["lo1"].set(0, freq=IF1 - F)
    td = c.simulate_td(st, resolution="1MHz", fmax="30GHz")["adc.out"]
    tone = c.simulate(st)["adc.out"]
    rows = []
    for f, lab, what in ((5e6, "LO1 + RF - LO2", "wanted, -30 dBm at F + 5 MHz"),
                         (7e6, "LO2 - LO1 - RF2", "I/Q image of -30 dBm at F - 7 MHz")):
        p_td = td.power_at(f)
        rows.append((what, f"{tone.power(lab):.2f}", f"{p_td:.2f}"))
    md += ["## Time-domain cross-check (improved, tuned to 1 GHz, upper half)", "",
           md_table(["line", "tone solver dBm", "time domain dBm"], rows), ""]

    (HERE / "results.md").write_text("\n".join(md))
    plots(budgets, resp)
    print(f"wrote results.md and plots in {time.time() - t0:.0f} s")


# ---------------------------------------------------------------- plots
def plots(budgets, resp):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from hetsim.plot import C1, C2, GRID, INK, INK2, SURFACE, _ax, _labels
    colours = {"specified": C1, "improved": C2}
    names = {"specified": "as specified", "improved": "+ IF gain + anti-alias filter"}

    # gain and DANL across the band
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), facecolor=SURFACE)
    for ax, key, ylabel, title in ((axes[0], "gain", "dB", "Gain, input to ADC"),
                                   (axes[1], "danl", "dBm/Hz", "Displayed average noise level (DANL)")):
        _ax(ax)
        for v in VARIANTS:
            bs = [b for b in budgets if b["variant"] == v]
            ax.plot([b["F"] / 1e9 for b in bs], [b[key] for b in bs], color=colours[v], lw=2, marker="o", ms=4,
                    label=names[v])
        ax.set_xscale("log")
        ax.set_xlabel("tuned frequency (GHz)", color=INK2)
        ax.set_ylabel(ylabel, color=INK2)
        ax.set_title(title, color=INK, loc="left", fontsize=11)
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(HERE / "sa_gain_danl.png", dpi=130)

    # spurious response map at 1 GHz
    fig, axes = plt.subplots(2, 1, figsize=(11, 7.5), sharex=True, facecolor=SURFACE)
    for ax, v in zip(axes, VARIANTS):
        _ax(ax)
        rs = [r for r in resp if r["variant"] == v and r["F"] == 1e9 and not r["kind"].startswith("resid")]
        wanted = max(r["gain"] for r in rs if r["mech"] == "wanted")
        best = {}
        for r in rs:
            key = (r["mech"], round(r["stim"] / 20e6))
            if key not in best or best[key]["gain"] < r["gain"]:
                best[key] = r
        pts = [(r["stim"] / 1e9, r["gain"] - wanted, r["mech"]) for r in best.values() if r["gain"] - wanted > -110]
        for x, y, _ in pts:
            ax.plot([x, x], [-110, y], color=colours[v], lw=1.5)
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "o", color=colours[v], ms=5)
        seen, notes = {"wanted"}, []
        for x, y, m in sorted(pts, key=lambda p: -p[1]):
            if m in seen or m.startswith("ADC alias of") or len(seen) > 7:
                continue
            seen.add(m)
            notes.append((x * 1e9, y, m))
        _labels(ax, notes, 1e9, 25)
        ax.axvspan(0, 3, color=GRID, alpha=0.5, lw=0)
        ax.set_ylim(-110, 5)
        ax.set_ylabel("dB relative to wanted", color=INK2)
        ax.set_title(f"Input frequencies that reach the display when tuned to 1 GHz: {names[v]}",
                     color=INK, loc="left", fontsize=11)
    axes[1].set_xlabel("input frequency (GHz); shaded: the 0-3 GHz input band", color=INK2)
    fig.tight_layout()
    fig.savefig(HERE / "sa_spurious_1GHz.png", dpi=130)

    # the displayed capture for the test scene
    fig, axes = plt.subplots(2, 1, figsize=(11, 7.5), sharex=True, facecolor=SURFACE)
    for ax, v in zip(axes, VARIANTS):
        _ax(ax)
        b = next(b for b in budgets if b["variant"] == v and b["F"] == 1e9)
        c, _ = build(v)
        floor = b["danl"] + b["gain"] + 10 * math.log10(10e3) - c["adc"].fsdbm   # dBFS in a 10 kHz RBW
        lines = scene(v)
        for x, y, lab in lines:
            ax.plot([x / 1e6] * 2, [-140, y], color=colours[v], lw=1.5)
        ax.plot([x / 1e6 for x, _, _ in lines], [y for _, y, _ in lines], "o", color=colours[v], ms=4)
        _labels(ax, [(x, y, describe(x, lab)) for x, y, lab in sorted(lines, key=lambda p: -p[1])[:6]], 1e6, 90)
        ax.axhline(floor, color=INK2, lw=1, ls="--")
        ax.annotate(f"noise floor, 10 kHz RBW ({floor:.0f} dBFS)", (19.5, floor), xytext=(0, 4), ha="right",
                    textcoords="offset points", fontsize=8, color=INK2)
        ax.set_xlim(-20, 20)
        ax.set_ylim(-140, 5)
        ax.set_ylabel("dBFS", color=INK2)
        ax.set_title(f"Displayed capture, tuned to 1 GHz: {names[v]}", color=INK, loc="left", fontsize=11)
    axes[1].set_xlabel("offset from 1 GHz (MHz). Inputs: -30 dBm at +5 MHz, -7 MHz and +30 MHz (outside the capture)",
                       color=INK2)
    fig.tight_layout()
    fig.savefig(HERE / "sa_capture_1GHz.png", dpi=130)


if __name__ == "__main__":
    main()
