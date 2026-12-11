"""DC-3 GHz analyser: the recommended line-up (sa_dc3g_recommended.yaml), checked and costed.

  1. operating states: input attenuation x LNA in/bypassed, and the gain options at baseband
  2. input-related spurious responses and residuals, against the improved chain of the first study
  3. dual-IF acquisition: stepping IF1 (both LOs) moves every response except the wanted one
  4. bill of materials for the signal path, by line-up

Writes recommended.md next to this file.   python examples/sa_dc3g/recommend_sa_dc3g.py
"""
from __future__ import annotations

import copy
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import yaml

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from explore_sa_dc3g import budget, vga
from run_sa_dc3g import IF1, OFF, USABLE, md_table, mechanism, shown_offset

from hetsim import from_dict
from hetsim.analysis import find_responses
from hetsim.spectrum import parse_label, vec_coeff

REC = yaml.safe_load((HERE / "sa_dc3g_recommended.yaml").read_text())
IMP = yaml.safe_load((HERE / "sa_dc3g_improved.yaml").read_text())
SPEC = yaml.safe_load((HERE / "sa_dc3g.yaml").read_text())
ATT_IL = REC["blocks"]["att"]["loss_db"]
TUNINGS = (100e6, 1e9, 2.5e9, 2.9e9)


def state(att=0.0, lna="on", d=None, drv=None, bits=None):
    """The recommended chain at one setting: att dB of input attenuation, LNA 'on' or 'bypass';
    drv: None (fixed driver), or ('vga', G) for an LMH6401-like VGA in its place; bits: 14 for an AD9251."""
    d = copy.deepcopy(d or REC)
    b = d["blocks"]
    b["att"]["loss_db"] = ATT_IL + att
    if lna == "bypass":
        b["lna"] = {"type": "attenuator", "loss_db": 0}
    if drv is not None:
        b["drv"] = vga(drv[1])
    if bits == 14:
        b["adc"].update(bits=14, snr_db=74.3 + 3, hd2_dbc=-90, hd3_dbc=-90)
    d.pop("layout", None)
    return d


def bare(d):
    d = copy.deepcopy(d)
    d.pop("layout", None)
    return d


def _budget(job):
    key, d, kw = job
    return key, budget(d, **kw)


# ---------------------------------------------------------------- responses
def _search(job):
    """One response search: (name, dict, F, view, kind). kind 'rf': every response before the ADC;
    'alias': only those the ADC folds in; 'resid'/'resid_alias': LO1 stepped with no input."""
    name, d, F, view, kind = job
    d = copy.deepcopy(d)
    d["blocks"]["dem"]["sideband"] = "upper" if view > 0 else "lower"
    c, st = from_dict(d, HERE)
    c["lo1"].set(0, freq=IF1 - F)
    c["ant"].set(0, freq=F + OFF)
    pre = "aaf.out"
    if kind.startswith("resid"):
        port = "adc.out" if kind == "resid_alias" else pre
        tab = find_responses(c, "lo1", port, USABLE, 2.795e9, 5.799e9, mute=["ant"], settings=st)
    else:
        port = "adc.out" if kind == "alias" else pre
        tab = find_responses(c, "ant", port, USABLE, 1e6, 30e9, settings=st)
    rows = []
    for r in tab.responses:
        if kind.endswith("alias") and "adc_FS" not in r.label:
            continue
        shown = shown_offset(view, r.out_freq, r.label)
        rows.append(dict(name=name, F=F, view=view, kind=kind, stim=r.freq, gain=r.gain_db, label=r.label,
                         mech=mechanism(r.label, F, r.freq, shown)))
    return rows


def worst_responses(rows, name, F):
    """Worst response (dBc) other than the wanted one and the I/Q image, and the I/Q image."""
    mine = [r for r in rows if r["name"] == name and r["F"] == F and not r["kind"].startswith("resid")]
    w = max(r["gain"] for r in mine if r["mech"] == "wanted")
    others = [r for r in mine if r["mech"] not in ("wanted", "I/Q image (ADL5380 imbalance)")]
    worst = max(others, key=lambda r: r["gain"])
    return w - worst["gain"], worst["mech"], worst["stim"]


def worst_residual(rows, name):
    """Strongest residual, referred to the input (dBm), from the wanted gain at 1 GHz."""
    mine = [r for r in rows if r["name"] == name and r["kind"].startswith("resid")]
    g = max(r["gain"] for r in rows if r["name"] == name and r["F"] == 1e9 and r["mech"] == "wanted")
    p_lo = 0.0
    r = max(mine, key=lambda r: r["gain"])
    return p_lo + r["gain"] - g, r["mech"], IF1 - r["stim"]


# ---------------------------------------------------------------- dual-IF acquisition
def dual_if(F, stim, m, shift=10e6):
    """Where the response of a fixed input at `stim` through LO1 harmonic m (m = 1, LO2 harmonic -1: the
    wanted path; m = -3: 3x1; m = -1: image; the product of the RF and LO1 coefficients) lands, as a signed baseband offset, and its level at the AAF
    output, with IF1 at 5.8 GHz and at 5.8 GHz + shift (LO1 and LO2 moved together)."""
    out = []
    for if1 in (IF1, IF1 + shift):
        d = state()
        d["blocks"]["ant"]["tones"][0].update(freq=stim, power=-40, band=["1MHz", "30GHz"])
        d["blocks"]["lo2"]["tones"][0]["freq"] = if1
        c, st = from_dict(d, HERE)
        c["lo1"].set(0, freq=if1 - F)
        best = None
        for t in c.simulate(st)["aaf.out"]:
            v = parse_label(t.label)
            n, a, k = (vec_coeff(v, x) for x in ("RF", "LO1", "LO2"))
            if abs(n) != 1 or a * n != m or "adc_FS" in t.label:
                continue
            off = abs(n * stim + a * (if1 - F) + k * if1)      # distance from the tuned frequency
            if abs(off) < 30e6 and (best is None or t.power_dbm > best[1]):
                best = (off, t.power_dbm)
        out.append(best)
    return out


# ---------------------------------------------------------------- bill of materials
# Approximate single-unit distributor prices, USD, from distributor listings (README links); "est." = estimate.
BOM = {
    "LFCN-3000+": 4, "LFCG-3000+": 5, "printed low-pass": 0, "ADL5801": 12, "ZVBP-5800-S+": 470, "BFCN-5750+": 14,
    "IF gain block (generic)": 5, "ADL5380": 12, "AAF, LC (I and Q)": 4, "roofing filter, LC (I and Q)": 4,
    "AD9231-40": 39, "AD9251-40": 45, "PE43711": 9, "ADRF5720": 140, "HMC8410": 55, "2x SPDT bypass (est.)": 20,
    "ADA4930-2 dual driver": 10, "2x LMH6401": 53,
}
LINEUPS = {
    "specified": ["LFCN-3000+", "ADL5801", "ZVBP-5800-S+", "ADL5380", "AD9231-40"],
    "improved (first study)": ["LFCN-3000+", "ADL5801", "ZVBP-5800-S+", "IF gain block (generic)", "ADL5380",
                               "AAF, LC (I and Q)", "AD9231-40"],
    "all options (ADRF5720, cavity BPF, VGAs)": ["ADRF5720", "HMC8410", "2x SPDT bypass (est.)", "LFCG-3000+",
                                                 "printed low-pass", "ADL5801", "ZVBP-5800-S+", "ADL5380",
                                                 "roofing filter, LC (I and Q)", "2x LMH6401", "AAF, LC (I and Q)",
                                                 "AD9251-40"],
    "recommended": ["PE43711", "HMC8410", "2x SPDT bypass (est.)", "LFCG-3000+", "printed low-pass", "ADL5801",
                    "BFCN-5750+", "ADL5380", "roofing filter, LC (I and Q)", "ADA4930-2 dual driver",
                    "AAF, LC (I and Q)", "AD9231-40"],
}


def fmt(x, nd=1):
    return "-" if x is None or not math.isfinite(x) else f"{x:.{nd}f}"


def main():
    t0 = time.time()
    md = ["# Recommended configuration: results", "", "Generated by `recommend_sa_dc3g.py`. Tuned to 1 GHz, RBW 1 kHz, "
          "two-tone offset 1 MHz unless a table says otherwise. Read with README.md, \"Recommended configuration\".", ""]
    jobs = [(("spec",), bare(SPEC), {}), (("imp",), bare(IMP), {})]
    for lna in ("on", "bypass"):
        for att in (0, 10, 20, 30):
            jobs.append((("rec", lna, att), state(att, lna), {}))
    jobs.append((("rec30", "on"), state(0, "on"), {"offset": 30e6}))
    jobs += [(("vga", g), state(0, "on", drv=("vga", g)), {}) for g in (6, 16, 26)]
    jobs += [(("rec14",), state(0, "on", bits=14), {})]
    lineups = {"improved": bare(IMP), "recommended": state()}
    searches = [(n, d, F, v, k) for n, d in lineups.items() for F in TUNINGS for v in (1, -1) for k in ("rf", "alias")]
    searches += [(n, d, 1e9, v, k) for n, d in lineups.items() for v in (1, -1) for k in ("resid", "resid_alias")]
    with ProcessPoolExecutor() as ex:
        res = dict(ex.map(_budget, jobs))
        rows = [r for rs in ex.map(_search, searches) for r in rs]

    # ---- 1. states
    out = []
    for lna in ("on", "bypass"):
        for att in (0, 10, 20, 30):
            r = res[("rec", lna, att)]
            out.append((f"LNA {lna}", f"{att}", fmt(r["nf"]), fmt(r["danl"]), fmt(r["iip3"]), fmt(r["ip1"]),
                        fmt(r["ip1"] - r["floor"]), fmt(r["sfdr"])))
    md += ["## Operating states", "", md_table(["LNA", "input attenuation dB", "NF", "DANL dBm/Hz", "IIP3 dBm",
                                                 "input at ADC full scale dBm", "full scale to floor (1 kHz) dB",
                                                 "SFDR (1 kHz) dB"], out), ""]
    r30 = res[("rec30", "on")]
    md += [f"Blocker 30 MHz outside the capture (inside the IF band-pass), LNA on: 1 dB compression at "
           f"{r30['ip1_blk']:.1f} dBm, set by {r30['limits'].get('blocking DR, compression')}.", ""]
    out = []
    for key, lab in ((("spec",), "specified"), (("imp",), "improved (first study)"), (("rec", "on", 0), "recommended, LNA on"),
                     (("rec", "bypass", 0), "recommended, LNA bypassed"), (("rec14",), "recommended with AD9251 (14-bit)"),
                     *[(("vga", g), f"recommended, LMH6401 at {g} dB in place of the driver") for g in (6, 16, 26)]):
        r = res[key]
        out.append((lab, fmt(r["nf"]), fmt(r["danl"]), fmt(r["iip3"]), fmt(r["ip1"]), fmt(r["ip1"] - r["floor"])))
    md += ["## Against the other line-ups (0 dB input attenuation)", "",
           md_table(["line-up", "NF", "DANL dBm/Hz", "IIP3 dBm", "input at full scale dBm", "full scale to floor dB"], out), ""]

    # ---- 2. responses
    out = []
    for F in TUNINGS:
        cells = [f"{F / 1e9:g}"]
        for n in lineups:
            rej, mech, stim = worst_responses(rows, n, F)
            cells += [f"{-rej:.1f}", f"{mech} at {stim / 1e9:.3f} GHz"]
        out.append(cells)
    md += ["## Spurious responses (both halves of the capture; I/Q image excluded, it is the same in both)", "",
           md_table(["tuned GHz", "improved dBc", "worst, improved", "recommended dBc", "worst, recommended"], out), ""]
    out = []
    for n in lineups:
        p, mech, f = worst_residual(rows, n)
        out.append((n, f"{p:.1f}", mech, f"{f / 1e9:.4f}"))
    md += ["## Residuals (no input; LO1 stepped over its range), strongest, referred to the input", "",
           md_table(["line-up", "dBm", "mechanism", "tuned to GHz"], out), ""]

    # ---- 3. dual-IF acquisition
    out = []
    cases = [(1e9, 1e9 + 4e6, 1, "wanted"), (2.95e9, 2 * IF1 - 3 * 2.95e9 - 4e6, -3, "3x1, input inside the band"),
             (1e9, 2 * IF1 - 1e9 + 4e6, -1, "first-mixer image")]
    for F, stim, m, what in cases:
        ra, rb = dual_if(F, stim, m)
        out.append((what, f"{F / 1e9:g}", f"{stim / 1e9:.4f}",
                    f"{ra[0] / 1e6:.2f} MHz, {ra[1]:.1f} dBm" if ra else "-",
                    f"{rb[0] / 1e6:.2f} MHz, {rb[1]:.1f} dBm" if rb else "-"))
    md += ["## Dual-IF acquisition: IF1 5.80 then 5.81 GHz (LO1 and LO2 moved together), -40 dBm input", "",
           md_table(["response", "tuned GHz", "input GHz", "distance from tuned frequency, level at AAF output: IF1 = 5.80 GHz", "IF1 = 5.81 GHz"], out), ""]

    # ---- 4. BOM
    out = []
    for name, parts in LINEUPS.items():
        out.append((name, f"${sum(BOM[p] for p in parts):,}", ", ".join(f"{p} ${BOM[p]}" for p in parts)))
    md += ["## Signal-path parts, approximate single-unit prices (synthesisers, clocks, power and FPGA excluded)", "",
           md_table(["line-up", "total", "parts"], out), ""]

    (HERE / "recommended.md").write_text("\n".join(md))
    print(f"wrote recommended.md in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
