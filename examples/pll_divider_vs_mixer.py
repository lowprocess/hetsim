"""Two ways to close a phase-locked loop on 1.05 GHz, from the same 10 MHz reference, phase detector, VCO and
loop bandwidth: a divider in the feedback path (pll_divider_loop.yaml), and a mixer (pll_offset_loop.yaml).

    divider loop   VCO / 105 = 10 MHz                      the loop gain sees N = 105
    offset loop    (VCO - 1 GHz) / 5 = 10 MHz              the loop gain sees N = 5

    python examples/pll_divider_vs_mixer.py     # prints the comparison, writes examples/pll_divider_vs_mixer.png
"""
from pathlib import Path

import numpy as np

from hetsim import VCO, Attenuator, LoopFilter, Source, load
from hetsim.units import fmt_freq

HERE = Path(__file__).parent
OFFSETS = (1e3, 1e4, 1e5, 1e6)


def loops():
    return load(HERE / "pll_divider_loop.yaml")[0], load(HERE / "pll_offset_loop.yaml")[0]


def row(label, *cells):
    print(f"  {label:<34}" + "".join(f"{c:>22}" for c in cells))


def main():
    div, off = loops()
    rd, ro = div.simulate(), off.simulate()
    pd, po = rd.plls["vco"], ro.plls["vco"]

    print("Same reference, detector, VCO and 200 kHz loop; both locked at", fmt_freq(pd.freq), "\n")
    row("", "divider loop", "offset (mixer) loop")
    row("feedback", "LO/105", po.feedback_text)
    row("N the loop gain sees", f"{pd.n:g}", f"{po.n:g}")
    row("reference and detector noise x N", f"+{20 * np.log10(pd.n):.1f} dB", f"+{20 * np.log10(po.n):.1f} dB")
    for f in OFFSETS:
        row(f"phase noise at {fmt_freq(f)}", f"{pd.phase_noise(f):.1f} dBc/Hz", f"{po.phase_noise(f):.1f} dBc/Hz")
    row("rms phase, 100 Hz to 10 MHz", f"{pd.integrated_noise()[0]:.3f}°", f"{po.integrated_noise()[0]:.3f}°")
    row("rms jitter", f"{pd.integrated_noise()[1] * 1e15:.0f} fs", f"{po.integrated_noise()[1] * 1e15:.0f} fs")
    row("reference spur at 10 MHz", f"{pd.spurs()[0][1]:.1f} dBc", f"{po.spurs()[0][1]:.1f} dBc")
    k = lambda p: p.zpk[2]  # noqa: E731
    row("loop filter gain for that bandwidth", "1 (reference)", f"x {k(po) / k(pd):.3f} ({20 * np.log10(k(po) / k(pd)):.1f} dB)")

    print("\nWhat sets the noise inside the loop, at 10 kHz (dBc/Hz):")
    for name, p in (("divider loop", pd), ("offset loop", po)):
        parts = ", ".join(f"{k_} {p.phase_noise(1e4, k_):.1f}" for k_ in p.noise if k_ != "total")
        print(f"  {name:<14}{parts}  ->  total {p.phase_noise(1e4):.1f}")

    print("\nThe offset loop is only as clean as its offset oscillator, whose noise goes straight to the output:")
    for worse in (0, 10, 20, 30):
        c = loops()[1]
        base = c["offset"].tones[0].phase_noise
        c.replace("offset", Source(tones=[{"name": "OFS", "freq": "1GHz", "power": 7,
                                           "phase_noise": [[f, v + worse] for f, v in base]}]))
        p = c.pll("vco")
        print(f"  offset oscillator {worse:>2} dB noisier: {p.phase_noise(1e4):7.1f} dBc/Hz at 10 kHz, "
              f"{p.integrated_noise()[0]:.3f}° rms")
    print(f"  the divider loop, for comparison:      {pd.phase_noise(1e4):7.1f} dBc/Hz at 10 kHz, {pd.integrated_noise()[0]:.3f}° rms")

    print("\nThe offset oscillator also leaks out through the mixer and the splitter:")
    lo = ro["split.a"].power("LO")
    print(f"  with a 40 dB buffer ahead of the mixer   {ro['split.a'].power('OFS') - lo:7.1f} dBc at 1 GHz, 50 MHz from the carrier")
    bare = loops()[1]
    bare.replace("buf", Attenuator(loss_db=0))
    r = bare.simulate()
    print(f"  without it                               {r['split.a'].power('OFS') - r['split.a'].power('LO'):7.1f} dBc")
    print(f"  the divider loop has no such spur; its reference spur is {pd.spurs()[0][1]:.1f} dBc")

    print("\nA mixer makes a sum and two differences, so the offset loop has more than one place to lock:")
    wide = loops()[1]
    wide.replace("vco", VCO(f0="1.0GHz", kvco="20MHz", power_dbm=10, name="LO"))      # no tuning range to choose with
    print("  " + wide.simulate().warning_text().replace("\n", "\n  "))

    print("\nLocking from 20 MHz away (1.03 GHz):")
    td, to = pd.transient(start="1.03GHz", duration=150e-6), po.transient(start="1.03GHz", duration=150e-6)
    for name, p, tr in (("divider loop", pd, td), ("offset loop", po, to)):
        print(f"  {name:<14}error at the detector {fmt_freq(20e6 / p.n, 3):>9}: {tr.cycle_slips:>2} cycle slips, "
              f"within 1 ppm after {tr.lock_time() * 1e6:.1f} µs")

    print("\nThe filters are not interchangeable. The divider loop's order-2 filter, as components, in each loop:")
    d2 = loops()[0]
    d2.replace("lf", LoopFilter(order=2, bw="200kHz", phase_margin_deg=50))
    d2.resolve()
    parts = d2["lf"].components()
    for name, c in (("divider loop", loops()[0]), ("offset loop", loops()[1])):
        c.replace("lf", LoopFilter(order=2, **parts))
        p = c.simulate().plls["vco"]
        print(f"  {name:<14}bandwidth {fmt_freq(p.bandwidth, 3):>9}, phase margin {p.phase_margin:5.1f}°"
              + ("" if p.locked and not p.warnings else "   <- " + (p.warnings[0].split(":")[0] if p.warnings else "")))

    plot(pd, po, td, to, off)


def plot(pd, po, td, to, off):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from hetsim.plot import C1, C2, C3, INK, INK2, SURFACE, _ax
    except ImportError:
        return
    from hetsim.pll import _extended
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), facecolor=SURFACE)
    ax = _ax(axes[0])
    f = np.geomspace(100, 1e7, 200)
    ax.semilogx(f, _extended(off["vco"].pn_free)(f), color=INK2, linewidth=1, linestyle="--", label="VCO free-running")
    ax.semilogx(pd.offsets, pd.noise["total"], color=C1, linewidth=2, label="divider loop, N = 105")
    ax.semilogx(po.offsets, po.noise["total"], color=C2, linewidth=2, label="offset loop, N = 5")
    ax.set_ylim(-165, -70)
    ax.set_xlabel("offset (Hz)", color=INK2)
    ax.set_ylabel("phase noise (dBc/Hz)", color=INK2)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    ax.set_title("the same 1.05 GHz, reference, detector, VCO and 200 kHz loop", fontsize=10, color=INK, loc="left")

    ax = _ax(axes[1])
    names = {"reference": "reference x 5", "detector": "detector x 5", "offset": "offset oscillator, as it is", "vco": "VCO"}
    for (k, y), col in zip(((k, v) for k, v in po.noise.items() if k != "total"), (C1, C3, INK2, "#6a4ce2")):
        ax.semilogx(po.offsets, y, color=col, linewidth=1.3, label=names.get(k, k))
    ax.semilogx(po.offsets, po.noise["total"], color=C2, linewidth=2.2, label="total")
    ax.set_ylim(-175, -70)
    ax.set_xlabel("offset (Hz)", color=INK2)
    ax.set_ylabel("phase noise (dBc/Hz)", color=INK2)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    ax.set_title("offset loop: what its noise is made of", fontsize=10, color=INK, loc="left")

    ax = _ax(axes[2])
    ax.plot(td.t * 1e6, (td.freq - td.target) / 1e6, color=C1, linewidth=1.8, label=f"divider loop: {td.cycle_slips} cycle slips")
    ax.plot(to.t * 1e6, (to.freq - to.target) / 1e6, color=C2, linewidth=1.8, label=f"offset loop: {to.cycle_slips} cycle slips")
    ax.set_xlim(0, 90)
    ax.set_xlabel("time (µs)", color=INK2)
    ax.set_ylabel("frequency error (MHz)", color=INK2)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="lower right")
    ax.set_title("locking from 1.03 GHz, 20 MHz away", fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(HERE / "pll_divider_vs_mixer.png", dpi=110)
    print(f"\nwrote {HERE / 'pll_divider_vs_mixer.png'}")


if __name__ == "__main__":
    main()
