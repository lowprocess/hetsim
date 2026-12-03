"""Two ways to close a phase-locked loop on 1.05 GHz, from the same 10 MHz reference, phase detector and VCO: a
divider in the feedback path (pll_divider_loop.yaml), and a mixer (pll_offset_loop.yaml). First with one loop
filter specification for both, to compare like with like; then with a filter chosen for each, which is what the
netlists carry.

    divider loop   VCO / 105 = 10 MHz, against the reference          the loop gain sees N = 105
    offset loop    VCO - 1 GHz = 50 MHz, against the reference x 5    the loop gain sees N = 1

    python examples/pll_divider_vs_mixer.py     # prints the comparison, writes examples/pll_divider_vs_mixer.png
"""
from pathlib import Path

import numpy as np

from hetsim import VCO, Attenuator, Filter, LoopFilter, PhaseDetector, Source, load, optimise_loop_filter
from hetsim.units import fmt_freq, parse_freq

HERE = Path(__file__).parent
OFFSETS = (1e3, 1e4, 1e5, 1e6)


SAME = dict(order=3, bw="200kHz", phase_margin_deg=50)      # one loop filter specification for both, to compare like with like


def loops(same: bool = True):
    """The two example loops: with the same 200 kHz, 50 degree loop filter, or each with the netlist's own."""
    div, off = load(HERE / "pll_divider_loop.yaml")[0], load(HERE / "pll_offset_loop.yaml")[0]
    if same:
        div.replace("lf", LoopFilter(**SAME))
        off.replace("lf", LoopFilter(**SAME))
    return div, off


def lock_text(tr) -> str:
    t = tr.lock_time()
    slips = f", {tr.cycle_slips} cycle slips" if tr.cycle_slips else ""
    return (f"within 1 ppm after {t * 1e6:.1f} µs" if t is not None else f"not locked after {tr.t[-1] * 1e6:.0f} µs") + slips


def row(label, *cells):
    print(f"  {label:<34}" + "".join(f"{c:>22}" for c in cells))


def main():
    div, off = loops()
    rd, ro = div.simulate(), off.simulate()
    pd, po = rd.plls["vco"], ro.plls["vco"]

    print("Same reference, detector, VCO and 200 kHz, 50° loop filter; both locked at", fmt_freq(pd.freq), "\n")
    row("", "divider loop", "offset (mixer) loop")
    row("feedback", "LO/105", po.feedback_text)
    row("comparison frequency", fmt_freq(pd.f_pd), fmt_freq(po.f_pd))
    row("N the loop gain sees", f"{pd.n:g}", f"{po.n:g}")
    row("reference noise at the output", f"x {pd.n / pd.r:g}, +{20 * np.log10(pd.n / pd.r):.1f} dB",
        f"x {po.n / po.r:g}, +{20 * np.log10(po.n / po.r):.1f} dB")
    row("detector noise at the output", f"{pd.phase_noise(1e4, 'detector'):.1f} dBc/Hz", f"{po.phase_noise(1e4, 'detector'):.1f} dBc/Hz")
    for f in OFFSETS:
        row(f"phase noise at {fmt_freq(f)}", f"{pd.phase_noise(f):.1f} dBc/Hz", f"{po.phase_noise(f):.1f} dBc/Hz")
    row("rms phase, 100 Hz to 10 MHz", f"{pd.integrated_noise()[0]:.3f}°", f"{po.integrated_noise()[0]:.3f}°")
    row("rms jitter", f"{pd.integrated_noise()[1] * 1e15:.0f} fs", f"{po.integrated_noise()[1] * 1e15:.0f} fs")
    row("reference spur", f"{pd.spurs()[0][1]:.1f} dBc at {fmt_freq(pd.f_pd)}", f"{po.spurs()[0][1]:.1f} dBc at {fmt_freq(po.f_pd)}")
    row("hump in the phase noise", f"{pd.noise_hump:.1f} dB", f"{po.noise_hump:.1f} dB")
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
    td, to = pd.transient(start="1.03GHz", duration=300e-6), po.transient(start="1.03GHz", duration=300e-6)
    for name, p, tr in (("divider loop", pd, td), ("offset loop", po, to)):
        print(f"  {name:<14}error at the detector {fmt_freq(20e6 / p.n, 3):>9} against {fmt_freq(p.f_pd):>6}: " + lock_text(tr))

    print("\nThe transient above passes the 50 MHz difference whatever its frequency. With a bandpass IF filter, 50 MHz")
    print("and 20 MHz wide, and a detector that counts edges only above -10 dBm, the offset loop (its own filter) can lose")
    print("the signal on the way in. A phase-frequency detector with no feedback drives flat out towards a faster one:")
    bp = loops(same=False)[1]
    bp.replace("iff", Filter(response="bandpass", family="butter", order=3, f0="50MHz", bw="20MHz"))
    bp.replace("pfd", PhaseDetector(mode="pfd", icp_ma=5, leakage_na=5, noise_floor_dbc_hz=-225, sensitivity_dbm=-10))
    pb = bp.pll("vco")
    for start in ("1.03GHz", "1.045GHz", "1.06GHz", "1.07GHz"):
        tr = pb.transient(start=start, duration=100e-6)
        spells = f", {tr.dropouts} spell{'s' if tr.dropouts != 1 else ''} without it" if tr.dropouts else ", never lost"
        end = "" if tr.locked else f", stuck at {fmt_freq(tr.freq[-1], 4)}"
        print(f"  from {start:<8} difference {fmt_freq(abs(parse_freq(start) - 1e9), 3):>7}: {lock_text(tr)}{spells}{end}")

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

    # So one filter specification doesn't suit both. Each loop with a filter chosen for it:
    print("\nA loop filter chosen for each loop (optimise_loop_filter: least phase noise, then quickest lock):")
    for name, c, limits in (("divider loop", loops()[0], dict(max_hump_db=1.0, max_spur_dbc=-115, noise_slack=0.05)),
                            ("offset loop", loops()[1], dict(max_hump_db=1.0, order=2))):
        print("\n" + name + ", " + ", ".join(f"{k_} = {v}" for k_, v in limits.items()))
        print(optimise_loop_filter(c, start="1.03GHz", **limits).table())

    own_d, own_o = loops(same=False)                          # the netlists carry those choices, rounded
    qd, qo = own_d.pll("vco"), own_o.pll("vco")
    print("\nAs passive networks, behind the 5 mA charge pump:")
    for name, q in (("divider loop", qd), ("offset loop", qo)):
        print(f"  {name:<14}" + q.filter_text.replace("\n", "\n" + " " * 20))
    ud, uo = qd.transient(start="1.03GHz", duration=300e-6), qo.transient(start="1.03GHz", duration=300e-6)
    print("\nBefore and after, each loop:")
    print(f"  {'':<28}{'filter':>16}{'peaking':>10}{'noise hump':>12}{'at 300 kHz':>16}{'rms phase':>11}{'spur':>12}"
          f"   lock, 20 MHz hop")
    for name, p, tr in (("divider loop, same filter", pd, td), ("divider loop, its own", qd, ud),
                        ("offset loop, same filter", po, to), ("offset loop, its own", qo, uo)):
        print(f"  {name:<28}{fmt_freq(p.bandwidth, 3) + f', {p.phase_margin:.0f}°':>16}{max(p.peaking):>7.1f} dB"
              f"{p.noise_hump:>9.1f} dB{p.phase_noise(3e5):>9.1f} dBc/Hz{p.integrated_noise()[0]:>10.3f}°"
              f"{p.spurs()[0][1]:>8.1f} dBc   {lock_text(tr)}, +{tr.overshoot / 1e6:.1f} MHz")

    plot((pd, po, td, to), (qd, qo, ud, uo), own_o)


def plot(same, own, off):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from hetsim.plot import C1, C2, INK, INK2, NOISE_COLOURS, SURFACE, _ax
    except ImportError:
        return
    from hetsim.pll import _extended
    (pd, po, td, to), (qd, qo, ud, uo) = same, own
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), facecolor=SURFACE)
    ax = _ax(axes[0])
    f = np.geomspace(100, 1e7, 200)
    ax.semilogx(f, _extended(off["vco"].pn_free)(f), color=INK2, linewidth=1, linestyle=":", label="VCO free-running")
    for p, q, col, name in ((pd, qd, C1, "divider loop"), (po, qo, C2, "offset loop")):
        ax.semilogx(p.offsets, p.noise["total"], color=col, linewidth=1.1, linestyle="--",
                    label=f"{name}: 200 kHz, 50° for both")
        ax.semilogx(q.offsets, q.noise["total"], color=col, linewidth=2.2,
                    label=f"{name}: its own, {fmt_freq(q.bandwidth, 3)}, {q.phase_margin:.0f}°")
    ax.set_ylim(-165, -70)
    ax.set_xlabel("offset (Hz)", color=INK2)
    ax.set_ylabel("phase noise (dBc/Hz)", color=INK2)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    ax.set_title("1.05 GHz both ways: one filter for both, and a filter for each", fontsize=10, color=INK, loc="left")

    ax = _ax(axes[1])
    names = {"reference": "reference x 5", "detector": "detector, as it is", "offset": "offset oscillator, as it is", "vco": "VCO",
             "filter": "loop filter's resistors"}
    for k, y in qo.noise.items():
        if k != "total":
            ax.semilogx(qo.offsets, y, color=NOISE_COLOURS.get(k, "#008a17"), linewidth=1.3, label=names.get(k, k))
    ax.semilogx(qo.offsets, qo.noise["total"], color=C2, linewidth=2.2, label="total")
    ax.set_ylim(-175, -70)
    ax.set_xlabel("offset (Hz)", color=INK2)
    ax.set_ylabel("phase noise (dBc/Hz)", color=INK2)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    ax.set_title("offset loop with its own filter: what its noise is made of", fontsize=10, color=INK, loc="left")

    ax = _ax(axes[2])
    for before, after, col, name in ((td, ud, C1, "divider loop"), (to, uo, C2, "offset loop")):
        took = lambda tr: f"{tr.lock_time() * 1e6:.0f} µs" if tr.lock_time() is not None else "not yet locked"  # noqa: E731
        ax.plot(before.t * 1e6, (before.freq - before.target) / 1e6, color=col, linewidth=1.1, linestyle="--",
                label=f"{name}, same filter: {before.cycle_slips} slips, {took(before)}")
        ax.plot(after.t * 1e6, (after.freq - after.target) / 1e6, color=col, linewidth=2.2,
                label=f"{name}, its own: {after.cycle_slips} slips, {took(after)}")
    ax.set_xlim(0, 80)
    ax.set_xlabel("time (µs)", color=INK2)
    ax.set_ylabel("frequency error (MHz)", color=INK2)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="lower right")
    ax.set_title("locking from 1.03 GHz, 20 MHz away", fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(HERE / "pll_divider_vs_mixer.png", dpi=110)
    print(f"\nwrote {HERE / 'pll_divider_vs_mixer.png'}")


if __name__ == "__main__":
    main()
