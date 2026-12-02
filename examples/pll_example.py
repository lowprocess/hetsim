"""A PLL synthesiser built in Python: where it locks, how the loop filter's order and bandwidth trade
reference spurs against lock time and phase noise, and the lock transient.

    python examples/pll_example.py            # prints the tables, writes examples/pll_loop.png
"""
from pathlib import Path

from hetsim import VCO, Circuit, Divider, Load, LoopFilter, PhaseDetector, Source, Splitter
from hetsim.units import fmt_freq

HERE = Path(__file__).parent


def synthesiser(n=1107, order=3, bw="5kHz", margin=50):
    """10 MHz reference / 100 -> 100 kHz at the detector; the VCO locks at n x 100 kHz."""
    c = Circuit("synthesiser")
    c.add("ref", Source(tones=[{"name": "REF", "freq": "10MHz", "power": 0,
                                "phase_noise": [["100Hz", -125], ["1kHz", -145], ["10kHz", -155], ["1MHz", -158]]}]))
    c.add("rdiv", Divider(n=100))
    c.add("pfd", PhaseDetector(mode="pfd", icp_ma=1, leakage_na=2, noise_floor_dbc_hz=-218))
    c.add("lf", LoopFilter(order=order, bw=bw, phase_margin_deg=margin))
    c.add("vco", VCO(f0="108MHz", kvco="5MHz", fmin="96MHz", fmax="122MHz", power_dbm=10, name="LO",
                     phase_noise=[["1kHz", -70], ["10kHz", -95], ["100kHz", -118], ["1MHz", -140], ["10MHz", -155]]))
    c.add("split", Splitter())
    c.add("ndiv", Divider(n=n))
    c.add("out", Load())
    c.chain("ref", "rdiv", "pfd", "lf", "vco", "split")     # default ports: pfd.ref, lf.in, vco.tune, split.sum
    c.connect("split.a", "out")
    c.connect("split.b", "ndiv")
    c.connect("ndiv", "pfd.fb")
    return c


def main():
    c = synthesiser()
    r = c.simulate()
    pll = r.plls["vco"]
    print(pll.summary())
    print()
    print(r["split.a"].table(min_dbm=-110, ref="LO", fmax=200e6))     # the LO with its reference spurs

    print("\nSame bandwidth (5 kHz) and margin (50 deg), by loop filter order:")
    print(f"{'order':>5}  {'spur at 100 kHz':>16}  {'at 200 kHz':>11}  {'lock, 98.7 to 110.7 MHz':>24}  {'rms phase':>9}")
    for order in (1, 2, 3, 4):
        p = synthesiser(order=order).pll("vco")
        s = p.spurs()
        lock = p.transient(start="98.7MHz").lock_time()
        print(f"{order:>5}  {s[0][1]:>12.1f} dBc  {s[1][1]:>7.1f} dBc  {lock * 1e6:>21.0f} µs  {p.integrated_noise()[0]:>8.2f}°")

    print("\nOrder 3, by loop bandwidth: a wider loop locks faster and cleans up more of the VCO, and lets more ripple through.")
    print(f"{'bandwidth':>10}  {'spur at 100 kHz':>16}  {'lock':>9}  {'noise at 1 kHz':>15}  {'at 10 kHz':>10}  {'rms phase':>9}")
    for bw in (1e3, 2e3, 5e3, 10e3):
        p = synthesiser(bw=bw).pll("vco")
        lock = p.transient(start="98.7MHz", duration=0.03).lock_time()
        print(f"{fmt_freq(bw):>10}  {p.spurs()[0][1]:>12.1f} dBc  {lock * 1e6:>6.0f} µs  {p.phase_noise(1e3):>9.1f} dBc/Hz"
              f"  {p.phase_noise(1e4):>10.1f}  {p.integrated_noise()[0]:>8.2f}°")

    try:
        import matplotlib
        matplotlib.use("Agg")
        from hetsim.plot import plot_pll
    except ImportError:
        return
    fig = plot_pll(pll, pll.transient(start="98.7MHz"), title="synthesiser: 10 MHz / 100 x 1107 = 110.7 MHz")
    fig.savefig(HERE / "pll_loop.png", dpi=110)
    print(f"\nwrote {HERE / 'pll_loop.png'}")


if __name__ == "__main__":
    main()
