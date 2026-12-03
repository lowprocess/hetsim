"""A PLL synthesiser built in Python: where it locks, how the loop filter's order and bandwidth trade
reference spurs against lock time and phase noise, the lock transient, and a fractional-N loop with
each order of modulator and a real charge pump.

    python examples/pll_example.py            # prints the tables, writes examples/pll_loop.png
"""
from pathlib import Path

from hetsim import VCO, Circuit, Divider, Load, LoopFilter, PhaseDetector, Source, Splitter
from hetsim.units import fmt_freq

HERE = Path(__file__).parent


def synthesiser(n=1107, order=3, bw="5kHz", margin=50, pump=None):
    """10 MHz reference / 100 -> 100 kHz at the detector; the VCO locks at n x 100 kHz. pump: more for the
    phase detector, and the VCO is then centred on 2.5 V of tuning voltage, as a 5 V charge pump would want."""
    c = Circuit("synthesiser")
    c.add("ref", Source(tones=[{"name": "REF", "freq": "10MHz", "power": 0,
                                "phase_noise": [["100Hz", -125], ["1kHz", -145], ["10kHz", -155], ["1MHz", -158]]}]))
    c.add("rdiv", Divider(n=100))
    c.add("pfd", PhaseDetector(mode="pfd", icp_ma=1, leakage_na=2, noise_floor_dbc_hz=-218, **(pump or {})))
    c.add("lf", LoopFilter(order=order, bw=bw, phase_margin_deg=margin))
    c.add("vco", VCO(f0="108MHz", kvco="5MHz", fmin="96MHz", fmax="122MHz", power_dbm=10, name="LO", v0=2.5 if pump else 0,
                     phase_noise=[["1kHz", -70], ["10kHz", -95], ["100kHz", -118], ["1MHz", -140], ["10MHz", -155]]))
    c.add("split", Splitter())
    c.add("ndiv", Divider(n=n))
    c.add("out", Load())
    c.chain("ref", "rdiv", "pfd", "lf", "vco", "split")     # default ports: pfd.ref, lf.in, vco.tune, split.sum
    c.connect("split.a", "out")
    c.connect("split.b", "ndiv")
    c.connect("ndiv", "pfd.fb")
    return c


def fractional_n(n="48.2517", order=3, **pump):
    """50 MHz at the detector and a fractional divider: the VCO at n x 50 MHz, here 2412.585 MHz."""
    c = Circuit("fractional-N")
    c.add("ref", Source(tones=[{"name": "REF", "freq": "50MHz", "power": 0,
                                "phase_noise": [["100Hz", -120], ["1kHz", -145], ["10kHz", -155], ["1MHz", -160]]}]))
    c.add("pfd", PhaseDetector(mode="pfd", icp_ma=2.5, noise_floor_dbc_hz=-225, **pump))
    c.add("lf", LoopFilter(order=4, bw="100kHz", phase_margin_deg=50))
    c.add("vco", VCO(f0="2.4GHz", kvco="60MHz", fmin="2.3GHz", fmax="2.6GHz", power_dbm=5, name="LO",
                     phase_noise=[["10kHz", -85], ["100kHz", -110], ["1MHz", -132], ["10MHz", -152], ["100MHz", -160]]))
    c.add("split", Splitter())
    c.add("ndiv", Divider(n=n, sd_order=order))
    c.add("out", Load())
    c.chain("ref", "pfd", "lf", "vco", "split")
    c.connect("split.a", "out")
    c.connect("split.b", "ndiv")
    c.connect("ndiv", "pfd.fb")
    return c


def fractional():
    print("\nFractional-N, 48.2517 x 50 MHz = 2412.585 MHz, 100 kHz loop: the modulator's order, then the charge pump.")
    print(f"{'modulator':>12}  {'pump':>22}  {'noise at 10 kHz':>16}  {'at 1 MHz':>9}  {'worst fractional spur':>26}  "
          f"{'reference spur':>14}  {'rms phase':>9}")
    for order, pump, label in ((None, {}, "ideal"), (1, {}, "ideal"), (2, {}, "ideal"), (3, {}, "ideal"),
                               (3, dict(mismatch_pct=5, on_time_ns=1.5), "5 % mismatch"),
                               # a steady current on the tuning line moves the pattern clear of the pump's bend
                               (3, dict(mismatch_pct=5, on_time_ns=1.5, leakage_na=150e3), "...and 150 µA offset"),
                               (3, dict(dead_zone_ps=100), "100 ps dead zone")):
        p = fractional_n(order=order, **pump).pll("vco")
        frac = sorted((x for x in p.spurs() if x[0] < 0.999 * p.f_pd), key=lambda x: -x[1])
        spur = f"{frac[0][1]:.1f} dBc at {fmt_freq(frac[0][0], 4)}" if frac else "none"
        name = {None: "none (ideal)", 1: "accumulator", 2: "MASH 1-1", 3: "MASH 1-1-1"}[order]
        ref = next((f"{d:.1f} dBc" for f, d in p.spurs() if f >= 0.999 * p.f_pd), "none")
        print(f"{name:>12}  {label:>22}  {p.phase_noise(1e4):>9.1f} dBc/Hz  {p.phase_noise(1e6):>9.1f}  {spur:>26}  "
              f"{ref:>14}  {p.integrated_noise()[0]:>8.2f}°")


# a 5 V charge pump: it drives 0.5 to 4.5 V, its pumps lose current over the last 0.6 V at each end, and the up
# pump's excess over the down pump grows with the voltage, as a data sheet's curve does
REAL_PUMP = dict(compliance_v=[0.5, 4.5], headroom_v=0.6, on_time_ns=2,
                 mismatch_pct=[[0.5, -6], [1.5, -1], [2.5, 0], [3.5, 1], [4.5, 6]])


def across_the_band():
    print("\nAcross the band, with a 5 V charge pump (0.5 to 4.5 V) and the filter designed for its full current:")
    print(f"{'channel':>10}  {'tuning':>7}  {'up':>5}  {'down':>5}  {'mismatch':>8}  {'bandwidth':>10}  {'margin':>6}  "
          f"{'spur at 100 kHz':>16}  {'lock, 1 MHz hop':>16}")
    for n in (970, 990, 1010, 1080, 1150, 1170, 1180, 1200):
        p = synthesiser(n=n, pump=REAL_PUMP).pll("vco")
        su, sd = p.pump_share
        if not p.locked:
            print(f"{fmt_freq(n * 1e5, 5):>10}  {p.v_pump:>5.2f} V  not locked: the pump can't reach it")
            continue
        lock = p.transient(start=(n - 10) * 1e5, duration=0.01).lock_time()      # from the channel 1 MHz below
        lock = "never" if lock is None else f"{lock * 1e6:.0f} µs"
        print(f"{fmt_freq(n * 1e5, 5):>10}  {p.v_pump:>5.2f} V  {100 * su:>4.0f}%  {100 * sd:>4.0f}%  {100 * p.pump[0]:>6.1f} %  "
              f"{fmt_freq(p.bandwidth, 3):>10}  {p.phase_margin:>5.0f}°  {p.spurs()[0][1]:>12.1f} dBc  {lock:>16}")


def seeds_and_dither():
    print("\nA simple fraction, 48.3125 x 50 MHz (5/16), MASH 1-1-1: a seed or dither breaks up its short pattern.")
    print(f"{'divider':>34}  {'pattern':>27}  {'worst fractional spur':>26}  {'noise at 10 kHz':>16}  {'rms phase':>9}")
    for label, kw in (("as it is", {}), ("modulus 4096, seed 1", dict(modulus=4096, seed=1)),
                      ("modulus 65536, seed 1", dict(modulus=1 << 16, seed=1)),
                      ("dither, modulus 16", dict(dither=True)),
                      ("dither, modulus 65536", dict(modulus=1 << 16, dither=True))):
        c = fractional_n(n="48.3125", order=3)
        c.replace("ndiv", Divider(n="48.3125", sd_order=3, **kw))
        p = c.pll("vco")
        frac = sorted((x for x in p.spurs() if x[0] < 0.999 * p.f_pd), key=lambda x: -x[1])
        spur = f"{frac[0][1]:.1f} dBc at {fmt_freq(frac[0][0], 4)}" if frac else "none"
        pattern = p.modulator.split(", ")[-1]
        print(f"{label:>34}  {pattern:>27}  {spur:>26}  {p.phase_noise(1e4):>9.1f} dBc/Hz  {p.integrated_noise()[0]:>8.2f}°")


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

    across_the_band()
    fractional()
    seeds_and_dither()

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
