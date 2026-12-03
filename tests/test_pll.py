"""VCO, phase detector, loop filter, divider, multiplier and comb generator; phase-locked loops."""
import cmath
import math
from fractions import Fraction

import numpy as np
import pytest
from scipy import signal
from scipy.special import jv

from hetsim import (PLL, VCO, Circuit, CombGenerator, Divider, Load, LoopFilter, Mixer, Multiplier, PhaseDetector,
                    Settings, Source, Splitter, from_dict, phase_noise_skirts, to_dict)
from hetsim import analysis
from hetsim.blocks.pll import Z0, design_time_constants, ladder_zpk
from hetsim.spectrum import parse_label, vec, vec_comb, vec_label, vec_scale

REF_PN = [[100, -120], [1e3, -140], [1e4, -150], [1e6, -155]]
VCO_PN = [[1e3, -70], [1e4, -95], [1e5, -118], [1e6, -140], [1e7, -155]]


def synth(n=1107, lf=None, pd=None, vco=None, noise=True):
    """10 MHz reference / 100 -> charge pump -> loop filter -> VCO -> / N: locks at N * 100 kHz."""
    c = Circuit("synth")
    c.add("ref", Source(tones=[{"name": "REF", "freq": "10MHz", "power": 0, "phase_noise": REF_PN if noise else None}]))
    c.add("rdiv", Divider(n=100))
    c.add("pd", pd or PhaseDetector(icp_ma=1, leakage_na=10))
    c.add("lf", lf or LoopFilter(order=3, bw="5kHz", phase_margin_deg=50))
    c.add("vco", vco or VCO(f0="108MHz", kvco="5MHz", fmin="98MHz", fmax="119MHz", power_dbm=10, name="LO",
                            phase_noise=VCO_PN if noise else None))
    c.add("spl", Splitter())
    c.add("ndiv", Divider(n=n))
    c.add("load", Load())
    c.chain("ref", "rdiv", "pd", "lf", "vco", "spl")
    c.connect("spl.a", "load")
    c.connect("spl.b", "ndiv")
    c.connect("ndiv", "pd.fb")
    return c


# ---------------------------------------------------------------- fractions of a symbol
def test_fraction_of_a_symbol():
    v = vec_scale(vec(VCO=1), Fraction(1, 8))
    assert v == (("VCO/8", 1),) and vec_label(v) == "VCO/8"
    assert vec_comb(v, 8, (), 0) == vec(VCO=1)                      # eight eighths are the whole
    assert vec_comb(v, 2, (), 0) == (("VCO/4", 1),)                 # kept in lowest terms
    assert vec_comb(v, 1, vec(VCO=1), 1) == (("VCO/8", 9),)
    assert vec_label(vec_comb(v, 3, vec(RF=1), -1)) == "3*VCO/8 - RF"
    assert parse_label("3*VCO/8 - RF") == vec_comb(v, 3, vec(RF=1), -1)
    assert vec_scale(vec(LO=1, RF=-1), Fraction(1, 4)) == (("LO/4", 1), ("RF/4", -1))
    assert vec_scale(vec_scale(vec(LO=3), Fraction(1, 6)), 2) == vec(LO=1)


# ---------------------------------------------------------------- divider, multiplier, comb
def chain(block, tones=None, **src):
    c = Circuit()
    c.add("src", Source(tones=tones) if tones else Source(**src))
    c.add("x", block)
    c.add("load", Load())
    c.chain("src", "x", "load")
    return c


def test_divider_output_and_harmonics():
    r = chain(Divider(n=4, power_dbm=-3, max_harmonic=5), freq="100MHz", power=0, name="CLK").simulate()
    out = r["x.out"]
    assert [t.label for t in out] == ["CLK/4", "3*CLK/4", "5*CLK/4"]          # 50 % duty: odd harmonics only
    assert out.get("CLK/4").freq == pytest.approx(25e6)
    assert out.power("CLK/4") == pytest.approx(-3)
    assert out.power("3*CLK/4") == pytest.approx(-3 - 20 * math.log10(3))    # a square wave's 1/k
    assert out.power("5*CLK/4") == pytest.approx(-3 - 20 * math.log10(5))
    # 25 % duty brings the even harmonics: |sin(pi k d)| / (k sin(pi d))
    out = chain(Divider(n=4, duty=0.25, max_harmonic=2), freq="100MHz", power=0, name="CLK").simulate()["x.out"]
    assert out.power("CLK/2") == pytest.approx(20 * math.log10(1 / (2 * math.sin(math.pi / 4))))


def test_divider_lowers_fm_sidebands_by_20_log_n():
    c = Circuit()
    c.add("mod", Source(freq="100kHz", power=-30, name="M"))       # 10 mV peak: index 0.02 at 200 kHz/V
    c.add("vco", VCO(f0="100MHz", kvco="200kHz", name="C"))
    c.add("x", Divider(n=10, max_harmonic=1))
    c.add("load", Load())
    c.chain("mod", "vco", "x", "load")
    r = c.simulate()
    dbc = 20 * math.log10(jv(1, 0.02))
    assert r["vco.out"].power("C + M") == pytest.approx(dbc, abs=1e-3)
    out = r["x.out"]
    assert out.get("C/10").freq == pytest.approx(10e6)
    for label, f in (("C/10 - M", 9.9e6), ("C/10 + M", 10.1e6)):               # same offset, 20 dB lower
        assert out.get(label).freq == pytest.approx(f)
        assert out.power(label) - out.power("C/10") == pytest.approx(dbc - 20, abs=1e-3)
    sp = c.simulate_td().spectrum("x.out")
    assert sp.power_at(10.1e6) == pytest.approx(dbc - 20, abs=0.02)


def test_lone_sideband_is_half_phase_modulation():
    """A single-sideband spur is half AM, which a divider or multiplier removes: the phase half comes out
    on both sides, 6 dB down. The time-domain solver, which limits for real, agrees."""
    tones = [{"name": "C", "freq": "100MHz", "power": 0}, {"name": "S", "freq": "100.5MHz", "power": -50}]
    c = chain(Multiplier(n=3, conversion_loss_db=10), tones)
    out = c.simulate()["x.out"]
    want = -10 - 50 + 20 * math.log10(3) - 6.02
    assert out.power("3*C") == pytest.approx(-10)
    assert out.power("2*C + S") == pytest.approx(want, abs=0.01)
    assert out.power("4*C - S") == pytest.approx(want, abs=0.01)
    sp = c.simulate_td(resolution="500kHz").spectrum("x.out")
    assert sp.power_at(300.5e6) == pytest.approx(want, abs=0.05)
    assert sp.power_at(299.5e6) == pytest.approx(want, abs=0.05)


def test_multiplier_levels():
    out = chain(Multiplier(n=2, conversion_loss_db=11), freq="1GHz", power=7, name="LO").simulate()["x.out"]
    assert [t.label for t in out] == ["2*LO"] and out.power("2*LO") == pytest.approx(-4)
    out = chain(Multiplier(n=3, power_dbm=5, rejection_db=25), freq="1GHz", power=7, name="LO").simulate()["x.out"]
    assert out.power("3*LO") == pytest.approx(5)
    assert [round(out.power(f"{k}*LO" if k > 1 else "LO"), 6) for k in (1, 2, 4, 5, 6)] == [-20] * 5


def test_multiplied_lo_drives_a_mixer():
    c = Circuit()
    c.add("ant", Source(freq="2.1GHz", power=-40, name="RF"))
    c.add("osc", Source(freq="1GHz", power=7, name="LO"))
    c.add("x2", Multiplier(n=2, conversion_loss_db=0))
    c.add("mix", Mixer(conversion_loss_db=6))
    c.add("load", Load())
    c.chain("ant", "mix", "load")
    c.chain("osc", "x2")
    c.connect("x2", "mix.lo")
    out = c.simulate()["mix.if"]
    assert out.get("RF - 2*LO").freq == pytest.approx(100e6)
    assert out.power("RF - 2*LO") == pytest.approx(-46)


def test_comb_lines():
    c = chain(CombGenerator(max_harmonic=12, power_dbm=-10, slope_db=1.5), freq="100MHz", power=10, name="X")
    out = c.simulate()["x.out"]
    assert len(out) == 12
    assert out.power("X") == pytest.approx(-10) and out.power("7*X") == pytest.approx(-10 - 6 * 1.5)
    # a 1 ns pulse: sin(x)/x envelope with its null at 1 GHz, the tenth line
    c = chain(CombGenerator(max_harmonic=12, power_dbm=-10, pulse_width_ps=1000), freq="100MHz", power=10, name="X")
    out = c.simulate()["x.out"]
    assert "10*X" not in out
    assert out.power("5*X") == pytest.approx(-10 + 20 * math.log10(np.sinc(0.5) / np.sinc(0.1)))
    sp = c.simulate_td().spectrum("x.out")
    for k in (1, 5, 9, 12):
        assert sp.power_at(k * 100e6) == pytest.approx(out.power(f"{k}*X" if k > 1 else "X"), abs=0.02)


def test_divider_time_domain_matches():
    c = chain(Divider(n=4, power_dbm=-3, max_harmonic=5), freq="100MHz", power=0, name="CLK")
    r = c.simulate_td()
    assert r.plan.resolution == pytest.approx(25e6)          # the grid takes the divider's output in
    sp = r.spectrum("x.out")
    assert sp.power_at(25e6) == pytest.approx(-3, abs=0.01)
    assert sp.power_at(75e6) == pytest.approx(-3 - 9.54, abs=0.01)
    assert sp.power_at(50e6) < -200


def test_fractional_divide_ratio():
    out = chain(Divider(n=2.5, max_harmonic=1), freq="100MHz", power=0, name="C").simulate()["x.out"]
    assert out.get("2*C/5").freq == pytest.approx(40e6)


# ---------------------------------------------------------------- VCO alone
def test_free_running_vco_and_fm():
    c = Circuit()
    c.add("mod", Source(freq="1MHz", power=-10, name="M"))       # -10 dBm is 0.1 V peak across 50 ohm
    c.add("vco", VCO(f0="100MHz", kvco="1MHz", power_dbm=0, name="C"))
    c.add("load", Load())
    c.chain("mod", "vco", "load")
    r = c.simulate()
    assert not r.plls                                              # nothing behind the tune port but a source
    out = r["vco.out"]
    beta = 0.1 * 1e6 / 1e6                                         # volts * Hz/V / modulating frequency
    assert out.power("C") == pytest.approx(20 * math.log10(jv(0, beta)), abs=1e-6)
    for n, label in ((1, "C + M"), (1, "C - M"), (2, "C + 2*M"), (3, "C - 3*M")):
        assert out.power(label) == pytest.approx(20 * math.log10(jv(n, beta)), abs=1e-6)
    sp = c.simulate_td().spectrum("vco.out")
    for f, n in ((100e6, 0), (101e6, 1), (98e6, 2), (103e6, 3)):
        assert sp.power_at(f) == pytest.approx(20 * math.log10(jv(n, beta)), abs=0.01)


def test_vco_harmonics_and_symbol():
    c = Circuit()
    c.add("osc", VCO(f0="1GHz", power_dbm=3, harmonics_dbc=[-20, -30]))
    c.add("load", Load())
    c.chain("osc", "load")
    out = c.simulate()["osc.out"]
    assert c.symbols() == {"osc": 1e9}
    assert out.power("osc") == pytest.approx(3) and out.power("3*osc") == pytest.approx(-27)


# ---------------------------------------------------------------- loop filter
def test_second_order_design_is_the_textbook_one():
    for pm in (35.0, 50.0, 65.0):
        x2, (x1,) = design_time_constants(2, pm)
        phi = math.radians(pm)
        assert x1 == pytest.approx(1 / math.cos(phi) - math.tan(phi), rel=1e-9)   # T1 = (sec - tan) / wc
        assert x2 == pytest.approx(1 / x1, rel=1e-9)                              # T2 = 1 / (wc^2 T1)


@pytest.mark.parametrize("order", [1, 2, 3, 4])
@pytest.mark.parametrize("ratio", [1.0, 0.4])
def test_designed_filter_gives_the_loop_asked_for(order, ratio):
    c = synth(lf=LoopFilter(order=order, bw="7kHz", phase_margin_deg=55, pole_ratio=ratio))
    p = c.pll("vco")
    assert p.locked
    assert p.bandwidth == pytest.approx(7e3, rel=1e-6)
    assert p.phase_margin == pytest.approx(55, abs=1e-4)
    # behind a detector that doesn't sample the loop gain is L itself, and its phase peaks at the crossover:
    # either side has less margin
    c = synth(pd=PhaseDetector(mode="mixer", kd=0.5), lf=LoopFilter(order=order, bw="7kHz", phase_margin_deg=55, pole_ratio=ratio))
    p = c.pll("vco")
    assert not p.sampled and p.bandwidth == pytest.approx(7e3, rel=1e-6) and p.phase_margin == pytest.approx(55, abs=1e-4)
    for f in (0.8 * p.bandwidth, 1.25 * p.bandwidth):
        assert np.degrees(np.angle(p.open_loop(f)[0])) + 180 < 55 + 1e-6 or order == 1


def test_designed_filter_follows_the_loop_gain():
    a, b = synth(n=1000).pll("vco"), synth(n=1180).pll("vco")
    assert a.bandwidth == pytest.approx(5e3, rel=1e-6) and b.bandwidth == pytest.approx(5e3, rel=1e-6)
    assert b.zpk[2] / a.zpk[2] == pytest.approx(1180 / 1000)      # more filter gain for the larger N


def test_ladder_transimpedance_against_the_circuit():
    parts = dict(c1=1e-9, r2=10e3, c2=10e-9, r3=5e3, c3=100e-12, r4=5e3, c4=47e-12)

    def direct(order, s):
        y1 = s * parts["c2"] / (1 + s * parts["r2"] * parts["c2"]) + (s * parts["c1"] if order >= 2 else 0)
        m = np.array([[1, 0], [y1, 1]], complex)
        for r, cap in (("r3", "c3"), ("r4", "c4"))[:max(order - 2, 0)]:
            m = m @ np.array([[1, parts[r]], [0, 1]]) @ np.array([[1, 0], [s * parts[cap], 1]])
        return 1 / m[1, 0]

    for order in (1, 2, 3, 4):
        z, p, k = ladder_zpk(order, parts)
        assert np.count_nonzero(p == 0) == 1 and len(p) == order
        for f in (1e2, 1e4, 1e6):
            s = 2j * math.pi * f
            assert k * np.prod(s - z) / np.prod(s - p) == pytest.approx(direct(order, s), rel=1e-9)


def test_components_realise_the_design():
    """An order-2 design's passive network, entered as components, is the same filter."""
    designed = synth(lf=LoopFilter(order=2, bw="5kHz", phase_margin_deg=50))
    parts = designed["lf"].components() if designed.pll("vco") else None
    assert set(parts) == {"c1", "c2", "r2"}
    built = synth(lf=LoopFilter(order=2, **parts)).pll("vco")
    assert built.bandwidth == pytest.approx(5e3, rel=1e-6) and built.phase_margin == pytest.approx(50, abs=1e-4)
    # a real filter doesn't follow the loop gain: twice the pump current widens the loop
    wider = synth(lf=LoopFilter(order=2, **parts), pd=PhaseDetector(icp_ma=2)).pll("vco")
    assert wider.bandwidth > 1.3 * built.bandwidth and wider.phase_margin < built.phase_margin


def test_component_values_take_units():
    lf = LoopFilter(order=3, c1="1nF", r2="10k", c2="10n", r3="5kΩ", c3="100pF")
    assert lf.parts == pytest.approx({"c1": 1e-9, "r2": 1e4, "c2": 1e-8, "r3": 5e3, "c3": 1e-10})
    with pytest.raises(ValueError, match="needs bw"):
        LoopFilter(order=3, c1="1nF", r2="10k", c2="10n")


def test_designed_filter_outside_a_loop_says_so():
    c = chain(LoopFilter(order=2, bw="5kHz"), freq="100kHz", power=-20)
    r = c.simulate()
    assert len(r["x.out"]) == 0 and "only mean something inside a phase-locked loop" in r.warning_text()


# ---------------------------------------------------------------- the loop
def test_loop_locks_at_n_times_the_comparison_frequency():
    c = synth(n=1107)
    r = c.simulate()
    p = r.plls["vco"]
    assert isinstance(p, PLL) and p.locked and not r.warnings
    assert (p.f_pd, p.n, p.r) == pytest.approx((100e3, 1107, 100))
    assert p.freq == pytest.approx(110.7e6) and c["vco"].tone.freq == pytest.approx(110.7e6)
    assert p.vtune == pytest.approx((110.7e6 - 108e6) / 5e6)
    assert (p.reference, p.ref_tone, p.detector, p.loop_filter) == ("ref", "REF", "pd", "lf")
    out = r["spl.a"]
    assert out.get("LO").freq == pytest.approx(110.7e6)
    assert out.power("LO") == pytest.approx(10 - 3.01, abs=0.01)
    fb = r.incident("pd.fb").strongest(1)[0]
    assert fb.label == "LO/1107" and fb.freq == pytest.approx(100e3)
    assert c.pll("vco").freq == p.freq and c.pll().freq == p.freq       # without a solve, and by default


def test_divide_ratio_retunes():
    assert synth(n=1000).simulate()["spl.a"].get("LO").freq == pytest.approx(100e6)
    assert synth(n=1185).simulate()["spl.a"].get("LO").freq == pytest.approx(118.5e6)


def test_out_of_range_does_not_lock():
    c = synth(n=1300)                     # wants 130 MHz from a VCO that stops at 119
    r = c.simulate()
    p = r.plls["vco"]
    assert not p.locked and p.target == pytest.approx(130e6) and p.freq == pytest.approx(119e6)
    assert "outside the VCO's range" in r.warning_text() and "top" in r.warning_text()
    assert r["spl.a"].get("LO").freq == pytest.approx(119e6)
    assert len([t for t in r["spl.a"] if t.label != "LO"]) == 0      # no spurs claimed for a loop that isn't one


def test_broken_loops_free_run_and_say_why():
    c = synth()
    c.disconnect("ndiv.out")
    r = c.simulate()
    assert not r.plls["vco"].locked and "pd.fb isn't connected" in r.warning_text()
    assert r["spl.a"].get("LO").freq == pytest.approx(108e6)
    c = synth()
    c.disconnect("ref.out")
    assert "rdiv.in isn't connected" in c.simulate().warning_text()
    c.connect("ref", "rdiv")                                        # restored: locks again
    assert c.simulate().plls["vco"].locked


def test_reference_spur_level():
    """Leakage i on the tuning line: the pump's pulses carry 2 i at each harmonic of the comparison frequency;
    through the filter's transimpedance that is a voltage, and the VCO turns volts * kvco / f into the
    modulation index. The spur is half of it."""
    c = synth(noise=False, pd=PhaseDetector(icp_ma=1, leakage_na=50))
    r = c.simulate()
    p = r.plls["vco"]
    ripple = r["lf.out"].get("REF/100")
    z = abs(c["lf"].response(100e3)[0])
    assert ripple.power_dbm == pytest.approx(10 * math.log10((2 * 50e-9 * z) ** 2 / (2 * Z0)) + 30, abs=1e-6)
    beta = 2 * 50e-9 * z * 5e6 / 100e3       # all of it: the steady pulse is what the lock settles on, not an error to take back
    want = 20 * math.log10(beta / 2)
    assert p.spurs()[0] == pytest.approx((100e3, want), abs=1e-3)
    out = r["vco.out"]
    assert out.power("LO + REF/100") - out.power("LO") == pytest.approx(want, abs=0.01)
    assert out.get("LO - REF/100").freq == pytest.approx(110.6e6)
    sp = c.simulate_td(fmax="300MHz").spectrum("vco.out")
    assert sp.power_at(110.8e6) - sp.power_at(110.7e6) == pytest.approx(want, abs=0.1)


def test_higher_order_filters_lower_the_spurs():
    """Same bandwidth and margin: each extra pole takes more off the ripple, most at the higher harmonics."""
    def spurs(order):
        c = synth(noise=False, pd=PhaseDetector(icp_ma=1, leakage_na=50), lf=LoopFilter(order=order, bw="5kHz"))
        return [dbc for _, dbc in c.pll("vco").spurs()]
    by_order = [spurs(o) for o in (1, 2, 3, 4)]
    for a, b in zip(by_order, by_order[1:3]):
        assert all(y < x for x, y in zip(a, b))
    # a fourth pole, spaced above the third (pole_ratio 0.3), is past the first harmonic: it helps the higher ones
    third, fourth = by_order[2], by_order[3]
    assert fourth[0] == pytest.approx(third[0], abs=0.5) and fourth[1] < third[1] - 1 and fourth[2] < third[2] - 3
    assert by_order[0][0] - by_order[1][0] > 12 and by_order[1][2] - by_order[3][2] > 10


def test_no_leakage_no_spurs():
    r = synth(noise=False, pd=PhaseDetector(icp_ma=1)).simulate()
    assert [t.label for t in r["vco.out"]] == ["LO"] and len(r["lf.out"]) == 0


def test_loop_noise_shaping():
    c = synth(pd=PhaseDetector(icp_ma=1, noise_floor_dbc_hz=-215))
    p = c.pll("vco")
    up = 20 * math.log10(110.7e6 / 10e6)
    # well inside the loop the reference comes through, multiplied up; the VCO's own noise is removed
    assert p.phase_noise(100, "reference") == pytest.approx(-120 + up, abs=0.1)
    assert p.phase_noise(100, "detector") == pytest.approx(-215 + 50 + 20 * math.log10(1107), abs=0.1)
    assert p.phase_noise(100, "vco") < -45 - 50      # free-running it would be near -45 there (its end slope)
    # well outside it the VCO free-runs
    for f in (1e5, 1e6, 1e7):
        assert p.phase_noise(f) == pytest.approx(dict((a, b) for a, b in VCO_PN)[f], abs=0.2)
    assert p.phase_noise(1e6, "reference") < -200
    # the tone carries the total, so everything downstream sees it
    tone = c["vco"].tone
    assert tone.pn_dbc(1e4) == pytest.approx(p.phase_noise(1e4), abs=0.05)
    deg, jitter = p.integrated_noise()
    assert 0.05 < deg < 5 and jitter == pytest.approx(math.radians(deg) / (2 * math.pi * 110.7e6))
    assert p.integrated_noise(1e5, 1e6)[0] < deg


def test_narrow_loop_peaks_more_than_a_wide_margin():
    low = synth(lf=LoopFilter(order=2, bw="5kHz", phase_margin_deg=25)).pll("vco")
    good = synth(lf=LoopFilter(order=2, bw="5kHz", phase_margin_deg=65)).pll("vco")
    peak = lambda p: max(abs(p.closed_loop(f)[0]) for f in np.geomspace(500, 50e3, 200))  # noqa: E731
    assert peak(low) > 2 * peak(good) / 1.3 and peak(low) > 2.0
    assert any("phase margin is only" in w for w in low.warnings) and not good.warnings


def test_phase_noise_skirts_use_the_loop_profile():
    c = synth()
    c.simulate()
    lo = next(s for s in phase_noise_skirts(c, "spl.a") if s.label == "LO")
    p = c.pll("vco")
    level = c.simulate()["spl.a"].power("LO")
    assert lo.density(np.array([1e4]))[0] == pytest.approx(level + p.phase_noise(1e4), abs=0.1)
    assert not c["vco"].hold and c["vco"].tone.freq == pytest.approx(110.7e6)      # put back as they were


def test_skirts_through_worker_processes(monkeypatch):
    c = synth()
    serial = next(s for s in phase_noise_skirts(c, "spl.a") if s.label == "LO")
    monkeypatch.setattr(analysis, "PARALLEL_MIN_S", 0.0)
    par = next(s for s in phase_noise_skirts(c, "spl.a", workers=2) if s.label == "LO")
    assert par.density() == pytest.approx(serial.density(), abs=1e-6)
    assert par.offsets == pytest.approx(serial.offsets)


def test_swept_reference_is_followed():
    c = synth(noise=False)
    c.replace("ref", Source(tones=[{"name": "REF", "band": ["9.9MHz", "10.1MHz"], "mode": "sweep", "power": 0,
                                    "points": 5}]))
    sw = c.simulate_sweep()
    lo = next(s for s in sw.products("spl.a") if s.label == "LO")
    assert lo.freqs == pytest.approx(np.linspace(9.9e6, 10.1e6, 5) * 11.07)


def test_one_loop_as_anothers_reference():
    c = Circuit()
    c.add("xtal", Source(freq="10MHz", power=0, name="X"))
    for i, n in ((1, 10), (2, 8)):
        c.add(f"pd{i}", PhaseDetector())
        c.add(f"lf{i}", LoopFilter(order=2, bw="50kHz" if i == 1 else "200kHz"))
        c.add(f"vco{i}", VCO(f0="90MHz" if i == 1 else "700MHz", kvco="20MHz", name=f"V{i}"))
        c.add(f"spl{i}", Splitter())
        c.add(f"div{i}", Divider(n=n))
        c.chain(f"pd{i}", f"lf{i}", f"vco{i}", f"spl{i}")
        c.connect(f"spl{i}.b", f"div{i}")
        c.connect(f"div{i}", f"pd{i}.fb")
    c.connect("xtal", "pd1.ref")
    c.connect("spl1.a", "pd2.ref")
    c.add("load", Load())
    c.connect("spl2.a", "load")
    r = c.simulate()
    assert r.plls["vco1"].freq == pytest.approx(100e6) and r.plls["vco2"].freq == pytest.approx(800e6)
    assert r.plls["vco2"].reference == "vco1" and r["spl2.a"].get("V2").freq == pytest.approx(800e6)


def test_netlist_round_trip():
    c = synth()
    d = to_dict(c)
    assert d["blocks"]["lf"]["bw"] == "5kHz" and d["blocks"]["vco"]["phase_noise"][0] == [1000.0, -70.0]
    c2, _ = from_dict(d)
    assert to_dict(c2) == d
    assert c2.simulate()["spl.a"].get("LO").freq == pytest.approx(110.7e6)


def test_coherent_solver_agrees():
    c = synth(noise=False)
    a, b = c.simulate()["spl.a"], c.simulate(Settings(coherent=True))["spl.a"]
    assert {t.label for t in a if t.power_dbm > -150} == {t.label for t in b if t.power_dbm > -150}
    for t in a:
        if t.power_dbm > -150:
            assert b.power(t.vec) == pytest.approx(t.power_dbm, abs=0.01)


def test_reflections_dont_upset_the_loop():
    c = synth(noise=False)
    c.replace("load", Load(vswr=2.0))
    assert c.simulate()["spl.a"].power("LO") == pytest.approx(6.99, abs=0.01)
    r = c.simulate_td(fmax="300MHz")
    assert r.converged and r.spectrum("spl.a").power_at(110.7e6) == pytest.approx(6.99, abs=0.01)


# ---------------------------------------------------------------- mixer-type detector
def analog(lf=True, f0="99MHz"):
    c = Circuit("analog")
    c.add("ref", Source(freq="10MHz", power=0, name="REF"))
    c.add("pd", PhaseDetector(mode="mixer", kd=0.3))
    if lf:
        c.add("lf", LoopFilter(order=2, bw="100kHz", phase_margin_deg=60))
    c.add("vco", VCO(f0=f0, kvco="2MHz", power_dbm=5, name="LO"))
    c.add("spl", Splitter())
    c.add("div", Divider(n=10))
    c.add("load", Load())
    c.connect("ref", "pd.ref")
    c.chain(*(["pd", "lf", "vco", "spl"] if lf else ["pd", "vco", "spl"]))
    c.connect("spl.a", "load")
    c.connect("spl.b", "div")
    c.connect("div", "pd.fb")
    return c


def test_mixer_detector_loop():
    c = analog()
    r = c.simulate()
    p = r.plls["vco"]
    assert p.locked and p.mode == "mixer" and p.freq == pytest.approx(100e6)
    assert p.bandwidth == pytest.approx(100e3, rel=1e-6) and p.phase_margin == pytest.approx(60, abs=1e-4)
    # the detector's sum frequency, 2 x 10 MHz at kd volts, is the reference spur
    ripple = r["pd.out"].strongest(1)[0]
    assert ripple.freq == pytest.approx(20e6) and ripple.power_dbm == pytest.approx(10 * math.log10(0.3 ** 2 / 100) + 30)
    f, dbc = p.spurs()[0]
    assert f == pytest.approx(20e6)
    out = r["vco.out"]
    assert out.get("11*LO/10 + REF").freq == pytest.approx(120e6)      # LO + (LO/10 + REF), in lowest terms
    assert out.power("11*LO/10 + REF") - out.power("LO") == pytest.approx(dbc, abs=0.01)
    sp = c.simulate_td(fmax="300MHz").spectrum("vco.out")
    assert sp.power_at(120e6) - sp.power_at(100e6) == pytest.approx(dbc, abs=0.1)


def test_first_order_loop_holds_only_so_far():
    near, far = analog(lf=False, f0="99.9MHz"), analog(lf=False, f0="99MHz")
    assert near.pll("vco").locked
    p = far.pll("vco")
    assert not p.locked and "first-order loop holds only ±600 kHz" in p.reason and p.freq == pytest.approx(99e6)
    r = far.simulate()
    assert r.converged and [t.label for t in r["vco.out"]] == ["LO"]      # no beat-note fiction
    tr = near.pll("vco").transient()
    assert tr.locked and tr.freq[-1] == pytest.approx(100e6)
    # it holds lock with a standing phase error: sin(e) = offset / hold range
    assert math.sin(tr.phase_error[-1]) == pytest.approx(100e3 / 600e3, rel=1e-3)


# ---------------------------------------------------------------- acquisition
@pytest.mark.parametrize("order", [2, 3, 4])
def test_small_step_follows_the_linear_closed_loop(order):
    p = synth(lf=LoopFilter(order=order, bw="5kHz", phase_margin_deg=55)).pll("vco")
    step = 1e5
    tr = p.transient(start=p.target - step, duration=2e-3, points=800)
    z, poles, k = p.zpk
    num = np.real(p.loop_gain * k * np.poly(z))
    den = np.real(np.polymul([1, 0], np.poly(poles)))
    _, y = signal.step(signal.TransferFunction(num, np.polyadd(den, num)), T=tr.t)
    assert (tr.freq - tr.start) / step == pytest.approx(y, abs=2e-3)
    assert 1.1 < y.max() < 1.5                                   # a zero in the loop: it overshoots
    assert tr.lock_time(100) == pytest.approx(tr.t[np.nonzero(np.abs(y - 1) * step > 100)[0][-1] + 1], abs=1e-5)


def test_acquisition_with_cycle_slips():
    p = synth(lf=LoopFilter(order=3, bw="500Hz")).pll("vco")
    hop = p.transient(start="100MHz")          # 10.7 MHz away: 9.7 kHz at the detector, far past the loop bandwidth
    assert hop.cycle_slips >= 1 and hop.locked
    near = p.transient(start=p.target - 1e5)
    assert near.cycle_slips == 0 and near.lock_time() < hop.lock_time()
    assert hop.freq[-1] == pytest.approx(110.7e6, rel=1e-9)
    assert hop.vtune[-1] == pytest.approx(p.vtune, abs=1e-6)
    assert hop.vtune[0] == pytest.approx((100e6 - 108e6) / 5e6)


def test_mixer_detector_does_not_pull_in_from_far():
    p = analog().pll("vco")
    assert p.transient(start="99.9MHz").locked
    far = p.transient(start="60MHz")           # the beat note is far above the loop bandwidth: nothing pulls
    assert not far.locked and far.freq[-1] < 61e6


def test_summary_text():
    txt = synth(pd=PhaseDetector(icp_ma=1, leakage_na=10, noise_floor_dbc_hz=-215)).pll("vco").summary()
    for part in ("locked at 110.7 MHz", "N = 1107", "100 kHz at pd", "bandwidth 5 kHz", "phase margin 50.0°",
                 "reference spurs", "rms jitter", "charge pump 1 mA"):
        assert part in txt
    assert "passive network: C1" in synth(lf=LoopFilter(order=2, bw="5kHz")).pll("vco").summary()


# ---------------------------------------------------------------- examples, viewers, command line
from pathlib import Path  # noqa: E402

from hetsim import load  # noqa: E402

EXAMPLES = Path(__file__).parent.parent / "examples"
SYNTH = EXAMPLES / "pll_synthesiser.yaml"


def test_synthesiser_example():
    c, st = load(SYNTH)
    r = c.simulate(st)
    assert not r.warnings and r.plls["vco"].locked
    assert r["ifamp.out"].get("LO - RF").freq == pytest.approx(10.7e6)
    assert r["ifamp.out"].power("LO - RF") == pytest.approx(-53.0, abs=0.05)
    assert r["split.a"].power("LO") == pytest.approx(7.0, abs=0.02)        # the mixer's nominal drive
    td = c.simulate_td(st)
    assert td.plan.resolution == pytest.approx(100e3) and not td.warnings
    assert td.spectrum("ifamp.out").power_at(10.7e6) == pytest.approx(-53.0, abs=0.1)


def test_comb_and_multiplier_example():
    c, st = load(EXAMPLES / "comb_multiplier_lo.yaml")
    r = c.simulate(st)
    assert not r.warnings                    # the mixer's LO arrives late down the chain, but it arrives
    assert r["x2.out"].get("20*REF").freq == pytest.approx(2e9)
    wanted = r["iff.out"].get("RF - 20*REF")
    assert wanted.freq == pytest.approx(140e6) and wanted.power_dbm == pytest.approx(-67.0, abs=0.05)
    lo = next(s for s in phase_noise_skirts(c, "x2.out") if s.label == "20*REF")
    assert lo.m == 20                        # the reference's noise at 10 kHz lands 200 kHz out, 20 log(20) = 26 dB up
    assert lo.density(np.array([2e5]))[0] - r["x2.out"].power("20*REF") == pytest.approx(-155 + 26.02, abs=0.2)


def test_viewer_parameters_and_grid():
    from hetsim.viewer import ViewerModel, describe
    m = ViewerModel.from_file(SYNTH)
    assert m.default_resolution == pytest.approx(100e3)        # the comparison frequency, which no source emits
    g = {x["block"]: {p["path"]: p for p in x["params"]} for x in describe(m.base)}
    assert g["vco"]["f0"]["kind"] == "freq" and g["vco"]["kvco"]["value"] == 5e6
    assert g["vco"]["phase_noise"]["kind"] == "pn" and g["vco"]["phase_noise"]["value"][0] == [1e3, -70.0]
    assert g["pfd"]["kd"]["when"] == {"mode": ["mixer"]} and g["pfd"]["icp_ma"]["unit"] == "mA"
    assert g["lf"]["bw"]["optional"] and g["lf"]["bw"]["enabled"] and g["lf"]["order"]["kind"] == "int"
    assert g["ndiv"]["n"]["kind"] == "int" and g["ndiv"]["n"]["limits"] == [987, 1187]
    assert "c1" not in g["lf"]                                  # components are edited in the netlist


def test_viewer_follows_the_divider():
    from hetsim.viewer import ViewerModel
    m = ViewerModel.from_file(SYNTH)
    out = m.simulate({"probe": "ifamp.out", "solver": "tone", "params": {"ndiv": {"n": 1087}, "ant": {"tones.0.freq": 98e6}}})
    assert "locked at 108.7 MHz (1087 x 100 kHz)" in out["notes"][0] and not out["warnings"]
    wanted = next(t for t in out["tone"] if t["label"] == "LO - RF")
    assert wanted["f"] == pytest.approx(10.7e6) and wanted["fund"]       # the VCO counts as the mixer's LO
    out = m.simulate({"probe": "split.a", "solver": "tone", "rbw": 1e3})
    assert out["has_pn"] and out["skirts"][0]["label"] == "LO" and "LO" in out["pn"]
    off = m.simulate({"probe": "split.a", "solver": "tone", "rbw": 1e3, "phase_noise": False})
    assert not off.get("skirts")
    out = m.simulate({"probe": "split.a", "solver": "td", "params": {"ndiv": {"n": 1300}}})
    assert "1187 x 100 kHz" in out["notes"][0]                           # the netlist's limits on n hold
    out = m.simulate({"probe": "split.a", "solver": "td", "params": {"vco": {"fmax": 105e6}}})
    assert "outside the VCO's range" in out["warnings"] and not out["notes"]


def test_viewer_adds_every_new_block():
    from hetsim.viewer import ViewerModel
    m = ViewerModel.new()
    for kind in ("vco", "phase_detector", "loop_filter", "divider", "multiplier", "comb"):
        info = m.edit({"op": "add", "type": kind})
        assert info["added"] in {b["name"] for b in info["schematic"]["blocks"]}
    assert m.simulate({"probe": "load1.in", "incident": True, "solver": "tone"})["tone"]      # still solves, unwired


def test_pll_analysis_for_the_viewers():
    from hetsim.viewer import ViewerModel
    from hetsim.viewer.analysis import analyse, options
    m = ViewerModel.from_file(SYNTH)
    assert options(m)["vcos"] == ["vco"]
    r = analyse(m, {"kind": "pll", "vco": "vco", "start": "98.7MHz"})
    assert "locked at 110.7 MHz" in r["text"] and "lock transient from 98.7 MHz: within 1 ppm after" in r["text"]
    charts = {c["id"]: c for c in r["charts"]}
    assert list(charts) == ["lock", "vtune", "perr", "gain", "phase", "pn"]
    assert charts["pn"]["x_log"] and not charts["lock"]["x_log"]
    assert charts["lock"]["y_unit"] == "MHz" and charts["lock"]["series"][0]["y"][0] == pytest.approx(-12.0)
    assert charts["lock"]["series"][0]["y"][-1] == pytest.approx(0, abs=1e-6)
    assert [s["name"] for s in charts["pn"]["series"]] == ["In the loop", "VCO free-running"]
    wider = analyse(m, {"kind": "pll", "params": {"lf": {"bw": 20e3}}})
    assert "bandwidth 20 kHz" in wider["text"]
    assert "no phase-locked loop" in analyse(ViewerModel.new(), {"kind": "pll"})["error"]


def test_command_line(capsys, tmp_path):
    import json

    from hetsim.cli import main
    assert main(["pll", str(SYNTH), "--from", "98.7MHz", "--noise", "--plot", str(tmp_path / "pll.png")]) == 0
    out = capsys.readouterr().out
    assert "locked at 110.7 MHz" in out and "lock transient from 98700000 Hz: within 1 ppm after" in out
    assert "reference" in out and (tmp_path / "pll.png").stat().st_size > 10000
    assert main(["pll", str(SYNTH), "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)["vco"]
    assert doc["locked"] and doc["n"] == pytest.approx(1107) and doc["lock_time"] > 0
    assert doc["spurs"][0]["offset"] == pytest.approx(100e3)
    assert main(["pll", str(EXAMPLES / "vhf_single_conversion.yaml")]) == 2
    assert main(["blocks"]) == 0 and "loop_filter" in capsys.readouterr().out


# ---------------------------------------------------------------- fractional-N, a real charge pump, offset loops
from hetsim import Filter  # noqa: E402
from hetsim.fracn import detector_drive, mash_noise_dbc, modulator_sequence, smooth_psd  # noqa: E402


def test_accumulator_is_a_sawtooth():
    e, repeats = modulator_sequence(Fraction(1, 4), 1)
    assert repeats and e.tolist() == [-0.25, -0.5, -0.75, 0.0]          # edges early by up to a cycle, then caught up
    e, repeats = modulator_sequence(Fraction(3, 8), 1)
    assert len(e) == 8 and sorted(e) == [-k / 8 for k in range(7, -1, -1)]
    assert modulator_sequence(Fraction(0), 3)[0].tolist() == [0.0]
    # the same fraction in a larger modulus is the same pattern for a plain accumulator
    assert np.array_equal(modulator_sequence(Fraction(1, 4), 1, modulus=64)[0][:4], e[:0].tolist() or [-0.25, -0.5, -0.75, 0.0])
    with pytest.raises(ValueError, match="can't make"):
        modulator_sequence(Fraction(1, 3), 1, modulus=64)


def test_mash_keeps_the_average_and_bounds_the_error():
    for order in (1, 2, 3):
        e, repeats = modulator_sequence(Fraction(123, 1000), order)
        assert repeats and len(e) in (1000, 2000, 4000)
        assert abs(e[-1] - e[0]) < 2 ** order and np.ptp(e) <= 2 ** order      # a few cycles, never drifting


@pytest.mark.parametrize("order", [2, 3])
def test_mash_noise_is_the_textbook_shape(order):
    """A long pattern through an ideal detector: (2 pi)^2 / (12 f_pd) (2 sin(pi f / f_pd))^(2 (order - 1))."""
    f_pd, n = 1e5, 1100 + 12345 / 65521
    e, repeats = modulator_sequence(Fraction(12345, 65521), order)
    assert not repeats
    d = detector_drive(1e-3, f_pd, n * f_pd, e, repeats)
    assert d.kappa == pytest.approx(1) and not d.lines
    at = np.array([1e3, 3e3, 1e4, 3e4])
    kd = 1e-3 / (2 * math.pi)
    got = 10 * np.log10(smooth_psd(d.noise_f, d.noise_psd, at, 1.3) * (n / kd) ** 2 / 2)
    assert got == pytest.approx(mash_noise_dbc(at, f_pd, order), abs=2.0)


def frac_synth(n="1107.25", order=1, pd=None, **kw):
    c = synth(pd=pd or PhaseDetector(icp_ma=1), **kw)
    c.replace("ndiv", Divider(n=n, sd_order=order))
    return c


def test_first_order_fractional_spur():
    """N + 1/4 from a plain accumulator: a sawtooth of one VCO cycle at a quarter of the comparison frequency.
    Its fundamental is 2 pi / (4 sin(pi / 4)) rad at the VCO, through the loop's lowpass."""
    c = frac_synth(noise=False)
    r = c.simulate()
    p = r.plls["vco"]
    assert p.locked and p.freq == pytest.approx(110.725e6) and "accumulator, fraction 1/4" in p.modulator
    beta = 2 * math.pi / (4 * math.sin(math.pi / 4)) * abs(p.closed_loop(25e3)[0])
    want = 20 * math.log10(jv(1, beta) / jv(0, beta))        # against the carrier that is left
    f, dbc = p.spurs()[0]
    assert f == pytest.approx(25e3) and dbc == pytest.approx(want, abs=0.05)
    out = r["vco.out"]
    assert out.get("LO + REF/400").freq == pytest.approx(110.75e6)           # a quarter of REF/100
    assert out.power("LO + REF/400") - out.power("LO") == pytest.approx(want, abs=0.05)
    assert "fractional spurs" in p.summary()
    td = c.simulate_td(fmax="300MHz")
    assert td.plan.resolution == pytest.approx(25e3)                         # the grid takes the fraction in
    sp = td.spectrum("vco.out")
    assert sp.power_at(110.75e6) - sp.power_at(110.725e6) == pytest.approx(want, abs=0.2)


def test_ideal_fraction_has_no_spurs():
    r = frac_synth(order=None, noise=False).simulate()
    assert r.plls["vco"].freq == pytest.approx(110.725e6) and [t.label for t in r["vco.out"]] == ["LO"]


def test_higher_order_modulators_move_the_noise_out():
    """At an offset well inside the comparison frequency, each order of shaping lowers the modulator's noise."""
    def noise(order, f):
        p = frac_synth("1107.1234567", order, lf=LoopFilter(order=3, bw="2kHz")).pll("vco")
        return p.phase_noise(f, "modulator")
    assert noise(3, 300) < noise(2, 300) - 15
    # and what MASH 1-1-1 leaves is the textbook density through the loop's lowpass
    p = frac_synth("1107.1234567", 3, lf=LoopFilter(order=3, bw="2kHz")).pll("vco")
    for f in (2e3, 1e4):
        want = mash_noise_dbc(f, 1e5, 3) + 20 * math.log10(abs(p.closed_loop(f)[0]))
        assert p.phase_noise(f, "modulator") == pytest.approx(want, abs=2.5)
    assert p.phase_noise(1e4) == pytest.approx(p.phase_noise(1e4, "modulator"), abs=0.5)     # it is the loop's noise there
    assert "not repeating" in p.modulator


def test_pump_mismatch_folds_modulator_noise_into_the_loop():
    ideal = frac_synth("1107.1234567", 3).pll("vco")
    bent = frac_synth("1107.1234567", 3, pd=PhaseDetector(icp_ma=1, mismatch_pct=10)).pll("vco")
    assert ideal.kappa == pytest.approx(1) and bent.kappa == pytest.approx(1, abs=0.01)
    assert abs(bent.tau0) > 1e-10                              # it sits off zero, where the two pumps balance
    assert bent.phase_noise(300, "modulator") > ideal.phase_noise(300, "modulator") + 20
    assert bent.phase_noise(3e4, "modulator") == pytest.approx(ideal.phase_noise(3e4, "modulator"), abs=3)
    # a short pattern is lines, not noise; the fold raises what lies inside the loop just the same
    short = lambda pd: frac_synth("1107.01", 3, noise=False, pd=pd).pll("vco")  # noqa: E731
    assert "repeating every 200 cycles" in short(PhaseDetector(icp_ma=1)).modulator
    assert (short(PhaseDetector(icp_ma=1, mismatch_pct=10)).phase_noise(1e3, "modulator")
            > short(PhaseDetector(icp_ma=1)).phase_noise(1e3, "modulator") + 20)


def test_mismatch_and_on_time_make_a_reference_spur():
    """Integer-N: mismatch x on time is charge every cycle, cancelled by a pulse beside it. That doublet's
    harmonic k is 2 pi k * mismatch * icp * (on time * f_pd)^2, so it matters at high comparison frequencies."""
    pd = PhaseDetector(icp_ma=1, mismatch_pct=5, on_time_ns=2)
    assert pd.ripple(10e6)[0] == pytest.approx((10e6, 2 * math.pi * 0.05 * 1e-3 * (2e-9 * 10e6) ** 2))
    assert pd.ripple(10e6)[1][1] == pytest.approx(2 * pd.ripple(10e6)[0][1])
    assert pd.ripple(100e3)[0][1] == pytest.approx(pd.ripple(10e6)[0][1] / 1e4)           # 100 times slower: 80 dB less
    both = PhaseDetector(icp_ma=1, mismatch_pct=5, on_time_ns=2, leakage_na=100)
    assert both.ripple(10e6)[0][1] == pytest.approx(math.hypot(200e-9, pd.ripple(10e6)[0][1]))   # in quadrature
    c = synth(noise=False, pd=pd)
    p = c.pll("vco")
    assert p.locked and p.kappa == pytest.approx(0.975)        # it sits on the down pump's side, 2.5 % short
    assert p.tau0 == pytest.approx(-0.05 * 2e-9 / 0.975)       # ...by enough to cancel mismatch x on time
    assert p.spurs()[0][0] == pytest.approx(100e3)


def test_dead_zone():
    dead = PhaseDetector(icp_ma=1, dead_zone_ps=50)
    r = synth(noise=False, pd=dead).simulate()
    p = r.plls["vco"]
    assert not p.locked and p.kappa == 0 and "dead zone of 50 ps swallows the loop" in r.warning_text()
    # leakage holds the error outside the dead zone: the pump has to make it up every cycle
    held = synth(noise=False, pd=PhaseDetector(icp_ma=1, dead_zone_ps=50, leakage_na=1)).pll("vco")
    assert held.locked and held.kappa == pytest.approx(1) and held.tau0 == pytest.approx(50e-12 + 1e-9 / 1e-3 / 100e3)
    # the loop's own noise carries the error across it some of the time: gain in proportion, and a narrower loop
    noisy = synth(pd=dead, lf=LoopFilter(order=2, c1="2.69nF", c2="17.6nF", r2="4.79k")).pll("vco")
    ideal = synth(pd=PhaseDetector(icp_ma=1), lf=LoopFilter(order=2, c1="2.69nF", c2="17.6nF", r2="4.79k")).pll("vco")
    assert 0 < noisy.kappa < 0.9 and noisy.bandwidth < ideal.bandwidth
    # a fractional divider's pattern is far larger than the dead zone, and hardly notices
    assert frac_synth("1107.123", 3, pd=dead, noise=False).pll("vco").kappa > 0.97


def test_dead_zone_and_mismatch_in_the_transient():
    p = synth(noise=False, pd=PhaseDetector(icp_ma=1, dead_zone_ps=500, leakage_na=1, mismatch_pct=10)).pll("vco")
    tr = p.transient(start="100MHz")
    assert tr.locked and tr.freq[-1] == pytest.approx(110.7e6, rel=1e-7)
    # it settles to the standing error the pump needs: outside the dead zone by the leakage, on the up pump
    want = 2 * math.pi * 100e3 * (500e-12 + (1e-9 / 100e3) / (1e-3 * 1.05))
    assert tr.phase_error[-1] == pytest.approx(want, rel=0.02) and tr.phase_error[0] == pytest.approx(want, rel=1e-6)


def offset_loop(vco=None, n=5):
    """The VCO mixed with a 1 GHz oscillator; the difference, divided by n, against a 10 MHz reference."""
    c = Circuit("offset")
    c.add("ref", Source(freq="10MHz", power=0, name="REF"))
    c.add("lo2", Source(tones=[{"name": "OFF", "freq": "1GHz", "power": 7,
                                "phase_noise": [[1e3, -110], [1e5, -140], [1e7, -160]]}]))
    c.add("pd", PhaseDetector())
    c.add("lf", LoopFilter(order=3, bw="200kHz"))
    c.add("vco", VCO(name="LO", power_dbm=10, kvco="20MHz", phase_noise=[[1e4, -85], [1e6, -130], [1e7, -150]],
                     **(vco or dict(f0="1.04GHz", fmin="1.01GHz", fmax="1.09GHz"))))
    c.add("spl", Splitter())
    c.add("mix", Mixer(conversion_loss_db=7))
    c.add("iff", Filter("lowpass", "butter", 5, fc="200MHz"))
    c.add("div", Divider(n=n))
    c.add("load", Load())
    c.chain("ref", "pd", "lf", "vco", "spl")
    c.connect("spl.a", "load")
    c.connect("spl.b", "mix.rf")
    c.connect("lo2", "mix.lo")
    c.chain("mix", "iff", "div")
    c.connect("div", "pd.fb")
    return c


def test_offset_loop_locks_above_the_offset_oscillator():
    c = offset_loop()
    r = c.simulate()
    p = r.plls["vco"]
    assert p.locked and not r.warnings and p.freq == pytest.approx(1.05e9)       # (1.05 - 1) GHz / 5 = 10 MHz
    assert p.n == pytest.approx(5) and p.offset == pytest.approx(-200e6) and not p.inverted
    assert p.feedback == pytest.approx({"vco": 0.2, "lo2": -0.2}) and "LO/5 - OFF/5 at pd: an offset loop" in p.summary()
    fb = r.incident("pd.fb").strongest(1)[0]
    assert fb.label == "LO/5 - OFF/5" and fb.freq == pytest.approx(10e6)
    # the loop gain is the divider's 5, not f_vco / f_pd = 105: a 1 Hz step at the VCO is 0.2 Hz at the detector
    assert p.bandwidth == pytest.approx(200e3, rel=1e-6)
    tr = p.transient()
    assert tr.locked and tr.freq[-1] == pytest.approx(1.05e9, rel=1e-9)
    # inside the loop the VCO takes the offset oscillator's noise as it is, and the reference's times 5
    assert p.phase_noise(1e3, "lo2") == pytest.approx(-110, abs=0.2)
    assert p.phase_noise(1e7, "vco") == pytest.approx(-150, abs=0.2)


def test_offset_loop_below_and_ambiguous():
    low = offset_loop(dict(f0="0.96GHz", fmin="0.91GHz", fmax="0.99GHz")).pll("vco")
    assert low.locked and low.freq == pytest.approx(0.95e9) and low.inverted
    assert "the VCO on the low side" in low.summary()
    assert low.transient().freq[-1] == pytest.approx(0.95e9, rel=1e-9)
    r = offset_loop(dict(f0="1.0GHz")).simulate()               # no range: either side would do
    assert "could lock at 950 MHz or 1.05 GHz" in r.warning_text() and r.plls["vco"].locked


def test_viewer_knows_the_new_parameters():
    from hetsim.viewer import ViewerModel, describe
    c = frac_synth("1107.25", 3, pd=PhaseDetector(icp_ma=1, mismatch_pct=5, on_time_ns=2))
    m = ViewerModel.from_circuit(c)
    assert m.default_resolution == pytest.approx(12.5e3)       # MASH 1-1-1 on 1/4 repeats every 8 cycles of 100 kHz
    g = {x["block"]: {p["path"]: p for p in x["params"]} for x in describe(m.base)}
    assert g["ndiv"]["sd_order"]["kind"] == "int" and g["ndiv"]["sd_order"]["value"] == 3
    assert g["ndiv"]["n"]["kind"] == "number" and g["ndiv"]["n"]["value"] == 1107.25
    assert g["pd"]["mismatch_pct"]["unit"] == "%" and g["pd"]["dead_zone_ps"]["when"] == {"mode": ["pfd"]}
    assert not g["pd"]["dead_zone_ps"]["enabled"] and g["pd"]["on_time_ns"]["value"] == 2
    out = m.simulate({"probe": "vco.out", "solver": "tone"})
    assert any(t["label"] == "LO + REF/800" for t in out["tone"])
    m2 = ViewerModel.from_circuit(offset_loop())
    assert "LO/5 - OFF/5 = 10 MHz" in m2.simulate({"probe": "spl.a", "solver": "tone"})["notes"][0]


def test_fractional_example():
    c, st = load(EXAMPLES / "pll_fractional_n.yaml")
    r = c.simulate(st)
    p = r.plls["vco"]
    assert not r.warnings and p.locked and p.freq == pytest.approx(2415.625e6)
    assert "MASH 1-1-1, fraction 5/16, repeating every 32 cycles" in p.modulator
    spur = next(d for f, d in p.spurs() if f == pytest.approx(50e6 / 32))
    out = r["split.a"]
    assert out.power("LO + REF/32") - out.power("LO") == pytest.approx(spur, abs=0.05)
    d = to_dict(c, st)
    for spec in d["blocks"].values():          # without phase noise, which would share the spur's bin
        spec.pop("phase_noise", None)
        spec.pop("noise_floor_dbc_hz", None)
        for t in spec.get("tones", []):
            t.pop("phase_noise", None)
    td = from_dict(d)[0].simulate_td(st)
    assert td.plan.resolution == pytest.approx(50e6 / 32) and "<plan>" not in td.warnings     # the lines are on the grid
    sp = td.spectrum("split.a")
    assert sp.power_at(2415.625e6 + 50e6 / 32) - sp.power_at(2415.625e6) == pytest.approx(spur, abs=0.5)


# ---------------------------------------------------------------- the schematic: flipped blocks, inputs and outputs
def test_flip_and_port_roles_for_the_viewers(tmp_path):
    from hetsim.viewer import ViewerModel
    f = tmp_path / "synth.yaml"
    f.write_text(SYNTH.read_text())
    m = ViewerModel.from_file(f)
    blocks = {b["name"]: b for b in m.info()["schematic"]["blocks"]}
    assert blocks["ndiv"]["flip"] and not blocks["lf"]["flip"]            # the example draws its feedback right to left
    assert blocks["pfd"]["outputs"] == ["out"] and blocks["vco"]["outputs"] == ["out"]
    assert blocks["split"]["outputs"] == ["a", "b"] and blocks["mix"]["outputs"] == ["if"]
    assert blocks["ref"]["outputs"] == ["out", "sweep"] and blocks["ifamp"]["outputs"] == ["out"]
    info = m.edit({"op": "flip", "block": "lf", "layout": {"lf": {"x": 450, "y": 0}}})
    assert {b["name"]: b for b in info["schematic"]["blocks"]}["lf"]["flip"]
    assert "lf:    {x: 450, y: 0}" not in m.text and m.base["layout"]["lf"] == {"x": 450, "y": 0, "flip": True}
    assert "# a crystal oscillator" in m.text and "# ndiv is flipped" in m.text      # the file's comments survive the edit
    info = m.edit({"op": "flip", "block": "lf"})
    assert not {b["name"]: b for b in info["schematic"]["blocks"]}["lf"]["flip"] and "flip" not in m.base["layout"]["lf"]
    info = m.edit({"op": "move", "layout": {"ndiv": {"x": 500, "y": 140}}})
    assert m.base["layout"]["ndiv"] == {"x": 500, "y": 140, "flip": True}     # moving keeps it flipped
    with pytest.raises(Exception, match="no block"):
        m.edit({"op": "flip", "block": "nothing"})
    # flipping is drawing only: the circuit is the same
    assert m.simulate({"probe": "split.a", "solver": "tone"})["notes"][0].startswith("vco: locked at 110.7 MHz")


def test_divider_loop_against_offset_loop():
    """The two example loops reach 1.05 GHz from the same reference, detector and VCO; the one with a mixer in its
    feedback path compares at 50 MHz with nothing dividing the VCO, where the other divides it by 105."""
    div, _ = load(EXAMPLES / "pll_divider_loop.yaml")
    off, _ = load(EXAMPLES / "pll_offset_loop.yaml")
    for c in (div, off):                       # one loop filter specification for both: like with like
        c.replace("lf", LoopFilter(order=3, bw="200kHz", phase_margin_deg=50))
    rd, ro = div.simulate(), off.simulate()
    pd, po = rd.plls["vco"], ro.plls["vco"]
    assert not rd.warnings and not ro.warnings
    assert pd.freq == pytest.approx(1.05e9) and po.freq == pytest.approx(1.05e9)
    assert (pd.n, po.n) == pytest.approx((105, 1)) and po.feedback_text == "LO - OFS"
    assert (pd.f_pd, po.f_pd) == pytest.approx((10e6, 50e6)) and "from ref x 5: 50 MHz at pfd" in po.summary()
    assert pd.bandwidth == pytest.approx(200e3, rel=1e-6) and po.bandwidth == pytest.approx(200e3, rel=1e-6)
    # the reference's noise is multiplied by 105 in one loop and by 5 in the other; the detector's by 105 and not at all
    assert pd.phase_noise(1e4, "reference") - po.phase_noise(1e4, "reference") == pytest.approx(20 * math.log10(105 / 5), abs=0.01)
    # ...where a detector comparing five times as often is 7 dB noisier to begin with
    assert pd.phase_noise(1e4, "detector") - po.phase_noise(1e4, "detector") == pytest.approx(
        20 * math.log10(105) - 10 * math.log10(5), abs=0.01)
    assert po.phase_noise(1e4, "offset") == pytest.approx(-138, abs=0.2)  # the offset oscillator's own, as it is
    assert pd.phase_noise(1e4) - po.phase_noise(1e4) > 15                 # so the loop is that much cleaner inside
    assert pd.phase_noise(1e7) == pytest.approx(po.phase_noise(1e7), abs=0.1)     # and no different far outside
    # the same bandwidth from 105 times the loop gain, but for what each filter allows for its detector's sampling
    assert pd.zpk[2] / po.zpk[2] == pytest.approx(105, rel=1e-3)
    # the offset oscillator leaks out: mixer isolation 35 dB, buffer 40 dB, splitter 25 dB below its 7 dBm
    out = ro["split.a"]
    assert out.power("OFS") == pytest.approx(7 - 35 - 40 - 25, abs=0.05)
    assert out.power("OFS") - out.power("LO") == pytest.approx(-100, abs=0.1) and "OFS" not in rd["split.a"]
    # a hop of 20 MHz is 190 kHz at one detector and all 20 MHz at the other, a hundred times its loop bandwidth
    td, to = pd.transient(start="1.03GHz", duration=150e-6), po.transient(start="1.03GHz", duration=150e-6)
    assert td.cycle_slips == 0 and to.cycle_slips > 100 and td.locked and to.locked and to.lock_time() > 3 * td.lock_time()


def test_phase_frequency_detector_forgets_whole_cycles():
    """A loop pulled in through hundreds of cycle slips arrives with no memory of them: the detector's error stays
    within a cycle either way, the frequency closes on the lock steadily and barely passes it."""
    off, _ = load(EXAMPLES / "pll_offset_loop.yaml")
    off.replace("lf", LoopFilter(order=3, bw="200kHz", phase_margin_deg=50))
    tr = off.pll("vco").transient(start="1.03GHz", duration=150e-6)
    assert np.abs(tr.phase_error).max() < 2 * math.pi and tr.cycle_slips > 100
    assert tr.locked and tr.overshoot < 1e6                        # 20 MHz of pull-in, well under 1 MHz past
    pulling = tr.freq[tr.t < 0.8 * tr.lock_time()]
    assert np.all(np.diff(pulling[::20]) > 0)                      # on its way in it only closes
    assert abs(tr.phase_error[-1]) < 1e-3
    # a mixer-type detector's error does run on, and its slips are counted from that
    c = synth(pd=PhaseDetector(mode="mixer", kd=0.5), lf=LoopFilter(order=2, bw="20kHz"))
    m = c.pll("vco").transient(start=c.pll("vco").target - 2e3)
    assert m.cycle_slips == int(np.abs(m.phase_error).max() // (2 * math.pi))


def test_names_yaml_reads_as_booleans_are_explained():
    """`off:` as a block and `name: OFF` as a tone come out of YAML as False; say so rather than fail obscurely."""
    with pytest.raises(ValueError, match="block name False isn't text: YAML reads a bare on, off"):
        from_dict({"blocks": {False: {"type": "load"}}})
    with pytest.raises(ValueError, match="its name False isn't text"):
        from_dict({"blocks": {"s": {"type": "source", "tones": [{"name": False, "freq": 1e6}]}}})


def test_peaking_follows_the_phase_margin():
    """The closed loop's rise at its corner is what bumps the phase noise there; margin takes it down."""
    peak = lambda pm: synth(lf=LoopFilter(order=3, bw="5kHz", phase_margin_deg=pm)).pll("vco").peaking  # noqa: E731
    low, mid, high = peak(45), peak(60), peak(75)
    assert low[0] > mid[0] > high[0] > 0 and low[1] > mid[1] > high[1] > 0
    assert low[0] == pytest.approx(3.2, abs=0.15) and high[0] == pytest.approx(0.6, abs=0.15)
    assert "peaking 2.6 dB" in synth().pll("vco").summary()        # the closed loop's rise at 50 degrees


def test_noise_hump_measures_how_far_the_profile_climbs_back():
    off, _ = load(EXAMPLES / "pll_offset_loop.yaml")
    flat = off.pll("vco")
    assert flat.noise_hump < 0.5 and flat.summary().endswith("; no hump")
    y = flat.noise["total"][flat.offsets >= 1e5]
    assert y.max() - y[0] < 1.0                                    # past 100 kHz it never rises 1 dB above where it was
    off.replace("lf", LoopFilter(order=3, bw="200kHz", phase_margin_deg=50))        # too narrow to hold the VCO down
    assert off.pll("vco").noise_hump == pytest.approx(13.8, abs=0.3)
    div, _ = load(EXAMPLES / "pll_divider_loop.yaml")
    assert div.pll("vco").noise_hump == pytest.approx(1.0, abs=0.1) and "a hump of 1.0 dB" in div.pll("vco").summary()
    assert synth(noise=False).pll("vco").noise_hump == 0.0         # nothing to climb


def test_optimiser_flattens_the_offset_loop_and_speeds_its_lock():
    from hetsim import optimise_loop_filter
    off, _ = load(EXAMPLES / "pll_offset_loop.yaml")
    off.replace("lf", LoopFilter(order=3, bw="200kHz", phase_margin_deg=50))        # where it started
    ch = optimise_loop_filter(off, start="1.03GHz", max_hump_db=1.0)
    assert off["lf"].bw == pytest.approx(200e3) and off.pll("vco").bandwidth == pytest.approx(200e3, rel=1e-6)   # untouched
    b = ch.before
    assert (b["bw"], b["phase_margin"]) == pytest.approx((200e3, 50), rel=1e-4) and b["cycle_slips"] > 100
    assert b["hump_db"] == pytest.approx(13.8, abs=0.3)
    # as wide as the comparison frequency allows, with as much margin as its sampling leaves there: half the noise,
    # no hump, a lock an order of magnitude sooner without a slip, at the price of the spur
    assert ch.bw == pytest.approx(5e6) and ch.phase_margin == 70 and ch.limits["bw_max"] == pytest.approx(5e6)
    assert ch.rms_deg < 0.5 * b["rms_deg"] and ch.peaking_db < 1.0 and ch.hump_db < 0.5
    assert ch.lock_time < b["lock_time"] / 10 and ch.cycle_slips == 0
    assert b["spur_dbc"] < -150 and -130 < ch.spur_dbc < -120
    # every row obeys the limits it is marked as meeting
    assert all(r["peaking_db"] <= 1.5 + 1e-6 and r["hump_db"] <= 1.0 + 1e-6 for r in ch.rows if r["ok"])
    assert {r["why"] for r in ch.rows} == {"", "hump", "peaking", "sampling"}
    out = [r for r in ch.rows if r["why"] == "sampling"]           # margins the detector's sampling puts out of reach
    assert all(r["bw"] > 0.02 * 50e6 and r["phase_margin"] >= 75 for r in out) and "limits the margin a wide loop can have: 75° up to" in ch.table()
    text = ch.table()
    assert "before" in text and "chosen" in text and "noise hump up to 1 dB" in text
    assert "netlist:  lf: {type: loop_filter, order: 3, bw: 5e+06, phase_margin_deg: 70}" in text
    # the netlist ships with that choice, at order 2: a third pole this far out would want a capacitor under 1 pF
    shipped = load(EXAMPLES / "pll_offset_loop.yaml")[0].pll("vco")
    assert shipped.bandwidth == pytest.approx(ch.bw, rel=1e-6) and shipped.phase_margin == pytest.approx(70, abs=0.01)
    assert "order 2" in shipped.filter_text and not shipped.warnings
    noise_peak = lambda p: p.noise["total"][(p.offsets > 2e4) & (p.offsets < 3e6)].max()  # noqa: E731
    assert noise_peak(shipped) < noise_peak(off.pll("vco")) - 15                     # the bump, gone
    ch.apply(off)
    assert off.pll("vco").bandwidth == pytest.approx(ch.bw, rel=1e-6)


def test_optimiser_trades_a_little_noise_for_lock_time_in_the_divider_loop():
    from hetsim import PLLError, optimise_loop_filter
    div, _ = load(EXAMPLES / "pll_divider_loop.yaml")
    quiet = optimise_loop_filter(div, start="1.03GHz", max_hump_db=1.0, max_spur_dbc=-115)
    quick = optimise_loop_filter(div, start="1.03GHz", max_hump_db=1.0, max_spur_dbc=-115, noise_slack=0.05)
    assert (quiet.phase_margin, quick.phase_margin) == (75, 70) and quiet.bw <= quick.bw
    assert quiet.rms_deg < quick.rms_deg < 1.05 * quiet.rms_deg and quick.lock_time < 0.8 * quiet.lock_time
    assert quiet.hump_db <= 1.0 and quick.hump_db <= 1.0 and max(quiet.spur_dbc, quick.spur_dbc) <= -115
    shipped = div.pll("vco")                                       # the netlist carries the quick one, rounded
    assert shipped.bandwidth == pytest.approx(quick.bw, rel=0.02) and shipped.phase_margin == pytest.approx(70, abs=0.01)
    assert quiet.hump_cost() is None and "costs noise" not in quiet.table()
    # a loop that can't be made wide enough is flat only by following its VCO, and the table says what that costs
    off, _ = load(EXAMPLES / "pll_offset_loop.yaml")
    narrow = optimise_loop_filter(off, max_hump_db=1.0, bw_limit=0.01)                 # no wider than 500 kHz
    cost = narrow.hump_cost()
    assert narrow.bw < 10e3 and narrow.hump_db <= 1.0 and cost["rms_deg"] < 0.1 * narrow.rms_deg and cost["hump_db"] > 3
    assert "the hump limit costs noise here" in narrow.table() and "compare at a higher frequency" in narrow.table()
    # and when nothing is flat enough, the error says the same
    with pytest.raises(PLLError, match="still has a hump of .* compare at a higher frequency"):
        optimise_loop_filter(off, max_hump_db=0.01, bw_limit=0.01, margins=(50, 60, 70))


def test_optimiser_limits_and_choices():
    from hetsim import PLLError, optimise_loop_filter
    c = synth(noise=True)
    free = optimise_loop_filter(c)                                # no spur limit: as wide as the comparison frequency allows
    assert free.bw == pytest.approx(10e3) and free.limits["bw_max"] == pytest.approx(10e3)
    held = optimise_loop_filter(c, max_spur_dbc=-80)
    assert held.bw < free.bw and held.spur_dbc <= -80 and held.rms_deg > free.rms_deg
    loose = optimise_loop_filter(c, max_spur_dbc=-80, max_peaking_db=3.0, noise_slack=0.3)
    assert loose.lock_time < held.lock_time and loose.phase_margin < held.phase_margin    # allowed to ring: it settles sooner
    order2 = optimise_loop_filter(c, order=2, apply=True)
    assert c["lf"].order == 2 and c["lf"].bw == pytest.approx(order2.bw)
    with pytest.raises(PLLError, match="within the limits"):
        optimise_loop_filter(c, max_spur_dbc=-250)
    with pytest.raises(PLLError, match="no phase-locked loop"):
        optimise_loop_filter(c, "nothing")
    # with no noise anywhere there is nothing to weigh: the quickest lock wins
    quiet = optimise_loop_filter(synth(noise=False, pd=PhaseDetector(icp_ma=1)))
    assert quiet.rms_deg == 0 and quiet.bw > 5e3
    assert quiet.lock_time == min(r["lock_time"] for r in quiet.rows if r["ok"] and r.get("lock_time"))


def test_optimiser_from_the_command_line_and_the_viewers(capsys):
    from hetsim.cli import main
    from hetsim.viewer import ViewerModel
    from hetsim.viewer.analysis import analyse
    assert main(["pll", str(EXAMPLES / "pll_offset_loop.yaml"), "--optimise", "--max-spur", "-110", "--from", "1.03GHz"]) == 0
    out = capsys.readouterr().out
    assert "loop filter for vco: order 2" in out and "reference spur below -110 dBc" in out and "chosen" in out
    m = ViewerModel.from_file(EXAMPLES / "pll_divider_loop.yaml")
    r = analyse(m, {"kind": "pll_opt", "vco": "vco", "max_peaking": "2"})
    assert "peaking up to 2 dB" in r["text"] and [c["id"] for c in r["charts"]] == ["rms", "hump", "spur"]
    assert r["charts"][0]["x_log"] and min(r["charts"][0]["series"][0]["y"]) < 0.14
    assert "within the limits" in analyse(m, {"kind": "pll_opt", "max_spur": "-250"})["error"]
    flat = analyse(m, {"kind": "pll_opt", "max_hump": "1", "max_spur": "-115"})
    assert "noise hump up to 1 dB" in flat["text"] and "phase margin 75°" in flat["text"]
    assert main(["pll", str(EXAMPLES / "pll_offset_loop.yaml"), "--optimise", "--max-hump", "1"]) == 0
    assert "loop bandwidth 5 MHz, phase margin 70°" in capsys.readouterr().out
    assert main(["pll", str(EXAMPLES / "pll_divider_loop.yaml"), "--optimise", "--max-hump", "1", "--max-spur", "-115",
                 "--noise-slack", "0.05", "--from", "1.03GHz"]) == 0
    assert "loop bandwidth 161 kHz, phase margin 70°" in capsys.readouterr().out


# ---------------------------------------------------------------- a detector that compares once a cycle
def test_sampled_loop_gain_is_the_sum_over_its_images():
    """A charge pump puts out one pulse a comparison cycle, so the loop's gain at f has every L(f + m f_pd) added
    to it. The closed form is checked against that sum, term by term."""
    p = synth(lf=LoopFilter(order=3, bw="10kHz", phase_margin_deg=55)).pll("vco")
    assert p.sampled and p.f_pd == pytest.approx(100e3)
    f = np.array([1e2, 3e3, 1e4, 3.3e4, 4.9e4])
    m = np.arange(-20000, 20001)
    brute = np.array([p.open_loop(fi + m * p.f_pd, sampled=False).sum() for fi in f])
    assert p.open_loop(f) == pytest.approx(brute, rel=1e-9)
    # the images matter at the loop's corner and not far below it
    plain = p.open_loop(f, sampled=False)
    assert abs(p.open_loop(1e2) / plain[0] - 1) < 1e-3 < 0.05 < abs(p.open_loop(1e4) / plain[2] - 1)
    # the filter was designed for the sampled loop: the bandwidth and margin asked for are the ones it has
    assert abs(p.open_loop(10e3)[0]) == pytest.approx(1, abs=1e-9)
    assert math.degrees(cmath.phase(-p.open_loop(10e3)[0])) == pytest.approx(55, abs=1e-6)
    assert (p.bandwidth, p.phase_margin) == pytest.approx((10e3, 55), rel=1e-6) and not p.out_of_reach
    assert abs(plain[2]) < 1 and math.degrees(cmath.phase(-plain[2])) > 58     # a continuous loop would have more margin
    # what the loop does with its reference, and with a line born in its detector
    lam, img = p.open_loop(3e3)[0], p.open_loop(3e3)[0] - p.open_loop(3e3, sampled=False)[0]
    assert p.closed_loop(3e3)[0] == pytest.approx((lam - img) / (1 + lam))
    assert complex(p.error(3e3)) == pytest.approx((1 + img) / (1 + lam))
    assert p.line_gain(np.array([3e3]))[0] == pytest.approx(1 / (1 + lam))
    assert p.line_gain(np.array([100e3, 200e3])) == pytest.approx([1, 1])       # at the comparison frequency, untouched
    assert p.gain_span()[-1] == pytest.approx(50e3)                             # nothing to plot above half of it
    # a mixer detector is on all the time: its loop is the continuous one
    q = synth(pd=PhaseDetector(mode="mixer", kd=0.5), lf=LoopFilter(order=3, bw="10kHz", phase_margin_deg=55, r1="10k")).pll("vco")
    assert not q.sampled and q.open_loop(f) == pytest.approx(q.open_loop(f, sampled=False))
    assert q.line_gain(f) == pytest.approx(q.error(f)) and q.phase_margin == pytest.approx(55, abs=1e-6)


def test_sampling_limits_the_margin_and_the_bandwidth():
    """Each image takes phase from the loop: a wide loop can't have the margin a narrow one can, and past about a
    quarter of the comparison frequency there is no loop at all."""
    p = synth(lf=LoopFilter(order=3, bw="10kHz", phase_margin_deg=85)).pll("vco")
    assert p.out_of_reach and p.locked and p.phase_margin == pytest.approx(69, abs=0.5)
    assert len(p.warnings) == 2 and "can't give 10 kHz with 85° of margin to a loop comparing at 100 kHz" in p.warnings[0]
    assert "it comes to 10.3 kHz and 69°" in p.warnings[0] and "over a tenth of the comparison frequency" in p.warnings[1]
    narrow = synth(lf=LoopFilter(order=3, bw="1kHz", phase_margin_deg=85)).pll("vco")       # a hundredth: no trouble
    assert not narrow.out_of_reach and narrow.phase_margin == pytest.approx(85, abs=1e-6) and not narrow.warnings
    ok = synth(lf=LoopFilter(order=2, bw="20kHz", phase_margin_deg=50)).pll("vco")
    assert ok.locked and (ok.bandwidth, ok.phase_margin) == pytest.approx((20e3, 50), rel=1e-6)
    wide = synth(lf=LoopFilter(order=2, bw="30kHz", phase_margin_deg=50))
    p = wide.pll("vco")
    assert not p.locked and "gain is still above one at half the comparison frequency 100 kHz" in p.reason
    assert p.bandwidth == pytest.approx(50e3) and p.phase_margin == 0
    # the same filter behind a detector that is on all the time holds its loop
    wide.replace("pd", PhaseDetector(mode="mixer", kd=0.5))
    wide.replace("lf", LoopFilter(order=2, bw="30kHz", phase_margin_deg=50, r1="10k"))
    assert wide.pll("vco").locked and wide.pll("vco").phase_margin == pytest.approx(50, abs=1e-6)


# ---------------------------------------------------------------- the filter as resistors and capacitors
@pytest.mark.parametrize("order", [1, 2, 3, 4])
def test_designed_filter_as_a_passive_network(order):
    """Every order of designed filter lists the network that realises it: built from those parts, it is the same loop."""
    c = synth(lf=LoopFilter(order=order, bw="5kHz", phase_margin_deg=50))
    p, parts = c.pll("vco"), c["lf"].components()
    assert list(parts) == (["r2", "c2"] if order == 1 else ["c1", "r2", "c2", "r3", "c3", "r4", "c4"][:2 * order - 1])
    assert all(v > 0 for v in parts.values()) and "passive network: " + ("R2" if order == 1 else "C1") in p.filter_text
    built = synth(lf=LoopFilter(order=order, **parts)).pll("vco")
    f = np.geomspace(10, 4e4, 40)
    assert built.open_loop(f) == pytest.approx(p.open_loop(f), rel=1e-9)
    assert (built.bandwidth, built.phase_margin) == pytest.approx((5e3, 50), rel=1e-9)
    if order >= 3:                         # the last capacitor is the one the VCO's own input adds to: not a tiny one
        assert parts[f"c{order}"] > 0.1 * parts["c1"]


def test_passive_network_limits():
    from hetsim.blocks.pll import passive_network
    assert passive_network(1, 2.0, 1e-3, []) == pytest.approx({"r2": 2e-3, "c2": 0.5})
    assert passive_network(3, 1e-6, 1e-4, [1e5, 1e5]) is None      # two poles in one place: no ladder of R and C has them
    c = synth(lf=LoopFilter(order=4, bw="5kHz", pole_ratio=1))
    p = c.pll("vco")
    assert c["lf"].components() == {} and p.locked and p.phase_margin == pytest.approx(50, abs=1e-6)
    assert "no passive network" in p.filter_text and "(pole_ratio 1); 0.2 to 0.6 gives a practical one" in p.filter_text
    assert LoopFilter(order=3, bw="5kHz").pole_ratio == 0.3         # the default has one
    # a loop this wide behind a third pole wants less capacitance than a board trace has
    off, _ = load(EXAMPLES / "pll_offset_loop.yaml")
    assert not off.pll("vco").warnings
    off.replace("lf", LoopFilter(order=3, bw="5MHz", phase_margin_deg=70))
    assert any("passive network needs C3" in w and "below 1 pF" in w for w in off.pll("vco").warnings)


# ---------------------------------------------------------------- noise from the filter's resistors and the dividers
def test_loop_filter_resistors_add_noise():
    """4kT Re(Z) at the filter's output, where Z is what the VCO's tuning pin sees with the pump off; the VCO turns
    it into phase like any other voltage there, and the loop takes it out as it does the VCO's own noise."""
    from hetsim.blocks.pll import K_BOLTZMANN, T0_KELVIN
    c = synth()
    p, lf = c.pll("vco"), c["lf"]
    parts = lf.components()
    f = np.array([10.0, 1e3, 1e5, 1e7])
    w = 2j * np.pi * f
    zs = 1 / (w * parts["c1"] + 1 / (parts["r2"] + 1 / (w * parts["c2"])))
    z = 1 / (w * parts["c3"] + 1 / (parts["r3"] + zs))
    assert lf.output_impedance(f) == pytest.approx(z, rel=1e-12)
    assert lf.noise_voltage(f) == pytest.approx(4 * K_BOLTZMANN * T0_KELVIN * z.real, rel=1e-12)
    assert lf.noise_voltage(np.array([10.0]))[0] == pytest.approx(4 * K_BOLTZMANN * T0_KELVIN * (parts["r2"] + parts["r3"]) *
                                                                  (parts["c2"] / (parts["c1"] + parts["c2"] + parts["c3"])) ** 2, rel=0.01)
    assert list(p.noise) == ["reference", "vco", "filter", "total"]
    off = p.offsets
    want = 10 * np.log10(lf.noise_voltage(off) * (p.kv / off) ** 2 / 2) + 20 * np.log10(abs(p.error(off)))
    assert p.noise["filter"] == pytest.approx(want, abs=1e-9)
    assert p.phase_noise(1e4, "filter") == pytest.approx(-101.7, abs=0.2) and "filter" in p.noise_table().splitlines()[0]
    quiet = synth(lf=LoopFilter(order=3, bw="5kHz", phase_margin_deg=50, resistor_noise=False)).pll("vco")
    assert "filter" not in quiet.noise and quiet.open_loop(off) == pytest.approx(p.open_loop(off))
    assert 0.3 < p.phase_noise(1e4) - quiet.phase_noise(1e4) < 0.7 and quiet.integrated_noise()[0] < p.integrated_noise()[0]
    # more pump current means smaller resistors for the same loop: the noise falls 3 dB for each doubling
    more = synth(pd=PhaseDetector(icp_ma=4, leakage_na=10)).pll("vco")
    assert more.phase_noise(1e4, "filter") - p.phase_noise(1e4, "filter") == pytest.approx(-10 * math.log10(4), abs=0.01)
    # a filter with no network has no resistors to count
    assert "filter" not in synth(lf=LoopFilter(order=3, bw="5kHz", pole_ratio=1)).pll("vco").noise


def test_flicker_corners_on_detector_and_divider():
    """Below a corner the floor rises 10 dB a decade: by 1 + corner / offset, through the same loop lowpass."""
    flat = synth(pd=PhaseDetector(icp_ma=1, noise_floor_dbc_hz=-215)).pll("vco")
    pink = synth(pd=PhaseDetector(icp_ma=1, noise_floor_dbc_hz=-215, flicker_corner="10kHz")).pll("vco")
    f = pink.offsets
    rise = 10 * np.log10(1 + 10e3 / f)
    assert pink.noise["detector"] == pytest.approx(flat.noise["detector"] + rise, abs=1e-9)
    assert pink.phase_noise(100, "detector") - flat.phase_noise(100, "detector") == pytest.approx(10 * math.log10(101), abs=0.05)
    assert pink.integrated_noise()[0] > flat.integrated_noise()[0]

    def div(corner):
        c = synth()
        c.replace("ndiv", Divider(n=1107, floor_dbc_hz=-150, flicker_corner=corner))
        c.replace("rdiv", Divider(n=100, floor_dbc_hz=-150))
        return c.pll("vco")
    a, b = div(None), div("1kHz")
    # only one of the two dividers has a corner: the sum of a rising and a flat floor
    want = 10 * np.log10((2 + 1e3 / a.offsets) / 2)
    assert b.noise["divider"] - a.noise["divider"] == pytest.approx(want, abs=1e-9)
    with pytest.raises(ValueError, match="positive frequency"):
        Divider(n=2, floor_dbc_hz=-150, flicker_corner=-1)


def test_divider_noise_floor():
    """A divider's output has a floor of its own. At the detector it is one more input: the loop multiplies it by N
    inside its bandwidth, whichever side it came in on."""
    def loop(fb=None, ref=None, **kw):
        c = synth(**kw)
        c.replace("ndiv", Divider(n=1107, floor_dbc_hz=fb))
        c.replace("rdiv", Divider(n=100, floor_dbc_hz=ref))
        return c.pll("vco")
    assert "divider" not in loop().noise
    a, b, both = loop(fb=-150), loop(ref=-150), loop(fb=-150, ref=-150)
    assert list(a.noise) == ["reference", "divider", "vco", "filter", "total"]
    inside = -150 + 20 * math.log10(1107)
    assert a.phase_noise(100, "divider") == pytest.approx(inside, abs=0.05)
    assert b.phase_noise(100, "divider") == pytest.approx(a.phase_noise(100, "divider"), abs=1e-9)
    assert both.phase_noise(100, "divider") - a.phase_noise(100, "divider") == pytest.approx(10 * math.log10(2), abs=1e-9)
    f = a.offsets
    assert a.noise["divider"] == pytest.approx(inside + 20 * np.log10(abs(a.closed_loop(f))), abs=1e-9)
    assert a.phase_noise(1e6, "divider") < inside - 60 and a.integrated_noise()[0] > loop().integrated_noise()[0]
    # a divider's floor is divided by whatever divides after it
    c = synth()
    c.replace("ndiv", Divider(n=9, floor_dbc_hz=-150))
    c.add("ndiv2", Divider(n=123))
    c.disconnect("ndiv")
    c.connect("ndiv", "ndiv2")
    c.connect("ndiv2", "pd.fb")
    p = c.pll("vco")
    assert p.n == pytest.approx(1107) and p.phase_noise(100, "divider") == pytest.approx(inside - 20 * math.log10(123), abs=0.05)


def test_viewer_knows_the_noise_parameters():
    from hetsim.viewer import ViewerModel, describe
    c = synth(lf=LoopFilter(order=3, bw="5kHz", resistor_noise=False))
    c.replace("ndiv", Divider(n=1107, floor_dbc_hz=-150))
    m = ViewerModel.from_circuit(c)
    g = {x["block"]: {p["path"]: p for p in x["params"]} for x in describe(m.base)}
    assert g["lf"]["resistor_noise"]["kind"] == "bool" and g["lf"]["resistor_noise"]["value"] is False
    assert g["lf"]["pole_ratio"]["value"] == 0.3 and g["lf"]["pole_ratio"]["when"] == {"order": [3, 4]}
    assert g["ndiv"]["floor_dbc_hz"]["enabled"] and g["ndiv"]["floor_dbc_hz"]["value"] == -150
    assert g["ndiv"]["floor_dbc_hz"]["unit"] == "dBc/Hz" and not g["rdiv"]["floor_dbc_hz"]["enabled"]
    assert m.base["blocks"]["lf"]["resistor_noise"] is False and "floor_dbc_hz" not in m.base["blocks"]["rdiv"]
    # the header's phase-noise switch turns both off with the rest
    on = m.simulate({"probe": "vco.out", "solver": "tone", "rbw": 1e3, "params": {"lf": {"resistor_noise": True}}})
    off = m.simulate({"probe": "vco.out", "solver": "tone", "rbw": 1e3, "params": {"lf": {"resistor_noise": True}},
                      "phase_noise": False})
    assert on["has_pn"] and on.get("skirts") and not off.get("skirts")


# ---------------------------------------------------------------- the charge pump's output range
def pumped(n, leakage_na=10, **pump):
    """The synthesiser with its VCO centred on 2.5 V and a charge pump given by `pump`."""
    return synth(n=n, pd=PhaseDetector(icp_ma=1, leakage_na=leakage_na, **pump),
                 vco=VCO(f0="108MHz", kvco="5MHz", v0=2.5, fmin="98MHz", fmax="119MHz", power_dbm=10, name="LO",
                         phase_noise=VCO_PN))


def test_charge_pump_current_against_its_output_voltage():
    pd = PhaseDetector(icp_ma=2, mismatch_pct=4, compliance_v=["0.5", 4.5], headroom_v=0.5)
    assert pd.varies and pd.pump_at(2.5) == pytest.approx((2e-3, 0.04, 1, 1))
    i, m, su, sd = pd.pump_at(4.25)                       # halfway into the top's headroom: the up pump at half
    up, dn = 2e-3 * 1.02 * 0.5, 2e-3 * 0.98
    assert (su, sd) == pytest.approx((0.5, 1)) and i == pytest.approx((up + dn) / 2) and m == pytest.approx((up - dn) / i)
    assert pd.pump_at(0.6)[2:] == pytest.approx((1, 0.2)) and pd.pump_at(5)[2:] == (0, 1) and pd.pump_at(0)[2:] == (1, 0)
    hard = PhaseDetector(compliance_v=[0.5, 4.5])         # no headroom: full current right up to the ends
    assert hard.pump_at(4.49)[2:] == (1, 1) and hard.pump_at(4.5)[2:] == (0, 1)
    table = PhaseDetector(mismatch_pct=[[4.5, 6], [0.5, -6], [2.5, 0]])
    assert table.pump_at(3.5)[1] == pytest.approx(0.03) and table.pump_at(9)[1] == pytest.approx(0.06)
    assert table.pump_at(None)[1] == pytest.approx(0) and table.varies and not PhaseDetector(mismatch_pct=3).varies
    for bad in (dict(compliance_v=[4, 1]), dict(compliance_v=[0, 1], headroom_v=0.6), dict(headroom_v=-1),
                dict(mismatch_pct=[[1, 250]])):
        with pytest.raises(ValueError):
            PhaseDetector(**bad)


def test_loop_near_the_ends_of_the_pumps_range():
    pump = dict(compliance_v=[0.5, 4.5], headroom_v=0.5)
    mid = pumped(1100, **pump).pll("vco")                 # 2.9 V: the pump at full current, as if it had no limits
    plain = pumped(1100).pll("vco")
    assert mid.locked and mid.v_pump == pytest.approx(2.9) and mid.pump_share == (1, 1) and not mid.warnings
    assert (mid.bandwidth, mid.phase_margin) == pytest.approx((plain.bandwidth, plain.phase_margin))
    assert "2.900 V on the pump, which works from 0.5 to 4.5 V" in mid.summary()
    # 4.3 V: the up pump has 40 % of its current; the filter stays as designed for all of it, so the loop narrows
    top = pumped(1170, **pump).pll("vco")
    assert top.locked and top.pump_share == pytest.approx((0.4, 1)) and top.pump[0] == pytest.approx(-0.6 / 0.7)
    assert top.bandwidth < 0.8 * mid.bandwidth and top.phase_margin < mid.phase_margin
    assert "up pump at 40 % of its current" in top.summary()
    assert any("near the top of its range: its up pump has 40 % of its current" in w and "designed for 5 kHz" in w
               for w in top.warnings)
    # past the end of its range it can't hold the loop, and the VCO sits where the pump runs out
    out = pumped(1180, **pump).pll("vco")
    assert not out.locked and "needs 4.500 V from pd's charge pump, and its up pump has no current left" in out.reason
    assert out.freq == pytest.approx(108e6 + 5e6 * 2.0) and out.vtune == pytest.approx(4.5)
    low = pumped(1000, compliance_v=[1, 4.5]).pll("vco")
    assert not low.locked and "needs 0.900 V" in low.reason and "down pump has no current left there: it drives 1 to 4.5 V" in low.reason
    assert low.freq == pytest.approx(100.5e6)
    assert pumped(1180).pll("vco").locked                 # without a range it locks there


def test_mismatch_against_voltage_moves_the_spur_across_the_band():
    """With an on time, mismatch is a charge per cycle: the reference spur follows the mismatch where the pump sits."""
    def spur(n, m):
        return pumped(n, leakage_na=0.001, mismatch_pct=m, on_time_ns=20).pll("vco").spurs()[0][1]
    table = [[0.5, -8], [2.5, 0], [4.5, 8]]
    assert spur(1080, table) < spur(1080, 2) - 20       # at 2.5 V the table has none
    assert spur(1100, table) == pytest.approx(spur(1100, 1.6), abs=0.01)   # at 2.9 V it has 1.6 %
    assert spur(1060, table) == pytest.approx(spur(1060, -1.6), abs=0.01)
    p = pumped(1100, leakage_na=0.001, mismatch_pct=table, on_time_ns=20).pll("vco")
    assert p.pump[0] == pytest.approx(0.016) and "mismatch 1.6 %" in p.summary()


def test_transient_holds_the_pump_inside_its_range():
    """The pump's own node, C1, is what its range limits: the transient models the network to see it."""
    from hetsim.blocks.pll import ladder_state_space
    for order in (1, 2, 3, 4):              # the state-space network is the filter
        c = synth(lf=LoopFilter(order=order, bw="5kHz"))
        lf = c["lf"]
        c.pll("vco")
        a, b, co, do, ci, di = ladder_state_space(order, lf.components())
        f = np.array([100.0, 1e3, 1e4, 1e5])
        h = np.array([co @ np.linalg.solve(2j * np.pi * fi * np.eye(len(b)) - a, b) + do for fi in f])
        assert h == pytest.approx(lf.response(f), rel=1e-9)
    p = pumped(1170, compliance_v=[0.5, 4.5], headroom_v=0.5).pll("vco")
    assert p.network is not None
    seen = []
    p.pump_now = (lambda f: lambda v: (seen.append(v), f(v))[1])(p.pump_now)
    t = p.transient(start="100MHz")
    assert t.locked and max(seen) <= 4.5 + 1e-9 and t.vtune.max() <= 4.5 + 1e-9
    free = pumped(1170).pll("vco").transient(start="100MHz")
    assert free.vtune.max() > 5                             # without a range the pump's node runs far past it
    assert t.freq.max() <= 118e6 + 1 and free.freq.max() > 118.9e6     # ...and so the VCO overshoots less


def test_viewer_edits_the_pumps_range():
    from hetsim.viewer import ViewerModel, describe
    c = pumped(1100, compliance_v=[0.5, 4.5], headroom_v=0.5, mismatch_pct=[[0.5, -5], [4.5, 5]])
    m = ViewerModel.from_circuit(c)
    g = {x["block"]: {p["path"]: p for p in x["params"]} for x in describe(m.base)}["pd"]
    assert (g["compliance_v.0"]["value"], g["compliance_v.1"]["value"], g["headroom_v"]["value"]) == (0.5, 4.5, 0.5)
    assert g["compliance_v.1"]["unit"] == "V" and g["headroom_v"]["when"] == {"mode": ["pfd"]}
    assert "mismatch_pct" not in g                         # a table: edited in the netlist
    out = m.simulate({"probe": "vco.out", "solver": "tone", "params": {"pd": {"compliance_v.1": 3.0}}})
    assert "2.900 V, near the top of its range: its up pump has 20 % of its current" in out["warnings"]
    assert "dead zone" not in out["warnings"]
    assert m.base["blocks"]["pd"]["compliance_v"] == [0.5, 4.5]          # the netlist itself is unchanged


# ---------------------------------------------------------------- losing the feedback on the way in
def if_loop(sensitivity=-10, mode="pfd", **vco):
    """The offset loop with its own filter, a 50 MHz bandpass IF filter 20 MHz wide, and a detector that needs
    `sensitivity` dBm to count edges."""
    from hetsim import Filter
    c, _ = load(EXAMPLES / "pll_offset_loop.yaml")
    c.replace("iff", Filter(response="bandpass", family="butter", order=3, f0="50MHz", bw="20MHz"))
    if mode == "pfd":
        c.replace("pfd", PhaseDetector(icp_ma=5, leakage_na=5, sensitivity_dbm=sensitivity))
    else:
        c.replace("pfd", PhaseDetector(mode="mixer", kd=0.5, sensitivity_dbm=sensitivity))
        c.replace("lf", LoopFilter(order=2, bw="1MHz", phase_margin_deg=60, r1="1k"))
    if vco:
        c.replace("vco", VCO(**{**dict(f0="1.04GHz", kvco="20MHz", fmin="1.01GHz", fmax="1.09GHz", power_dbm=10,
                                       name="LO"), **vco}))
    return c


def test_detector_loses_the_feedback_outside_the_if_filter():
    c = if_loop()
    p = c.pll("vco")
    assert p.sensitivity == -10 and [(b.name, cv, r) for b, cv, r in p.fb_stages] == [("iff", 1.0, -1e9)]
    assert p.fb_level() == pytest.approx(0, abs=0.1)        # 10 dBm, split, through the mixer: about 0 dBm at the detector
    near = p.transient(start="1.045GHz", duration=100e-6)
    assert near.locked and near.dropouts == 0 and not near.lost.any()
    # 70 MHz is 13 dB down the filter's skirt: lost, and the detector drives towards a faster feedback, the wrong way
    far = p.transient(start="1.07GHz", duration=100e-6)
    assert not far.locked and far.dropouts == 1 and far.lost[1:].all() and far.freq[-1] == pytest.approx(1.09e9)
    # 30 MHz is lost too, but there "faster" is the right way: it comes back into the filter and locks
    low = p.transient(start="1.03GHz", duration=100e-6)
    assert low.locked and low.dropouts >= 1 and low.lost[1] and not low.lost[-1]
    # a detector that needs less signal never loses it from there
    deaf = if_loop(sensitivity=-40).pll("vco").transient(start="1.07GHz", duration=100e-6)
    assert deaf.locked and deaf.dropouts == 0
    # without a sensitivity the filter isn't looked at
    plain = load(EXAMPLES / "pll_offset_loop.yaml")[0].pll("vco").transient(start="1.07GHz", duration=100e-6)
    assert plain.lost is None and plain.dropouts == 0
    from hetsim import PLLError
    with pytest.raises(PLLError, match="below its sensitivity of 10 dBm even in lock"):
        if_loop(sensitivity=10).pll("vco").transient(start="1.07GHz")


def test_mixer_detector_without_feedback_drives_nothing():
    p = if_loop(mode="mixer").pll("vco")
    tr = p.transient(start="1.07GHz", duration=20e-6)
    assert tr.lost[1:].all() and np.ptp(tr.vtune) < 1e-9         # the filter holds where it was


def test_offset_loop_whose_vco_crosses_the_offset_turns_round():
    """The detector sees the size of the difference. Below the offset oscillator a difference under 50 MHz still
    reads as too slow, so the loop pulls the VCO up through the offset and on to lock; one over 50 MHz reads as too
    fast, and pulls it down, away from the lock, to the end of its range. 950 MHz is a lock point the loop runs from."""
    c, _ = load(EXAMPLES / "pll_offset_loop.yaml")
    c.replace("vco", VCO(f0="1.04GHz", kvco="20MHz", fmin="0.9GHz", fmax="1.09GHz", power_dbm=10, name="LO"))
    p = c.pll("vco")
    assert p.locked and p.freq == pytest.approx(1.05e9)
    above = p.transient(start="1.01GHz", duration=50e-6)
    through = p.transient(start="0.99GHz", duration=50e-6)
    away = p.transient(start="0.93GHz", duration=50e-6)
    assert above.locked and through.locked and through.freq.min() < 1e9
    assert not away.locked and away.freq[-1] == pytest.approx(0.9e9)


def test_feedback_loss_in_the_viewer_and_the_command_line(capsys, tmp_path):
    from hetsim import to_dict
    from hetsim.cli import main
    from hetsim.viewer import ViewerModel
    from hetsim.viewer.analysis import analyse
    c = if_loop()
    r = analyse(ViewerModel.from_circuit(c), {"kind": "pll", "vco": "vco", "start": "1.07GHz", "duration": "100e-6"})
    assert "not locked after" in r["text"] and "1 spell(s) with the feedback below pfd's sensitivity" in r["text"]
    import yaml
    f = tmp_path / "if.yaml"
    f.write_text(yaml.safe_dump(to_dict(c)))
    assert main(["pll", str(f), "--from", "1.03GHz"]) == 0
    assert "spell(s) with the feedback below pfd's sensitivity" in capsys.readouterr().out


# ---------------------------------------------------------------- the modulator's seed and dither
def test_modulator_period_seed_and_dither():
    # the period found is the pattern's own: 1/4 in a modulus of 1000 is still 1/4 to an unseeded accumulator
    assert len(modulator_sequence(Fraction(1, 4), 3, modulus=1000)[0]) == 8
    assert np.array_equal(modulator_sequence(Fraction(1, 4), 3, modulus=1000)[0], modulator_sequence(Fraction(1, 4), 3)[0])
    # an odd seed in the first accumulator, in a modulus larger than the fraction needs, makes it long
    e, repeats = modulator_sequence(Fraction(1, 4), 3, modulus=1000, seed=1)
    assert repeats and len(e) == 2000 and abs(e.mean()) < 0.01
    assert not modulator_sequence(Fraction(1, 4), 3, modulus=1 << 16, seed=1)[1]       # too long: noise
    assert len(modulator_sequence(Fraction(1, 4), 3, modulus=1000, seed=[0, 1])[0]) == 1000   # one for each stage
    # dither: no pattern at all, the same fraction on average, and the error still bounded
    e, repeats = modulator_sequence(Fraction(1, 4), 3, modulus=1 << 16, dither=True)
    assert not repeats and len(e) == 65536 and abs(e.mean()) < 0.05 and np.ptp(e) < 2 ** 3 + 1
    assert np.array_equal(e, modulator_sequence(Fraction(1, 4), 3, modulus=1 << 16, dither=True)[0])   # every time
    for bad in (dict(seed=4), dict(seed=-1), dict(seed=[0, 0, 0, 1])):
        with pytest.raises(ValueError, match="seed must be"):
            modulator_sequence(Fraction(1, 4), 3, **bad)


def test_seed_and_dither_turn_a_short_patterns_spurs_into_noise():
    def loop(**kw):
        c = frac_synth("1107.25", 3, noise=False)
        c.replace("ndiv", Divider(n="1107.25", sd_order=3, **kw))
        return c.pll("vco")

    def worst(p):
        return max((d for f, d in p.spurs() if f < 0.999 * p.f_pd), default=None)
    plain, seeded, long_, dithered = loop(), loop(modulus=1000, seed=1), loop(modulus=1 << 16, seed=1), \
        loop(modulus=1 << 16, dither=True)
    assert "repeating every 8 cycles" in plain.modulator
    assert "of modulus 1000, seeded 1, repeating every 2000 cycles" in seeded.modulator
    assert worst(seeded) < worst(plain) - 10                       # its lines are weaker and closer together
    assert worst(long_) is None and "modulator" in long_.noise     # too long to be lines: noise
    assert "dithered, not repeating" in dithered.modulator and worst(dithered) is None
    assert dithered.freq == pytest.approx(plain.freq)               # the fraction is exact
    # a dither of one step of 4 is coarse: inside the loop it is white, and far above the shaped noise of a fine one
    coarse = loop(dither=True)
    assert coarse.phase_noise(100, "modulator") > dithered.phase_noise(100, "modulator") + 60
    for bad in (dict(seed=1), dict(dither=True)):
        with pytest.raises(ValueError, match="need a modulator"):
            Divider(n="1107.25", **bad)
    with pytest.raises(ValueError, match="from 0 to 3"):
        Divider(n="1107.25", sd_order=3, seed=4)
    # the netlist keeps them, and the viewers offer them
    from hetsim.viewer import ViewerModel, describe
    c = frac_synth("1107.25", 3)
    c.replace("ndiv", Divider(n="1107.25", sd_order=3, modulus=1000, seed=1, dither=True))
    d = to_dict(c)["blocks"]["ndiv"]
    assert (d["seed"], d["dither"], d["modulus"]) == (1, True, 1000)
    g = {x["block"]: {p["path"]: p for p in x["params"]} for x in describe(ViewerModel.from_circuit(c).base)}["ndiv"]
    assert g["dither"]["kind"] == "bool" and g["seed"]["kind"] == "int" and g["seed"]["value"] == 1


def test_the_optimisers_choice_applied_from_the_viewer():
    from hetsim.viewer import ViewerModel
    from hetsim.viewer.analysis import analyse
    from hetsim.viewer.model import NetlistTextError
    m = ViewerModel.from_file(EXAMPLES / "pll_divider_loop.yaml")
    r = analyse(m, {"kind": "pll_opt", "vco": "vco", "max_peaking": "2"})
    change = r["apply"]
    assert change["label"] == "Apply to lf" and "Apply puts this filter into the netlist" in r["text"]
    assert change["params"] == {"order": 3, "bw": "128kHz", "phase_margin_deg": 75}
    assert "c1" in change["drop"] and "pole_ratio" in change["drop"]
    info = m.edit({k: v for k, v in change.items() if k != "label"})
    assert "lf: {type: loop_filter, order: 3, bw: 128kHz, phase_margin_deg: 75}" in info["text"]
    assert "bandwidth 128 kHz, phase margin 75.0°" in analyse(m, {"kind": "pll", "vco": "vco"})["text"]
    # a filter given by its components gives them up to the design
    m.edit({"op": "set", "block": "lf", "params": {"c1": "1nF", "r2": "1k", "c2": "10nF", "r3": "2k", "c3": "200pF"},
            "drop": ["bw"]})
    m.edit({k: v for k, v in change.items() if k != "label"})
    assert "c1" not in m.base["blocks"]["lf"] and m.base["blocks"]["lf"]["bw"] == "128kHz"
    for bad in ({"block": "nosuch", "params": {"bw": 1}}, {"block": "lf", "params": {"type": "filter"}},
                {"block": "lf", "params": {"order": 9}}):
        with pytest.raises(NetlistTextError):
            m.edit({"op": "set", **bad})
    assert m.base["blocks"]["lf"]["order"] == 3                    # a refused edit leaves the netlist as it was
