"""The DC-3 GHz analyser example (examples/sa_dc3g): its netlists load, and the figures README.md quotes hold."""
import sys
from pathlib import Path

import numpy as np
import pytest

from hetsim import load
from hetsim.budget import receiver_budget

DIR = Path(__file__).parent.parent / "examples" / "sa_dc3g"


def _tuned(name, F=1e9):
    c, st = load(DIR / name)
    c["lo1"].set(0, freq=5.8e9 - F)
    c["ant"].set(0, freq=F + 5e6)
    return c, st


@pytest.mark.parametrize("name, gain", [("sa_dc3g.yaml", 4.85), ("sa_dc3g_improved.yaml", 24.27)])
def test_line_up(name, gain):
    c, st = _tuned(name)
    s = c.simulate(st)["adc.out"]
    assert s.power("LO1 + RF - LO2") - (-30) == pytest.approx(gain, abs=0.05)
    assert s.get("LO1 + RF - LO2").freq == pytest.approx(5e6)


def test_budget_specified_is_adc_limited():
    c, st = _tuned("sa_dc3g.yaml")
    b = receiver_budget(c, "ant", "RF", "adc.out", bw=1e3, offset=1e6, settings=st)
    assert b.nf_db == pytest.approx(33.5, abs=0.3)
    assert b.iip3_dbm == pytest.approx(23.3, abs=0.2)
    assert b.rejection_db < 1          # no anti-alias filter: an input 30 MHz away aliases in at full level


def test_budget_improved():
    c, st = _tuned("sa_dc3g_improved.yaml")
    b = receiver_budget(c, "ant", "RF", "adc.out", bw=1e3, offset=1e6, settings=st)
    assert b.nf_db == pytest.approx(14.7, abs=0.3)
    assert b.ip1db_dbm == pytest.approx(-14.3, abs=0.2)
    # the worst remaining m x 1 response is the first-mixer image at 2*IF1 - F, limited by the LPF's re-entry
    assert b.rejection_at == pytest.approx(10.605e9, rel=1e-3)
    assert 15 < b.rejection_db < 21


def test_iq_image_from_adl5380_imbalance():
    c, st = load(DIR / "sa_dc3g_improved.yaml")
    assert c["dem"].image_rejection_db() == pytest.approx(38.2, abs=0.2)


# ---------------------------------------------------------------- design options (explore_sa_dc3g.py)
def _explore():
    import importlib
    if str(DIR) not in sys.path:
        sys.path.insert(0, str(DIR))
    return importlib.import_module("explore_sa_dc3g")


def test_printed_lowpass_passband_and_reentry():
    e = _explore()
    f = np.array([3e9, 4.8e9, 8.6e9, 12.2e9])
    s21, _, length = e.stepped_impedance(f, 3.45e9)
    il = -20 * np.log10(np.abs(s21))
    assert il[0] < 1.0 and il[1] > 35 and il[2] > 50
    assert il[3] < 20               # the high-Z lines near half a wavelength: passband comes back
    assert 0.03 < length < 0.06


def test_lna_and_attenuator_move_the_window():
    e = _explore()
    off = e.budget(e.variant(lpf="lfcg", att=0, lna="bypass"))
    on = e.budget(e.variant(lpf="lfcg", att=0, lna="on"))
    pad = e.budget(e.variant(lpf="lfcg", att=20, lna="bypass"))
    assert on["danl"] < off["danl"] - 12
    assert abs((pad["ip1"] - pad["danl"]) - (off["ip1"] - off["danl"])) < 0.3   # same window, moved
    assert abs(pad["danl"] - off["danl"] - 20) < 0.3


def test_baseband_gain_placement():
    e = _explore()
    kw = dict(lpf="lfcg", att=0, lna="on", ifamp=None)
    before = e.budget(e.variant(bb=("vga", 16, "before"), **kw), offset=30e6)
    after = e.budget(e.variant(bb=("vga", 16, "after"), **kw), offset=30e6)
    split = e.budget(e.variant(bb=("vga", 16, "split"), **kw), offset=30e6)
    assert after["nf"] > before["nf"] + 4          # VGA noise folds without the AAF after it
    assert split["nf"] < before["nf"] + 0.5
    assert split["ip1_blk"] > before["ip1_blk"] + 15


# ---------------------------------------------------------------- recommended line-up (recommend_sa_dc3g.py)
def test_recommended_lineup():
    _explore()
    import importlib
    r = importlib.import_module("recommend_sa_dc3g")
    on, byp = r.budget(r.state(0, "on")), r.budget(r.state(0, "bypass"))
    assert on["nf"] == pytest.approx(7.2, abs=0.3) and on["iip3"] == pytest.approx(5.0, abs=0.5)
    assert byp["ip1"] - on["ip1"] > 18
    blk = r.budget(r.state(0, "on"), offset=30e6)
    assert blk["ip1_blk"] > on["ip1"] + 20          # roofing filter keeps out-of-capture blockers off the driver


def test_dual_if_moves_spurs_not_the_wanted():
    _explore()
    import importlib
    r = importlib.import_module("recommend_sa_dc3g")
    (a, _), (b, _) = r.dual_if(1e9, 1e9 + 4e6, 1)
    assert a == pytest.approx(b, abs=1e3)
    (a, _), (b, _) = r.dual_if(2.95e9, 2 * r.IF1 - 3 * 2.95e9 - 4e6, -3)
    assert abs(b - a) == pytest.approx(20e6, abs=1e3)
