"""The DC-3 GHz analyser example (examples/sa_dc3g): its netlists load, and the figures README.md quotes hold."""
from pathlib import Path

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
