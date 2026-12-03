"""Desktop viewer: the Qt window driven in-process (offscreen), and its pure plotting helpers."""
import gc
import math
import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtCore import QEvent, QPointF, QSettings, Qt  # noqa: E402
from PySide6.QtGui import QMouseEvent  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from hetsim.desktop.tracks import auto_layout, interp_track, noise_at, pn_at, rbw_trace, route, step_at  # noqa: E402
from hetsim.viewer import ViewerModel, parse_text  # noqa: E402

VHF = Path(__file__).parent.parent / "examples" / "vhf_single_conversion.yaml"


# ---------------------------------------------------------------- pure helpers
def test_interp_track_matches_the_page():
    f, p, at = interp_track([10, 12, 14, None, 20, 22], [-80, -60, -60, None, -50, -40], 4, smooth=False)
    assert len(f) == 4 * 2 + 1 + 1 + 4 + 1 and f[1] == 10.5 and f[4] == 12
    assert f[9] is None and p[2] == -70 and at[2] == 0.5
    _, ps, _ = interp_track([10, 12, 14], [-80, -60, -60], 4, smooth=True)
    assert ps[4:9] == [-60] * 5                                  # flat stays flat: no overshoot
    assert all(b >= a for a, b in zip(ps[:5], ps[1:5]))         # monotone where the data is


def test_rbw_trace_and_profile():
    tr = rbw_trace(0, 2e6, 2000, [(1e6, -20.0)], 10e3)
    i = int(1e6 / 1e3)
    assert max(tr) == pytest.approx(-20, abs=0.01) and abs(int(tr.argmax()) - i) <= 1
    assert tr[i + 5] == pytest.approx(-20 - 10 * math.log10(2) * (2 * 5e3 / 10e3) ** 2, abs=0.5)   # -3 dB at +-RBW/2
    prof = [[1e3, -80], [1e5, -120]]
    assert pn_at(prof, 1e4) == pytest.approx(-100) and pn_at(prof, 1e6) is None
    assert step_at([{"LO": 100.0}, {"LO": 110.0}], 0.25) == {"LO": 102.5}


def test_rbw_trace_adds_the_noise_floor():
    noise = {"f": [0, 1e6, 2e6], "dbm_hz": [-170, -150, -170]}
    assert noise_at(noise, 0.5e6) == pytest.approx(-160) and noise_at(noise, 5e6) == -170   # held beyond the end
    tr = rbw_trace(0, 2e6, 2000, [], 10e3, noise=noise)
    bn = 10 * math.log10(1.0645 * 10e3)
    assert tr[1000] == pytest.approx(-150 + bn, abs=0.1) and tr[0] == pytest.approx(-170 + bn, abs=0.1)
    tr = rbw_trace(0, 2e6, 2000, [(1e6, -20.0)], 10e3, noise=noise)
    assert max(tr) == pytest.approx(-20, abs=0.01)                 # a tone stands above it

def test_auto_layout_and_route():
    blocks = [{"name": "ant", "ports": ["out"]}, {"name": "mix", "ports": ["rf", "lo", "if"]},
              {"name": "lo", "ports": ["out"]}, {"name": "iff", "ports": ["in", "out"]}]
    pos = auto_layout(blocks, [["ant.out", "mix.rf"], ["lo.out", "mix.lo"], ["mix.if", "iff.in"]])
    assert pos["ant"] == (0, 0) and pos["mix"] == (150, 0) and pos["iff"] == (300, 0)
    assert pos["lo"] == (0, -130)                                 # LO above, one column before its mixer
    pts = route((64, 24, 1, 0), (120, 24, -1, 0))
    assert pts[0] == (64, 24) and pts[-1] == (120, 24)


# ---------------------------------------------------------------- the window
@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def win(app, tmp_path):
    from hetsim.desktop.app import MainWindow
    f = tmp_path / "rx.yaml"
    f.write_text(VHF.read_text())
    m = ViewerModel.from_file(f)
    m.sweep_workers = 1
    w = MainWindow(m, sync=True, settings=_settings(tmp_path))
    w.resize(1400, 900)
    w.show()
    app.processEvents()
    yield w
    _dispose(w, app)


def _settings(tmp_path):
    return QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)   # not the user's own


def _dispose(w, app):
    w.runner.stop()
    w.editor.load(w.model.text, None, False)   # no unsaved-edits prompt on close
    # delete the window here, not whenever the garbage collector runs (which may be in the
    # middle of building the next test's widgets)
    w.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
    w.close()
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    del w
    gc.collect()


def _paint(w):
    """Render the window as if on screen (runs every paintEvent)."""
    return w.grab()


def test_window_simulates_and_draws(win):
    _paint(win)
    assert win.vs.data["tone"] and win.plot.points and len(win.sch.blocks) == 7 and len(win.sch.wires) == 6
    assert win.probe == "ifamp.out" and "N = 21504" in win.status.text()


def test_window_draws_the_noise_floor(win):
    win.noise.setChecked(True)
    noise = win.vs.data["noise"]
    assert noise["f"] and min(noise["dbm_hz"]) < -150 < max(noise["dbm_hz"]) < -140
    _paint(win)                                                    # the dashed floor, per Hz
    win.rbw.setCurrentIndex(win.rbw.count() - 1)
    _paint(win)                                                    # and inside the RBW trace
    win.noise.setChecked(False)
    assert "noise" not in win.vs.data

def test_slider_edit_resimulates(win):
    win.panel.show_block("lna")
    row = win.panel.rows[("lna", "gain_db")]
    before = {t["label"]: t["p"] for t in win.vs.data["tone"]}["LO - RF"]
    row.edit.setText("25")
    row._typed()
    after = {t["label"]: t["p"] for t in win.vs.data["tone"]}["LO - RF"]
    assert after == pytest.approx(before + 10, abs=0.2) and win.sliders_dirty
    assert win.panel.collect()["lna"]["gain_db"] == 25


def test_schematic_edits_and_undo(win):
    win.sch_op({"op": "add", "type": "amplifier", "x": 600, "y": 200})
    assert "amp1" in win.sch.blocks and "amp1:" in win.model.text
    win.sch_op({"op": "connect", "a": "ifamp.out", "b": "amp1.in"})
    assert ["ifamp.out", "amp1.in"] in win.info["schematic"]["wires"]
    win.sch_op({"op": "rename", "block": "amp1", "to": "post"})
    assert "post" in win.sch.blocks and win.panel.rows.get(("post", "gain_db"))
    for _ in range(3):
        win.do_undo()
    assert win.model.text == VHF.read_text() and "amp1" not in win.sch.blocks


def test_dragging_a_block_and_wiring_with_the_mouse(win, app):
    view, vp = win.sch, win.sch.viewport()

    def send(kind, scene_pt, buttons):
        p = QPointF(view.mapFromScene(scene_pt))
        btn = Qt.MouseButton.LeftButton
        e = QMouseEvent(kind, p, view.viewport().mapToGlobal(p), btn if kind != QEvent.Type.MouseMove else Qt.MouseButton.NoButton,
                        buttons, Qt.KeyboardModifier.NoModifier)
        QApplication.sendEvent(vp, e)
        app.processEvents()

    lna = view.blocks["lna"]
    start = lna.scenePos() + QPointF(32, 24)
    send(QEvent.Type.MouseButtonPress, start, Qt.MouseButton.LeftButton)
    for k in range(1, 6):
        send(QEvent.Type.MouseMove, start + QPointF(0, 16 * k), Qt.MouseButton.LeftButton)
    send(QEvent.Type.MouseButtonRelease, start + QPointF(0, 80), Qt.MouseButton.NoButton)
    assert view.pos["lna"] == (300.0, 80.0)                     # auto-placed at (300, 0), dragged 80 down, on the grid
    assert win.info["schematic"]["layout"]["lna"] == {"x": 300, "y": 80} and "lna: {x: 300, y: 80}" in win.model.text

    win.sch_op({"op": "disconnect", "a": "lo.out"})
    a = view.blocks["lo"].ports["out"].scenePos()
    b = view.blocks["mix"].ports["lo"].scenePos()
    send(QEvent.Type.MouseButtonPress, a, Qt.MouseButton.LeftButton)
    for k in range(1, 6):
        send(QEvent.Type.MouseMove, a + (b - a) * (k / 5), Qt.MouseButton.LeftButton)
    send(QEvent.Type.MouseButtonRelease, b, Qt.MouseButton.NoButton)
    assert ["lo.out", "mix.lo"] in win.info["schematic"]["wires"]

    p = view.blocks["ant"].ports["out"].scenePos()   # a click on a port probes it
    send(QEvent.Type.MouseButtonPress, p, Qt.MouseButton.LeftButton)
    send(QEvent.Type.MouseButtonRelease, p, Qt.MouseButton.NoButton)
    assert win.probe == "ant.out" and win.port.currentText() == "ant.out"


def test_editor_reports_errors_and_applies(win):
    text = win.model.text
    win.apply_text(text.replace("type: amplifier, gain_db: 15", "type: amplifier, gane_db: 15"), False)
    assert "gane_db" in win.editor.note.text() and win.editor.code.err_line == 20
    win.apply_text(text.replace("ifamp:", "ifa:").replace("iff, ifamp]", "iff, ifa]"), True)
    assert "ifa" in win.sch.blocks and win.probe == "ifa.out" and "ifa:" in Path(win.info["file"]).read_text()


def test_sweep_controls_rbw_and_phase_noise(win):
    text = win.model.text.replace(
        "lo:    {type: source, name: LO, freq: 110.7MHz, power: 7, harmonics_dbc: [-30, -40]}",
        "lo:    {type: source, tones: [{name: LO, freq: 110.7MHz, power: 7, band: [98.7MHz, 118.7MHz], mode: sweep, "
        "phase_noise: [[10kHz, -90], [1MHz, -135], [10MHz, -145]]}]}")
    win.apply_text(text, False)
    win.set_probe("mix.if")
    assert win.vs.data["sweep"]["products"] and not win.swbar.isHidden()
    win.set_sw_out((5e6, 15e6))
    win.sweep_pts = 11
    win.simulate()
    lo_rf = {p["label"]: p for p in win.vs.data["sweep"]["products"]}["LO - RF"]
    assert [round(f) for f in lo_rf["f"]] == [round(5e6 + 1e6 * k) for k in range(11)]
    win.sw_interp.setCurrentIndex(5)                 # smooth x16
    win.set_sw_sel("LO - RF")
    _paint(win)
    assert any(p["kind"] == "sweep" and not float(p["at"]).is_integer() for p in win.plot.points)
    win.solver_group.actions()[2].trigger()          # tone solver
    win.rbw.setCurrentText("10 kHz")
    assert win.vs.data["skirts"] and win.vs.data["has_pn"] and win.pn_act.isVisible()
    _paint(win)
    win.pn.setChecked(False)
    assert win.vs.data["skirts"] == []


def test_phase_noise_table_and_limits(win):
    win.panel.show_block("lo")
    row = win.panel.rows[("lo", "tones.0.phase_noise")]
    row.en.setChecked(True)
    assert win.panel.collect()["lo"]["tones.0.phase_noise"][0] == [1e3, -80.0]
    win.panel.limitsRequested.emit("pre", "f1", [80e6, 95e6])
    assert "f1: [80MHz, 95MHz]" in win.model.text
    win.panel.show_block("pre")
    assert win.panel.rows[("pre", "f1")].p["limits"] == [80e6, 95e6]


# ---------------------------------------------------------------- without a netlist
@pytest.fixture
def bare(app, tmp_path):
    from hetsim.desktop.app import MainWindow
    w = MainWindow(None, sync=True, settings=_settings(tmp_path), workers=1)
    w.show()
    app.processEvents()
    yield w
    if w.model is not None:
        _dispose(w, app)
    else:
        w.runner.stop()
        w.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        w.close()
        app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        del w
        gc.collect()


def test_opens_on_the_start_page(bare):
    assert bare.pages.currentWidget() is bare.start and bare.model is None
    assert bare.view_bar.isHidden() and not bare.save_act.isEnabled() and not bare.recent_menu.isEnabled()
    assert bare.start.examples is not None and bare.start.examples.count() >= 3      # source checkout
    assert bare.start.recent.isHidden()
    _paint(bare)


def test_new_circuit_then_save_as_and_reopen(bare, tmp_path, monkeypatch):
    bare.new_circuit()
    assert bare.pages.currentIndex() == 1 and set(bare.sch.blocks) == {"src1", "load1"}
    assert bare.vs.data["tone"] and bare.probe == "src1.out" and "not saved" in bare.windowTitle()
    bare.sch_op({"op": "add", "type": "amplifier", "x": 120, "y": 100})
    from PySide6.QtWidgets import QFileDialog
    target = tmp_path / "mine.yaml"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(target), ""))
    bare.save()                                           # no file yet: Save goes to Save As
    assert "amp1:" in target.read_text() and "mine.yaml" in bare.windowTitle() and bare.editor.can_save
    assert bare._recent() == [str(target.resolve())] and bare.recent_menu.isEnabled()
    bare.close_model()
    assert bare.pages.currentWidget() is bare.start and bare.start.recent.count() == 1
    bare.start.openPath.emit(str(target))                 # reopen from the recent list
    assert "amp1" in bare.sch.blocks and bare.model.source_path == target


def test_open_errors_keep_the_window(bare, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox
    shown = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: shown.append(a[2]))
    bad = tmp_path / "bad.yaml"
    bad.write_text("blocks: {x: {type: nosuch}}\n")
    bare.open_path(str(bad))
    assert shown and "nosuch" in shown[0] and bare.pages.currentWidget() is bare.start
    bare.open_path(str(VHF))
    assert bare.pages.currentIndex() == 1 and len(bare.sch.blocks) == 7


def test_panel_shows_the_selected_block(win, app):
    panel = win.panel
    assert panel.current == "ant" and {b for b, _ in panel.rows} == {"ant"}           # one block at a time
    assert set(panel.collect()) == {"ant", "pre", "lna", "lo", "mix", "iff", "ifamp"}   # values for all of them
    win.sch.scene_.clearSelection()                                                    # a click on mix
    win.sch.blocks["mix"].setSelected(True)
    app.processEvents()
    assert panel.current == "mix" and ("mix", "iip3_dbm") in panel.rows and panel.pick.currentData() == "mix"
    panel._picked("iff")                                                               # pick from the menu
    assert win.sch.blocks["iff"].isSelected() and not win.sch.blocks["mix"].isSelected()
    win.sch_op({"op": "move", "layout": {}})                                           # edits keep it shown
    win.sch_op({"op": "rename", "block": "iff", "to": "ifbpf"})
    assert panel.current == "ifbpf" and win.sch.blocks["ifbpf"].isSelected()
    win.sch_op({"op": "delete", "block": "ifbpf"})
    assert panel.current == "ant"                                                      # gone: the first block


def test_schematic_shows_critical_values(win):
    from hetsim.desktop.schematic import details
    g = win.info["groups"]
    by = {b["name"]: b for b in win.info["schematic"]["blocks"]}
    assert details(by["lna"], g) == ["15 dB", "OIP3 30 dBm · P1 18 dBm"]
    assert details(by["mix"], g) == ["CL 6 dB · LO 7 dBm", "IIP3 15 dBm"]
    assert details(by["pre"], g) == ["BP 88–108 MHz", "butter 3 · IL 1.5 dB"]
    assert details(by["ant"], g) == ["RF 100 MHz · -80 dBm", "B1 100.4 MHz · -30 dBm", "+2 more tones"]
    win.panel.show_block("lna")
    row = win.panel.rows[("lna", "gain_db")]
    row.edit.setText("21")
    row._typed()
    assert details(by["lna"], win.info["groups"])[0] == "21 dB"                        # follows the sliders


def test_animated_sweep_and_xy_plot(monkeypatch, app, tmp_path):
    monkeypatch.setattr("hetsim.viewer.model.SWEEP_BUDGET_S", 1e6)   # all the steps, however busy the machine
    from hetsim.desktop.app import MainWindow
    from hetsim.desktop.schematic import details
    from test_viewer import _xy_model
    w = MainWindow(_xy_model(tmp_path), sync=True, settings=_settings(tmp_path))
    w.resize(1400, 900)
    w.show()
    app.processEvents()
    try:
        assert not w.xy_tabs.isHidden() and w.xy_tabs.tabText(0) == "xy1"
        _paint(w)
        view = w.xy_tabs.widget(0)
        assert len(view.pts) == 81
        det = next(b for b in w.info["schematic"]["blocks"] if b["name"] == "det1")
        assert details(det, w.info["groups"], w.sch.readings) == ["peak · log · 10.6–10.8 MHz", "-43.1 dBm"]
        assert {p.ref: p.control for p in w.sch.blocks["lo"].ports.values()} == {"lo.out": False, "lo.sweep": True}
        assert sum(wi.control for wi in w.sch.wires) == 2                  # the two X/Y wires, dashed
        sweep_before = w.vs.data["sweep"]
        w._tick()
        w._tick()                                                          # two frames
        assert w.frame == 1 and "step 2/81: LO 108.75 MHz" in w.frame_label.text()
        assert w.vs.data["sweep"] is sweep_before                          # frames keep the sweep
        w.frame_slider.setValue(48)                                        # scrub to LO = 111.1 MHz
        assert w.frame == 48 and w.sch.readings["det1"]["dbm"] == pytest.approx(-3.0, abs=0.1)
        _paint(w)                                                          # cursor on the X/Y, marks on tracks
        w.stop_animation()
        assert w.frame is None and w.sch.readings["det1"]["dbm"] == pytest.approx(-43.06, abs=0.05)
        w.panel.show_block("det1")
        row = w.panel.rows[("det1", "scale")]
        row.edit.setCurrentText("linear")                                  # switch the detector to linear
        assert w.sch.readings["det1"]["unit"] == "V"
        assert details(det, w.info["groups"], w.sch.readings) == ["peak · linear · 10.6–10.8 MHz", "2.224 mV"]
        _paint(w)                                                          # the X/Y in volts
        assert w.xy_tabs.widget(0).record()["y_unit"] == "V"
    finally:
        _dispose(w, app)


def test_analysis_dialog(win, app):
    from hetsim.desktop.analysis import AnalysisDialog
    d = AnalysisDialog(win.model, win.panel.collect(), win)
    d.source.setCurrentText("ant")
    d.tone.setCurrentText("RF")
    d.port.setCurrentText("ifamp.out")
    d.run_noise()
    assert "noise figure" in d.out.toPlainText() and "LO - RF" in d.out.toPlainText()
    d.band.setText("1GHz:2GHz")
    d.run_noise()
    assert "no product" in d.out.toPlainText()
    d.band.setText("nonsense")
    d.run_noise()
    assert "low:high" in d.out.toPlainText() and d.plot.chart is None
    d.run_wires()
    assert "ant.out" in d.out.toPlainText()
    d.band.setText("10.6MHz:10.8MHz")
    d.run_noise()
    assert d.plot.chart["id"] == "nf" and d.pick.count() == 2
    d.pick.setCurrentIndex(1)
    assert d.plot.chart["id"] == "gain"
    d.grab()                                                       # paints with a chart in place
    d.look.setCurrentText("lna.in")
    d.range.setText("88MHz:108MHz")
    d.run_match()
    assert d.plot.chart["id"] == "vswr" and len(d.plot.chart["series"]) == 2
    d.grab()
    d.bw.setText("200kHz")
    d.run_budget()
    assert "cum NF" in d.out.toPlainText() and "lna" in d.out.toPlainText() and d.plot.chart is None
    d.vary.setCurrentText("lna.gain_db")
    d.v_from.setText("5")
    d.v_to.setText("25")
    d.v_points.setValue(5)
    d.run_vary()
    assert d.plot.chart is not None and len(d.plot.chart["x"]) == 5
    d.grab()
    win.model.sweep_workers = 1
    d.run_tolerance()
    assert "no tolerances" in d.out.toPlainText()     # the VHF netlist has none
    d.close()
    win.open_analysis()
    assert win.analysis.isVisible() and win.analysis.source.count() == 2
    win.analysis.close()


# ---------------------------------------------------------------- phase-locked loops
SYNTH = Path(__file__).parent.parent / "examples" / "pll_synthesiser.yaml"


def test_feedback_layout_and_route():
    blocks = [{"name": "ref", "ports": ["out", "sweep"]}, {"name": "pd", "ports": ["ref", "fb", "out"]},
              {"name": "lf", "ports": ["in", "out"]}, {"name": "vco", "ports": ["tune", "out"]},
              {"name": "spl", "ports": ["sum", "a", "b"]}, {"name": "div", "ports": ["in", "out"]},
              {"name": "load", "ports": ["in"]}]
    wires = [["ref.out", "pd.ref"], ["pd.out", "lf.in"], ["lf.out", "vco.tune"], ["vco.out", "spl.sum"],
             ["spl.a", "load.in"], ["spl.b", "div.in"], ["div.out", "pd.fb"]]
    pos = auto_layout(blocks, wires)
    assert [pos[n][0] for n in ("ref", "pd", "lf", "vco", "spl", "load")] == [0, 150, 300, 450, 600, 750]   # the loop, in order
    assert pos["div"] == (300, 130)                              # the feedback divider under it, after the detector
    # as a receiver's LO, the loop sits above, the mixer after its last block, and the divider above the loop
    rx = [{"name": "ant", "ports": ["out", "sweep"]}, {"name": "mix", "ports": ["rf", "lo", "if"]}]
    pos = auto_layout([b for b in blocks if b["name"] != "load"] + rx,
                      [w for w in wires if "load" not in w[1]] + [["spl.a", "mix.lo"], ["ant.out", "mix.rf"]])
    assert pos["spl"] == (600, -130) and pos["mix"] == (750, 0) and pos["ant"] == (0, 0)
    assert pos["div"] == (300, -260)
    # an output feeding an input to its left goes round by the gap between the rows, not back through the blocks
    pts = route((664, 32, 1, 0), (300, 154, -1, 0))
    assert pts[1] == (676, 32) and pts[2][0] == 676 and pts[3][0] == 288 and pts[2][1] == pts[3][1]
    assert 32 + 24 < pts[2][1] < 154 - 24


def test_pll_blocks_in_the_schematic(app):
    from hetsim.desktop.schematic import details, symbol
    m = ViewerModel.from_file(SYNTH)
    info = m.info()
    by = {b["name"]: b for b in info["schematic"]["blocks"]}
    g = info["groups"]
    assert details(by["vco"], g) == ["f0 108 MHz · 5 MHz/V", "96–122 MHz · 10 dBm"]
    assert details(by["pfd"], g) == ["pump 1 mA", "leak 2 nA · floor -218 dBc/Hz"]
    assert details(by["lf"], g) == ["order 3", "5 kHz · margin 50 °"]
    assert details(by["ndiv"], g) == ["÷ 1107", "0 dBm"]
    assert symbol("divider", 1107)[2] == "÷ 1107" and symbol("multiplier", 2)[2] == "× 2"
    assert symbol("phase_detector", "pfd")[2] == "PFD" and symbol("phase_detector", "mixer")[2] == "φ ×"
    for kind in ("vco", "loop_filter", "comb"):
        assert symbol(kind)[2] is None and not symbol(kind)[1].isEmpty()       # drawn, not lettered


def test_reflection_choice_and_phase_menu(app, tmp_path):
    from hetsim.desktop.app import MainWindow
    f = tmp_path / "pad.yaml"
    f.write_text((VHF.parent / "vhf_reactive_pad.yaml").read_text())
    m = ViewerModel.from_file(f)
    m.sweep_workers = 1
    w = MainWindow(m, sync=True, settings=_settings(tmp_path))
    w.show()
    app.processEvents()
    try:
        w._solver_changed("tone")
        assert [w.phase.itemText(i) for i in range(w.phase.count())] == ["coherent", "power"]
        assert w.phase.currentText() == "coherent" and w.status.text().startswith("tone solver")
        w.panel.show_block("iff")
        row = w.panel.rows[("iff", "reflection")]
        assert row.edit.currentText() == "reactive" and not w.panel.rows[("iff", "vswr")].isVisible()
        row.edit.setCurrentText("vswr")                            # the number shows, off until ticked
        assert w.panel.rows[("iff", "vswr")].isVisible() and w.sliders_dirty
        w.phase.setCurrentText("power")
        assert w.status.text().startswith("power solver (estimate)")
        w.pull_sliders()                                           # both go into the netlist text
        d = parse_text(w.editor.code.toPlainText())
        assert d["settings"] == {"coherent": False} and "vswr" not in d["blocks"]["iff"]
        assert d["blocks"]["img"]["vswr"] == "reactive"
        w.grab()                                                   # the toolbar and rows paint
    finally:
        _dispose(w, app)

def test_pll_window_and_analysis_dialog(app, tmp_path):
    from hetsim.desktop.analysis import AnalysisDialog
    from hetsim.desktop.app import MainWindow
    m = ViewerModel.from_file(SYNTH)
    m.sweep_workers = 1
    w = MainWindow(m, sync=True, settings=_settings(tmp_path))
    w.resize(1400, 900)
    w.show()
    app.processEvents()
    try:
        w.grab()                                                   # the loop's symbols and feedback wires paint
        assert "locked at 110.7 MHz" in w.msgs.text()              # the loop's line under the plots
        d = AnalysisDialog(w.model, w.panel.collect(), w, on_apply=w.sch_op)
        assert d.vco.count() == 1 and d.vco.currentText() == "vco"
        d.start.setText("98.7MHz")
        d.run_pll()
        assert "locked at 110.7 MHz" in d.out.toPlainText() and d.pick.count() == 6
        assert d.plot.chart["id"] == "lock"
        d.grab()
        d.pick.setCurrentIndex(5)
        assert d.plot.chart["id"] == "pn" and d.plot.chart["x_log"]
        d.grab()                                                   # the logarithmic axis paints
        d.max_spur.setText("-80")
        d.run_pll_opt()                                            # a loop filter chosen within the limits typed
        assert "reference spur below -80 dBc" in d.out.toPlainText() and "chosen" in d.out.toPlainText()
        assert d.plot.chart["id"] == "rms" and d.pick.count() == 3
        assert d.apply_btn.isVisibleTo(d) and d.apply_btn.text() == "Apply to lf"
        before = w.model.text
        d.apply_btn.click()                                        # the choice goes into the netlist, undoably
        lf = w.model.base["blocks"]["lf"]
        assert w.model.text != before and "Applied to lf" in d.out.toPlainText() and not d.apply_btn.isVisibleTo(d)
        assert str(lf["bw"]).endswith("Hz") and "phase_margin_deg" in lf
        w.do_undo()
        assert w.model.text == before
        d.max_spur.setText("-250")                                 # a spur no loop filter here gets below
        d.run_pll_opt()
        assert "keeps vco locked within the limits" in d.out.toPlainText() and not d.apply_btn.isVisibleTo(d)
        d.close()
    finally:
        _dispose(w, app)


def test_flipped_ports_and_routes():
    from hetsim.desktop.tracks import port_layout
    assert port_layout(["in", "out"]) == {"in": (0.0, 24.0, -1, 0), "out": (64.0, 24.0, 1, 0)}
    assert port_layout(["in", "out"], flip=True) == {"in": (64.0, 24.0, 1, 0), "out": (0.0, 24.0, -1, 0)}
    flipped = port_layout(["rf", "lo", "if"], flip=True)
    assert flipped["rf"][0] == 64 and flipped["if"][0] == 0 and flipped["lo"] == (32.0, 0.0, 0, -1)   # the LO stays on top
    # two ports facing right (an output into a flipped block's input): out past both, then back in
    pts = route((664, 32, 1, 0), (584, 154, 1, 0))
    assert [p[0] for p in pts] == [664, 676, 676, 676, 596, 584]
    # and two facing left (a flipped block's output into an input on its left)
    pts = route((520, 154, -1, 0), (300, 32, -1, 0))
    assert [p[0] for p in pts] == [520, 508, 288, 288, 288, 300]


def test_flip_in_the_window(app, tmp_path):
    from hetsim.desktop.app import MainWindow
    f = tmp_path / "synth.yaml"
    f.write_text(SYNTH.read_text())
    m = ViewerModel.from_file(f)
    m.sweep_workers = 1
    w = MainWindow(m, sync=True, settings=_settings(tmp_path))
    w.resize(1400, 900)
    w.show()
    app.processEvents()
    try:
        ndiv, lf = w.sch.blocks["ndiv"], w.sch.blocks["lf"]
        assert ndiv.flip and ndiv.layout["in"][0] == 64 and ndiv.layout["out"][0] == 0     # as the netlist draws it
        assert not lf.flip and lf.ports["out"].output and not lf.ports["in"].output         # arrowhead out, ring in
        assert "output" in lf.ports["out"].toolTip() and "input" in lf.ports["in"].toolTip()
        w.sch.select_block("lf")
        w.sch.flip_selected()
        app.processEvents()
        assert w.sch.blocks["lf"].flip and w.model.base["layout"]["lf"]["flip"] is True
        assert w.sch.blocks["lf"].isSelected() and w.undo_btn.isEnabled()
        w.grab()                                                   # a mirrored symbol paints
        w.sch.flip_selected()
        app.processEvents()
        assert not w.sch.blocks["lf"].flip and "flip" not in w.model.base["layout"]["lf"]
    finally:
        _dispose(w, app)


def test_palette_and_family_colours(app, tmp_path):
    from hetsim.desktop import theme
    from hetsim.desktop.app import MainWindow
    from hetsim.desktop.palette import block_pixmap
    from hetsim.viewer.model import ADD_DEFAULTS
    assert theme.family("mixer").name() in ("#f47230", "#e76624") and theme.family("nothing") == theme.family("passive")
    assert theme.tint(theme.family("mixer")).lightness() != theme.family("mixer").lightness()    # a tint, not the hue
    f = tmp_path / "rx.yaml"
    f.write_text(VHF.read_text())
    m = ViewerModel.from_file(f)
    m.sweep_workers = 1
    w = MainWindow(m, sync=True, settings=_settings(tmp_path))
    w.resize(1400, 900)
    w.show()
    app.processEvents()
    try:
        assert w.pal_btn.isChecked() and w.palette.isVisible()
        assert sorted(w.palette.tiles) == sorted(ADD_DEFAULTS)           # every block type has a tile
        assert w.palette.tiles["vco"].family == "oscillator" and w.palette.tiles["comb"].family == "frequency"
        assert not block_pixmap("vco", "oscillator").toImage().allGray()  # painted in its family's colour
        assert w.sch.blocks["lna"].b["family"] == "amplifier"
        w.grab()
        n = len(w.sch.blocks)
        w.palette.tiles["divider"].click()                                # a click adds one at the centre
        app.processEvents()
        assert len(w.sch.blocks) == n + 1 and "div1" in w.sch.blocks and w.sch.blocks["div1"].isSelected()
        w.sch.add_block_at("comb", QPointF(400, -200))                    # a drop places one where it lands
        app.processEvents()
        assert w.model.base["layout"]["comb1"] == {"x": 360, "y": -220}   # centred on the drop, on the grid
        w.pal_btn.click()
        assert not w.palette.isVisible()
        w.pal_btn.click()
        assert w.palette.isVisible()
    finally:
        _dispose(w, app)


def test_panels_dock_float_and_come_back(app, tmp_path):
    """Every panel is a dock: it can float as its own window, share a place as a tab, be closed and reopened,
    and the arrangement is kept for the next window."""
    from hetsim.desktop.app import MainWindow

    def window():
        m = ViewerModel.from_file(VHF)
        m.sweep_workers = 1
        w = MainWindow(m, sync=True, settings=_settings(tmp_path))
        w.resize(1400, 900)
        w.show()
        app.processEvents()
        return w

    w = window()
    try:
        assert set(w.docks) == {"params", "netlist", "blocks", "schematic", "spectrum", "xy", "waveform", "messages"}
        assert not w.pages.isVisible()                                   # the panels have the whole window
        shown = {k for k, d in w.docks.items() if d.isVisible()}
        assert shown == {"params", "blocks", "schematic", "spectrum", "waveform", "messages"}   # no X/Y plot in this circuit
        assert [a.text() for a in w.view_menu.actions() if a.text()][-1] == "&Reset panel layout"
        # the toolbar's buttons and the panels follow each other
        w.ed_btn.click()
        assert w.docks["netlist"].isVisible() and w.editor.isVisible()
        assert w.tabifiedDockWidgets(w.docks["params"]) == [w.docks["netlist"]]     # a tab behind the parameters
        w.docks["netlist"].toggleViewAction().trigger()                  # closed from the View menu
        assert not w.docks["netlist"].isVisible() and not w.ed_btn.isChecked()
        w.sch_btn.click()
        assert not w.docks["schematic"].isVisible()
        w.sch_btn.click()
        assert w.docks["schematic"].isVisible()
        # float the spectrum: it is a window of its own and still follows the sliders
        w.docks["spectrum"].setFloating(True)
        app.processEvents()
        assert w.docks["spectrum"].isFloating() and w.docks["spectrum"].isWindow() and w.plot.isVisible()
        w.panel.show_block("lna")
        row = w.panel.rows[("lna", "gain_db")]
        row.edit.setText("21")
        row._typed()
        assert w.plot.isVisible() and "LO - RF" in [t["label"] for t in w.vs.data["tone"]]
        w.docks["spectrum"].grab()
        w.tabifyDockWidget(w.docks["schematic"], w.docks["waveform"])    # and stack the waveform on the schematic
        w.close()
        app.processEvents()
    finally:
        _dispose(w, app)
    w = window()
    try:        # the next window opens the way the last one was left
        assert w.docks["spectrum"].isFloating()
        assert w.tabifiedDockWidgets(w.docks["schematic"]) == [w.docks["waveform"]]
        w.reset_layout()
        app.processEvents()
        assert not w.docks["spectrum"].isFloating() and w.tabifiedDockWidgets(w.docks["schematic"]) == []
        assert not w.docks["netlist"].isVisible() and not w.ed_btn.isChecked()
        # back to the start page and in again: the panels step aside and return as they were
        w.docks["messages"].close()
        w.close_model()
        assert w.pages.isVisible() and not any(d.isVisible() for d in w.docks.values())
        w.new_circuit()
        app.processEvents()
        assert not w.pages.isVisible() and w.docks["spectrum"].isVisible() and not w.docks["messages"].isVisible()
    finally:
        _dispose(w, app)
