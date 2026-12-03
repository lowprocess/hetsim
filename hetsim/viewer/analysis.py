"""Noise, match, budget and phase-locked loops for both viewers: text tables and chart data as plain JSON.

A chart is {id, title, x, x_label, x_unit, y_unit, series: [{name, y}]}, with one y unit per chart:
measures on different scales become separate charts, which the viewers show one at a time. With
x_log, x is drawn on a logarithmic axis (offsets and loop frequencies, in Hz).
"""
from __future__ import annotations

import math

import numpy as np

from ..budget import METRICS, budget_sweep, receiver_budget
from ..netlist import from_dict
from ..smallsignal import match_sweep, mismatch_report, noise_figure
from ..tolerance import monte_carlo, tolerances_of
from ..units import parse_freq
from .model import describe


def _clean(ys) -> list:
    """Floats for JSON; a value with no number becomes a gap in the line."""
    return [float(y) if y is not None and math.isfinite(y) else None for y in ys]


def _band(text):
    """'low:high', or nothing, to a pair of frequencies."""
    text = (text or "").strip()
    if not text:
        return None
    parts = text.split(":")
    if len(parts) != 2:
        raise ValueError(f"a band is written low:high, e.g. 10.6MHz:10.8MHz, not {text!r}")
    lo, hi = parse_freq(parts[0]), parse_freq(parts[1])
    if not 0 < lo < hi:
        raise ValueError(f"band {text!r}: need 0 < low < high")
    return lo, hi


def options(model) -> dict:
    """What the analysis controls offer for the current circuit."""
    c, _ = from_dict(model.base, model.base_dir)
    sources = {n: [t.name for t in b.specs if t.mode != "wideband"] for n, b in c.blocks.items() if b.kind == "source"}
    ports = [f"{n}.{p}" for n, b in c.blocks.items() for p in b.ports if p not in b.controls]
    outputs = [f"{n}.{p}" for n, b in c.blocks.items() if b.kind != "source" for p in b.ports if p not in b.controls]
    vary = []
    for g in describe(model.base):
        for p in g["params"]:
            if p["kind"] in ("number", "level") and (not p["optional"] or p["enabled"]) and not p["path"].endswith("phase"):
                vary.append({"path": f"{g['block']}.{p['path']}", "value": p["value"], "min": p["min"], "max": p["max"]})
    return {"sources": sources, "ports": ports, "outputs": outputs, "vary": vary, "tolerances": tolerances_of(c),
            "correlations": len(c.correlations),
            "vcos": [n for n, b in c.blocks.items() if b.kind == "vco"],
            "metrics": [{"id": k, "label": v[0], "unit": v[1]} for k, v in METRICS.items()]}


def analyse(model, req: dict) -> dict:
    """req: kind (noise | wires | match | budget | vary | tolerance | pll | pll_opt), params (slider edits), and what the kind needs.
    Returns {text, charts}; {error} for anything the circuit or the request can't answer."""
    try:
        return _run(model, req)
    except (ValueError, KeyError, TypeError) as e:
        return {"error": str(e.args[0]) if e.args else str(e)}


def _run(model, req: dict) -> dict:
    c, st = from_dict(model.netlist(req.get("params") or {}), model.base_dir)
    kind = req.get("kind")
    source, tone, port = req.get("source") or None, req.get("tone") or None, req.get("port") or None
    if kind == "noise":
        r = noise_figure(c, source, port, _band(req.get("band")), tone if tone is not None else 0, st)
        charts = []
        if len(r.freqs_out) > 1:
            x = r.freqs_out.tolist()
            charts = [_chart("nf", "Noise figure across the band", x, "Output frequency", "Hz", "dB",
                             [("Noise figure", r.nf_at)]),
                      _chart("gain", "Gain across the band", x, "Output frequency", "Hz", "dB",
                             [("Gain", r.gain_at)])]
        return {"text": r.table(), "charts": charts}
    if kind == "wires":
        return {"text": mismatch_report(c, st, tone).table(), "charts": []}
    if kind == "match":
        rng = _band(req.get("range"))
        if rng is None:
            raise ValueError("give a frequency range to sweep, e.g. 88MHz:108MHz")
        sw = match_sweep(c, port, np.linspace(*rng, int(req.get("points") or 41)), st)
        x = sw.freqs.tolist()
        return {"text": sw.table(), "charts": [
            _chart("vswr", f"VSWR looking into {sw.port}", x, "Frequency", "Hz", ":1",
                   [("Phased", sw.vswr_phased), ("Worst case", sw.vswr_worst)], "VSWR"),
            _chart("rl", f"Return loss looking into {sw.port}", x, "Frequency", "Hz", "dB",
                   [("Return loss", sw.return_loss_db)])]}
    if kind == "pll":
        return _pll(c, req)
    if kind == "pll_opt":
        return _pll_opt(c, req)
    kw = dict(source=source, tone=tone, port=port, bw=req.get("bw") or None, offset=req.get("offset") or None,
              snr_db=float(req.get("snr") if req.get("snr") not in (None, "") else 10.0))
    if kind == "budget":
        return {"text": receiver_budget(c, settings=st, **kw).table(), "charts": []}
    if kind == "vary":
        param = req.get("param")
        if not param:
            raise ValueError("pick a parameter to vary")
        lo, hi = float(req["from"]), float(req["to"])
        n = int(req.get("points") or 11)
        if n < 2:
            raise ValueError("varying a parameter needs at least 2 points")
        sw = budget_sweep(c, param, np.linspace(lo, hi, n).tolist(), st, **kw)
        x = [float(v) for v in sw.values]
        charts = [_chart(k, label, x, param, "", unit, [(label, sw.series(k))]) for k, (label, unit) in METRICS.items()]
        return {"text": sw.table(), "charts": charts}
    if kind == "tolerance":
        mc = monte_carlo(c, int(req.get("runs") or 200), None, req.get("specs") or (), settings=st, workers=model.sweep_workers,
                         **kw)
        charts = []
        for k, (label, unit) in METRICS.items():
            xs, pct = mc.cdf(k)
            if len(xs):
                charts.append(_chart(k, f"{label}: share of runs at or below", xs, f"{label} ({unit})", "", "%",
                                     [("Runs", pct)], "Runs (%)"))
        return {"text": mc.table(), "charts": charts}
    raise ValueError(f"unknown analysis {kind!r}")


def _scaled(values, units) -> tuple[list, str]:
    """Values in the largest of `units` ((scale, name), largest first) that keeps the peak at one or more."""
    top = max((abs(v) for v in values), default=0.0)
    scale, name = next(((s, u) for s, u in units if top >= s), units[-1])
    return [v / scale for v in values], name


def _pll(c, req: dict) -> dict:
    """A loop's summary, its lock transient, its gain and its phase noise. req: vco (name; default: the
    only loop), start (the frequency the VCO hops from; default: one step of the divider away), duration."""
    plls = c.resolve()
    if not plls:
        raise ValueError("no phase-locked loop here: a VCO's tune port needs a phase detector behind it, through a loop filter")
    name = req.get("vco") or next(iter(plls))
    if name not in plls:
        raise ValueError(f"{name} isn't in a phase-locked loop; loops: {', '.join(plls)}")
    p = plls[name]
    text = p.summary()
    charts = []
    if p.target is not None and p.detector and p.bandwidth:
        start = parse_freq(req["start"]) if req.get("start") else None
        if start is None:        # free-running if that is somewhere else, or else one divider step away
            start = p.f0 if abs(p.f0 - p.target) > 1e-6 * p.target else p.target - p.f_pd * max(p.n / round(max(p.n, 1)), 1)
        tr = p.transient(start=start, duration=float(parse_freq(req["duration"])) if req.get("duration") else None,
                         points=600)
        lock = tr.lock_time()
        text += (f"\n\nlock transient from {_ff(start)}: " +
                 (f"within 1 ppm after {_ft(lock)}" if lock is not None else f"not locked after {_ft(tr.t[-1])}") +
                 (f", {tr.cycle_slips} cycle slip(s)" if tr.cycle_slips else "") +
                 (f", {tr.dropouts} spell(s) with the feedback below {p.detector}'s sensitivity" if tr.dropouts else ""))
        t, tu = _scaled(tr.t.tolist(), ((1.0, "s"), (1e-3, "ms"), (1e-6, "µs"), (1e-9, "ns")))
        err, eu = _scaled((tr.freq - tr.target).tolist(), ((1e6, "MHz"), (1e3, "kHz"), (1.0, "Hz")))
        charts += [_chart("lock", f"{name}: frequency while locking, against {_ff(tr.target)}", t, f"Time ({tu})", "", eu,
                          [("Frequency error", err)], f"Frequency error ({eu})"),
                   _chart("vtune", f"{name}: tuning voltage while locking", t, f"Time ({tu})", "", "V",
                          [("Tuning voltage", tr.vtune.tolist())], "Tuning voltage (V)"),
                   _chart("perr", f"{name}: phase error at {p.detector} while locking", t, f"Time ({tu})", "", "deg",
                          [("Phase error", np.degrees(tr.phase_error).tolist())], "Phase error (deg)")]
        f = p.gain_span(161)
        ol, cl = p.open_loop(f), p.closed_loop(f)
        charts += [_chart("gain", f"{name}: loop gain", f.tolist(), "Frequency", "Hz", "dB",
                          [("Open loop", 20 * np.log10(np.abs(ol))), ("Closed loop", 20 * np.log10(np.abs(cl)))],
                          "Gain (dB)", x_log=True),
                   _chart("phase", f"{name}: open-loop phase (margin is its height above -180 at {_ff(p.bandwidth)})",
                          f.tolist(), "Frequency", "Hz", "deg",
                          [("Open loop", np.degrees(np.unwrap(np.angle(ol))))], "Phase (deg)", x_log=True)]
    if p.noise.get("total") is not None:
        text += "\n\n" + p.noise_table()
        series = [("In the loop", p.noise["total"])]
        if "vco" in p.noise:
            vco = c.blocks[name]
            from ..blocks.sources import ToneSpec
            free = ToneSpec(0.0, 0.0, phase_noise=vco.pn_free).pn_dbc
            series.append(("VCO free-running", [free(x) for x in p.offsets]))
        charts.append(_chart("pn", f"{name}: phase noise at {_ff(p.freq)}", p.offsets.tolist(), "Offset", "Hz", "dBc/Hz",
                             series, "Phase noise (dBc/Hz)", x_log=True))
    return {"text": text, "charts": charts}


def _pll_opt(c, req: dict) -> dict:
    """A loop filter chosen for the least phase noise and quickest lock. req: vco, start, max_peaking, max_spur,
    max_hump."""
    from ..pll import PLLError, optimise_loop_filter
    num = lambda k, default=None: float(req[k]) if req.get(k) not in (None, "") else default  # noqa: E731
    try:
        ch = optimise_loop_filter(c, req.get("vco") or None, max_peaking_db=num("max_peaking", 1.5),
                                  max_spur_dbc=num("max_spur"), max_hump_db=num("max_hump"),
                                  start=parse_freq(req["start"]) if req.get("start") else None)
    except PLLError as e:
        raise ValueError(str(e)) from None
    rows = sorted((r for r in ch.rows if r["phase_margin"] == ch.phase_margin and math.isfinite(r["rms_deg"])),
                  key=lambda r: r["bw"])
    x = [r["bw"] for r in rows]
    name = f"at {ch.phase_margin:g}° of margin"
    charts = [_chart("rms", f"{ch.vco}: rms phase error against loop bandwidth", x, "Loop bandwidth", "Hz", "deg",
                     [(name, [r["rms_deg"] for r in rows])], "rms phase error (deg)", x_log=True)]
    charts.append(_chart("hump", f"{ch.vco}: hump in the phase noise against loop bandwidth", x, "Loop bandwidth", "Hz",
                         "dB", [(name, [r["hump_db"] for r in rows])], "Noise hump (dB)", x_log=True))
    if any(r["spur_dbc"] is not None for r in rows):
        charts.append(_chart("spur", f"{ch.vco}: worst spur against loop bandwidth", x, "Loop bandwidth", "Hz", "dBc",
                             [(name, [r["spur_dbc"] for r in rows])], "Worst spur (dBc)", x_log=True))
    return {"text": ch.table() + f"\n\nApply puts this filter into the netlist, in place of {ch.loop_filter}'s settings.",
            "charts": charts,
            "apply": {**ch.edit(), "label": f"Apply to {ch.loop_filter}"}}


def _ff(f: float) -> str:
    from ..units import fmt_freq
    return fmt_freq(f, 7)


def _ft(t: float) -> str:
    from ..units import fmt_si
    return fmt_si(t, "s", 3)


def _chart(id_, title, x, x_label, x_unit, y_unit, series, y_label=None, x_log=False) -> dict:
    return {"id": id_, "title": title, "x": x, "x_label": x_label, "x_unit": x_unit, "y_unit": y_unit,
            "y_label": y_label or y_unit, "x_log": x_log,
            "series": [{"name": n, "y": _clean(y)} for n, y in series]}


__all__ = ["analyse", "options"]
