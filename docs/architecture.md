# Architecture

## Layers

| Module | Job |
|---|---|
| `hetsim/spectrum.py` | Tones and their mixing vectors; `Spectrum` |
| `hetsim/blocks/` | The block types, and what each does to incident waves |
| `hetsim/circuit.py` | The block graph, and the power solver: an estimate that adds in power |
| `hetsim/coherent.py` | The tone solver, with phase and a direct network solve |
| `hetsim/td/` | The time-domain solver and its block models |
| `hetsim/pll.py` | Phase-locked loops: finding them, where they lock, stability, noise, the lock transient |
| `hetsim/fracn.py` | Fractional-N modulators and the charge pump as it is: the lines and noise they put on the tuning line |
| `hetsim/analysis.py` | Response search, band sweeps, phase noise |
| `hetsim/smallsignal.py` | Noise figure and port match |
| `hetsim/budget.py` | The receiver budget and parameter sweeps, built on the small-signal trace |
| `hetsim/tolerance.py` | Monte Carlo of the budget |
| `hetsim/netlist.py` | YAML and JSON netlists |
| `hetsim/cli.py` | The command line |
| `hetsim/viewer/`, `hetsim/desktop/` | The browser viewer and desktop app, sharing `viewer/model.py` and `viewer/analysis.py` |

## Tone solver

A wire joins two ports and carries a wave each way. On each iteration every block turns its
incident waves into outgoing waves (`Block.respond`), and each outgoing wave becomes the incident
wave at the far end of its wire, until nothing moves by more than `tol_db`. A port with no wire is
a matched termination.

A tone's identity is its mixing vector, such as `LO - RF`, and its frequency follows from that.
The same product reached by two paths merges by power sum, while different products on one
frequency stay separate and labelled.

A port with a `vswr` also sends part of its incident wave straight back. The solver adds this for
every block, so `respond` doesn't deal with it. A block can compute that reflection itself by overriding
`reflection` and `gamma_c`, as `Filter` does for `vswr: reactive`: it finds F(s) in S11 = F/E from
|F|² = |E|² − |P|² on the normalised lowpass prototype, then maps frequency to that prototype. The polynomial
is an exact square for every family but Bessel, so it takes a square root rather than finding roots, which
would scatter the double roots on the axis.

## Tone solver

The same tones, with a phase each, so the same product by two paths interferes. It is the tone solver;
`Settings.coherent = False` runs the power solver in `Circuit._simulate_power` instead, an estimate that
adds in power. Reflections would make plain iteration crawl, so the linear network is solved directly,
one matrix per tone:

    b = A(f) b + s(f)

`A` comes from `Block.linear_c`, the block's same-frequency complex gains, and from `gamma_c`. The sources
`s` come from `Block.generate`: source tones and products. Only `generate` and each block's operating
point go round the outer loop.

## Time-domain solver

The same iteration, on sampled waveforms. Tones sit exactly on FFT bins, so the steady state is
periodic: linear blocks multiply the spectrum by their complex response, and nonlinear blocks act
sample by sample. Waveforms add in amplitude and phase, so same-bin products interfere, which the
power solver can't show. Block models are in `td/models.py`. With reflections present, the linear network
is solved per FFT bin, as above, and only what blocks add beyond their linear paths goes round.

## Phase-locked loops

Plain iteration can't solve a loop whose gain is far above one, so the loops are solved first.
`Circuit.simulate()` calls `pll.resolve()`, which traces each VCO's `tune` port back to a phase
detector and the detector's inputs back to their origins, sets the VCO's tone to the lock frequency,
designs the loop filter if it is given by bandwidth and margin, and gives the tone the loop's phase
noise. The solvers then run as for any circuit, with no feedback left to iterate:

- The detector emits only its own ripple, whatever arrives at its inputs.
- The loop filter is a `TwoPort` whose gain is its transimpedance over 50 Ω: tuning-line waves are
  volts across the reference impedance.
- The VCO turns what arrives at `tune` into FM, multiplied by 1 / (1 + L), the closed loop's answer
  to a disturbance on the tuning line.

Tracing gives each detector input as coefficients of its origins' frequencies, so a mixer on the way
simply adds a second origin, and one answer per product it makes. The lock point solves
coefficient × f_vco + the rest = the reference side.

A fractional-N divider's modulator is run cycle by cycle (`fracn.modulator_sequence`), and its timing
error is put through the pump's characteristic at the standing offset where the pump's mean output is
zero (`fracn.detector_drive`). What comes out is current on the tuning line: lines, which the detector
emits like its reference ripple, and a noise density, which joins the loop's phase noise.

Detuning a tone to trace its phase noise must not move the loops with it, so `phase_noise_skirts`
holds the VCOs (`analysis.held_vcos`), in worker processes too.

A divider's output is a fraction of its input's symbol. The symbol's name carries the denominator
(`LO/8`), and `spectrum.vec_comb` keeps such symbols in lowest terms, so vectors stay tuples of
whole numbers and the same product always has the same vector.

## Small-signal analyses

`smallsignal.py` traces a small wave backwards from one port at one frequency, using a tone solve
as the operating point (LO frequencies and compressed gain). Each block lists what feeds each port
(`Block.transfers`). The (port, frequency) pairs reached form a linear system, solved directly, so
loops are exact and the result gives the gain from every point in the circuit to that port.

- **Noise figure:** each port emits `Block.noise_emission`, the block's `noise_target` less what
  it passes through. The default target makes a passive block a load at T0.
- **Port match:** the trace ends where it started, with the port's wire cut.

## Adding a block

1. Subclass `Block` or `TwoPort` in `hetsim/blocks/` and decorate it with `@register("kind")`.
2. Name the constructor's parameters and pass them to `super().__init__`, so that netlists round-trip
   and the viewers can find them. Include `vswr=None`.
3. For the tone solver, implement `linear_c` for its same-frequency paths and `generate` for what it
   creates. Set `td_linear` if `linear_c` is all it does. `conversions_c` lets phased match see through a
   frequency change. Warnings belong in `generate`, which the tone solver calls every round.
4. Implement `respond` for the power solver (a `TwoPort` only needs `s21_db`).
5. Add a model with `@td_model` in `td/models.py` for time-domain support.
6. Implement `transfers` for noise and match to see through it, and `noise_target` if it's active.
7. For the viewers, give it starting parameters in `ADD_DEFAULTS` and a family in `FAMILIES`
   (`viewer/model.py`): the family sets its colour on the schematic and its place in the palette. A
   symbol goes in `symbol()` in both `viewer/static/index.html` and `desktop/schematic.py`; without
   one the block is a box with its type's name.
