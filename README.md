# hetsim

Tone-domain simulation of mixer / filter / amplifier chains, for frequency planning
and comparing superheterodyne architectures. Datecode `261029-r3`.

You draw the chain as a graph of blocks (in Python or a YAML/JSON netlist a GUI can
write). The engine pushes discrete tones through it and tells you every product that
reaches every port, with its level and its origin, e.g. `LO2 + RF - LO1` or
`3*LO - RF`.

```python
from hetsim import Circuit, Source, Filter, Amplifier, Mixer

c = Circuit("rx")
c.add("ant", Source(tones=[{"name": "RF",  "freq": "100MHz",   "power": -80},
                           {"name": "IMG", "freq": "121.4MHz", "power": -50}]))
c.add("pre", Filter("bandpass", "butter", 3, f1="88MHz", f2="108MHz", insertion_loss_db=1.5))
c.add("lna", Amplifier(gain_db=15, oip3_dbm=30))
c.add("lo",  Source(freq="110.7MHz", power=7, name="LO"))
c.add("mix", Mixer(conversion_loss_db=6, lo_rf_isolation_db=35, lo_if_isolation_db=30,
                   rf_if_isolation_db=25, iip3_dbm=15, spur_table="dbm_generic"))
c.add("iff", Filter("bandpass", "cheby1", 4, f0="10.7MHz", bw="200kHz"))
c.chain("ant", "pre", "lna", "mix", "iff")     # default in/out ports
c.connect("lo", "mix.lo")

r = c.simulate()
print(r["iff.out"].table(ref="LO - RF", sort="power"))   # wave leaving the IF filter
print(r.incident("ant.out").table())                      # LO radiated from the antenna
```

## What it does

| | |
|---|---|
| **Solvers** | Tone solver (with phase; a power-sum estimate on request), and time-domain FFT solver for the exact periodic steady state |
| **Blocks** | Sources, mixers, I/Q mixers, amplifiers, filters (analytic, ideal, Touchstone), lines, ADCs, pads, splitters, loads, and detector and X/Y display blocks |
| **Frequency generation** | VCOs, phase detectors, loop filters of order 1 to 4, dividers, multipliers and comb generators: phase-locked loops with their lock, stability, spurs, phase noise and lock transient |
| **Reflections** | Per-port `vswr`, measured S11 and S22, lines with real delay, and filters that reflect what they reject |
| **Sweeps and spurs** | Tuned, swept and wideband sources, every spurious response into a band, phase noise and reciprocal mixing |
| **Receiver analysis** | Noise figure, port match, stage-by-stage budget (IIP3, IP1dB, IIP2, SFDR, blocking), comparing architectures, Monte Carlo yield |
| **Interfaces** | Python, YAML or JSON netlists, the `hetsim` command line, a desktop app and a browser viewer |

[ROADMAP.md](ROADMAP.md) lists what isn't modelled yet and what comes next. [docs/](docs/README.md) has the short route in.

## Model

**Tones carry their mixing vector.** Each source tone is a symbol (`RF`, `LO1`...).
Every product is an integer combination of symbols, and its frequency follows from
that. Products landing on the same frequency stay separate and labelled; `--combine`
(or `Spectrum.combined()`) adds them up per frequency. The same product reached by two
paths adds with its phase (see Phase and electrical length).

**Waves in both directions.** Each wire carries a forward and a reverse wave, and
blocks map incident waves to outgoing waves at all their ports. The tone solver iterates
to a fixed point. This is how LO leakage travels back through the LNA to the
antenna, and how a second LO's leakage comes back through the first IF. A port's
`vswr` is one more such term: part of what arrives comes straight back (see VSWR).

**Blocks** (`python -m hetsim blocks` lists parameters):

| type | what it models |
|---|---|
| `source` | CW tones, optional harmonics (`harmonics_dbc`); an antenna, a generator or an LO |
| `mixer` | ports `rf`, `lo`, `if`. Ideal multiplier by default (LO ± RF, nothing else). Optional: conversion loss, LO→RF, LO→IF, RF→IF and RF→LO isolation, IIP3, IIP2, m×n spur table, nominal LO drive (warns if off), `max_order` (depth: only m×n spurs with m + n ≤ it; 2 = the 1×1 product only). Reciprocal, so it also up-converts. |
| `amplifier` | gain, OIP3/IIP3, OIP2/IIP2 (two-tone IM, HD2, HD3), output P1dB (Rapp compression from total power), reverse isolation, noise figure (`nf_db`) and its 1/f corner (`flicker_corner`) |
| `filter` | Butterworth, Chebyshev I/II, elliptic or Bessel LP/HP/BP/BS. Insertion loss and a finite ultimate rejection (`max_rejection_db`, e.g. ~80 dB for a crystal filter). `vswr: reactive` reflects what it rejects (see Reactive filters) |
| `line` | Delay and loss: `delay_ns`, or `length_m` with `velocity_factor`; `loss_db` flat, rising as √f from `loss_freq`, or a table; `z0` its own impedance (see Phase and electrical length) |
| `iq_mixer` | ports `rf`, `lo`, `if`. A quadrature pair and its 90° combination as one block: an image-reject mixer, or the analogue half of a low-IF or zero-IF receiver. Everything a `mixer` has, plus `sideband`, `gain_imbalance_db`, `phase_imbalance_deg` |
| `adc` | `sample_rate`, `bits`, `full_scale_dbm`, optional `snr_db`, `hd2_dbc`, `hd3_dbc`, `analog_bw`. Aliases carry the sampling frequency's symbol, e.g. `RF - adc_FS` |
| `sparam` | Touchstone `.s2p` (\|S21\|, \|S12\|; `vswr: file` adds S11 and S22), e.g. a filter out of openEMS, mom25d or Qucs |
| `ideal_filter`, `attenuator`, `splitter`, `load` | as named |
| `vco`, `phase_detector`, `loop_filter`, `divider`, `multiplier`, `comb` | Oscillators, loops and frequency scaling (see Phase-locked loops and frequency generation) |

**Bands and source modes.** A source tone can carry a `band` (`[88MHz, 108MHz]` or
`"88MHz:108MHz"`), and its `mode` sets what the band means:

| mode | behaviour |
|---|---|
| `cw` | a single tone at `freq`, with no band (the default without a band) |
| `tune` | a single tone at `freq` (default: the band centre). The band is its tuning range, and the viewer's slider stays inside it. This is the default with a band. |
| `sweep` | as `tune` for a single run. `c.simulate_sweep()` (or `hetsim run --sweep`) also steps it across the band in `points` steps (default 41) and follows every product: the frequency range it covers and its worst level. All sweep tones move together, so an LO given its own band tracks the RF and the IF stays put. |
| `wideband` | `points` tones (default 21), or one every `step`, spread over the band and sharing `power` equally. Use it for a modulated or noise-like signal. Both solvers see the whole comb, and the tones are named `RF~1`, `RF~2`, and so on. |

```yaml
ant:
  type: source
  tones:
    - {name: RF, band: [88MHz, 108MHz], mode: sweep, power: -80}
    - {name: BLK, freq: 100.4MHz, power: -30, mute: true}   # kept, but not emitted
lo: {type: source, tones: [{name: LO, band: [98.7MHz, 118.7MHz], mode: sweep, power: 7}]}
```

`mute: true` switches a tone off without deleting it.

**Parallel sweeps.** The tone solver is pure Python, so threads can't run sweep
steps at the same time (the GIL); worker processes can. `c.simulate_sweep(workers=None)`
uses one process per physical core, and `workers=1` (the default in the Python API)
keeps it in-process. The viewer and `hetsim run --sweep` use the workers by default;
pass `--workers N` to change that. On a 12-core machine, a 32-step sweep that took
240 ms in-process takes about 40 ms. A script that uses workers needs the usual
`if __name__ == "__main__":` guard. If the workers can't start, the sweep warns once
and runs in-process.

`spacing: log` places sweep steps or comb tones geometrically (equal ratios, not
equal Hz), which suits bands spanning decades: `{band: [10MHz, 3GHz], mode: sweep,
spacing: log, points: 61}`.
- **Swept tones together:** at each step, every swept tone sits at the same
  fraction of its own band. The steps follow the log grid of the first log-spaced
  tone, so an LO whose band is the RF band plus the IF still tracks exactly.
- **Wideband combs:** a log comb takes `points`, not `step`. Its tones can't all
  share one FFT grid, so the time-domain solver moves each to its nearest bin and
  says so.

```python
sw = c.simulate_sweep()
print(sw.table("iff.out", fmin="10.6MHz", fmax="10.8MHz"))   # what crosses the IF, and its worst level
```

**Phase noise.** A tone can carry `phase_noise: [[1kHz, -75], [10kHz, -95],
[100kHz, -118], [1MHz, -135], [10MHz, -145]]`: single-sideband dBc/Hz at each offset,
interpolated on a log-frequency scale, with none outside the listed offsets (add a
far-out point to extend the floor).

- **Time-domain solver:** the tone's phase is modulated by noise with that spectrum,
  one sinusoid per FFT bin, so it stays periodic on the grid. The mixer takes its LO
  phase from the actual waveform, so LO noise converts, is filtered and compresses
  for real. To see it, the resolution has to be finer than the offsets you care about.
- **Tone solver** (`phase_noise_skirts()`, and the viewer's RBW trace): the noisy tone
  is detuned by offsets d and the circuit re-solved. A product carrying m times the
  tone then lands m·d away, at whatever level the filters on its path give it, and
  its density there is that level + L(d) + 20·log m. Samples are added where a
  product's level jumps (filter edges); the profile itself is evaluated exactly.
- **Reciprocal mixing** comes out of both. A blocker converted to just outside the
  IF filter puts its LO-noise skirt on the wanted channel. In the VHF example with
  the LO given that profile, the two solvers agree within 1 dB across the IF
  passband edges. It costs about 150 ms per update on the worker pool.

**Limits.** Any block can carry `limits: {param: [min, max]}`, for example
`limits: {f1: [80MHz, 95MHz], tones.0.power: [-100, -20]}`. The engine ignores
them. The viewer's slider for that parameter keeps to the range and clamps typed
values.

**Spur tables.** Entry (m, n) is dBc below the 1×1 output at RF level
`ref_rf_dbm`. Products of RF order n move (n−1) dB per dB of RF drive, which is
the usual datasheet convention. Load your mixer's chart from CSV (format in
`hetsim/blocks/spurtable.py`). The `dbm_generic` preset holds illustrative values
for a diode DBM, not any real part.

## VSWR

Any RF block takes `vswr`: one number for all its ports, a `[[freq, vswr], ...]` table
(linear between points, edge values held), or either of those per port.

```yaml
lna:  {type: amplifier, gain_db: 18, vswr: {in: 1.8, out: 1.5}}
mix:  {type: mixer, conversion_loss_db: 6, vswr: {rf: [[80MHz, 1.5], [120MHz, 2.0]], lo: 2.5, if: 1.8}}
ant:  {type: source, vswr: 2.0, tones: [{name: RF, freq: 100MHz, power: -80}]}
```

A block's gain and loss stay as you gave them, as S21 measured in 50 Ω, so a mismatch
against a matched neighbour costs nothing extra. It only sends power back. A filter's
stopband does not reflect by itself: it stays absorptive unless you give it a table, or
`vswr: reactive`. See Reactive filters.

What a bounce does depends on its phase, so it depends on the solver:

- **Tone solver:** bounces add with their phase. See Phase and electrical length.
- **Power solver:** bounces add in power, which gives the average of the ripple. It runs only when
  asked, with `settings: {coherent: false}`, `run --phase power` or the viewers' **Phase** menu, as a
  quick estimate.
- **Time-domain solver:** always coherent. A plain wire has zero length, so without a `line` it shows
  the top of the ripple. `sparam` with `vswr: file` uses the file's real phase. A mixer's IF port
  reflects with the opposite sign to its RF port, as a lossless converting network must; see below.

`hetsim match` reports what each port sees, including everything behind it. A pad
improves the return loss by twice its loss, an amplifier by its gain less its reverse
isolation, and a mixer passes its far side's match through by conversion, both
sidebands. Each figure comes in three forms: typical, with reflections added in power; worst
case, with them added in amplitude; and phased, with the delays of lines and the phases of
filters and measured S-parameters, which shows the true standing wave. The ripple is
±20·log(1 ± Γa·Γb) between the two ends of a wire.

```
$ python -m hetsim match examples/vhf_noise_match.yaml --tone RF
wire                            frequency  VSWR a  VSWR b       ripple dB  product
ant.out - pre.in                  100 MHz   2.000   1.815  -0.882/+0.800  RF
pre.out - lna.in                  100 MHz   1.962   1.816  -0.859/+0.781  RF
...
$ python -m hetsim match examples/vhf_noise_match.yaml --port lna.in --range 88MHz:108MHz --points 11
```

`port_match()`, `match_sweep()` and `mismatch_report()` are the same from Python.

## Reactive filters

A real LC filter doesn't absorb what it rejects: it sends it back. `vswr: reactive` on a `filter` works that
reflection out from the filter's own response, phase included, for both ports:

```yaml
iff: {type: filter, response: bandpass, family: cheby1, order: 4, f0: 10.7MHz, bw: 200kHz, vswr: reactive}
```

```
python -m hetsim match examples/vhf_reactive.yaml --port iff.in --range 10.2MHz:11.2MHz --points 21
```

- **Where the numbers come from.** A lossless filter has |S11|² = 1 − |S21|². The phase comes from its
  polynomials, worked out on the normalised prototype and mapped to the real frequency, so a narrow filter
  costs nothing in accuracy. For Butterworth and Chebyshev the result matches an LC ladder built from the
  textbook element values, including S22 and the phase. An order it can't work out to 1 part in a million
  (above about 12 for elliptic and 16 for the others) is an error rather than a wrong answer.
- **What it assumes.** The phase is that of a ladder starting with a series element, which is open far out of
  band. A shunt-first ladder has the same magnitude and the opposite sign, which moves the ripple along a cable.
  Bessel filters take the minimum-phase choice. If the real part matters, measure it and use `sparam` with `vswr: file`.
- **Loss.** `insertion_loss_db` comes off the wave passing through, not the reflection. Return loss stops at
  0.1 dB, since a real stopband always dissipates a little and facing ideal stopbands have no steady state.
- **Solver.** The power solver adds its reflections in power, as it does every reflection. `ideal_filter` doesn't take
  it: a brick wall has no phase to derive.

**A mixer between reactive filters.** A wave that the IF filter sends back goes through the mixer again,
to the image filter, back, and so on. Whether that dies away depends on the mixer being passive, and two things
make it so:

- **The LO harmonics have the signs of a switching waveform.** The input is multiplied by the sum of the LO
  harmonics, at the spur table's levels. With them all in phase that sum peaks well above 1 (1.29 for
  `dbm_generic` at 6 dB conversion loss), and each pass gained. A diode ring switches, so the harmonics take a
  square wave's signs: + + − − from m = 0, with the even ones as for a slightly uneven duty cycle. The sum
  then peaks at 0.91, and each pass loses. `Mixer.conversion_peak()` gives the figure.
- **The IF port reflects with the opposite sign to the RF port.** With both in phase, a conversion of 0.91
  and the VSWRs of 1.5 and 1.8 on `examples/vhf_reactive_pad.yaml` would come to 1.16.

The VHF receiver with both filters reactive and no pad now settles in 83 rounds, and the time-domain solver
agrees to 0.001 dB. The tone solver needs more rounds than usual here, since high above the IF both filters
reflect nearly everything and the mixer loses only a few percent a pass; after 20 rounds it combines the last
few (Anderson acceleration) to get there sooner, and a change 20 dB below the floor counts as settled.

A mixer given only a conversion loss has a sine LO, and a sine converts without loss at 6 dB: its sum peaks at
1.00, so between reactive filters it never settles, and below 6 dB it gains and runs away. That is a
multiplier, not a passive mixer. The solvers say so, naming the mixer; give it its spur table or
`lo_waveform: square`, more conversion loss, or a pad of a few dB.

## Phase and electrical length

A `line` block is a length of line: `delay_ns`, or `length_m` with `velocity_factor`, plus `loss_db`.
In the tone solver, tones keep their phase and the same product by two paths interferes, so a line's
length matters. The power solver (`settings: {coherent: false}`) passes a line as its loss alone.

```
python -m hetsim match examples/vhf_cable.yaml --port coax.in --range 88MHz:108MHz --points 41
```

**Its impedance and loss.** Without `z0` a line is matched to the system's 50 Ω, and mismatch comes from the
`vswr` of what it joins, or its own `vswr`. With `z0` it is a length of that impedance, so its ends reflect
and it transforms what is behind it: a quarter wave of 75 Ω turns a 100 Ω load into 56.25 Ω, and a half
wave isn't there at all. The S-parameters are the textbook ones for a lossy line between 50 Ω ends. A line
takes `z0` or `vswr`, not both.

Its loss is the loss one way when matched, in one of three forms:

```yaml
coax: {type: line, length_m: 10, loss_db: 1.2}                          # flat
coax: {type: line, length_m: 10, loss_db: 1.2, loss_freq: 100MHz}       # 1.2 dB at 100 MHz, as sqrt(f)
coax: {type: line, length_m: 10, loss_db: [[10MHz, 0.4], [100MHz, 1.2], [1GHz, 4.1]]}   # a datasheet's
```

The square root is a conductor's skin effect, which dominates coax at VHF; a table can add the dielectric's
loss, which rises as f, and is held at its end values outside its range. The line's own noise follows from
its loss as for every passive block.

**Why strong reflections cost nothing.** Iterating around a loop gets slower as reflections near
total, so both solvers now solve the linear network directly, one matrix per tone or FFT bin. Facing
ports at VSWR 1000 settle in 2 rounds and match the closed form exactly. Only nonlinear parts go round
the outer loop: what sources and mixers create, and what an amplifier adds beyond its linear gain. Plain
iteration remains in the power solver.

**What phase does:**

- Reflections, parallel paths, IM from different stages (which then matches the budget's in-phase
  cascade), and conversion, including lower sidebands reversing phase. Levels match the time-domain
  solver on these.
- Different products on one frequency stay separate in the table, each with its own phase.
  `run --combine` adds them per frequency as phasors, which is what the time-domain solver's bin
  shows. Five products land on 10.7 MHz at the VHF example's IF output:

  ```
  python -m hetsim run examples/vhf_single_conversion.yaml -p ifamp.out --band 10.6MHz:10.8MHz --combine
  ```

  They come to −44.76 dBm together against −44.70 dBm in the time-domain bin. Added in power they'd
  be −42.62 dBm, and all in phase −40.19 dBm; the table gives both for comparison. The power solver
  has no phases, so there `--combine` adds in power. The viewers show the sum in a tone's tooltip,
  and the time-domain table's products column says which way they were added.
- Unspecified source phases are the same fixed pseudo-random values in both solvers.

The tone solver applies the floor to final levels, so it keeps products that are below the floor
mid-chain and then amplified. The power solver prunes each port at the floor as it goes, so it may list
fewer tones.

**Costs.** A tone solve with phase took 1–3× a power solve on some receiver examples and less on others,
and band sweeps, budgets and Monte Carlo runs took about as long either way. In the time-domain solver,
reflections cost about 50–100 ms on the same examples. Phase noise filling the band makes every bin need its
own network solve: the VHF receiver with LO phase noise and mismatched LNA and mixer ports, on a 1.5M-point
record, takes 8.4 s against 1.9 s without reflections. Each bin's network is a small sparse matrix with the
same pattern in every bin, so it is factorised once and each elimination step runs across all the bins at
once; a general sparse LU of the whole took 28 s. Most of what is left is FFTs. Noise figure stays
power-based, so correlated noise across reflections is approximate, and `port_match` is what shows the
standing wave. A band sweep has to step finer than the ripple, whose period is 1 / (2 × delay): about
10 MHz for 10 m of coax.

## Noise figure

`nf_db` on an amplifier or mixer sets its noise figure. Passive blocks need nothing: a
passive circuit at T0 (290 K) delivers exactly kT0 whatever it holds, mismatches
included, and that fixes each block's own noise. An amplifier without `nf_db` is
noiseless, and the analysis says so. A mixer without it has NF = conversion loss, as a
passive mixer does. A mixer's `nf_db` is the datasheet SSB figure.

`flicker_corner` adds 1/f noise: the noise a block adds of its own rises by 1 + corner / f at the
frequency it leaves on. An amplifier's is at its output frequency, so it matters for a baseband or
audio amplifier; a mixer's is at its IF, so it matters for direct conversion, where a 100 kHz corner
takes a 10 dB mixer to 26 dB at a 2 kHz IF. The amplifier needs `nf_db` to have a corner.

```
$ python -m hetsim noise examples/vhf_noise_match.yaml --source ant --tone RF --port ifamp.out --band 10.6MHz:10.8MHz
noise figure   2.89 dB   ant RF -> ifamp.out, LO - RF (100 MHz -> 10.7 MHz)
gain          30.05 dB
noise out     -88.8 dBm in 188.6 kHz noise bandwidth
input floor  -118.8 dBm

  share    dBm/Hz  noise at the output, from
  51.4%    -144.7  ant: input termination at the wanted response
  26.7%    -147.5  lna
   ...
```

The figure is single-sideband, the IEEE definition: noise from the input termination at
the image and spur responses counts against the receiver. An LNA with no image filter
after it therefore reads 3 dB worse, and noise follows every m×1 response in the spur
table, so the budget shows who adds what and the response list shows where it comes in.
A filter ahead of the LNA doesn't help with the image, since the filter itself is then
the source of noise there; it has to come after the gain.

The trace works backwards from the output around a tone-solver operating point:

- **Operating point.** LO frequencies come from the solve, and small signals see the
  compressed gain, so a blocker in the netlist desensitises the receiver. A muted tone
  can be the stimulus, so only the blockers set the operating point.
- **Exact loops.** The paths form a linear system, solved directly. Reflections, reverse
  leakage and isolation paths are all in it. A loop with gain of one or more is an error,
  since there is no steady state to measure.
- **`--band`.** Integrates over the band, giving the noise bandwidth and the input floor.
  Without it you get the spot figure at the product.
- **`--sweep`.** Steps the `mode: sweep` tones as a band sweep does, and the stimulus with
  them if it has a band. Give the stimulus and its LO tracking bands.

`noise_figure()` and `noise_sweep()` are the same from Python. Both viewers offer `nf_db`, `flicker_corner` and a
single-number `vswr` as parameters, and a filter's `vswr: reactive` (see Live viewer).

`noise_floor(circuit, port, fmin, fmax)` is the thermal noise density at a port across a band: every
block's noise and every termination at T0, traced through gain, filters, conversions and reflections as
the noise figure is. At a product it gives the noise figure's `noise_out_dbm` exactly. It refines its
grid wherever the floor moves by more than 1 dB, so a narrow IF passband isn't missed:

```python
from hetsim import load, noise_floor
c, st = load("examples/vhf_single_conversion.yaml")
fl = noise_floor(c, "ifamp.out", "10MHz", "11.5MHz", settings=st)
fl.at(10.7e6)             # -142.1 dBm/Hz in the 200 kHz IF passband
fl.in_bandwidth(30e3)     # dBm in a 30 kHz noise bandwidth, at each point
```

Both viewers' **Noise** switch draws it under the spectrum (see Live viewer).

## Receiver budget

`hetsim budget` follows the signal path stage by stage and adds it up to sensitivity and
dynamic range, naming what sets each figure. The defaults find the input source, its first
tone and the end of the path, so netlists with different block names can be compared.

```
$ python -m hetsim budget examples/vhf_noise_match.yaml --tone RF --bw 200kHz --offset 1MHz
stage             frequency    gain cum gain  cum NF cum IIP3 cum IP1dB
pre                 100 MHz   -0.45    -0.45    0.97        -         -
lna                 100 MHz   18.01    17.55    2.17     12.5       1.4
...
noise figure                 2.89 dB                  set by lna
input floor (MDS)            -118.8 dBm
IIP3                         12.5 dBm                 set by lna
spur-free dynamic range      87.5 dB
...
$ python -m hetsim budget a.yaml b.yaml --bw 200kHz --offset 1MHz     # side by side
```

- **Stage rows** are spot figures at the signal's frequency. The summary is over the channel
  `--bw`, centred on the product, so the two differ slightly when a filter has ripple.
- **Gain and NF** come from the noise trace, so filter shapes, image noise, mismatches and
  compression are all in them.
- **IIP3** uses the standard in-phase cascade, not the power solver's sum, and matches a
  time-domain two-tone run and the tone solver. With `--offset` the two tones sit at f + offset and f + 2·offset, and
  each stage is referred with the gain they have up to it, so a roofing filter takes the stages
  behind it out of the sum.
- **Input P1dB** is the first stage to compress, OP1dB + 1 less the gain to its output. Only an
  amplifier's `op1db_dbm` counts.
- **Dynamic range:** spur-free is 2/3 (IIP3 - floor). Blocking is limited by compression at the
  offset and by reciprocal mixing, -L(offset) - 10·log(noise bandwidth), from the phase noise of
  the LOs on the path.
- **Worst other response** comes from the noise trace, so it covers m×1 responses only.
  `hetsim responses` finds the higher-order ones.

To see a trade-off, step one parameter and read every figure at each value:

```
$ python -m hetsim budget examples/vhf_noise_match.yaml --tone RF --bw 200kHz --vary lna.gain_db=0:30:7
             lna.gain_db       NF     gain    floor     IIP3    IP1dB     SFDR      BDR
                       0    13.13    12.05  -108.60    13.36    19.45    81.31   128.05
                       5     8.83    17.05  -112.91     8.36    14.45    80.84   127.35
                      10     5.49    22.05  -116.24     3.36     9.45    79.74   125.69
                      15     3.51    27.05  -118.22    -1.64     4.45    77.72   122.67
                      20     2.64    32.05  -119.09    -6.64    -0.55    74.97   118.54
...
```

In this receiver, more LNA gain keeps lowering the NF but costs intercept faster, so spur-free
dynamic range falls throughout, and the choice is how much of it to trade for sensitivity.

`receiver_budget()`, `compare_budgets()` and `budget_sweep()` are the same from Python.

## Tolerances and yield

`hetsim tolerance` repeats the budget with parameters drawn at random, then gives the spread of
each figure, what drives it, and the yield against your limits. Tolerances are ± amounts on the
blocks. The solvers ignore them, and they survive saving.

```yaml
lna: {type: amplifier, gain_db: 18, nf_db: 1.2, tolerance: {gain_db: 1.5, nf_db: 0.3}}
iff: {type: filter, response: bandpass, family: cheby1, order: 4, f0: 10.7MHz, bw: 200kHz, tolerance: {f0: 20kHz}}
```

```
$ python -m hetsim tolerance examples/vhf_noise_match.yaml --tone RF --bw 200kHz --spec 'nf_db<=3.2' --spec 'sfdr_db>=75.5'
figure    nominal     mean    std      min       5%      95%      max  driven by
NF           2.89     2.90   0.12     2.56     2.73     3.12     3.28  lna.nf_db 49%, lna.gain_db 45%
...
```

- **Distribution:** with `--dist normal` (the default), the amount is 3σ and draws stop there, so
  no run leaves the tolerance. `--dist uniform` is flat across it. Parameters are independent unless
  correlated (below).
- **Yield** comes with a 95% interval, which shows when you need more `--runs`. A run with no
  answer, such as a filter drawn away from the signal, counts as a failure.
- **Drivers** are the squared correlation of each parameter with the figure. They are rough where a
  response is strongly nonlinear, such as on a filter edge.
- **Repeatable:** the same `--seed` gives the same draws, whatever the number of `--workers`.
- `--tol lna.gain_db=1.5` adds or overrides a tolerance without editing the netlist.

**Correlated tolerances.** Parameters that move together on a real part, a lot or with temperature
can be correlated, at the top of the netlist or with `--corr`:

```yaml
correlations:
  - [lna.gain_db, lna.nf_db, -0.6]       # a hot LNA has less gain and more noise
  - [lna.gain_db, ifamp.gain_db, 0.8]    # the same process, the same lot
```

```
$ python -m hetsim tolerance examples/vhf_noise_match.yaml --tone RF --bw 200kHz --spec 'nf_db<=3.2' \
      --spec 'sfdr_db>=75.5' --corr lna.gain_db,lna.nf_db=-0.6
500 runs, 7 tolerances, 1 correlation, normal, seed 1
figure    nominal     mean    std      min       5%      95%      max  driven by
NF           2.89     2.89   0.14     2.49     2.67     3.13     3.41  lna.nf_db 78%, lna.gain_db 73%
...
correlated, as asked and as drawn (drivers that move together share their influence, so their shares can add to more than 100%):
  lna.gain_db with lna.nf_db: -0.60, -0.60
```

Low gain now comes with high NF, so the NF spreads wider and the yield against NF falls from 99.4 % to
97.8 %. The draws go through a Gaussian copula: correlated normal draws, cut off at 3σ, or mapped to flat
ones for `--dist uniform` with the coefficient corrected so the flat draws keep the one asked for. A set of
coefficients no real parts could have (A like B, B like C, A opposite C) is refused. The table shows each
correlation as drawn. Renaming or deleting a block in the viewers updates the list.

`monte_carlo()` is the same from Python, with `correlations=[("lna.gain_db", "lna.nf_db", -0.6)]`.

## Phase-locked loops and frequency generation

Six blocks make LOs the way hardware does. Wired reference → phase detector → loop filter → VCO →
divider → phase detector, they are a phase-locked loop:

```python
from hetsim import VCO, Circuit, Divider, Load, LoopFilter, PhaseDetector, Source, Splitter

c = Circuit("synthesiser")
c.add("ref",  Source(freq="10MHz", power=0, name="REF"))
c.add("rdiv", Divider(n=100))                                  # 100 kHz at the detector
c.add("pfd",  PhaseDetector(mode="pfd", icp_ma=1, leakage_na=2))
c.add("lf",   LoopFilter(order=3, bw="5kHz", phase_margin_deg=50))
c.add("vco",  VCO(f0="108MHz", kvco="5MHz", fmin="96MHz", fmax="122MHz", power_dbm=10, name="LO"))
c.add("split", Splitter())
c.add("ndiv", Divider(n=1107))
c.add("out",  Load())
c.chain("ref", "rdiv", "pfd", "lf", "vco", "split")           # default ports: pfd.ref, lf.in, vco.tune
c.connect("split.a", "out")                                    # or a mixer's lo port
c.connect("split.b", "ndiv")
c.connect("ndiv", "pfd.fb")

r = c.simulate()
print(r["split.a"].table(ref="LO"))      # LO at 110.7 MHz, with its reference spurs: LO ± REF/100 ...
pll = r.plls["vco"]                      # or c.pll("vco"), without solving the circuit
print(pll.summary())
print(pll.transient(start="98.7MHz").lock_time())
```

| type | what it models |
|---|---|
| `vco` | ports `tune`, `out`. One tone at `f0` + `kvco` × tuning voltage, kept inside `fmin`–`fmax`; `power_dbm`, `harmonics_dbc`, free-running `phase_noise`. A tone arriving at `tune` frequency-modulates it, with Bessel sidebands, so a source wired there makes FM |
| `phase_detector` | ports `ref`, `fb`, `out`. `mode: pfd` is a phase-frequency detector with a charge pump (`icp_ma`), which locks from any offset; `mode: mixer` is a multiplier of `kd` volts per radian, which only pulls in from nearby. `leakage_na` makes the reference spurs, and `noise_floor_dbc_hz` is the 1 Hz-normalised floor from a synthesiser chip's data sheet, and `flicker_corner` where its 1/f noise takes over. `mismatch_pct`, `on_time_ns` and `dead_zone_ps` make the pump a real one, and `compliance_v` with `headroom_v` limits its output voltage. `sensitivity_dbm` is the weakest feedback it counts, for the lock transient |
| `loop_filter` | An integrator, a zero and `order` − 1 further poles, order 1 to 4. Either designed for its loop from `bw` (open-loop bandwidth) and `phase_margin_deg`, or a real passive network from `c1, r2, c2, r3, c3, r4, c4` (`'4.7nF'`, `'1.2k'`), with `r1` for an active one. `pole_ratio` (0.3) spaces a designed filter's extra poles, and `resistor_noise: false` leaves its resistors' thermal noise out |
| `divider` | The strongest input tone at 1/`n` of its frequency: `power_dbm`, `duty` and `max_harmonic` shape the square wave. A fractional `n` is a fractional-N divider, and `sd_order` (1, 2 or 3) the modulator that makes the fraction, with its `modulus`, `seed` and `dither`. `floor_dbc_hz` is the phase-noise floor of its output, which a loop it sits in multiplies by N, with an optional `flicker_corner` |
| `multiplier` | The strongest input tone at `n` times its frequency: `conversion_loss_db` or a fixed `power_dbm`, and `rejection_db` for the other harmonics |
| `comb` | Every harmonic up to `max_harmonic`: `power_dbm`, `slope_db` per line, and `pulse_width_ps` for a sin(x)/x envelope. Follow it with a bandpass to pick a line |

**How a loop is solved.** Before any solve, each VCO's `tune` port is traced back through the loop
filter to a phase detector, and the detector's inputs back to their origins: the VCO itself through
the feedback path, and a source (or another loop's VCO) through the reference path. Dividers and
multipliers on the way set the ratio, so the VCO is put at f_ref ÷ R × N. All three solvers then see
an oscillator at that frequency. A loop that can't lock says why and is shown free-running: the
target outside the VCO's range (it sits at the edge), a missing path, an unstable loop, or a
first-order loop asked to hold too far from `f0`.

**Fractions of a symbol.** A divided tone is a fraction of its symbol: the VCO `LO` through a
divide-by-8 is `LO/8`, its third harmonic `3*LO/8`, and eight of them are `LO` again. Fractions are
kept in lowest terms, so `2*REF/100` reads `REF/50`. The VCO has its own symbol (`name`), so a
receiver's products still read `LO - RF`.

**Loop dynamics** come from the linear model L(s) = Kd · H(s) · 2π·Kvco / (N·s), with Kd the
detector gain and H the loop filter: `pll.bandwidth` (where |L| = 1), `pll.phase_margin`,
`pll.open_loop(f)`, `pll.closed_loop(f)` and `pll.error(f)`. A filter given by `bw` and
`phase_margin_deg` is designed for the loop it sits in and follows when the divide ratio, pump
current or `kvco` changes. A filter given by components keeps its values, so its bandwidth and
margin move with the loop gain, as a real one's do. A margin under 30° and a bandwidth over a tenth
of the comparison frequency each raise a warning.

**A charge pump samples.** A phase-frequency detector puts out one pulse per comparison cycle, so
the loop sees its own gain again at every multiple of the comparison frequency f_pd. With a `pfd`
detector the loop gain is λ(f) = Σ L(f + m·f_pd) over every m, in closed form, and the bandwidth,
margin, peaking, noise and spurs all come from it (`pll.sampled`; `pll.open_loop(f, sampled=False)`
is L alone). A `mixer` detector is on all the time and keeps the continuous loop.

- The images take phase away from a wide loop. A designed filter allows for that: it is built so
  that the sampled loop has the bandwidth and margin asked for. A loop at a hundredth of f_pd is as
  it would be without sampling, and one at a tenth needs a filter a few degrees more generous.
- Some margins can't be had. At a tenth of f_pd about 70° is the most there is, and at a twentieth
  about 80°. A filter asked for more is left as designed, with a warning that says what it comes to
  (`pll.out_of_reach`).
- Past roughly a quarter of f_pd there is no stable loop. Its gain is still above one at f_pd / 2,
  and it is reported as not locked.
- The reference and the detector's noise go through L / (1 + λ), the VCO's through 1 − L / (1 + λ),
  and a line the detector itself makes, such as the pump's ripple or a fractional-N pattern, is left
  as 1 / (1 + λ) of itself: untouched at f_pd and its harmonics (`pll.line_gain(f)`).

**The filter as components.** A designed filter of any order lists the passive network that
realises it behind its charge pump: C1 across the pump, R2 and C2 in series beside it, then R3–C3
and R4–C4 (`lf.components()`). For order 3 it is the solution with the largest C3, and for order 4
the largest C4, since the VCO's own input capacitance is added to the last one. The extra poles are
spaced by `pole_ratio`, 0.3 unless told otherwise. Resistors and capacitors can't put two poles in
the same place, so at `pole_ratio: 1` there is no network and the summary says so. A capacitor
under 1 pF raises a warning: that is less than the board's own, so use a lower order, more pump
current or a narrower loop.

Poles close together cost noise. At `pole_ratio: 0.6` the fractional-N example's fourth-order filter
needs 12 kΩ in its last section where 0.3 needs 615 Ω, and that resistor alone takes the loop's rms
phase error from 0.17° to 0.29°.

**Reference spurs** are not a separate estimate: the detector puts its ripple on the tuning line as
a wave like any other (the charge pump's leakage pulses at the comparison frequency and its
harmonics, or a mixer-type detector's sum frequency), the loop filter attenuates it, and the VCO turns
what arrives into FM sidebands, less what the loop takes back. The tone and time-domain solvers
agree on them within 0.1 dB, and `pll.spurs()` gives the same figures. Probe `lf.out` to see the
ripple itself.

**Phase noise.** In a locked loop the VCO's tone carries the loop's phase noise: the reference's
profile raised by 20·log(f_vco / f_ref) and the detector's floor raised by 10·log(f_pd) + 20·log(N),
both through the loop's lowpass, plus the VCO's own profile through its highpass. Two more join them:

- `filter`, the loop filter's resistors. Their thermal noise at the tuning pin is 4kT·Re(Z), with Z
  the network's impedance seen from the VCO, and the VCO turns it into phase, less what the loop
  takes back. It peaks near the loop's corner. More pump current means smaller resistors for the
  same loop, 3 dB less noise for each doubling.
- `divider`, each divider's `floor_dbc_hz`, taken to the detector through whatever divides after it
  and multiplied by N like the detector's own floor.

A `flicker_corner` on the detector or a divider raises its floor by 1 + corner / offset: 10 dB a decade
below the corner, as a chip's 1/f noise does, and flat above it.

`pll.noise` holds each contribution, `pll.integrated_noise()` the rms phase error and jitter. Everything downstream
uses it as it would a source's profile: the RBW trace, `phase_noise_skirts()`, reciprocal mixing
and the time-domain solver. Profiles are carried past their ends on their end slopes inside the
loop, so the VCO's unlisted close-in noise is what the loop removes rather than a step in the result.
A multiplier or comb raises its input's noise and spurs by 20·log(n), and a divider lowers them by
the same.

**Lock transient.** `pll.transient(start=...)` runs acquisition from the VCO sitting at another
frequency: frequency, tuning voltage and phase error against time, with `lock_time(tol)` and
`cycle_slips`. It is a behavioural, phase-domain model. The detector's output is averaged over each
time step and the loop filter is solved exactly, so pull-in, cycle slipping, overshoot and settling
are there, and the ripple inside one reference cycle isn't. A phase-frequency detector has no memory
of whole cycles: its error stays within one cycle either way and starts again from zero at each slip,
so its output always has the sign of the frequency error and the loop is steered in from any distance
without overshooting for it; `cycle_slips` counts the wraps. For small steps it matches the linear
closed loop's step response within 0.2 % of the step (1.2 % with an order-1 filter). A mixer-type detector fails to pull in from far away, as
a real one does.

The detector sees the feedback signal's real frequency: a mixer's difference is its size, so an offset
loop's sense turns round when the VCO crosses the offset oscillator. Give the detector `sensitivity_dbm`
and the transient also follows the feedback signal's level through the filters on its way: below the
sensitivity the detector has no feedback, and a phase-frequency detector then drives flat out towards a
faster one (a mixer type drives nothing). That pulls a VCO back into an IF filter from one side and
runs it to the end of its range from the other. `Transient.lost` marks when, and `dropouts` counts the
spells. The level at lock comes from a solve of the circuit.

With the same 5 kHz bandwidth and 50° margin, from `examples/pll_example.py`:

| Loop filter order | Spur at 100 kHz | At 200 kHz | Lock, 98.7 → 110.7 MHz |
|---|---|---|---|
| 1 | −65.4 dBc | −71.4 dBc | 888 µs |
| 2 | −80.4 dBc | −92.4 dBc | 486 µs |
| 3 | −83.6 dBc | −100.5 dBc | 525 µs |
| 4 | −83.4 dBc | −101.9 dBc | 594 µs |

The fourth pole sits above the third (`pole_ratio` 0.3), past the first spur, so it helps the higher
harmonics and not the first.

![Left: the frequency error overshooting by 3 MHz and settling within 1 ppm after 0.5 ms. Middle: open-loop gain crossing 0 dB at 5 kHz and levelling off towards half the comparison frequency, and the closed loop peaking 3 dB just below the crossing. Right: phase noise by contribution: the VCO's own sets the total from 200 Hz up, peaking at -84 dBc/Hz near 3 kHz, with the loop filter's resistors 10 dB under it and the detector 20 dB under.](examples/pll_loop.png)

```
python -m hetsim pll examples/pll_synthesiser.yaml --noise                 # lock, margin, spurs, phase noise, lock time
python -m hetsim pll examples/pll_synthesiser.yaml --from 98.7MHz --plot pll.png
```

**Fractional-N.** A divider with a fractional `n` and `sd_order` runs its sigma-delta modulator cycle
by cycle (`hetsim/fracn.py`): 1 is a plain accumulator, 2 and 3 are MASH 1-1 and 1-1-1. The timing
error of each divided edge goes through the phase detector and onto the tuning line, as the reference
ripple does, so its spurs come out of all three solvers, labelled as fractions of the reference
(`LO + REF/32`).

- A fraction that repeats soon is spurs. 1/4 from an accumulator is a sawtooth of one VCO cycle at
  a quarter of the comparison frequency, 2π / (4·sin(π/4)) rad at the VCO before the loop filters it,
  and the solvers give exactly that.
- A fraction that runs for thousands of cycles is noise. It joins the loop's phase noise as its
  own contribution, `modulator`, and matches the textbook density
  (2π)² / (12·f_pd) · (2·sin(π·f / f_pd))^(2·(order − 1)) within 2 dB. The 24 lines that reach the VCO
  most strongly are still listed as spurs.
- `modulus` sets the accumulators' size. The default is the fraction's own denominator.
- `seed` is what the accumulators hold at the start: one number for the first, or a list with one
  for each. With a modulus larger than the fraction needs, an odd seed in the first lengthens the
  pattern, and its lines get weaker and closer together. A larger modulus alone doesn't: unseeded,
  1/4 is the same eight-cycle pattern in a modulus of 4 or 4096.
- `dither: true` adds a random least significant bit to the first accumulator's input each cycle,
  first-differenced so that the fraction stays exact. The pattern no longer repeats and its lines
  become noise. The dither is one step of the modulus, so it wants a large one: in a modulus of 16 it
  is white noise of a sixteenth of a cycle, far above the modulator's own inside the loop.
- A pattern that repeats within 32768 cycles is lines; a longer one, or one that doesn't repeat, is
  noise alone.

For 48.3125 × 50 MHz (5/16) with MASH 1-1-1, from `examples/pll_example.py`:

| Divider | Pattern | Worst fractional spur | Noise at 10 kHz | rms phase |
|---|---|---|---|---|
| as it is | 32 cycles | −78.9 dBc at 3.125 MHz | −111.4 dBc/Hz | 0.17° |
| modulus 4096, seed 1 | 8192 cycles | −92.8 dBc at 604.2 kHz | −111.4 dBc/Hz | 0.17° |
| modulus 65536, seed 1 | not repeating | none | −111.4 dBc/Hz | 0.17° |
| dither, modulus 16 | not repeating | none | −98.9 dBc/Hz | 1.21° |
| dither, modulus 65536 | not repeating | none | −111.4 dBc/Hz | 0.17° |
- Without `sd_order` the fraction is ideal: the average frequency, and nothing else.

**A real charge pump.** Three parameters of `phase_detector` (in `pfd` mode) take it away from the ideal:

| Parameter | What it does |
|---|---|
| `mismatch_pct` | The up pump above the down pump. The detector's gain then differs for early and late edges, and that bend at zero folds a fractional-N modulator's high-frequency pattern down into the loop bandwidth, as spurs and as noise |
| `on_time_ns` | Both pumps conduct this long every cycle (the anti-backlash pulse). With mismatch that is a charge per cycle, which the loop cancels with a pulse beside it: a reference spur of 2π·k · mismatch · I · (on time · f_pd)² at harmonic k, so it matters at high comparison frequencies |
| `dead_zone_ps` | Timing errors smaller than this make no pulse. With nothing to hold the error outside it the loop has no gain and is reported as not locked; leakage, the loop's own noise or a fractional divider's pattern hold it out, wholly or in part |

| `compliance_v` | `[low, high]`: the voltage range the pump can drive. A channel that needs a tuning voltage outside it can't lock, and the VCO sits where the pump runs out |
| `headroom_v` | Over this much at each end of the range, the pump driving towards that end loses its current, linearly to none: the up pump near the top, the down pump near the bottom. 0 is a hard edge |

`mismatch_pct` may also be a table, `[[volts, percent], ...]`, against the pump's output voltage, as a
data sheet plots it. The pump's voltage is the tuning voltage over any gain between the filter and the
VCO, so set the VCO's `v0` to put the band where the pump is (`pll.v_pump`, `pll.pump_share`).

The loop's integrator forces the pump's mean output to zero, which sets the standing phase offset the
detector sits at (`pll.tau0`), and the bend or dead zone is felt around that point. The detector's
gain there against the ideal is `pll.kappa`. A loop filter given by `bw` is designed for that gain;
one given by components gets a narrower loop. A pump that has lost current near the end of its range
is the exception: the filter is designed for its full current, as a real one is, so the loop narrows
there. The lock transient uses the same characteristic. It models the filter's network itself, so the
pump sees the voltage on its own node, which runs ahead of the tuning voltage while it charges, and
never takes it past the end of the range.

Across the band of `examples/pll_example.py`'s synthesiser, with a 5 V pump (0.5 to 4.5 V, 0.6 V of
headroom, mismatch from −6 % to +6 % across the range, 2 ns on time):

| Channel | Pump voltage | Up / down pump | Mismatch | Loop | Reference spur | Lock, 1 MHz hop |
|---|---|---|---|---|---|---|
| 97 MHz | 0.30 V | | | not locked: past the pump's range | | |
| 99 MHz | 0.70 V | 100 % / 33 % | +96 % | 3.54 kHz, 48° | −78.9 dBc | 740 µs |
| 108 MHz | 2.50 V | 100 % / 100 % | 0 % | 5 kHz, 50° | −83.8 dBc | 475 µs |
| 117 MHz | 4.30 V | 33 % / 100 % | −96 % | 3.54 kHz, 48° | −77.4 dBc | 545 µs |
| 118 MHz | 4.50 V | | | not locked: past the pump's range | | |

The VCO tunes 96 to 122 MHz, but the pump holds only 98 to 118 MHz, and the last megahertz at each
end has a narrower loop and stronger spurs.

For 48.2517 × 50 MHz with a 100 kHz loop, from `examples/pll_example.py`:

| Modulator | Pump | Worst fractional spur | Reference spur | Noise at 1 MHz | rms phase |
|---|---|---|---|---|---|
| none (ideal fraction) | ideal | none | none | −131.2 dBc/Hz | 0.17° |
| accumulator | ideal | −23.7 dBc at 340 kHz | none | −121.7 | 0.61° |
| MASH 1-1 | ideal | −66.2 dBc at 172.5 kHz | none | −119.9 | 0.24° |
| MASH 1-1-1 | ideal | −92.6 dBc at 645 kHz | none | −130.5 | 0.17° |
| MASH 1-1-1 | 5 % mismatch, 1.5 ns on | −55.8 dBc at 32.5 kHz | −159.9 dBc | −126.4 | 0.36° |
| MASH 1-1-1 | ...and a 150 µA offset current | −92.6 dBc at 645 kHz | −123.5 dBc | −130.5 | 0.17° |
| MASH 1-1-1 | 100 ps dead zone | −35.8 dBc at 117.5 kHz | none | −111.1 | 1.93° |

The offset-current row is the usual cure, and the model shows why it works: a steady current on the
tuning line (`leakage_na`) moves the standing offset until the whole pattern lies on one pump, clear
of the bend, at the price of a larger reference spur.

**Offset loops.** A `mixer` or `iq_mixer` in the feedback path is followed: its other input is traced
to its own source or VCO, and the loop locks where the mixer's product, after any dividers, meets the
reference. A VCO mixed with a 1 GHz oscillator, with the difference divided by 5 and compared with
10 MHz, locks at 1.05 GHz, and the feedback reads `LO/5 - OFF/5`.

- The loop gain is the divider's 5, not f_vco / f_pd = 105, so an offset loop gets a wide bandwidth
  from a low divide ratio. `pll.n` is that ratio and `pll.offset` what the mixer subtracts.
- The offset oscillator's phase noise reaches the VCO as its own contribution, by its share of the
  VCO's frequency, through the loop's lowpass.
- A mixer makes a sum and two differences, so there can be several lock points. The one inside the
  VCO's range is taken, or the nearest to `f0` with a warning if more than one is. When the VCO sits
  below the offset oscillator, the summary says that the detector's sense is reversed.

**Choosing the loop filter.** `pll.peaking` is how far the loop's two responses rise above one at its
corner, in dB: the closed loop's rise lifts the reference's and detector's noise there, and the error
response's rise lifts the VCO's. Together they are the bump in the phase noise at the loop bandwidth
and the overshoot in the lock transient, and more phase margin lowers both: the larger of the two is
about 3.2 dB at 45°, 2.7 dB at 50°, 1.8 dB at 60° and 1.1 dB at 70° for a loop at a twentieth of its
comparison frequency.

`pll.noise_hump` is what that looks like in the output: how far the phase noise climbs back up as the
offset grows, in dB, and 0 for a profile that only falls. Peaking is one cause. The larger one is a loop
too narrow to hold its VCO down to the loop's own floor, which leaves the VCO's noise standing above
that floor at the corner whatever the margin.

`optimise_loop_filter(circuit, vco)` chooses the bandwidth and phase margin for a loop:

```
python -m hetsim pll examples/pll_offset_loop.yaml --optimise --max-hump 1 --from 1.03GHz
```

- Every bandwidth up to a tenth of the comparison frequency is tried with each phase margin from
  45° to 85°, as a filter designed for the loop, at the order of the filter that is there.
- A candidate must lock, have the margin it was asked for (a wide loop behind a sampling detector
  can't have the larger ones), and keep its peaking within `max_peaking_db` (1.5 dB unless told otherwise).
  When they are given, it must keep its worst spur below `max_spur_dbc` and its noise hump within
  `max_hump_db`: that last is the one to set for a profile that falls away flat.
- The least rms phase error wins. Candidates within 3 % of it (`noise_slack`) are timed locking
  from `start`, and the quickest is chosen.
- The table shows the loop before and after, the best at each margin, which limit ruled the others
  out, how wide a loop each margin allows, and the line to put in the netlist. Both viewers have it as **Optimise loop filter** beside
  **PLL loop**, with charts of rms phase error, noise hump and worst spur against bandwidth. Its
  **Apply** button writes the choice into the netlist (order, `bw`, `phase_margin_deg` and a
  `pole_ratio` other than 0.3), in place of the filter's design or components and keeping its other
  settings, as one edit that Undo takes back.

Without a spur limit it takes all the bandwidth the comparison frequency allows whenever the loop is
cleaner than the VCO, and the reference spur rises with it, so give `max_spur_dbc` when spurs
matter. Flat noise and a quick final settle pull against each other: more margin flattens the corner
and lowers the overshoot, and its slower zero lengthens the tail. `max_peaking_db`, `max_hump_db` and
`noise_slack` (`--max-peaking`, `--max-hump`, `--noise-slack`) set where that trade lands.

A flat profile needs a loop wide enough to reach the offset where the VCO's own noise has fallen to
the loop's floor, and the bandwidth may be no more than a tenth of the comparison frequency. When that
is too little, the only flat answer left is a narrow loop that follows the VCO's skirt, at many times
the noise; the table then says what the hump limit cost and to compare at a higher frequency, and
when nothing qualifies the error says the same.

**Divider or mixer in the feedback path.** `examples/pll_divider_vs_mixer.py` builds 1.05 GHz both ways,
from the same 10 MHz reference, detector (a 5 mA charge pump) and VCO: divided by 105 and compared at 10 MHz
(`pll_divider_loop.yaml`), and mixed with a clean 1 GHz oscillator, the 50 MHz difference compared
as it is with the reference times 5 (`pll_offset_loop.yaml`). With one loop filter specification for
both, 200 kHz and 50°:

| | Divider loop | Offset (mixer) loop |
|---|---|---|
| Feedback | `LO/105` | `LO - OFS` |
| Comparison frequency | 10 MHz | 50 MHz |
| Reference noise at the output | × 105, +40.4 dB | × 5, +14.0 dB |
| Detector noise at the output | × 105: −114.5 dBc/Hz | as it is: −148.0 dBc/Hz |
| Phase noise at 1 kHz / 10 kHz / 100 kHz | −104.2 / −111.5 / −109.8 dBc/Hz | −114.9 / −130.0 / −117.1 dBc/Hz |
| rms phase, 100 Hz to 10 MHz | 0.154° (407 fs) | 0.074° (195 fs) |
| Reference spur | −132.6 dBc at 10 MHz | −214.7 dBc at 50 MHz |
| Loop filter gain for the same bandwidth | 1 | 1/105, −40.4 dB |
| Other spurs | none | the offset oscillator, at −100 dBc with a 40 dB buffer and −60 dBc without |
| Lock points | one | two, 950 MHz and 1.05 GHz; the VCO's range chooses |
| Locking from 20 MHz away | 190 kHz at the detector: no cycle slips, 12 µs | 20 MHz at the detector: 659 cycle slips, 75 µs |

What the mixer buys is the low N: nothing divides the VCO, so the loop multiplies the reference's
noise by 5 instead of 105 and the detector's not at all, and needs 40 dB less filter gain, which takes
the reference spur down with it. What it costs:

- **A second oscillator, whose noise goes to the output as it is.** The offset loop is 18 dB quieter
  at 10 kHz here because its 1 GHz oscillator is that good. With one 20 dB noisier the loop's rms
  phase error is 0.33°, twice the divider loop's.
- **A new spur.** The offset oscillator leaks back through the mixer and the splitter to the output.
- **More than one lock point**, and a detector whose sense reverses on the other side.
- **Harder acquisition.** The frequency error reaches the detector undivided, a hundred times the
  loop bandwidth here, so the loop slips cycles all the way in where the divider loop pulls straight
  in. With a bandpass IF filter, 50 MHz and 20 MHz wide, and a detector needing −10 dBm, it also
  loses the signal: from 1.03 GHz the detector drives the difference up into the filter and the loop
  locks in 6 µs, but from 1.07 GHz it drives it further out, and the VCO ends at the top of its range.
  Such loops are steered close first.
- **A filter that isn't interchangeable.** The divider loop's order-2 filter, as components, gives
  the offset loop 3.4 MHz of bandwidth and 8° of margin.

One specification doesn't suit both, and the offset loop shows it: a hump of VCO noise at its corner,
14 dB above its own floor, and a lock that slips 659 cycles on the way in. The netlists carry a
filter chosen for each by the optimiser, with the noise hump held to 1 dB (and the divider loop's
reference spur to −115 dBc):

| | Filter | Peaking | Noise hump | Noise at 300 kHz | rms phase | Reference spur | Lock from 20 MHz away |
|---|---|---|---|---|---|---|---|
| Divider loop, 200 kHz, 50° | as above | 2.7 dB | 2.3 dB | −113.5 dBc/Hz | 0.154° | −132.6 dBc | 12 µs, 5.5 MHz overshoot |
| Divider loop, its own | 160 kHz, 70°, order 3 | 1.2 dB | 1.0 dB | −116.5 dBc/Hz | 0.133° | −126.7 dBc | 39 µs, 2.4 MHz overshoot |
| Offset loop, 200 kHz, 50° | as above | 2.7 dB | 13.8 dB | −119.9 dBc/Hz | 0.074° | −214.7 dBc | 75 µs, 659 cycle slips |
| Offset loop, its own | 5 MHz, 70°, order 2 | 0.7 dB | 0.3 dB | −142.7 dBc/Hz | 0.036° | −124.9 dBc | 5.7 µs, 0.6 MHz overshoot |

As parts, the divider loop's filter is C1 69 pF, R2 1.07 kΩ, C2 5.3 nF, R3 2.78 kΩ, C3 26 pF, and the
offset loop's C1 4.0 pF, R2 306 Ω, C2 2.9 nF.

- **The offset loop wanted bandwidth, and a comparison frequency that allows it.** Its floor is
  near −143 dBc/Hz, which the VCO's own noise doesn't reach until about 3 MHz out, so only a loop
  wider than that is flat. Comparing at 50 MHz allows 5 MHz. A loop that wide can have 70° of margin
  and no more, because its detector samples; that is enough to leave the corner flat: −142.9 dBc/Hz
  at 100 kHz and −142.8 at 1 MHz, then falling. The lock is thirteen times quicker with no slips.
  The price is the reference spur, up from −215 to −125 dBc. It is an order-2 filter because a third
  pole would sit far above the comparison frequency, on a capacitor under 1 pF.
- **The divider loop's hump was peaking.** Its floor is the reference and the detector times 105,
  which no filter moves, and it meets the VCO near 100 kHz, inside the loop already. 70° of margin
  in place of 50° takes the hump from 2.3 to 1.0 dB and the overshoot from 5.5 to 2.4 MHz. The
  slower zero that comes with the margin lengthens the tail: 39 µs to settle within 1 ppm, where the
  peakier loop took 12. The quietest flat choice, 161 kHz at 75°, takes 53 µs for 2 % less phase
  error; `noise_slack=0.05` (`--noise-slack 0.05`) is what prefers the quicker one.
- **The pump current is part of the filter.** With 1 mA the same loop needs resistors five times
  larger, 5.3 kΩ and 13.9 kΩ, and their noise takes the divider loop's hump from 1.0 to 1.6 dB. Both
  netlists use 5 mA.

![Left: phase noise of both loops with one filter for both, dashed, and with a filter for each, solid. With its own filter the offset loop falls to -143 dBc/Hz by 100 kHz and stays within 1 dB of that to 2 MHz, where the same filter for both left a 14 dB hump peaking at -116 dBc/Hz near 150 kHz; the divider loop's 2 dB bump at 150 kHz flattens to a plateau near -110 dBc/Hz. Middle: the offset loop's noise by contribution with its own filter: the offset oscillator below 5 kHz, then the reference times 5, with the detector 2 dB below it and the VCO 4 dB below out to the loop's corner, and the loop filter's resistors 20 dB under those. Right: frequency against time while locking from 20 MHz away. With the same filter the offset loop is pulled in steadily through 659 cycle slips for 75 microseconds; with its own it settles in 6. The divider loop settles in 12 with 5.5 MHz of overshoot before, and in 39 with 2.4 MHz after.](examples/pll_divider_vs_mixer.png)

**Without a loop.** A `vco` with nothing behind `tune` is an oscillator at `f0`. A `multiplier` or a
`comb` with a bandpass makes a fixed LO from a clean reference (`examples/comb_multiplier_lo.yaml`),
and a `divider` makes a prescaled or half-rate LO. These three take the strongest input tone as
their carrier, and they limit: other tones near it count as its phase modulation and scale with it,
a pair of sidebands in full and a lone one by half on each side.

**What isn't modelled:** a fractional divider with another divider or a mixer between it and the
detector, and noise above half the comparison frequency folding back into the loop. The lock
transient is averaged over comparison cycles, so it is smoother than a real one in a loop wider
than a tenth of the comparison frequency. An unlocked loop's beat note isn't put on the spectrum; the
transient shows it.

## Analysis in the viewers

Both viewers have all of this for the circuit as the sliders have it: in the desktop app under
**Analysis > Noise figure, VSWR, budget and PLL…**, and in the browser viewer behind the **Analysis**
button. Text tables come with charts where there is a curve to draw: NF and gain across a band, VSWR
and return loss across frequency, each figure against a varied parameter, and the share of Monte
Carlo runs at or below each value of a figure. Each chart holds one measure, and a list picks
between them. Monte Carlo runs while you wait, so start with few runs on a large circuit.

**PLL loop** gives a loop's summary with six charts: frequency error, tuning voltage and phase
error while locking, loop gain and phase, and phase noise in the loop against the VCO free-running.
The schematic draws the new blocks with their own symbols, and both viewers show a line for each
locked loop under the plots (`vco: locked at 110.7 MHz (1107 × 100 kHz), loop bandwidth 5 kHz...`).
Drag the divider's `n` to retune, or the loop filter's `bw`, `phase_margin_deg` and `order` to watch
the spurs and the phase-noise skirt move. An output wired to an input on its left, as a loop's
feedback is, is routed round the blocks.

**Flip.** Select a block and press **H**, or the **Flip** button, to draw it right to left: its
inputs on the right and its outputs on the left, with the symbol mirrored and its lettering left
readable. A feedback divider then sits under its loop with the signal running back the way it does.
The netlist keeps it as `flip: true` in the block's `layout` entry, and flipping is undone like any
edit. It changes the drawing only.

**Block palette.** The **Blocks** button shows a palette beside the schematic, with every block type
drawn with its symbol and grouped by family. Click one to add it at the centre of the view, or drag
it onto the schematic to place it. It replaces the old add-block menu, and its open or closed state
is remembered.

**Family colours.** Each family has its own colour, on the palette and on the schematic, where a
block wears it as its outline and as a tint inside:

| Family | Blocks | Colour |
|---|---|---|
| Oscillators | `source`, `vco` | blue |
| Mixers | `mixer`, `iq_mixer` | orange |
| Filters | `filter`, `ideal_filter`, `sparam` | aqua |
| Amplifiers | `amplifier` | yellow |
| Loop | `phase_detector`, `loop_filter` | magenta |
| Converters and instruments | `adc`, `detector`, `xyplot` | green |
| Frequency | `divider`, `multiplier`, `comb` | violet |
| Passive | `attenuator`, `splitter`, `line`, `load` | grey |

The seven hues are a colour-blind-safe sequence, each with a light and a dark step. Colour is never
the only cue: the symbols differ and every block is named. Symbols and lettering stay in the text
colour. A selected block is marked by a dashed ring round it, not by its outline, so selection
reads the same on every colour.

**Inputs and outputs.** A port that takes a signal in is a ring, and one that drives a signal out is
an arrowhead pointing the way the signal leaves. Both fill in when wired. Hovering names the port
and its role.

## Comparing architectures

`iq_mixer` and `adc` let a superhet be compared with image-reject and direct-conversion receivers:

```
$ python -m hetsim budget examples/rx_superhet.yaml examples/rx_direct_conversion.yaml --tone RF --bw 200kHz --offset 1MHz
```

**`iq_mixer`.** One sideband comes through at the conversion loss. The other is down by the image
rejection from the imbalances, (1 + 2g·cos φ + g²) / (1 − 2g·cos φ + g²), which is infinite until
you give one. Noise at the image is cancelled the same way, so there's no 3 dB penalty behind an LNA.

- The tone solver uses this closed form per product. The time-domain solver runs real I and Q branches.
  The two agree on wanted and image levels, third-harmonic responses and IM2.
- It is one block, not separate I and Q ports, because the noise analysis adds in power and can't
  show two wires cancelling: noise on two wires would add (stage 3 in the roadmap). Filters inside the I and Q branches
  can't be modelled, and only one `adc` is drawn for a complex baseband.
- Set `iip2_dbm` for direct conversion: IM2 lands in the channel, and the budget reports IIP2 at the
  mixers. A `flicker_corner` on the mixer raises its own noise near DC (see Noise figure). DC offset
  isn't modelled, and a product exactly at DC is dropped, so place the signal a little off the LO.

**`adc`.** The tone solver folds every tone into the first Nyquist zone, so an alias shows as a
labelled product, and `hetsim responses` finds alias responses. The time-domain solver samples, clips
and quantises for real, and its measured SNR matches 6.02·bits + 1.76 dB.

- **Noise:** the floor is full scale less the SNR, spread over the Nyquist band. Noise from every zone
  up to `analog_bw` folds in unless a filter stops it, so a missing anti-alias filter shows in the NF.
- **In the budget:** full scale sets input P1dB, and `hd3_dbc` sets an intercept. It clips only in the
  time-domain solver; the tone solver warns instead.
- **Filters after it** count as analogue for noise, so they add a little kT0 that a digital filter wouldn't.

## Time-domain / FFT solver

`c.simulate_td()` (or `--solver td` on the CLI) runs the same circuit or netlist
with sampled waveforms instead of tone lists.

```python
r = c.simulate_td(resolution="100kHz")      # every option is optional
print(r.plan)                                # fs, N, Nyquist, how high the products reach
print(r.summary("iff.out", min_dbm=-150))    # FFT bins, labelled with tone-solver products
x = r.waveform("iff.out")                    # volts into 50 ohms, period 1/resolution
```

**Coherent grid.** The record is exactly one period of the slowest common
frequency. The bin spacing defaults to the GCD of all source frequencies, so every
tone sits on a bin: no window, no leakage, and bin power is tone power.
Filters multiply each bin by their complex response, including phase. Amplifiers
and mixers act sample by sample. Two-way waves link the blocks: by iteration in a chain
with no reflections, and with the linear network solved directly per bin when a port
reflects. Either way the result is the exact periodic steady state.

**Sampling plan.** The tone solver runs first and finds how high the significant
products reach (within `alias_db`, default 120 dB, of the strongest). The sample
rate is then set to cover them, and anything that would alias is reported. The
`td` options are `resolution`, `fmax`, `fs`, `oversample`, `alias_db`,
`max_samples`, `impedance` and `seed`. They can go under `settings: td:` in a
netlist.

**What the TD solver shows that the tone solver can't:**
- Products in the same bin add with their phases. In the VHF example, the wanted
  signal, the image-frequency signal and the blockers' IM3 share the 10.7 MHz bin,
  and come out about 2 dB under their power sum. Source phases can be set per tone
  (`phase` in degrees); otherwise they are fixed pseudo-random values from `seed`.
- Full nonlinear interaction: products of products, triple beats, IM5 and above,
  and compression driven by instantaneous peaks.
- Real waveforms, ready for later noise, phase-noise or demodulation work.

**The TD block models** use the same parameters as the tone models. They are
calibrated so the two solvers agree for small signals, within 0.05 dB in the tests.
- **Amplifier:** cubic polynomial from OIP3/OIP2, plus a sample-wise Rapp limiter
  set from OP1dB. Near compression the limiter adds 5th-order distortion, so IM3
  rises above the ideal 3:1 line (`examples/td_vs_tone.py`).
- **Mixer:** each spur-table entry (m, n) becomes cos(m·φ_LO)·xⁿ. With several
  tones present, those terms also make the intermods they physically imply.
  `lo_waveform: square` gives a hard-switched mixer in both solvers.

**Limit.** It samples at RF, so N ≈ 2.5 · fmax / resolution. Fine up to a few
million samples. Tones that share no coarse common grid need a coarser
`resolution`, with sources moved onto it.

## Desktop app

```
pip install 'hetsim[desktop]'                         # PySide6
python -m hetsim app examples/vhf_single_conversion.yaml
python -m hetsim app                                  # or hetsim-app: opens on the start page
```

Opened without a netlist, the app shows a start page with **New circuit**, **Open
netlist…**, recent files and (in a source checkout) the examples. You can also drop a
netlist file on the window. A new circuit starts as one source wired to a load; build
it from the block palette and give it a file with **Save As**. The File menu has New
(Ctrl+N), Open (Ctrl+O), Open Recent, Save (Ctrl+S, which applies text waiting in the
netlist editor first), Save As (Ctrl+Shift+S), Export netlist (with the current slider
values), and Close (back to the start page). Saving as `.json` writes JSON.

**Panels.** Every panel is a dock: Parameters, Netlist, Blocks (the palette), Schematic, Spectrum,
X/Y plots, Waveform and Messages.

- **Resize** by dragging the edge between two panels.
- **Move** a panel by its title bar to another edge of the window, or beside or under another panel.
- **Stack** panels by dropping one on another: they share the place as tabs.
- **Float** a panel as a window of its own by dragging it off the main window, by double-clicking
  its title bar or with the title bar's float button. A floating panel can go on another screen, and
  it still follows the sliders. Dock it again the same way.
- **Close** a panel with its title bar's button, and bring it back from the **View** menu, which
  lists every panel. The toolbar's Schematic, Netlist and Blocks buttons show and hide theirs.
- **View > Reset panel layout** puts everything back where the app first shows it.

The arrangement and the window's size are remembered between runs. The Netlist panel starts as a tab
behind Parameters, and the X/Y plots panel appears when the circuit has an X/Y plot block.

A native window (PySide6) with everything the browser viewer below has: parameter
sliders, schematic editor, spectrum and waveform, band sweeps, RBW trace and phase
noise, the netlist text editor. It needs no server and no browser: the window drives
the same `ViewerModel` in-process and simulates on a worker thread, where the newest
request wins, so dragging a slider stays smooth. Band sweeps use the worker processes
as in the viewer; `--workers 1` keeps everything in one process. It follows the
system's light or dark palette.

The parameter panel shows one block at a time: the block selected on the schematic, or
chosen from the menu at the top of the panel. On the schematic, each block shows its
critical values under its name (an amplifier's gain, OIP3 and P1dB, a mixer's conversion
loss, LO drive and IIP3, a filter's band, family and order, a source's tones). They follow
the sliders.

**Animated sweep.** With a tone in sweep mode (on an RF source or an LO), the sweep toolbar
plays the sweep: ▶ steps the swept tones through it, a full simulation per frame, and the
spectrum, the waveform and the detector readings follow. The current step is marked on
every band-sweep track and X/Y trace. Drag the step slider to scrub. Set the speed in
frames per second and choose whether it loops; ■ returns to the tones' own frequencies.
Frames reuse the last sweep rather than recomputing it.

**Detector and X/Y plot** (block types in the palette, under Converters and instruments):
- `detector` terminates whatever arrives at `in` and reads its power, over an optional
  `fmin`–`fmax` band. `detect: peak` gives the strongest single product (a peak
  detector); `total` gives the power sum (a power meter). `scale: log` (the default)
  reads in dBm. `scale: linear` reads in volts: the peak amplitude of a sine carrying
  that power into 50 Ω, √(2RP), and 0 V with nothing in band, like a linear or
  envelope detector. The reading shows under the block, and the X/Y plot's y axis
  follows the scale (dBm down to the floor, or volts from 0).
- `xyplot` draws one detector's reading against one swept tone's frequency, a point
  per band-sweep step, in its own tab under the spectrum. It always spans the whole
  swept band: with "steps on output grid", which keeps only the steps that put the
  anchor in its window, the X/Y plots get their own even sweep with the same number of
  steps.
- Wiring uses **control ports**, drawn as diamonds with dashed wires: wire a source's
  `sweep` port to the plot's `x`, and the detector's `out` to its `y`. Control ports
  carry no RF, connect only to each other, and aren't offered as probe points.

With the LO swept and a detector behind the IF filter, the X/Y plot is a swept
spectrum analyser's display: a plateau wherever an input (wanted, image, blocker or
spur) converts into the detector's band.

```yaml
  det1: {type: detector, detect: peak, fmin: 10.6MHz, fmax: 10.8MHz}
  xy1:  {type: xyplot}
chain: [ant, pre, lna, mix, iff, ifamp, det1]
wires:
  - [lo.out, mix.lo]
  - [lo.sweep, xy1.x]
  - [det1.out, xy1.y]
```

From Python: `from hetsim.desktop import run; run(circuit=c)`.

## Live viewer

```
python -m hetsim view examples/vhf_single_conversion.yaml        # opens http://127.0.0.1:8765/
python -m hetsim view examples/hf_dual_conversion.yaml --port 9000 --no-browser
```

The viewer opens a page in your browser. The left side lists a control for every
parameter of every block in the netlist. The right side shows the FFT at any port,
and it recomputes as you drag. Optional parameters, such as a mixer's IIP3 or an
amplifier's OP1dB, have a checkbox that switches them in or out.

- **Colours.** Fundamental mixer products are orange, both stems and sweep tracks.
  That means the 1×1 conversion of each signal tone through the LOs (`LO - RF`,
  `LO2 + RF - LO1`, `LO - B1`, `LO1 - RF~3`). LO-by-LO leakage (`LO2 - LO1`),
  intermods and m×n spurs stay blue (stems) or aqua (tracks). LOs are found by
  tracing back from each mixer's LO port. A time-domain bin takes the colour of its
  strongest product. Tone-solver rings are grey.
- **Phase noise editor.** Each cw, tune or sweep tone has an optional "phase noise"
  row. Tick it to get a table of offset / dBc/Hz points to edit, add (a decade out,
  10 dB lower) or remove, plus ±5 dB buttons that shift the whole profile. A new
  profile starts from an example shape for you to edit; it is not a model of any
  real oscillator.
- **RBW trace.** RBW (1 kHz to 3 MHz) draws the spectrum as a swept analyser
  would. Each line goes through a Gaussian RBW filter (−3 dB at ±RBW/2), and a peak
  detector per display point keeps narrow lines from being missed. Phase noise is
  added as density × noise bandwidth. The stems fade underneath and stay
  hoverable. The **Phase noise** switch (shown when a source has phase noise) turns
  it off for comparison.
- **Noise floor.** The **Noise** switch draws the thermal noise floor at the probe as
  a dashed line: per Hz on the tone solver's spectrum, and in one bin's bandwidth on
  the time-domain solver's, where a tone's power is that of one bin too. With an RBW
  it is added into the trace as density × noise bandwidth, as an analyser shows it.
  It covers the zoomed span, or from 0 to just past the strongest tones.
- **Reflections.** A `filter` has a **reflection** menu: `vswr` (a number, or none) or
  `reactive`. A `sparam` block's offers `vswr` or `file`, its S11 and S22. Per-port
  `vswr` and tables are still edited in the netlist. The header's **Phase** menu
  picks the tone solver: `coherent` (the default) or `power`, the estimate, which is
  `settings: coherent`. The status line says when the estimate ran. Both are written to the netlist with the sliders.
- **Mixer depth.** `max_order` on each mixer (a slider with an on/off box) limits
  the spur-table products it generates. It's also a speed control: on a two-mixer
  analyser chain, max order 4 took an update from 62 ms to 27 ms.
- **Source modes.** Each source tone has a mute checkbox and a mode menu (`cw`,
  `tune`, `sweep`, `wideband`). The band controls appear when the mode needs them.
  With sweep tones present, the FFT also shows each product's track across the
  sweep in green, with a □ at its worst level. Hover a point to see the step and
  the tone frequencies there. **Band sweep** in the header hides the tracks. The
  tracks come from the tone solver.
  - **Steps** sets how many points the sweep computes, independently of the
    tones' `points`. Left empty, it uses the tones' points, reduced if needed to
    keep each update to about 0.5 s; a value you type is used up to a 10 s cap.
    The page says when it uses fewer steps.
  - **Interpolation** (linear or smooth, ×4 to ×16) fills in the tracks between
    computed steps, in the browser. Frequencies come out exact, because each
    product's frequency is linear in the swept frequencies. Levels are estimated:
    the smooth option is a monotone cubic, so it never overshoots the computed
    points. The □ worst case is always a computed step, and hovering an
    interpolated point says it's interpolated. Interpolation can't reveal a
    response narrower than the step spacing, such as a product crossing a narrow
    IF filter between two steps. Add steps for that.
  - **Steps on output grid.** Instead of spreading the steps evenly over the swept
    band, this places them so that one product, the *anchor*, lands on a fixed grid
    of output frequencies (from–to, with Steps points). The "view" button fills in
    the plot's current range. The anchor is the selected track; with none selected,
    it's the conversion of the signal (the first non-LO source's tone, the middle
    one of a comb). A product's frequency is linear in the sweep position, so each
    output frequency gives its step directly, using the other tones' current
    frequencies. The samples therefore stay on the same output frequencies when
    you move the RF. A product that crosses the window twice gets steps on both
    passes. From Python: `analysis.output_grid_fractions()` and
    `simulate_sweep(fractions=...)`.
  - **One track.** Click a green track to show only that product; the others dim
    and stay clickable. Click it again, or press Esc, to show all. The list beside
    the sweep controls offers every product, strongest worst case first.
- **Limits.** Click a slider's label to set its min and max. **Save limits** stores
  them in the netlist (`limits:`), and the slider then keeps to them.
- **Port selection.** Pick any port in the circuit. You can view the wave
  *leaving* the port or the wave *arriving* at it (for example, LO radiated back
  out of the antenna).
- **Solver.** Choose time domain (FFT bins), TD + tone overlay (the tone solver's
  power sum per bin shown as rings), or tone only.
- **Hover.** Shows a bin's frequency, its level and which products the tone
  solver puts there.
- **Zoom.** Drag or use the wheel to zoom; double-click to reset.
- **Waveform strip.** Shows one record period of the time waveform below the FFT.
- **Resolution.** Sets the FFT grid. Source frequency sliders snap to it, so tones
  always stay on bins. A coarser grid gives a smaller record and faster updates.
- **Schematic.** The panel above the FFT draws the circuit with RF symbols. Each
  block shows its key values, which follow the sliders, and the probed port is
  marked. You can edit the circuit from the schematic:
  - Drag a block to move it. Positions go in the netlist's `layout`. Blocks with no
    saved position are placed automatically, with each LO branch above its mixer.
  - Drag from one port to another to connect them. Each port takes one wire, so the
    new wire replaces any old one.
  - Click a port to probe it. Click a block to open its parameters.
  - Click a block in the palette to add it at the centre of the view, or drag it to where
    it should go. Select a block or wire and press Del to delete it. Double-click a block
    to rename it.
  - **Undo** (Ctrl+Z) steps back through netlist changes, including those applied
    from the text editor.

  Wheel zooms, dragging the background pans, and F or a background double-click fits
  the view. Drag the panel's bottom edge to resize it. The parameter column's right edge and the
  waveform strip's top edge drag the same way, and all three sizes are remembered. The browser's
  panels stay where they are; for panels that move, stack and float, use the desktop app.

  Edits change only the affected parts of the netlist text, so your comments stay.
  A `chain:` is kept until one of its links is rewired; then it's written out as
  explicit `wires`. The sliders keep their values through schematic edits.
- **Netlist editor.** The **Netlist** button swaps the parameter list for the netlist
  source, comments included. **Apply** (Ctrl+Enter) rebuilds the circuit from the text,
  so you can add, remove, rename or rewire blocks. **Save** (Ctrl+S) applies the text
  and then writes it back to the netlist file. If the text doesn't parse or a block
  won't build, the page shows the error, marks the line, and keeps the old circuit.
  Save won't overwrite a file that changed on disk unless you confirm. Slider changes
  aren't in the text, so applying the text resets them. **Pull slider values into
  text** rewrites the text from the current settings instead, which drops the
  comments (Ctrl+Z undoes it).
- **Export netlist.** Downloads the circuit with the current settings as YAML.

It uses only the Python standard library and a single self-contained page, with
no internet access needed. The server listens on 127.0.0.1 only. Blocks whose
parameters didn't change keep their cached filter responses and LO tables
between updates. Typical update times:

| Netlist | Record length | Update time |
|---|---|---|
| VHF example | N = 21 504 | about 25 ms |
| HF dual-conversion example | N = 141 120 | about 250 ms |

The page shows the compute time for each update.

From Python: `from hetsim.viewer import serve; serve(circuit=c)`.

## Analysis

`find_responses(circuit, source, port, band, fmin, fmax)` finds every stimulus
frequency that gets into the output band: wanted, image, IF feedthrough, half-IF,
m×n and multi-conversion spurs. It reports gain and rejection for each, exactly,
however narrow the IF is.

It works by running one probe simulation. Each output product c·f + K predicts
where it would land in the band, and each of those frequencies is then simulated.
`response_sweep()` gives the swept curve, but a coarse sweep will step over
responses as narrow as the IF bandwidth.

The CLI wraps the same calls:

```
python -m hetsim run examples/vhf_single_conversion.yaml -p ifamp.out --sort power --ref "LO - RF"
python -m hetsim run examples/vhf_single_conversion.yaml -p ant.out --incident
python -m hetsim responses examples/vhf_single_conversion.yaml --source ant --port ifamp.out \
    --band 10.6MHz:10.8MHz --range 1MHz:500MHz --mute ant --plot responses.png
```

`--mute` silences the other tones in a source, such as blockers, during a response
search.

## Examples

Each netlist's header lists the commands to run on it.

| Example | What it shows |
|---|---|
| `vhf_single_conversion.yaml`, `vhf_example.py` | Wanted, image and two blockers' IM3 all landing on 10.7 MHz; spurious responses with and without the preselector |
| `hf_dual_conversion.yaml`, `hf_single_vs_dual.py` | An HF receiver taken straight to 455 kHz, with 0 dB image rejection, against up-conversion to 45 MHz and a second conversion, with about 80 dB |
| `td_vs_tone.py` | A two-tone LNA test into compression in both solvers, and the VHF IF spectrum from each |
| `vhf_noise_match.yaml` | Noise figure, `vswr` per port and against frequency, port match, and tolerances with yield |
| `pll_synthesiser.yaml`, `pll_example.py` | The VHF receiver with its LO from a PLL synthesiser, tuned by the divide ratio; loop filter order and bandwidth against spurs, lock time and phase noise; modulator order and the charge pump against fractional spurs |
| `pll_divider_loop.yaml`, `pll_offset_loop.yaml`, `pll_divider_vs_mixer.py` | The same 1.05 GHz with a divider and with a mixer in the feedback path, compared: noise, spurs, lock points, acquisition |
| `pll_fractional_n.yaml` | A 2.4 GHz fractional-N synthesiser with a MASH 1-1-1 modulator and a mismatched charge pump: fractional spurs, in all three solvers |
| `comb_multiplier_lo.yaml` | A fixed 2 GHz LO from a 100 MHz reference: comb generator, bandpass and doubler, with the reference's noise 26 dB up |
| `rx_superhet.yaml`, `rx_direct_conversion.yaml` | Two architectures compared in one budget table: `iq_mixer`, `adc` and anti-alias filters |
| `vhf_cable.yaml` | A `line` between two mismatches, whose standing wave the power solver averages out |
| `vhf_reactive.yaml` | Reactive filters ahead of the LNA and after the mixer |
| `vhf_reactive_pad.yaml` | Reactive filters on both mixer ports, settled by a pad. Also shows the RF port's match improving at the one frequency that converts into the IF passband |
| `reflections.py` | The cable's ripple and a reactive filter's return loss, plotted, and both solvers on each |
| `spectrum_analyser.yaml`, `spectrum_analyser_highband.yaml` | Swept analysers with detector and X/Y display, for the desktop app: dual conversion, and a single-conversion high band |
| `sa_dc3g/` | A DC–3 GHz analyser design study from datasheet parts (LFCN-3000+, ADL5801, ZVBP-5800-S+, ADL5380, AD9231-40): budget, DANL, spurious and residual responses, aliasing of a complex I/Q capture, with a written report |

![Left: phased VSWR rippling between the in-phase limit and below the power-added average along 10 m of coax. Right: a reactive filter's return loss, with four reflection zeros in band and near 0 dB out of band.](examples/reflections.png)

## Limitations

The main ones, with the rest in [ROADMAP.md](ROADMAP.md):

- Mixer LO harmonics have the signs of an ideal switching waveform, not a real mixer's own phases (see Reactive filters).
- A `line` has a real `z0` but no dispersion beyond its loss, and no coupling to anything else.
- Noise figure and the noise floor add noise in power, so correlated noise across reflections is approximate.
- A phase-locked loop's lock transient is an averaged phase-domain model, without the ripple inside a reference cycle.

## Tests

`pytest tests` runs 487 checks. They compare against hand-calculated values:
mixer products, isolation, spur scaling, IM3/IM2 and harmonics, P1dB, filter
edges and phase, reverse leakage, image rejection and netlist round trip. They
also check that the TD and tone solvers agree, and that same-bin products add
coherently in the TD solver. Reactive filters are checked against LC ladders built from
textbook element values, and every example netlist has to simulate and settle. Viewer
back-end tests cover parameter discovery, edits, frequency snapping and the HTTP API.
Phase-locked loops are checked against the textbook second-order design, the passive ladder's own
circuit equations, Bessel sideband levels, the leakage-spur formula and the linear closed loop's
step response; fractional-N against the accumulator's sawtooth and the MASH noise formula.

Licence: GPL-3.0-or-later.
