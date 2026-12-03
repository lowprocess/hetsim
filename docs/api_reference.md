# API reference

Everything here imports from `hetsim`. The docstrings have the details.

## Circuit

| Name | What it does |
|---|---|
| `Circuit(name)` | The block graph |
| `add(name, block)`, `remove(name)`, `replace(name, block)` | Change the blocks; `replace` keeps the wiring |
| `connect(a, b)`, `disconnect(a)`, `chain(*refs)` | Wire ports, written `"blk.port"` or `"blk"` for the default port |
| `simulate(settings)` | Tone solver; returns a `Result` |
| `simulate_td(settings, td)` | Time-domain solver; returns a `TDResult` |
| `simulate_sweep(settings, points, workers)` | Steps the `mode: sweep` tones; returns a `BandSweep` |
| `resolve()`, `pll(vco)` | Solve the phase-locked loops without solving the circuit; `pll` returns one `PLL` |
| `Settings` | Solver options: `floor_dbm`, `max_tones`, `im_max_tones`, `tol_db`, `max_iter`, `td`, `coherent` (False: the power solver, an estimate) |

## Blocks

| Class | Netlist type | Models |
|---|---|---|
| `Source` | `source` | CW, tuned, swept and wideband tones, harmonics, phase noise |
| `Mixer` | `mixer` | Conversion, isolation, spur tables, IM, `nf_db`, `flicker_corner`. LO harmonics carry a switching waveform's signs; `conversion_peak()` is the peak of that waveform, at most 1 for a passive mixer |
| `Amplifier` | `amplifier` | Gain, intercepts, Rapp compression, reverse isolation, `nf_db`, `flicker_corner` (1/f) |
| `Filter` | `filter` | Analytic Butterworth, Chebyshev, elliptic and Bessel responses |
| `IdealFilter` | `ideal_filter` | Brick wall |
| `SParamFilter` | `sparam` | A Touchstone `.s2p` file |
| `IQMixer` | `iq_mixer` | Quadrature pair and combination: sideband, gain and phase imbalance, and all a `Mixer` has |
| `ADC` | `adc` | Aliasing, clipping, quantisation, noise floor, harmonics |
| `Line` | `line` | Delay, loss (flat, √f from `loss_freq`, or a table) and `z0`. `reflection_c(port, f)` is its S11, `matched_loss_db(f)` its loss |
| `Attenuator` | `attenuator` | Flat loss |
| `Splitter` | `splitter` | 2-way splitter or combiner |
| `Load` | `load` | Termination |
| `VCO` | `vco` | Tuned oscillator: `f0`, `kvco`, range, harmonics, phase noise, FM from its `tune` port |
| `PhaseDetector` | `phase_detector` | Charge-pump PFD or mixer type, with leakage ripple, a noise floor and its 1/f corner (`flicker_corner`), pump mismatch (or a table of it against voltage), on time, dead zone, and an output range (`compliance_v`, `headroom_v`). `pump_at(v)` is the pump at an output voltage |
| `LoopFilter` | `loop_filter` | Order 1 to 4, designed from bandwidth and phase margin or given by components. `components()` is a designed filter's passive network, `noise_voltage(f)` its resistors' noise at the tuning pin (`resistor_noise=False` leaves it out) |
| `Divider` | `divider` | Frequency ÷ n, square-wave harmonics; labels become fractions such as `LO/8`. Fractional n with a MASH modulator (`sd_order`, `modulus`, `seed`, `dither`). `floor_dbc_hz` is its output's phase-noise floor, `flicker_corner` its 1/f corner |
| `Multiplier` | `multiplier` | Frequency × n, conversion loss or fixed output, other harmonics |
| `CombGenerator` | `comb` | Every harmonic, with a slope or a pulse-width envelope |
| `Detector`, `XYPlot` | `detector`, `xyplot` | Power reading and X/Y display, for the desktop app (import from `hetsim.blocks`) |

All RF blocks take `vswr`; `Filter` also takes `vswr="reactive"`, which derives the reflection from its response. `register(kind)` adds a block type, and `REGISTRY` holds them.

## Results

| Name | What it does |
|---|---|
| `Result[ref]`, `Result.incident(ref)` | The `Spectrum` leaving or arriving at a port |
| `Result.summary(port)`, `Result.warning_text()` | Text output |
| `TDResult.waveform(ref)`, `incident_waveform(ref)` | Sampled waveforms |
| `TDResult.spectrum(ref)`, `incident_spectrum(ref)` | `TDSpectrum` from the FFT |
| `Spectrum.band(fmin, fmax)`, `total_dbm(fmin, fmax)`, `power(label)`, `strongest(n)` | Queries |
| `Spectrum.combined(fmin, fmax)` | One `Line` per frequency: `power_dbm` (phasor sum when `phased`, else power sum), `power_sum_dbm`, `peak_dbm` (all in phase), `tones`, `label` |
| `Spectrum.phased` | True for the tone solver's spectra, whose tone phases are real; False from the power solver |
| `Spectrum.table(..., combine=False)` | A text table; `combine=True` gives one row per frequency |
| `Result.plls`, `TDResult.plls` | `{VCO name: PLL}` for the loops in the circuit |
| `PLL.locked`, `freq`, `n`, `f_pd`, `bandwidth`, `phase_margin`, `vtune` | Where a loop locks and how stable it is |
| `PLL.v_pump`, `pump_share`, `compliance` | The charge pump's output voltage where the loop sits, and the up and down pumps' shares of their current there |
| `PLL.kappa`, `tau0`, `modulator`, `offset`, `feedback` | The detector's gain and standing offset with a real pump, the fractional-N modulator, and an offset loop's feedback |
| `PLL.open_loop(f)`, `closed_loop(f)`, `error(f)` | The loop's gain, lowpass and highpass. With a charge-pump detector (`PLL.sampled`) the gain includes its images at multiples of the comparison frequency; `open_loop(f, sampled=False)` leaves them out |
| `PLL.line_gain(f)` | What the loop leaves of a line its own detector makes: 1 / (1 + loop gain), and all of it at multiples of the comparison frequency |
| `PLL.out_of_reach` | True when the detector's sampling can't give the designed filter's bandwidth and margin; the warning says what it comes to |
| `PLL.peaking` | How far the closed loop and the error response rise at the loop's corner, dB |
| `passive_network(order, k, t2, poles)` | The resistors and capacitors behind a charge pump that make gain k, a zero at 1/t2 and those poles, or `None` when no passive network has them (`hetsim.blocks.pll`) |
| `PLL.noise_hump` | How far the phase noise climbs back up as the offset grows, dB; 0 for a profile that only falls |
| `optimise_loop_filter(circuit, vco, ...)` | `LoopChoice`: the bandwidth and phase margin with the least phase noise and quickest lock within limits on peaking, spurs and noise hump (`max_peaking_db`, `max_spur_dbc`, `max_hump_db`, `noise_slack`); `.table()`, `.apply(circuit)`, `.edit()` (the change to the filter's netlist entry, as the viewers apply it), `.hump_cost()` |
| `PLL.spurs()`, `noise`, `phase_noise(offset)`, `integrated_noise()` | Reference spurs and phase noise by contribution: `reference`, `detector`, `divider`, `vco`, `filter` (the loop filter's resistors), `modulator`, `offset` |
| `PLL.transient(start, duration)` | `Transient`: `t`, `freq`, `vtune`, `phase_error`, `lock_time(tol)`, `cycle_slips`, `overshoot`, and with a detector's `sensitivity_dbm`, `lost` (no feedback signal) and `dropouts` |
| `PLL.summary()`, `noise_table()` | Text output |

## Analyses

| Function | Returns |
|---|---|
| `find_responses(circuit, source, port, band, fmin, fmax)` | `ResponseTable`: every stimulus frequency reaching the band |
| `response_sweep(circuit, source, port, band, freqs)` | `Sweep`: a swept response curve |
| `band_sweep(circuit, ...)` | `BandSweep`: each product followed across a sweep |
| `phase_noise_skirts(circuit, ref)` | A list of `Skirt`: noise density around each product |
| `noise_figure(circuit, source, port, band, tone)` | `NoiseFigure`: NF, gain, noise, budget, responses |
| `noise_sweep(circuit, source, port, band, tone)` | `NoiseSweep`: NF at each sweep step |
| `noise_floor(circuit, port, fmin, fmax, incident, points)` | `NoiseFloor`: thermal noise density at a port across a band (`dbm_hz`, `at(f)`, `in_bandwidth(bw)`) |
| `port_match(circuit, port, freq)` | `PortMatch`: VSWR, return loss, mismatch loss, worst case |
| `match_sweep(circuit, port, freqs)` | `MatchSweep`: the same across frequency |
| `mismatch_report(circuit, tone=None)` | `MismatchReport`: both ends of every wire, with ripple |
| `receiver_budget(circuit, source, tone, port, bw, offset, snr_db)` | `Budget`: stages, sensitivity, dynamic range, what sets each |
| `compare_budgets(budgets)` | Text: several budgets side by side |
| `budget_sweep(circuit, param, values, ...)` | `BudgetSweep`: the budget with one parameter stepped |
| `monte_carlo(circuit, runs, tolerances, specs, dist, seed, correlations)` | `MonteCarlo`: spread, drivers and yield over the tolerances, with `correlations` as `[(a, b, rho)]` on top of the netlist's |

`hetsim.fracn` holds the fractional-N model on its own: `modulator_sequence(frac, order, modulus, seed, dither)` for the
timing error of each divided edge, `detector_drive(...)` for what a charge pump makes of it, and
`mash_noise_dbc(f, f_pd, order)` for the textbook density.

## Netlists

| Function | What it does |
|---|---|
| `load(path)` | Returns `(Circuit, Settings)` from YAML or JSON |
| `save(circuit, path, settings)` | Writes a netlist |
| `from_dict(d)`, `to_dict(circuit, settings)` | The same, on dictionaries |
