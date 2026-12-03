# Roadmap

What hetsim doesn't do yet, and what comes next. Each entry says what happens today, so you can judge whether it matters to your design.

## Next up

In priority order:

1. **Choices for reactive filters.** Add a setting for series-first or shunt-first ladders, which have opposite reflection signs, and make the 0.1 dB best stopband return loss a parameter.
2. **Per-port reflections in the viewers.** A `vswr` given per port, or as a table against frequency, and the coherent solver's `tol_deg`, are edited in the netlist only.

## Limitations

### Reflections and phase

- **Mixer spur phases.** LO harmonics take the signs of an ideal switching waveform, which keeps conversion passive, but a real mixer's harmonics have phases of their own, and products of more than one RF tone (n above 1) have none: interference between spurs is only indicative. A mixer port's reflection is flat, with the IF port's opposite the RF port's.
- **`vswr` numbers and tables have no phase.** A port reflects at zero phase, which is the worst case between zero-length neighbours. Only `sparam` with `vswr: file`, reactive filters and a `line` with `z0` have real phase.
- **Lines.** A `line` has loss and a real `z0`, but no dispersion beyond what its loss implies, no Z0 that changes with frequency, and no coupling or radiation.
- **Reactive filter phase is one realisation.** It assumes a series-first ladder, and Bessel filters take the minimum-phase choice. The magnitude doesn't depend on this.
- **Reactive filter orders.** Above about order 12 for elliptic and 16 for the others, the polynomials lose too much precision. These orders give an error.
- **`ideal_filter` can't be reactive.** A brick wall has no phase to derive. `splitter`, `attenuator` and other blocks take only a plain `vswr`.
- **`sparam` is 2-port only.** It reads Touchstone v1 `.s2p` data. Outside the file's range it holds the edge value and warns.

### Tone solvers

- **Products on one frequency are summed only on request.** The table lists them separately; `--combine` adds them per frequency (as phasors in the coherent solver, in power otherwise). The budget, `responses` and the optimiser still work per product.
- **The power solver adds in power.** That gives the average of any ripple, and reads optimistic on IM from several stages. The coherent solver and the budget's cascade don't have this problem.
- **The two prune differently.** The power solver drops products below the floor as it goes, so the coherent solver can list more tones.
- **Two-tone nonlinearity.** It uses the strongest `im_max_tones` tones (default 24) and has no triple beats. The time-domain solver has both.
- **IM3 stays on its 3:1 line.** The tone model has no IM5 or compression bend. The time-domain solver shows them.
- **LO model.** The strongest tone at a mixer's LO port is the LO, and other tones there only leak.

### Time-domain solver

- **Size.** It samples at RF, so N ≈ 2.5 · fmax / resolution. It is fine up to a few million samples.
- **Common grid.** Tones with no coarse common grid need a coarser `resolution`, with sources moved onto it. Log-spaced combs move each tone to its nearest bin, and it says so.

### Noise

- **Noise figure adds in power.** Correlated noise across reflections is approximate, and a line's ripple doesn't appear in the NF.
- **LO noise isn't in the noise figure.** LO wideband noise isn't converted by the mixer there, and phase noise has its own analysis.
- **Sources of noise.** It is T0 thermal plus `nf_db`, with an optional 1/f corner, and the source is always at T0. Shot noise, and a source at another temperature, aren't modelled.
- **The noise floor is thermal only.** It adds in power like the noise figure, and phase noise is drawn separately, as skirts. The time-domain solver's own record has no noise in it.

### Receiver blocks

- **`iq_mixer` is one block.** There are no separate I and Q ports, so no filters inside the branches and only one `adc` for a complex baseband. A product exactly at DC is dropped, and DC offset isn't modelled.
- **`adc` clipping.** Only the time-domain solver clips. The tone solver warns instead.
- **Digital filtering.** Filters after an `adc` count as analogue for noise, so they add a little kT0 that a digital filter wouldn't.
- **Spur tables.** The `dbm_generic` preset holds illustrative values, not any real part. Load a chart from CSV for real figures.

### Phase-locked loops

- **The lock transient is averaged.** It is a phase-domain model with the detector's output averaged over each time step. It has no ripple inside a reference cycle and no sampling effects, so in a loop wider than a tenth of the comparison frequency it is smoother than the real one. Such a loop gets a warning. The bandwidth, margin, peaking, noise and spurs do allow for sampling.
- **Sampling is impulse sampling.** The charge pump's pulse is taken as narrow against the loop's response, which holds for a locked loop. Noise above half the comparison frequency isn't folded back: the VCO's and the reference's own noise out there is taken as it would be in a continuous loop.
- **An unlocked loop is shown free-running.** The beat note that pulls a real VCO about isn't put on the spectrum. `PLL.transient()` shows it.
- **Fractional-N modulators.** Dither is one first-differenced bit on the first accumulator, from a fixed random sequence; parts that dither elsewhere, or by more, aren't modelled. A pattern longer than 32768 cycles is taken as noise alone, so a long pattern's residual spurs don't show. Only MASH orders 1 to 3 are modelled, with one fractional divider per loop and nothing changing its frequency before the detector.
- **Fractional lines kept as spurs.** A long pattern has thousands of lines. The 24 that reach the VCO most strongly are spurs and the rest are a noise density, so a line just outside that set shows as noise.
- **Fractional noise is averaged per cycle.** The modulator's pattern is taken as one charge per comparison cycle, so only what lies below half the comparison frequency is modelled.
- **Detector and pump.** The pump's current falls linearly over its headroom, where a real one's curve is rounded, and mismatch against voltage is the table given. A dead zone is a hard one. The pump's pulses are narrow, with equal harmonics. In the lock transient the pump sees its own node only for a passive network it knows (a designed filter, or one given by components); otherwise it sees the tuning voltage.
- **A dead zone's effect on noise is a gain.** The loop is analysed with the detector's mean gain across the dead zone. The limit cycle a real loop falls into there shows in `PLL.transient()`, not in the spectrum.
- **Noise sources.** The detector's and the dividers' floors are white plus an optional 1/f corner, and a divider's floor counts only inside a loop. The loop filter's resistor noise is that of the network on its own: an active filter's amplifier adds none, and anything between the filter and the VCO is taken as gain one. A filter with no passive network (`pole_ratio: 1`, or one designed for a mixer detector) has no resistors to count.
- **Loop topology.** The feedback and reference paths may hold dividers, multipliers, filters, amplifiers, pads, splitters and mixers. Only a mixer's `if` port is followed as an output, and the detector's polarity isn't checked: a loop on the reversed side is assumed to have its inputs swapped.
- **Component values are for a charge pump.** A designed filter lists its passive network when a charge pump drives it. Behind a mixer detector it gives the zero and poles only. The values are exact, not rounded to a preferred series, and take no account of the VCO's input capacitance.
- **Divider, multiplier and comb take one carrier.** The strongest input tone is the carrier, and other tones within half its frequency are its phase modulation. The power solver adds a pair of sidebands as phase modulation, which overstates an amplitude-modulated pair.
- **Product order of a fraction.** `LO/369` counts as order 1 although it is the third harmonic of `LO/1107`, because fractions are kept in lowest terms.

### Tolerances

- **Correlation is linear and fixed.** A correlation is one coefficient between two parameters, the same across the range; a part whose gain and NF move together only at temperature extremes, or a lot that shifts every part by one offset, isn't modelled beyond that.
- **Which tolerance decides is approximate.** It uses squared correlation, which is rough where a response is strongly nonlinear, such as at a filter edge. Correlated parameters share their influence, so their shares can add to more than 100 %.
