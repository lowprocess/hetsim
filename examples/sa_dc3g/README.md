# DC–3 GHz spectrum analyser: hetsim design study

**Chain as specified:** COTS low-pass → **ADL5801** mixer → COTS band-pass → **ADL5380** I/Q demodulator →
**AD9231-40** dual 12-bit 40 MSPS ADC. COTS filters chosen here: **Mini-Circuits LFCN-3000+** low-pass and
**Mini-Circuits ZVBP-5800-S+** band-pass.

| file | what it is |
|---|---|
| `sa_dc3g.yaml` | the chain as specified |
| `sa_dc3g_improved.yaml` | the same chain plus two recommended additions (IF gain, anti-alias filter) |
| `lfcn_3000_mask.s2p` | the LFCN-3000+ low-pass, built from its datasheet spec table |
| `run_sa_dc3g.py` | runs every analysis in this report; writes `results.md` and the three plots |
| `results.md` | the full generated tables, which this page quotes |

```
python examples/sa_dc3g/run_sa_dc3g.py          # about 3 minutes on 4 cores
python -m hetsim budget examples/sa_dc3g/sa_dc3g.yaml examples/sa_dc3g/sa_dc3g_improved.yaml --tone RF --bw 1kHz --offset 1MHz
python -m hetsim app examples/sa_dc3g/sa_dc3g.yaml   # interactive
```

## Schematic

As specified (`sa_dc3g.yaml`):

![schematic, as specified](schematic_specified.png)

With the recommended IF gain block and anti-alias filter (`sa_dc3g_improved.yaml`):

![schematic, improved](schematic_improved.png)

## Summary

| at 1 GHz, 1 kHz RBW | as specified | + IF gain + anti-alias filter |
|---|---|---|
| gain, input to ADC | 4.85 dB | 24.3 dB |
| noise figure | **33.5 dB** (set by the ADC) | 14.7 dB |
| DANL | **−140.5 dBm/Hz** (−110.5 dBm) | −159.3 dBm/Hz (−129.3 dBm) |
| input IIP3 (TOI) | +23.3 dBm (ADL5380) | +4.0 dBm (ADL5380 behind the IF gain) |
| input level at ADC full scale | +5.1 dBm | −14.3 dBm |
| spur-free dynamic range | 89 dB | 89 dB |
| ADC alias responses | **0 dBc**: any input within the 150 MHz IF band | −75 dBc |
| I/Q image (ADL5380 imbalance) | −38 dBc | −38 dBc |
| first-mixer image (2·5.8 GHz − F) | **−16 to −23 dBc** | same |
| 3×LO1 spur at F ≈ 2.9 GHz | **−9.5 dBc** (assumed hard-switched LO) | same |
| residual: LO1 2nd harmonic at F = 2.9 GHz | −61 dBm at the input | same |
| gain flatness, 1 MHz–3 GHz | 0.7 dB (from the filter mask only) | 0.7 dB |

**As specified, this chain doesn't work as a spectrum analyser.** It has three problems, in this order:

1. **No anti-alias filtering.** The band-pass is 150 MHz wide, the ADL5380's baseband runs to hundreds
   of MHz, and the AD9231 samples 700 MHz of input bandwidth. The complex capture is only ±20 MHz, so
   every input 20–75 MHz from the tuned frequency aliases onto the screen at full level.
2. **The ADC sets the noise floor.** The chain has only 4.85 dB of gain, so the AD9231's floor
   (71.3 dBFS SNR) referred to the input is NF ≈ 33 dB. DANL is −140 dBm/Hz.
3. **The front low-pass doesn't reject the first image.** The image sits at 2·IF1 − F = 8.6–11.6 GHz,
   where the LFCN-3000+ is only specified to ≥ 20 dB (at 10 GHz). Odd LO1 harmonics (3×, 5×) also bring
   in inputs at 14–23 GHz, where no LTCC low-pass rejects much.

Adding about 20 dB of IF gain and a 16 MHz anti-alias filter in each of I and Q fixes 1 and 2: alias
responses fall to −75 dBc and DANL to −159 dBm/Hz. Problem 3 needs a better preselector (see
Recommendations).

## Frequency plan

| | |
|---|---|
| input | 1 MHz to 3 GHz (the ADL5801's RF port is specified from 10 MHz, which sets the real low end) |
| LO1 | 2.8–5.8 GHz, low side: **LO1 = 5.8 GHz − F**, IF1 = LO1 + RF (no spectral inversion) |
| IF1 | 5.8 GHz (ZVBP-5800-S+, 5725–5875 MHz) |
| LO2 | 5.8 GHz fixed, ADL5380 → complex baseband |
| capture | 40 MSPS complex = ±20 MHz; about ±16 MHz is usable once an anti-alias filter is fitted, so 32 MHz per step and ~94 steps for 0–3 GHz |

The constraints that force this plan:

- **IF1 must sit above the band**, or the image and the IF feedthrough can't be filtered.
- **The ADL5801's LO stops at 6 GHz.** A high-side LO (F + IF1) would need up to 8.8 GHz, so the LO goes
  low-side, as LO1 = IF1 − F, and IF1 can be at most 6 GHz.
- **The ADL5380 tops out at 6 GHz**, and a COTS cavity filter exists at 5.8 GHz, so IF1 = 5.8 GHz.

The low-side choice has known consequences, all visible below:

- **3×1 spur crossing.** 3·LO1 − RF = IF1 crosses the tuned frequency at F = IF1/2 = 2.9 GHz.
- **LO1 2nd-harmonic residual.** 2·LO1 = IF1 at the same tuning.
- **Zero-frequency response.** LO1 feedthrough lands on the IF at F = 0.

## Models and where the numbers come from

**About the datasheets.** I couldn't download any datasheet PDF from this environment:
analog.com and minicircuits.com refuse automated downloads. The values below come from the datasheets'
indexed text (search results quoting the spec tables and product pages). Values not found there are
marked **assumed** or **est.** Check those against the PDFs before relying on them; every one is a single
line in the YAML.

| block | hetsim model | values | source |
|---|---|---|---|
| **LFCN-3000+** low-pass | `sparam`, |S21| mask | IL ≤ 1.2 dB DC–3 GHz; 3 dB at 3.6 GHz; ≥ 20 dB at 4.55 GHz; 30 dB typ 4.78–7.5 GHz; ≥ 20 dB at 10 GHz | datasheet spec table |
| | | above 10 GHz: 15 dB at 12 GHz, 10 dB at 20 GHz | **assumed** (LTCC re-entry) |
| **ADL5801** mixer (up-converter) | `mixer` | power conversion gain 1.8 dB; SSB NF 9.75 dB; IIP3 28.5 dBm; IP1dB 13.3 dBm; LO 0 dBm; LO→RF and LO→IF leakage better than −40 dBm | datasheet front page, quoted at down-conversion |
| | | RF→IF isolation 30 dB; IIP2 55 dBm; even-order spur table; hard-switched LO (3×1 at 9.5 dBc, 5×1 at 14 dBc) | **assumed**; the datasheet's spur tables weren't available |
| **ZVBP-5800-S+** band-pass | `filter`, Chebyshev order 4 | 5725–5875 MHz, IL 0.8 dB typ; ≥ 50 (54 typ) dB DC–5.2 GHz | datasheet; the prototype is fitted to these points |
| **ADL5380** I/Q demodulator | `iq_mixer` | NF 15.5 dB, IP1dB 8.2 dBm, phase error 1.25° at 5.8 GHz | datasheet table (5800 MHz column) |
| | | voltage gain 4.5 dB, IIP3 25 dBm, IIP2 55 dBm, gain imbalance 0.1 dB, 390 MHz baseband | **est.** from the 0.9–2.7 GHz figures (6.9 dB, 29.7/28 dBm, 0.07 dB) |
| **AD9231-40** ADC pair | `adc` | 12 bit, 40 MSPS, 2 V p-p = +10 dBm (50 Ω equivalent), SNR 71.3 dBFS at 9.7 MHz (+3 dB for the I/Q pair: 74.3), SFDR 93.8 dBc, 700 MHz input bandwidth | datasheet (Rev A/B figures) |
| LO1 | `source` | 0 dBm, 2nd harmonic −20 dBc | **assumed**; no synthesiser was specified |
| IF gain block | `amplifier` | 20 dB, NF 2 dB, OIP3 +33 dBm, OP1dB +20 dBm | **generic** recommendation, not a part |
| anti-alias filter | `filter`, elliptic 7th order | 16 MHz, 0.1 dB ripple, 75 dB stop, 0.5 dB loss | **generic** recommendation |

**Modelling conventions.**

- **Levels after the ADL5380** are "50 Ω equivalent": the node voltage expressed as power into 50 Ω.
  That puts the datasheet's voltage conversion gain and the ADC's 2 V p-p full scale on one scale.
- **The I/Q pair** is one `iq_mixer` and one `adc`, hetsim's convention for a complex baseband.
  `sideband: upper` shows the positive half of the capture and `lower` the negative half; the
  analyses run both.
- **ADC noise.** A complex pair has two independent ADC noise floors, but the wanted line is 3 dB
  stronger in the complex FFT than on one channel. The `adc` therefore carries SNR + 3 dB, so the
  floor relative to the signal is right.
- **Where aliases appear.** hetsim's `adc` folds like a single real converter. A complex pair aliases
  modulo fs, so an alias appears on the other half of the screen. Its level and offset are unchanged.
  `run_sa_dc3g.py` (`shown_offset`) corrects the displayed side.
- **What the model leaves out.** Port VSWR and LO phase noise aren't modelled; no synthesiser was
  specified. The ADL5801's gain is taken as flat with frequency. Up-converting to 5.8 GHz is outside
  the conditions its front-page figures were measured at, so expect less gain and a higher NF there.

## Results

### Line-up and noise

Stage-by-stage, tuned to 1 GHz (from `hetsim budget`):

```
as specified                                      + IF gain + anti-alias filter
stage   gain  cum gain  cum NF  cum IIP3          stage   gain  cum gain  cum NF  cum IIP3  cum IP1dB
lpf    -0.60    -0.60    0.60      -              lpf    -0.60    -0.60    0.60      -         -
mix1    1.80     1.20   10.35    29.1             mix1    1.80     1.20   10.35    29.1        -
bpf    -0.89     0.31   10.42    29.1             bpf    -0.89     0.31   10.42    29.1        -
dem     4.55     4.85   16.31    23.3             ifamp  20.00    20.31   10.63    12.6       0.7
dbw     0.00     4.85   16.31    23.3             dem     4.55    24.85   10.75     4.0       0.7
adc     0.00     4.85   33.52    23.3             aaf    -0.59    24.27   10.75     4.0       0.7
                                                  adc     0.00    24.27   14.68     4.0     -14.3
```

Where the output noise comes from (`hetsim noise`):

- **As specified:** ADC 67 %, ADL5380 29 %. The ADL5380's own noise folds in from every Nyquist zone
  up to its baseband bandwidth, because nothing filters it.
- **Improved:** ADC 59 %, ADL5801 28 %, the input termination only 3 %. The ADC is still the largest
  share. Another 10 dB of gain would take the NF to about 11.5 dB, but would cost 10 dB of TOI and of
  full-scale input.

![gain and DANL](sa_gain_danl.png)

DANL and gain stay within 0.7 dB from 1 MHz to 3 GHz. Only the low-pass's insertion-loss slope is in
the model; the real slope will be set by the ADL5801's gain against RF frequency.

### Input-related spurious responses

`find_responses` traces every product from the input to the screen. It runs before the ADC for the
RF-side responses and at the ADC for aliases, in both halves of the capture.

![spurious responses at 1 GHz](sa_spurious_1GHz.png)

Tuned to 1 GHz (dBc relative to the wanted response; `results.md` also has 100 MHz and 2.9 GHz):

| input at | mechanism | as specified | improved | limited by |
|---|---|---|---|---|
| 0.94–1.08 GHz (±20–75 MHz) | ADC alias | **0** | −75 | anti-alias filter |
| F − Δ shown at F + Δ | I/Q image | −38.2 | −38.2 | ADL5380 phase error 1.25° (est. 0.1 dB gain) |
| 10.61 GHz | first-mixer image | −17.9 | −17.9 | LFCN-3000+ at 10.6 GHz (20 dB spec) |
| 20.21 GHz | 3×1 (RF − 3·LO1) | −18.9 | −18.9 | low-pass above 10 GHz (**assumed**) |
| 18.21 GHz | 5×1 | −24.0 | −24.0 | low-pass above 10 GHz (**assumed**) |
| 8.61 GHz | 3×1 (3·LO1 − RF) | −33.6 | −33.6 | low-pass + hard-switched LO (**assumed**) |
| 3.79 GHz | 2×1 | −54.8 | −54.8 | assumed 50 dBc 2×1 + low-pass |
| 5.81 GHz | IF feedthrough | −61.2 | −61.2 | low-pass 30 dB + RF→IF isolation (**assumed** 30 dB) |
| 504 MHz | input 2nd harmonic (1×2), −30 dBm input | −85 | −85 | ADL5801 IIP2 (**assumed**) |

**Tuned to 2.9 GHz**, the 3×1 response (3·LO1 − RF = 5.8 GHz) passes through the tuned frequency:

- An input at F − Δ appears at F + Δ, spectrally inverted, at **−9.5 dBc**.
- It stays in band (RF = 11.6 GHz − 3F ≤ 3 GHz) for **F from 2.867 to 3 GHz**.
- The −9.5 dBc assumes the LO switches hard. The ADL5801's own spur table sets the real level, so check
  it before anything else.

At 100 MHz the first image moves up to 11.5 GHz, where the low-pass mask gives only 15 dB, so it reads
−15.7 dBc. That figure rests on the **assumed** rejection above 10 GHz.

### Residual responses (no input)

| tuned to | mechanism | at the input |
|---|---|---|
| F < 8 MHz | LO1 feedthrough: the zero-frequency response | −41 dBm |
| 2.896–2.904 GHz | LO1 2nd harmonic (2·LO1 = IF1) | −61 dBm |
| 31–150 MHz (as specified only) | LO1 feedthrough aliased by the ADC | −41 to −58 dBm; −116 dBm or below with the anti-alias filter |

The 2·LO1 residual comes from the **assumed** −20 dBc synthesiser harmonic plus the 40 dB LO→IF
isolation. A low-pass on the LO1 line removes the synthesiser's part, but the ADL5801's own LO buffer
also makes 2·LO1. A spectrum analyser normally specifies residuals below −90 dBm.

### Checks on the models

- **Two-tone IIP3 at 1 GHz.** The tone solver, measured at the ADC, gives +23.4 / +4.0 dBm against the
  budget's +23.3 / +4.0 dBm.
- **I/Q image in the time domain.** The time-domain solver runs real I and Q branches and samples and
  quantises at 12 bits. It agrees with the tone solver within 0.01 dB on the wanted line and 0.2 dB on
  the I/Q image (−5.74 / −44.05 dBm against −5.73 / −43.83 dBm).
- **Regression test.** `tests/test_sa_dc3g.py` pins the line-up, NF, TOI, image-rejection and alias
  figures quoted here.

![displayed capture](sa_capture_1GHz.png)

## Recommendations

In order of impact:

1. **Anti-alias filter in I and Q** (≈ 16 MHz, 7th-order elliptic or similar, ≥ 60 dB by 24 MHz).
   Without it, every input 20–75 MHz from the tuned frequency appears on screen at full level.
   Simulated effect: alias responses go from 0 to −75 dBc.
2. **About 20 dB of IF gain at 5.8 GHz** after the band-pass, or the same gain at baseband ahead of the
   ADC. Simulated effect: NF 33.5 → 14.7 dB, DANL −140 → −159 dBm/Hz. Full scale at the input becomes
   −14 dBm, so a step attenuator ahead of the low-pass is needed for large signals, as in any analyser.
3. **Preselector.** The LFCN-3000+ can't provide the 70–80 dB of image and 3×1/5×1 rejection an analyser
   needs at 8–23 GHz. Options:
   - a second low-pass of a different construction (coaxial or lumped elliptic) in cascade, with the
     stopbands checked against measured .s2p data to 25 GHz;
   - a switched sub-band filter bank.
4. **ADL5801 spur table and LO drive.** Replace the assumed spur values with the datasheet's tables.
   The 3×1 crossing at 2.86–3 GHz is then either acceptable or needs a sub-band filter there.
   A mixer with a sine-like LO response, or a different IF1, is the alternative.
5. **I/Q calibration.** Uncorrected, the ADL5380's 1.25° phase error at 5.8 GHz limits the image to
   −38 dBc. A digital gain/phase correction per tuning step normally brings that to 60–70 dBc.
6. **LO1 harmonic filtering**, and a check of the ADL5801's internal 2·LO1 leakage, for the
   2.9 GHz residual.
