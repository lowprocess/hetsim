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
| `explore_sa_dc3g.py` | the design-options study (low-pass, ADC resolution, input attenuator/LNA, baseband gain); writes `options.md`, two plots and the filter files below |
| `options.md` | its generated tables |
| `sa_dc3g_recommended.yaml` | **the recommended line-up** (cost and performance), LNA in, 0 dB attenuation |
| `recommend_sa_dc3g.py` | checks and costs it against the other line-ups; writes `recommended.md` |
| `recommended.md` | its generated tables |
| `lfcg_3000_mask.s2p`, `printed_lpf.s2p`, `lfcg_plus_printed.s2p` | the alternative low-passes: LFCG-3000+ mask, a printed stepped-impedance filter computed from its lines, and the two in cascade |

```
python examples/sa_dc3g/run_sa_dc3g.py          # about 3 minutes on 4 cores
python examples/sa_dc3g/explore_sa_dc3g.py      # design options, about 2 minutes
python examples/sa_dc3g/recommend_sa_dc3g.py    # recommended line-up, about 4 minutes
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

## Design options

Four follow-up questions, each run in hetsim by `explore_sa_dc3g.py`, starting from the improved chain.
All the tables are in [`options.md`](options.md). Parts marked *generic* are typical numbers, not a datasheet.

### 1. A harder cut-off low-pass, or a printed one?

The skirt is not what limits this design: stopband depth from 5.8 GHz up to about 25 GHz is. The
ADL5801 has no image rejection, and with IF1 = 5.8 GHz the image is at 8.6–11.6 GHz. The 3×1, 5×1 and 7×1
responses of the switching LO sit at 8–26 GHz. A steeper skirt only helps where the 3×1 response
(input at 11.6 − 3F) or the 2×1 response (5.8 − 2F) lands just above 3 GHz, which happens at tunings of
2.5–2.85 GHz and around 1.4 GHz.

![low-pass options](opt_lowpass.png)

| filter | loss at 3 GHz | image (8.6–11.6 GHz), worst | IF feedthrough | worst other out-of-band, tuned below 2.4 GHz |
|---|---|---|---|---|
| LFCN-3000+ (as built) | 1.2 dB | −15 dBc | −61 dBc | −15 dBc |
| [LFCG-3000+](https://www.minicircuits.com/pdfs/LFCG-3000+.pdf) | 1.1 dB | −31 dBc | −85 dBc | −27 dBc (5×1/7×1 at 23–26 GHz) |
| printed stepped impedance, 3.45 GHz design | 0.6 dB | −17 dBc | −82 dBc | −12 dBc (re-entry at 11–13 GHz and above 20 GHz) |
| **LFCG-3000+ then a printed 5.2 GHz low-pass** | 1.3 dB | **−88 dBc** | **−104 dBc** | −40 dBc (5×1/7×1 through the printed re-entry at 17–19 GHz) |

- **LFCG-3000+** (LTCC, same maker) is the better catalogue part: 50 dB typ at 4.8–7 GHz and 30 dB at
  7–11 GHz, against the LFCN-3000+'s 30 dB and 20 dB. It is an 0805 part, so check the footprint before treating it as a drop-in.
  It doubles the image rejection in dB, but −31 dBc is still far from what an analyser needs.
- **A printed filter on its own makes things worse.** The 9-section stepped-impedance design (120/15 Ω on
  0.508 mm RO4350B, 46 mm long) has the sharpest skirt: 0.6 dB at 3 GHz and 41 dB at 4.8 GHz. Its line
  lengths repeat, though. The high-impedance sections reach λ/2 at 11–13 GHz, so a passband reappears right
  in the image band, and again above 20 GHz.
- **The two together work.** The LTCC part handles 4–8 GHz, where the printed filter's skirt is still
  rising. A printed filter with a higher cutoff (5.2 GHz, 31 mm) handles 8–16 GHz, and its own re-entry at
  17–19 GHz falls where the LTCC part still gives 20–25 dB. The image goes from −15 to −88 dBc, and the
  printed section costs nearly nothing in the passband.
- **Unknowns.**
  - The printed results assume a 60 dB leakage floor around the filter (lid, via fences).
  - Above 15 GHz the LFCG mask is assumed.
  - The cascade's dB are added, ignoring reflections between the two filters.
  - The 5×1 and 7×1 levels come from the assumed square-wave LO.
  - The next step is an EM simulation of the printed section and the vendor .s2p.
- **What no low-pass can fix:** the 3×1 response whose input lies inside the passband. It is −9 dBc at
  tunings above 2.85 GHz (input at 2.6–3.05 GHz). That needs the real ADL5801 spur data, a sub-band filter or a
  different IF1 (Recommendation 4).

### 2. 8, 10, 12 or 14 bits

AD9204 (10-bit), AD9231 (12-bit) and AD9251 (14-bit) share one 64-lead footprint. AD9288 (8-bit) has a
different package and a 1 V p-p full scale, 6 dB below the others'.

| bits | part, 40 MSPS | SNR (1 ch) | DANL, specified chain | DANL, improved chain | full scale to floor in 1 kHz | largest quantisation spur, tone at −20 dBFS |
|---|---|---|---|---|---|---|
| 8 | [AD9288](https://www.analog.com/en/products/ad9288.html) | 47.5 dB | −124 dBm/Hz | −143.5 dBm/Hz | 93.5 dB | −69 dBFS |
| 10 | [AD9204](https://www.analog.com/en/products/ad9204.html) | 61.3 dB | −132 | −151.3 | 107.0 dB | −77 dBFS |
| 12 | AD9231 (as built) | 71.3 dB | −140.5 | −159.3 | 115.0 dB | −95 dBFS |
| 14 | [AD9251](https://www.analog.com/en/products/ad9251.html) | 74.3 dB | −142.2 | −160.8 | 116.5 dB | −99 dBFS |

- **The noise floor follows the ADC's SNR, not its bits.** The FFT's processing gain (43 dB from
  20 MHz to 1 kHz) is the same for every part. Even 8 bits gives 93 dB from full scale to the floor in a
  1 kHz RBW.
- **14 bits adds little here.** The AD9251-40 is only 3 dB better in SNR, and in the improved chain the
  analogue noise is already 41 % of the total. The step to 14 bits gains 1.5 dB at the same gain. To use
  it you would add gain, which lowers the full-scale input by the same amount.
- **What changes on screen is the spurs.** Quantisation spurs don't average down with RBW the way noise
  does. Undithered, they sit near a fixed level in dBFS: −60 to −69 for 8 bits, −74 to −78 for 10 bits
  and about −95 for 12 bits. For 14 bits the assumed −90 dBc harmonics take over. Against the 1 kHz noise
  floor (about −90 dBFS for 8 bits, −114 for 12 bits), they stand clear of it.
- **The chain doesn't dither the ADC.** The analogue noise at the ADC input is 0.03 LSB rms for 8 bits,
  0.2 for 12 and 0.8 for 14. With 8 or 10 bits a displayed spur-free range of about 60–75 dB is all you
  get, unless you add out-of-band dither or a lot more gain.
- **Recommendation:** keep the 12-bit AD9231 on the shared footprint, which leaves the AD9251 as an
  option.

### 3. Input step attenuator, then a bypassable LNA

The chain becomes [ADRF5720](https://www.analog.com/en/products/adrf5720.html) (9 kHz–40 GHz,
0.5 dB steps; 2 dB loss at ≤ 3 GHz estimated) → [HMC8410](https://www.analog.com/en/products/hmc8410lp2fe.html)
(19.5 dB, NF 1.3 dB, OIP3 +33 dBm, OP1dB +20 dBm) or a 1 dB bypass → LFCG-3000+ → the improved chain.

![attenuator and LNA](opt_frontend.png)

| setting | NF | DANL | IIP3 | input at ADC full scale | full scale to floor (1 kHz) |
|---|---|---|---|---|---|
| improved chain, no attenuator or LNA | 14.7 dB | −159.3 dBm/Hz | +4.0 dBm | −14.3 dBm | 115 dB |
| attenuator 0 dB, LNA bypassed | 17.6 | −156.4 | +6.9 | −11.4 | 115 |
| attenuator 30 dB, LNA bypassed | 47.6 | −126.4 | +36.9 | +18.6 | 115 |
| attenuator 0 dB, LNA on | **4.2** | **−169.8** | −13.6 | −31.9 | 108 |
| attenuator 20 dB, LNA on | 24.2 | −149.8 | +6.4 | −11.9 | 108 |

- **The attenuator moves the window; it doesn't widen it.** DANL and the full-scale input rise dB for
  dB, and the range between them stays at 115 dB. That is how an analyser handles large signals, and it
  is the reference-level control. The ADRF5720's 2 dB is paid at every setting.
- **The LNA buys 13 dB of sensitivity:** DANL −156 → −170 dBm/Hz.
- **With the LNA and the 20 dB IF amplifier both in, the gain is too high.** At 42 dB of gain the analogue
  noise is well above the ADC's, so 7 dB of the ADC's range is lost (108 instead of 115 dB). The ADL5380 is
  then driven hard enough to set IIP3 at −13.6 dBm. The fix is to make the gain after the mixers
  adjustable, which is question 4.
- **Order: attenuator, then LNA, then low-pass.**
  - The attenuator protects the LNA.
  - The low-pass after the LNA removes the LNA's noise at the image frequencies (the HMC8410 has gain to
    10 GHz).
  - The LNA's own second harmonic of a signal below 1.5 GHz lands inside the band. The analyser's
    second-harmonic distortion with the LNA on is therefore set by the LNA's IIP2. That is not modelled,
    because no IIP2 for the HMC8410 was found. It is the usual reason an analyser's preamp is switchable.

### 4. Gain control just before the ADC: step attenuator and driver, or a differential VGA

The chain is now: attenuator → HMC8410 → LFCG-3000+ → ADL5801 → band-pass → ADL5380, with **no IF gain
block**, then baseband gain → AAF → ADC. The VGA is [LMH6401](https://www.ti.com/product/LMH6401)-like:
−6 to 26 dB, NF 7.7 dB at full gain, OIP3 +43 dBm. The alternative is a step attenuator plus a *generic*
14 dB fully-differential driver.

| baseband gain | NF | DANL | IIP3 | input at full scale | full scale to floor (1 kHz) |
|---|---|---|---|---|---|
| fixed 20 dB IF amplifier (question 3, LNA on) | 4.2 dB | −169.8 | −13.6 | −31.9 | 108 dB |
| VGA at −6 dB | 22.5 | −151.5 | +5.3 | −5.9 | 116 |
| VGA at 6 dB | 11.4 | −162.6 | +4.8 | −17.9 | 115 |
| VGA at 16 dB | 6.0 | −168.0 | +1.7 | −27.9 | 110 |
| VGA at 26 dB | 4.8 | −169.2 | −6.1 | −36.7 | 103 |
| attenuator 0 dB + driver (13 dB net) | 6.5 | −167.5 | +3.7 | −24.9 | 113 |

- **Gain at baseband instead of at 5.8 GHz:**
  - It no longer overdrives the ADL5380.
  - At 16 dB, IIP3 is 15 dB better than with the fixed IF amplifier (+1.7 against −13.6 dBm), for 1.8 dB
    more NF.
  - The gain setting now chooses where in the 103–116 dB range the window sits, between ADC-noise-limited
    and analogue-noise-limited.
- **VGA or attenuator + driver: the same thing.** The LMH6401 is itself an attenuator ahead of a fixed
  amplifier, so in both its NF rises about dB for dB as gain is turned down. The results are within 1 dB.
  - The VGA is one part, set in 1 dB steps over SPI.
  - The attenuator and driver (e.g. an ADA4930-class driver) leave you free to choose for distortion at
    20 MHz and for cost.
- **Its place relative to the AAF matters more than which kind of part it is.** With the VGA at 16 dB, tested in each position:

  | placement | NF | IIP3, tones 30/60 MHz outside the capture | 1 dB compression, blocker 30 MHz out |
  |---|---|---|---|
  | VGA, then AAF | 6.0 dB | +1.8 dBm (VGA) | −20.5 dBm (VGA) |
  | AAF, then VGA | 12.3 dB | +5.3 dBm | +3.5 dBm (LNA) |
  | **roofing filter (18 MHz, 5th-order), VGA, AAF** | **6.1 dB** | **+5.3 dBm** | **+3.5 dBm** |

  - Ahead of the AAF, the VGA sees the whole 150 MHz the IF band-pass lets through. A signal 30 MHz
    outside the capture compresses it at −20.5 dBm.
  - After the AAF, its wideband noise is not filtered. The ADC's 700 MHz input bandwidth folds about
    35 Nyquist zones of that noise into the capture, costing 6 dB of NF.
  - A light roofing filter before the VGA and the AAF after it gets both.
- **Gain is set by total power.** The ADC and the VGA clip on everything inside the IF band-pass, not on
  the signal you're looking at, so the ranging logic has to measure total power.
- **I and Q must track.** A gain-step mismatch between the two channels' VGAs adds to the ADL5380's
  imbalance. 0.25 dB of extra mismatch takes the image rejection from 38 to 33 dB, and 0.5 dB takes it to
  29 dB. The digital I/Q correction (Recommendation 5) therefore needs a calibration for each gain state.

### Where this leaves the line-up

ADRF5720 → HMC8410 (bypassable) → LFCG-3000+ + printed 5 GHz low-pass → ADL5801 → ZVBP-5800-S+ → ADL5380 →
roofing filter → VGA or attenuator + driver → AAF → AD9231.

- **Sensitivity and window:** best DANL about −169 dBm/Hz (LNA on, baseband gain at the top of its range).
  The window spans 103–116 dB in 1 kHz, depending on the baseband gain. The two attenuators move full
  scale from about −37 dBm up past +20 dBm.
- **Spurious responses:** the remaining out-of-band ones are at −40 to −60 dBc. The in-band ones, the 3×1
  crossing near 2.9 GHz and the I/Q image, are handled by Recommendations 4 and 5.

## Recommended configuration

This line-up takes the design options above and weighs them against price. It is in
`sa_dc3g_recommended.yaml`, and `recommend_sa_dc3g.py` checks it against the other line-ups and costs it.
Every number below is in [`recommended.md`](recommended.md).

![schematic, recommended](schematic_recommended.png)

```
input → PE43711 step attenuator → [HMC8410 LNA | bypass] → LFCG-3000+ → printed 5.2 GHz low-pass
      → ADL5801 → BFCN-5750+ → ADL5380 → (I and Q) LC roofing filter → ADA4930-2 driver, 14 dB
      → LC anti-alias filter → AD9231-40
```

| line-up | signal-path parts, approx. | NF | DANL | input at full scale | out-of-band responses at 1 GHz |
|---|---|---|---|---|---|
| specified | $537 | 33.5 dB | −140.5 dBm/Hz | +5.1 dBm | −18 dBc (image), ADC aliases at 0 dBc |
| improved (first study) | $546 | 14.7 | −159.3 | −14.3 | −18 dBc (image) |
| all the premium options (ADRF5720, cavity BPF, two VGAs, 14-bit) | $820 | ≈ 6.5 (est. from the rows in `recommended.md`) | ≈ −167.5 | adjustable | as recommended |
| **recommended**, LNA on | **$184** | **7.2** | **−166.7** | −23.7 | **−47 dBc** (5×1) |
| recommended, LNA bypassed | | 24.4 | −149.5 | −4.2 | |

Prices are single-unit distributor listings: [PE43711](https://www.digikey.com/en/products/detail/psemi/PE43711B-Z/5269636),
[ADRF5720](https://www.digikey.com/en/products/detail/analog-devices-inc/ADRF5720BCCZN/9607385),
[ZVBP-5800-S+](https://ichome.com/product-detail/mini-circuits/zvbp-5800-s), [BFCN-5750+](https://www.minicircuits.com/pdfs/BFCN-5750+.pdf),
[HMC8410](https://www.digikey.com/en/products/detail/analog-devices-inc/HMC8410LP2FE/6190444),
[LMH6401](https://www.digikey.com/en/products/detail/texas-instruments/LMH6401IRMZT/5308300),
[ADL5801](https://www.digikey.com/en/products/detail/analog-devices-inc/ADL5801ACPZ-R7/2261216),
[ADL5380](https://shop.richardsonrfpd.com/Products/Product/ADL5380ACPZ),
[AD9231-40 / AD9251-40](https://www.findchips.com/search/ad9251bcpz-40), [LFCG-3000+](https://www.lcsc.com/product-detail/C4989784.html),
[ADA4930-2](https://www.analog.com/en/products/ada4930-2.html). The bypass switches are estimated. The
table leaves out the LO synthesisers, clock, power and FPGA. The synthesisers will probably cost as much as
this whole list, and they set the phase noise, which is not modelled here.

**What each choice buys, and what it costs:**

| choice | instead of | why |
|---|---|---|
| **BFCN-5750+** LTCC band-pass, about $14 | ZVBP-5800-S+ cavity filter, about $470 | The I/Q demodulator and the anti-alias filter do the selecting, so the band-pass only has to keep total power down. Modelled pessimistically (3rd order, rejection capped at 25 dB), it adds no response and no residual. It costs 1 dB more loss. This one change saves more than every other part costs. |
| **PE43711** step attenuator, about $9 | ADRF5720, about $140 | It covers 9 kHz–6 GHz, which is enough for a 3 GHz input. Loss is about 1.6 dB and IIP3 +57 dBm. The ADRF5720 is a 40 GHz part. |
| **HMC8410 LNA with a bypass**, about $75 including switches | no LNA | Sensitivity improves by 17 dB (NF 24.4 → 7.2 dB). The bypass adds about 20 dB at the top of the range: full scale reaches +26 dBm at 30 dB attenuation, against +6 dBm with the LNA always in. It also keeps the LNA's second harmonic out at high levels. |
| **LFCG-3000+ + printed 5.2 GHz low-pass**, about $5 | LFCN-3000+ alone | The image goes from −18 to below −80 dBc, and the worst out-of-band response from −18 to −47 dBc. The printed section costs board area only. |
| **gain at baseband**: a 14 dB dual driver behind a roofing filter, about $14 | the 20 dB IF amplifier at 5.8 GHz | The demodulator is no longer overdriven: IIP3 with the LNA on is +5.0 dBm, not −13.6. Out-of-capture blockers compress the chain only at +3.6 dBm, and the LNA sets that limit. |
| **fixed driver**, $10 | two LMH6401 VGAs, $53 | The input attenuator and the LNA switch already set the reference level. A VGA at 16 dB gives the same result within 0.3 dB (NF 7.0 against 7.2). |
| **AD9231-40** (12-bit), $39 | AD9204 (10-bit, $15) / AD9251 (14-bit, $45) | The 10-bit part costs 8 dB of floor and brings its spurs up to −77 dBFS. The 14-bit part gains 0.9 dB here. Lay out the shared footprint and fit the AD9251 later if that's wanted. |

**Firmware features, which cost nothing in parts:**

1. **I/Q correction per tuning step and gain state.** This is the only fix for the −38 dBc I/Q image.
2. **Dual-IF acquisition.** Take each step twice, with IF1 at 5.80 and then 5.81 GHz (both LOs moved by
   10 MHz), and keep the minimum.
   - The wanted response doesn't move. Every other response moves by a multiple of the shift.
   - Simulated: the 3×1 response that no filter can reach (input 2.746 GHz, tuned to 2.95 GHz) moves from
     4 to 24 MHz and leaves the capture. The image moves from 4 to 16 MHz.
   - That handles the −9.5 dBc 3×1 crossing at 2.85–3 GHz and the −25 dBc 3×1 response at 2.5 GHz.
   - It costs twice the sweep time, and a spur survives only if real signals sit at both of the input
     frequencies that would produce it.

**Still open:**
- the ADL5801's measured spur table, which replaces the assumed square-LO levels;
- vendor .s2p data, or an EM simulation, for the printed low-pass and the BFCN-5750+;
- the HMC8410's IIP2;
- LO residuals: −58 dBm at the input with the LNA on, about −41 dBm bypassed;
- choosing and modelling the two synthesisers.
