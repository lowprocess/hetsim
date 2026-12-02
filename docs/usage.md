# Usage

## Python

```python
from hetsim import Circuit, Source, Filter, Amplifier, Mixer, noise_figure

c = Circuit("rx")
c.add("ant", Source(tones=[{"name": "RF", "freq": "100MHz", "power": -80}]))
c.add("pre", Filter("bandpass", "butter", 3, f1="88MHz", f2="108MHz", insertion_loss_db=1.5))
c.add("lna", Amplifier(gain_db=15, oip3_dbm=30, nf_db=1.5))
c.add("lo",  Source(freq="110.7MHz", power=7, name="LO"))
c.add("mix", Mixer(conversion_loss_db=6, lo_rf_isolation_db=35, lo_if_isolation_db=30,
                   rf_if_isolation_db=25, iip3_dbm=15, spur_table="dbm_generic"))
c.add("iff", Filter("bandpass", "cheby1", 4, f0="10.7MHz", bw="200kHz"))
c.chain("ant", "pre", "lna", "mix", "iff")     # default in/out ports
c.connect("lo", "mix.lo")                      # anything else, by name

r = c.simulate()
print(r["iff.out"].table(ref="LO - RF", sort="power"))
print(noise_figure(c, "ant", "iff.out", tone="RF").table())
```

## Netlists

The same circuit in YAML. Keep it in a file and pass it to the command line or the viewers.
Values can carry units.

```yaml
name: rx
blocks:
  ant: {type: source, tones: [{name: RF, freq: 100MHz, power: -80}]}
  pre: {type: filter, response: bandpass, family: butter, order: 3, f1: 88MHz, f2: 108MHz, insertion_loss_db: 1.5}
  lna: {type: amplifier, gain_db: 15, oip3_dbm: 30, nf_db: 1.5}
  lo:  {type: source, name: LO, freq: 110.7MHz, power: 7}
  mix: {type: mixer, conversion_loss_db: 6, spur_table: dbm_generic}
  iff: {type: filter, response: bandpass, family: cheby1, order: 4, f0: 10.7MHz, bw: 200kHz}
chain: [ant, pre, lna, mix, iff]
wires:
  - [lo.out, mix.lo]
```

`python -m hetsim blocks` lists every block type and its parameters.

## Command line

```bash
# the spectrum leaving a port, or arriving at one
python -m hetsim run examples/vhf_single_conversion.yaml -p ifamp.out --sort power --limit 15
python -m hetsim run examples/vhf_single_conversion.yaml -p ant.out --incident
python -m hetsim run examples/vhf_single_conversion.yaml -p ifamp.out --solver td --band 9MHz:12MHz

# every stimulus frequency that reaches the output band
python -m hetsim responses examples/vhf_single_conversion.yaml --source ant --port ifamp.out \
    --band 10.6MHz:10.8MHz --range 1MHz:500MHz

# noise figure and port match
python -m hetsim noise examples/vhf_noise_match.yaml --source ant --tone RF --port ifamp.out --band 10.6MHz:10.8MHz
python -m hetsim match examples/vhf_noise_match.yaml --tone RF
python -m hetsim match examples/vhf_noise_match.yaml --port lna.in --range 88MHz:108MHz --points 11

# stage-by-stage budget and dynamic range; several netlists compare side by side
python -m hetsim budget examples/vhf_noise_match.yaml --tone RF --bw 200kHz --offset 1MHz
python -m hetsim budget examples/vhf_noise_match.yaml examples/vhf_single_conversion.yaml --tone RF --bw 200kHz
python -m hetsim budget examples/vhf_noise_match.yaml --tone RF --bw 200kHz --vary lna.gain_db=0:30:7

# Monte Carlo over the netlist's tolerances, with yield against limits
python -m hetsim tolerance examples/vhf_noise_match.yaml --tone RF --bw 200kHz --runs 100 --spec 'nf_db<=3.2'

# a cable: reflections with real phase, in the coherent solver
python -m hetsim match examples/vhf_cable.yaml --port coax.in --range 88MHz:108MHz --points 11
python -m hetsim run examples/vhf_cable.yaml -p iff.out --band 10MHz:12MHz

# filters that reflect what they reject, and a mixer between two of them
python -m hetsim match examples/vhf_reactive.yaml --port iff.in --range 10.2MHz:11.2MHz --points 21
python -m hetsim run examples/vhf_reactive_pad.yaml -p ifamp.out --sort power --limit 8

# a PLL synthesiser as the LO: lock, phase margin, reference spurs, phase noise and the lock transient
python -m hetsim pll examples/pll_synthesiser.yaml --noise
python -m hetsim pll examples/pll_synthesiser.yaml --from 98.7MHz --plot pll.png
python -m hetsim run examples/pll_synthesiser.yaml -p split.a --min-dbm -120
python -m hetsim run examples/comb_multiplier_lo.yaml -p x2.out --min-dbm -100     # comb, bandpass and doubler
python -m hetsim pll examples/pll_fractional_n.yaml --noise                        # fractional-N, with a real charge pump
python examples/pll_divider_vs_mixer.py                                            # a divider against a mixer in the feedback path
python -m hetsim pll examples/pll_offset_loop.yaml --optimise --max-hump 1         # choose the loop bandwidth and phase margin, for flat noise

# two architectures side by side
python -m hetsim budget examples/rx_superhet.yaml examples/rx_direct_conversion.yaml --tone RF --bw 200kHz --offset 1MHz

# the viewers
python -m hetsim app examples/vhf_single_conversion.yaml
python -m hetsim view examples/vhf_single_conversion.yaml
```
