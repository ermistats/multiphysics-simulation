# Cartridge: thermodynamics, two-phase discharge and thrust

26 December 2026. © 2026 Ermis Tatsis. Car A is the car printed in the manuscript. Every number is marked **[M]** measured, **[P]** published, **[D]** derived with the engine, or **[A]** assumed. Model results are never measurements.

## What was built and what it showed

| File | Content |
|---|---|
| `src/sim4stem/cartridge/outlet.py` | Flow through a short hole between frozen and equilibrium flashing: relaxation time, superheat limit from nucleation theory, hole length, exit cone, dry ice below the triple point |
| `src/sim4stem/cartridge/transient.py` | `TransientCartridge`: energy balance with a lumped steel shell, boiling heat transfer, nucleation delay, opening transient, vapour separation under the car's acceleration. Works in `dynamics/trajectory.race()` |
| `src/sim4stem/cartridge/closures.py` | The closures, the published stand curve, the fit to it, the ranked sensitivity. Run `python -m sim4stem.cartridge.closures` |
| `tests/test_cartridge_advanced.py` | 18 tests, about 10 s |

The isothermal and the adiabatic closure are both limits of the same model. With an infinite conductance it returns the paper's 1.1936 s for car A within 1 ms; with none it returns the website's adiabatic impulse within 1 %.

**The adapter.** The state has five variables (gas mass, energy, shell heat, vapour mass, vapour cap), but `race()` passes only the gas mass. Along one discharge that mass only falls, so the model integrates once and answers by mass. The first 0.1 ms uses its mean flow, because a closed hole has no flow and would never open. Against a separate integration in time the finish time agrees within 0.5 ms.

### Closures, car A, 18 °C, 8.04 g [D]

| Closure | Impulse, N·s | Peak, N | Burn, s | Heat from shell, J | Car A, s |
|---|---:|---:|---:|---:|---:|
| Isothermal, equilibrium outlet, 1.01 mm (the paper) | 2.205 | 5.19 | 0.66 | 707 | 1.195 |
| Same, but the heat comes from the real 21.55 g shell | 1.971 | 4.89 | 0.75 | 380 | 1.331 |
| Boiling at the critical heat flux | 1.910 | 4.89 | 0.77 | 290 | 1.367 |
| Adiabatic | 1.710 | 4.89 | 0.87 | 0 | 1.507 |
| Adiabatic, finite-rate flashing, vapour separates | 1.619 | 4.53 | 0.77 | 0 | 1.570 |
| 1.01 mm hole, Cd 0.85, the stand's cone and heat | 2.082 | 4.82 | 0.92 | 50 | 1.294 |
| **Fitted to the stand curve, in the car** | 2.105 | 8.76 | 0.46 | 39 | **1.189** |
| The same on a stand | 2.124 | 8.76 | 0.50 | 44 | (1.181) |

Burn time is the time until thrust falls below 2 % of its peak.

### Findings

1. **The isothermal closure breaks the first law.** It needs 707 J. The shell holds 9.9 J/K, so it would have to cool by 71 K while the CO2 inside stays at 18 °C. With the real shell and perfect contact, the time is 136 ms slower. This needs no heat-transfer correlation.
2. **The published stand curve rejects it too, by shape.** At 0.2 s the measured thrust is 63 % of its peak [P]. The isothermal model gives 98 %, the fitted model 66 % in the car and 63 % on the stand. This ratio does not depend on the load cell's calibration.
3. **The stand curve can be matched without a thrust scale.** Four settings fitted to the mean of four published trials give an RMS error of 0.09 N on a 9.1 N peak: effective hole 1.29 mm, exit area twice the throat, opening time 14 ms, and one tenth of the critical boiling flux. The old fit was 0.24 N with a scale of 1.25. A straight hole does not get below 0.57 N, however much heat it is given. A needle taper of about 18° through 0.8 mm would make that cone. The cone is a **hypothesis**: a straight hole with a thrust scale of 1.24 fits exactly as well (0.087 against 0.086 N), so the fit is no evidence for it. The cone would open to 1.82 mm, while the paper photographed openings of 1.005 mm.
4. **The heat is small.** With the boiling multiplier free, the fit wants 0.1-0.25, or 44-105 J out of the shell depending on how fast the liquid flashes, against 236 J at the full critical flux (RMS 0.34 N). The cartridge is much closer to adiabatic than to isothermal.
5. **The paper's time survives only if the stand's thrust is real.** A cartridge calibrated only on the stand curve gives car A 1.189 s, against 1.194 s. If the extra 24 % of thrust came from the stand or its load cell, car A would need 1.454 s. In the paper, heat that the shell cannot give stands in for thrust that a straight hole cannot give. The agreement to 5 ms is partly luck: the four trials peak between 7.7 and 9.9 N, so their mean is uncertain by about 5 %, which is 55 ms. The closure also changes the gap between cars: B beats A by 103 ms in the paper and by 117 ms here.
6. **The website's cartridge is not what separates the two models.** Its curve (2.07 N·s with the 1.2173 scale) gives car A 1.211 s, 17 ms from the paper. The real difference is the resistance: CdA 40.4 cm² with 0.17 N in the paper, 10.6 cm² with 0.50 N on the website.
7. **The hole does not fit.** The stand needs 1.29 mm effective; the paper's 38 cartridges measure 1.005 mm [M], or 0.93 mm after contraction. In car A, thrust would end at 7.2 m with the first and near 14 m with the second. The team that published the stand curve reports about one third of the track, 6.7 m [P], on its own cars. Either the punctures differ or the photographs do not show the throat.
8. **Flashing is fast enough here.** The liquid carries bubbles, and assuming equilibrium changes the time by only 13 ms. Flashing delayed to the superheat limit would cost 164 ms, but it fits the stand curve five times worse (best RMS 0.38 N against 0.08 N).
9. **A stand test transfers to the car** within about 7 ms, although the car's 6-10 g keep liquid on the hole. The pointing of the cartridge on the stand moves car A's time by at most 14 ms.
10. **Cartridge scatter alone explains the run-to-run scatter.** One standard deviation of fill (0.23 g, derived from the paper's weighings) is worth 28 ms and one of hole diameter (0.086 mm in 1.005 mm) 20 ms: 34 ms together, against 20-50 ms observed. The hole's deviation includes the photo method's own error.

### Which assumption moves car A's time most [D]

One setting at a time around the stand fit (1.189 s).

| Rank | Setting | Low → high | ms at low | ms at high | Range rests on |
|---:|---|---|---:|---:|---|
| 1 | Exit area / throat area | 1 → 2.6 | +282 | −61 | [A] straight hole to a 26° taper |
| 2 | Effective hole | 0.93 → 1.40 mm | +107 | −17 | [M] photographs with Cd 0.85, to the stand + 8 % |
| 3 | Boiling heat | 0 → 1 × critical flux | +21 | −75 | [A] bounds |
| 4 | Cartridge temperature | 15 → 21 °C | +41 | −32 | [A] |
| 5 | CO2 fill | 7.80 → 8.28 g | +31 | −27 | [M] ± 2 standard uncertainties |
| 6 | Flashing time | 0 → 3 × | −13 | +32 | [A] |
| 7 | Vapour separation | 0 → 2 × | −20 | +16 | [A] |
| 8 | Opening time | 5 → 20 ms | −9 | +5 | [A] |
| 9 | Hole length | 0.5 → 1.2 mm | +4 | −3 | [A] |
| 10 | Nucleation delay | 0 → 3 ms | −0.5 | +0.5 | [P] |
| 11 | Volume | 10.25 → 10.57 mL | −0.3 | +0.1 | [P] |

One per cent of impulse is worth 10.8 ms. Impulse alone is not enough: scaled to the same 2.105 N·s, the closures still span 1.189-1.282 s, because a short burn wins.

### The one measurement

**One thrust curve of a race cartridge, pierced by the race launcher, on a load cell at 500 Hz or more, with the cartridge weighed before and after and its temperature noted.**

* Without any calibration, thrust at 0.2 s over peak thrust separates the closures: 0.98 isothermal, 0.80 with the shell's heat, 0.70 adiabatic with a straight 1.01 mm hole, 0.63 for the published curve.
* Burn time gives the hole: 0.50 s at 1.29 mm, about 0.9 s at 1.01 mm.
* Impulse per gram gives the nozzle effect, whatever the hole size: 216 m/s without a cone or heat, about 270 m/s in the published curve.
* Over 180 random draws from the ranges above, car A's time has a standard deviation of 114 ms. Knowing impulse to 2 %, peak to 3 % and burn time to 15 ms leaves 32 ms (quadratic fit, leave-one-out). Most of that is the load cell's 2 %.

Free alternative: film the first 15 m from the side and note where the white plume stops: 7 m, 10 m (the paper) or 14 m. That settles the hole, not the impulse.

## Ideas, ranked

Effects are for car A, from the engine as built, unless said otherwise.

1. **Load-cell protocol and fitting tool.** Least squares for hole, cone, opening time and boiling, with the load cell's own resonance as a second-order filter (the published curves ring at about 100 Hz). *Why:* 114 → 32 ms. *Needs:* 5 cartridges, a load cell. *Validation:* fit three, predict two. *Effort:* S. *Risk:* the fixture confines the jet and adds thrust; leave the rear open.
2. **Hole geometry under a USB microscope.** Inner and outer diameter and cap thickness of about 10 spent cartridges; area ratio = (d_out / d_in)². *Why:* ±0.2 in area ratio is ∓25 ms, and no cone is +282 ms. *Validation:* idea 1 on the same cartridges. *Effort:* S. *Risk:* an irregular burr is not a cone.
3. **Weigh every race cartridge.** Correct each run by its own fill. *Why:* one standard deviation is 28 ms, as large as most design changes. *Needs:* a 0.01 g balance, before and after. *Validation:* scatter of repeat runs before and after the correction. *Effort:* S. *Risk:* shell mass also varies by 0.19 g, so weigh the spent shell too.
4. **Log the cartridge temperature.** *Why:* 13 ms per °C near 18 °C; above about 20 °C the cartridge is full of liquid and the slope drops to about 4 ms per °C. *Needs:* a contact probe. *Validation:* A/B runs at 10 °C and 25 °C (model: 164 ms apart). *Effort:* S. *Risk:* handling warms the shell.
5. **Bayesian cartridge.** Fit the four published trials separately, with priors from the ranges above; pass posterior draws to the race. *Why:* replaces guessed intervals; amplitude alone gives ±55 ms. *Algorithm:* emulator (idea 6) and MCMC. *Validation:* coverage on new curves. *Effort:* M. *Risk:* cone and load-cell gain cannot be separated without idea 1 or 2.
6. **Emulator.** One discharge takes about 0.3 s. Tabulate thrust and gas against time over hole, cone, heat, temperature and fill; adiabatic discharges collapse on ∫A dt. *Why:* no change in ms, but it opens Monte Carlo and GPU ensembles. *Validation:* under 0.5 ms against the full model. *Effort:* M. *Risk:* kink where the cartridge becomes liquid-full.
7. **Resolved flow in the hole.** Integrate the relaxation equations along the real area profile A(z), with wall friction, and look for the critical point; replaces the closure N(p) and the free Cd. *Why:* flashing −13 to +32 ms, Cd 0.74 → 1 about 85 ms on the 1.01 mm hole. *Needs:* idea 2. *Validation:* the six CO2 fluxes already in the tests, plus colder data. *Effort:* M. *Risk:* no published data for bubbly CO2 below 0 °C in a 1 mm hole.
8. **Boiling curve with film boiling.** The wall is 30-70 K hotter than the CO2, beyond the critical flux, so a vapour film should insulate it. Use nucleate, transition and film branches with a 1-D conduction layer in the steel. *Why:* predicts the factor 0.1-0.2 that is now fitted; range +21 to −75 ms. *Validation:* shell temperature right after the burn (model: −4 K, against −24 K at the full critical flux). *Effort:* M. *Risk:* residual cold gas and dry ice keep cooling the shell.
9. **Axial two-phase vessel.** Drift-flux equations along the cartridge and neck, with the car's acceleration as body force. *Why:* −20 to +16 ms now rests on one bubble-rise formula. *Validation:* X-ray or clear-tube tests; the published depressurisation profiles. *Effort:* L. *Risk:* much work for 20 ms.
10. **Opening from the launcher.** Pin position against time gives A(t), including a pin that still blocks the hole. *Why:* instantaneous −14 ms, 30 ms time constant +14 ms, plus any firing delay one to one. *Needs:* 1000 fps video. *Validation:* first 30 ms of the thrust curve. *Effort:* S. *Risk:* differs per launcher.
11. **The 4 g cartridge.** The same cone gives 1.25 N·s at 20 °C, but the website's fit to primary-class races wants 0.98. *Why:* a second, independent test of finding 3. *Needs:* one 4 g thrust curve. *Effort:* S. *Risk:* its volume is assumed.
12. **Dry-ice stage.** 0.24 g is left when the triple point is reached at 0.38 s; that tail is worth 18 ms in total. Add solid carried out as particles and slow sublimation. *Validation:* weight 1 s and 60 s after the burn. *Effort:* M. *Risk:* small gain, perhaps 5 ms.

## Not worth doing

* **A better equation of state.** Our equilibrium fluxes agree with an independent code on another equation of state within 0.5 %, and 1 % of flux is not 1 % of impulse.
* **Exact coupling of the car's acceleration into the cartridge.** ±30 % of acceleration changes the time by 0.4 ms.
* **Refining the nucleation delay or the volume.** Under 1 ms each.
* **Sloshing momentum of the liquid.** Flow times cartridge length is 0.002 N·s, 0.1 % of the impulse, about 1 ms.
* **Vapour-only outflow.** A burn of more than 1 s; already rejected in `THRUST-MODEL.md`.
* **Fitting the hole or cone to race times.** They trade off against drag and friction and would hide errors there.

## Known limits

* Stand conditions are unknown. Assuming 18 or 24 °C instead of 20 °C moves the calibrated car A time by −23 or +21 ms; a 7.8 g fill by −23 ms.
* The curve was digitised from the pixels of a chart, to about 0.1 N, and it is one team's rig.
* The bubbly relaxation constant was fitted by its authors to water, not CO2. The factor 1.53 in the bubble-rise velocity and the shell's area, dry-out limit and pull-through depth are textbook or assumed values that we did not check against a source.
* The six CO2 fluxes come from 4.5-12.7 mm holes with clear liquid upstream. The smallest orifice is underpredicted by 23 %, by every model in that paper as well.
* The outflow through the hole is one-dimensional: no wall friction, no slip between the phases.

## Sources

All opened. Values taken from each are named.

* Hammer, Deng, Austegard, Log, Munkejord (2022), *Int. J. Multiphase Flow* 156, 104201, doi:10.1016/j.ijmultiphaseflow.2022.104201; preprint https://www.pvv.ntnu.no/~stm/dring/outflow_preprint.pdf. Six CO2 nozzle and orifice fluxes, contraction 0.74-0.75, delayed equilibrium model, nucleation rate. It also quotes Cd 0.81-0.87 for 1 mm CO2 orifices (Edlebeck et al. 2014, not opened).
* Log, Hammer, Deng, Austegard, Hafner, Munkejord, *Depressurization of CO2 in a pipe: Effect of initial state on non-equilibrium two-phase flow*, preprint of 12 October 2023, https://www.pvv.ntnu.no/~stm/dring/depress_hrm_preprint.pdf. Relaxation times 0.04-2.5 ms.
* Collis et al. (2026), https://arxiv.org/abs/2604.23846, appendix B: constants of the Downar-Zapolski correlation at high pressure.
* Documentation of the `ht` library, https://ht.readthedocs.io/en/latest/ht.boiling_nucleic.html: Cooper and Zuber correlations and worked examples.
* CoolProp fluid file for CO2, https://github.com/CoolProp/CoolProp/blob/master/dev/fluids/CarbonDioxide.json: surface tension (Mulero et al. 2012).
* Published 8 g stand curves and the one-third-of-the-track remark: the engineering portfolio listed under Sources in `docs/reference/THRUST-MODEL.md`.
* The manuscript (draft v6): masses, hole diameter, car A.
