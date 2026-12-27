# Cartridge: thermodynamics, two-phase discharge and thrust

27 December 2026. © 2026 Ermis Tatsis. The car is ours, from its CAD file (`models/car.py`): 51.0 g (weighed by its owner), 16.54 cm² of drag (computed by our wind tunnel, [cfd-sparse.md](cfd-sparse.md)). A number without a mark is computed with that car. Measured, published and assumed numbers say so. A model result is never a measurement.

**In short.** The paper keeps the CO2 at 18 °C while it leaves. The steel shell cannot supply the heat for that. A cartridge that boils and cools, fitted to a published thrust curve and to nothing else, gives our car 1.013 s; the paper's cartridge gives 1.040 s. Which hole the race launcher makes is worth far more than that, and one thrust curve would settle it.

## What was built

| File | Content |
|---|---|
| `src/sim4stem/cartridge/outlet.py` | Flow through a short hole between frozen and equilibrium flashing: relaxation time, superheat limit from nucleation theory, hole length, exit cone, dry ice below the triple point |
| `src/sim4stem/cartridge/transient.py` | `TransientCartridge`: energy balance with a lumped steel shell, boiling heat transfer, nucleation delay, opening, vapour that separates while the car accelerates. Works in `dynamics/trajectory.race()` |
| `src/sim4stem/cartridge/closures.py` | The versions compared here, the published stand curve, the fit to it, the ranked sensitivity |
| `tests/test_cartridge_advanced.py` | 19 tests, about 10 s |

```bash
.venv/bin/python -m sim4stem cartridge
```

The paper's cartridge and the website's are both limits of the same model. With heat that flows without resistance it returns the paper's time within 1 ms. With no heat it returns the website's impulse within 1 %.

## From the paper's cartridge to one that boils

At 18 °C, with 8.04 g of CO2 (measured, the paper's mean).

| Cartridge | Impulse, N·s | Peak, N | Burn, s | Heat from shell, J | Our car, s |
|---|---:|---:|---:|---:|---:|
| Isothermal, equilibrium outlet, 1.01 mm (the paper) | 2.205 | 5.19 | 0.66 | 707 | 1.041 |
| Same, but the heat comes from the real 21.55 g shell | 1.971 | 4.89 | 0.75 | 380 | 1.160 |
| Boiling at the critical heat flux | 1.910 | 4.89 | 0.77 | 290 | 1.189 |
| Adiabatic | 1.710 | 4.89 | 0.87 | 0 | 1.305 |
| Adiabatic, finite-rate flashing, vapour separates | 1.619 | 4.53 | 0.77 | 0 | 1.348 |
| 1.01 mm hole, Cd 0.85, no cone, little heat | 1.661 | 3.87 | 0.92 | 50 | 1.358 |
| 1.01 mm hole, Cd 0.85, the stand's cone and heat | 2.082 | 4.82 | 0.92 | 50 | 1.136 |
| **Fitted to the stand curve, in the car** | 2.105 | 8.76 | 0.46 | 39 | **1.013** |
| The same on a stand | 2.124 | 8.76 | 0.50 | 44 | (1.009) |

Isothermal: the CO2 stays at one temperature. Adiabatic: it gets no heat. Critical heat flux: the most that a wall can give to a boiling liquid. Burn time runs until thrust falls below 2 % of its peak. The first line is 1 ms slower than the paper's own solver, because heat needs a small temperature difference to flow.

### Findings

1. **The paper's cartridge breaks the first law.** It needs 707 J. The shell holds 9.9 J for each degree, so it would have to cool by 71 degrees while the CO2 inside stays at 18 °C. With the real shell and perfect contact, our car is 120 ms slower. No heat-transfer formula is needed to see this.
2. **The published stand curve rejects it too, by its shape.** At 0.2 s the measured thrust is 63 % of its peak (published). The paper's model gives 98 %, the fitted model 66 % in the car and 65 % on a stand. This ratio does not depend on the load cell's calibration.
3. **The stand curve can be matched without a thrust scale.** Four settings fitted to the mean of four published trials miss it by 0.09 N on a 9.1 N peak: effective hole 1.29 mm, exit area twice the throat, opening time 14 ms, and a tenth of the largest possible boiling heat. A straight hole does not get below 0.57 N. A needle that tapers by about 18° would make that cone, but the cone is a **guess**: a straight hole with a thrust scale of 1.24 fits as well. The cone would open to 1.82 mm; the paper photographed openings of 1.005 mm.
4. **The heat is small.** The fit wants 44 to 104 J out of the shell, against 236 J at the largest boiling heat, which fits four times worse (0.33 N). The cartridge is much closer to one without heat than to one at constant temperature.
5. **All of it rests on the stand's thrust being real.** If its extra 24 % came from the rig, our car would need 1.225 s instead of 1.013. In the paper, heat that the shell cannot give stands in for thrust that a straight hole cannot give. That the two times are only 27 ms apart is partly luck: the four trials peak between 7.7 and 9.9 N (published), so their mean is uncertain by about 5 %, which is 44 ms.
6. **Measured times cannot choose between them yet.** Only the two cars of the paper with a measured time can be used for this check, and one goes each way:

   | | Measured, s | Paper's cartridge | Fitted to the stand |
   |---|---:|---:|---:|
   | Car A | 1.136 | 1.194 | 1.189 |
   | Car B | 1.109 | 1.090 | 1.072 |

7. **The website's cartridge is not what separates the two models.** Its curve (2.07 N·s with the 1.2173 scale) gives our car 1.036 s, 3 ms from the paper's. The real difference is in drag and friction ([analysis.md](analysis.md)).
8. **The hole does not fit.** The stand needs 1.29 mm effective; the paper's 38 cartridges measure 1.005 mm, or 0.93 mm after contraction. With the first, thrust on our car ends 7.6 m after the start; with the second near 15 m. The team that published the stand curve reports about a third of the track, 6.7 m, on its own cars. Either the punctures differ or the photographs do not show the throat.
9. **Flashing is fast enough here.** Bubbles are there already, and assuming equilibrium changes the time by only 10 ms. Flashing delayed to the superheat limit would cost 123 ms, but it fits the stand curve about five times worse.
10. **A stand test carries over to the car** within 4 ms, although the car accelerates at up to 11 g. Which way the cartridge points on the stand is worth at most 9 ms.
11. **Cartridge scatter alone can explain the scatter between runs.** One standard deviation of fill (0.23 g, derived from the paper's weighings) is worth 21 ms and one of hole diameter (0.086 mm in 1.005 mm, measured) 23 ms: 32 ms together, against 20 to 50 ms observed (published). The hole's deviation includes the error of the photographs.

### Which assumption moves the time most

One setting at a time, starting from the stand fit (1.013 s).

| Rank | Setting | Low to high | ms at low | ms at high | The range is |
|---:|---|---|---:|---:|---|
| 1 | Exit area / throat area | 1 to 2.6 | +229 | -50 | assumed: straight hole to a 26° taper |
| 2 | Effective hole | 0.93 to 1.40 mm | +124 | -20 | measured: photographs with Cd 0.85, to the stand + 8 % |
| 3 | Boiling heat | 0 to 1 × critical flux | +17 | -60 | assumed bounds |
| 4 | Cartridge temperature | 15 to 21 °C | +34 | -26 | assumed |
| 5 | CO2 fill | 7.80 to 8.28 g | +24 | -21 | measured: ± 2 standard uncertainties |
| 6 | Flashing time | 0 to 3 × | -10 | +23 | assumed |
| 7 | Vapour separation | 0 to 2 × | -12 | +12 | assumed |
| 8 | Opening time | 5 to 20 ms | -9 | +5 | assumed |
| 9 | Hole length | 0.5 to 1.2 mm | +3 | -2 | assumed |
| 10 | Nucleation delay | 0 to 3 ms | -1.4 | +1.0 | published |
| 11 | Volume | 10.25 to 10.57 mL | 0.0 | -0.1 | published |

One per cent of impulse is worth 8.7 ms. Impulse alone is not enough: scaled to the same 2.105 N·s, the versions still span 1.013 to 1.127 s, because a short burn wins.

## The one measurement

**One thrust curve of a race cartridge, pierced by the race launcher, on a load cell at 500 Hz or more. Weigh the cartridge before and after and note its temperature.**

* Without any calibration, thrust at 0.2 s over peak thrust tells the versions apart: 0.98 at constant temperature, 0.80 with the shell's heat, 0.70 without heat and with a straight 1.01 mm hole, 0.63 in the published curve.
* Burn time gives the hole: 0.50 s at 1.29 mm, about 0.9 s at 1.01 mm.
* Impulse per gram gives the effect of a nozzle, whatever the hole's size: 216 m/s without a cone or heat, about 270 m/s in the published curve.
* Over 180 random draws from the ranges above, our car's time has a standard deviation of 97 ms. Knowing impulse to 2 %, peak to 3 % and burn time to 15 ms leaves 25 ms.

Without a load cell: film the first 16 m from the side and note where the white plume stops, near 8, 11 (the paper) or 15 m. That settles the hole, not the impulse.

## Ideas, ranked

1. **Fitting tool for thrust curves.** Least squares for hole, cone, opening time and boiling, with the load cell's own ringing (the published curves ring at about 100 Hz). *Why:* 97 to 25 ms. *Needs:* 5 cartridges, a load cell. *Check:* fit three, predict two. *Risk:* the fixture confines the jet and adds thrust; leave the rear open. *Effort* S.
2. **The hole under a microscope.** Inner and outer diameter and cap thickness of about 10 spent cartridges. *Why:* ±0.2 in area ratio is -19 / +23 ms, and no cone at all +229 ms. *Risk:* an irregular burr is not a cone. *Effort* S.
3. **Weigh every race cartridge,** before and after, on a 0.01 g balance, and correct each run by its own fill. *Why:* one standard deviation is 21 ms, more than most design changes. *Effort* S.
4. **Log the cartridge temperature.** *Why:* 11 ms per °C near 18 °C. Above about 20 °C the cartridge is full of liquid and it drops to about 4. *Check:* runs at 10 and 25 °C (model: 135 ms apart). *Effort* S.
5. **Fit the four published trials one by one,** with the ranges above as a starting belief, and pass the spread on to the race. *Effort* M.
6. **A fast table of discharges** over hole, cone, heat, temperature and fill. One discharge takes about 0.3 s now. No change in ms, but it opens large studies. *Effort* M.
7. **Flow resolved along the hole,** with friction at its wall. *Why:* flashing is worth -10 to +23 ms. *Needs:* idea 2. *Risk:* no published data for bubbly CO2 below 0 °C in a 1 mm hole. *Effort* M.
8. **Boiling with a vapour film.** The wall is 30 to 70 degrees warmer than the CO2, so a film should insulate it. *Why:* it would predict the factor 0.1 that is now fitted. *Check:* the shell's temperature right after the burn (model: 4 degrees colder, against 21 at the largest boiling heat). *Effort* M.
9. **Opening from the launcher.** The pin's position against time. *Why:* an instant opening is worth -14 ms, one of 30 ms +14 ms. *Needs:* video at 1000 frames/s. *Effort* S.
10. **The 4 g cartridge as a second test.** The same cone gives 1.25 N·s at 20 °C, but the website's fit to primary-class races wants 0.98. *Needs:* one 4 g thrust curve. *Effort* S.
11. **Dry ice.** 0.24 g is left when the CO2 starts to freeze at 0.38 s; that tail is worth 13 ms in total. *Effort* M.

## Not worth doing

* **A better equation of state.** Our equilibrium fluxes agree within 0.5 % with an independent code on another equation of state.
* **Exact coupling of the car's acceleration into the cartridge.** ±30 % of acceleration changes the time by 0.4 ms.
* **Refining the nucleation delay or the volume.** 1 ms or less each.
* **Momentum of the liquid that sloshes.** 0.1 % of the impulse, about 1 ms.
* **Vapour-only outflow.** It would burn for more than 1 s; already rejected in [THRUST-MODEL.md](../reference/THRUST-MODEL.md).
* **Fitting the hole or cone to race times.** They trade off against drag and friction and would hide errors there.

## Known limits

* The stand's conditions are unknown; 20 °C and 8.0 g are assumed. With 18 or 24 °C the calibrated time of our car moves by -19 or +19 ms, with 7.8 g by -18 ms.
* The curve was read off the pixels of a chart, to about 0.1 N, and it is one team's rig.
* The constant for bubbly flow was fitted by its authors to water, not CO2. The factor 1.53 in the speed of the bubbles and the shell's area, dry-out limit and pull-through depth are textbook or assumed values that we did not check against a source.
* The six published CO2 fluxes come from 4.5 to 12.7 mm holes with clear liquid upstream. The smallest orifice is underpredicted by 23 %, by every model in that paper as well.
* The outflow through the hole is one-dimensional: no friction at its wall, no slip between liquid and vapour.

## Sources

All opened. Values taken from each are named.

* Hammer, Deng, Austegard, Log, Munkejord (2022), *Int. J. Multiphase Flow* 156, 104201, doi:10.1016/j.ijmultiphaseflow.2022.104201; preprint https://www.pvv.ntnu.no/~stm/dring/outflow_preprint.pdf. Six CO2 nozzle and orifice fluxes, contraction 0.74-0.75, delayed equilibrium model, nucleation rate. It also quotes Cd 0.81-0.87 for 1 mm CO2 orifices (Edlebeck et al. 2014, not opened).
* Log, Hammer, Deng, Austegard, Hafner, Munkejord, *Depressurization of CO2 in a pipe: Effect of initial state on non-equilibrium two-phase flow*, preprint of 12 October 2023, https://www.pvv.ntnu.no/~stm/dring/depress_hrm_preprint.pdf. Relaxation times 0.04-2.5 ms.
* Collis et al. (2026), https://arxiv.org/abs/2604.23846, appendix B: constants of the Downar-Zapolski correlation at high pressure.
* Documentation of the `ht` library, https://ht.readthedocs.io/en/latest/ht.boiling_nucleic.html: Cooper and Zuber correlations and worked examples.
* CoolProp fluid file for CO2, https://github.com/CoolProp/CoolProp/blob/master/dev/fluids/CarbonDioxide.json: surface tension (Mulero et al. 2012).
* Published 8 g stand curves and the one-third-of-the-track remark: the engineering portfolio listed under Sources in [THRUST-MODEL.md](../reference/THRUST-MODEL.md).
* The manuscript (draft v6): masses, hole diameter, its cars A and B with their measured times.
