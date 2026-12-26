# Analysis: why a result is what it is, how sure it is, and what to change

26 December 2026. All times are model results for the manuscript's car A (1.1936 s) unless stated. Marks: **[P]** published, **[D]** derived here from published numbers or from the model, **[A]** assumed.

## What was built and what it showed

| Module (`src/sim4stem/analysis/`) | What it does | Check |
|---|---|---|
| `ensemble.py` | The paper's model for many cars at once. The isothermal cartridge is one universal curve in s = A t / V, so hole, volume and fill only stretch and shift it | Within 0.4 µs of `trajectory.race` from 5 to 20 °C (21 µs where the cartridge starts liquid-full) |
| `sensitivity.py` | Exact slopes of the finish time in all 14 inputs, by the variational equations with the finish-event term and, separately, by the adjoint | The two routes agree to 4e-7; central differences of whole races to 2e-6; a closed-form car (constant thrust, drag) to 2e-7 |
| `explain.py` | One run: energy ledger, pace, loss budget. Two cars: Shapley values, at the line and at every metre. Sentences filled from the run | Ledger closes to 2e-14 J of 27.9 J; parts add up to 1e-14 s; Shapley code checked on the published glove game |
| `uncertainty.py` | Input doubt to time doubt with covariances; runs needed to settle an order | First order against 20 000 full races: within 3 % |
| `improve.py` | Races all 2^k plans of k allowed changes under a budget and two rules (T3.6, T7.5) | Equal to racing the rivals one by one |
| `measurements.py` | Judges a measurement before it is made, by simulation | Repeating a known measurement gains nothing; a direct one pins its own quantity |

The user still gets one time. Doubt appears only in the technical output.

### Slopes of the finish time [D]

| Input | Car A | Car B |
|---|---:|---:|
| Car mass | 9.10 ms per g | 9.20 |
| Air drag | 2.82 ms per 1 % | 1.62 |
| Start grade | 0.298 ms per 0.1 % grade (5.2 ms per degree of slope) | 0.230 |
| Wheel diameter, inertia fixed | −0.361 ms per 0.1 mm | −0.337 |
| Wheel inertia | 0.510 ms per 1 % | 0.477 |
| CO2 fill, total mass fixed | −7.93 ms per 0.1 g | −6.67 |
| Cartridge temperature | −10.9 ms per °C | −10.1 |
| Opening diameter | −3.65 ms per 0.01 mm | −4.06 |
| Cartridge volume | −2.20 ms per 0.1 mL | −1.78 |
| Ambient pressure alone | 0.025 ms per 100 Pa | 0.021 |

A constant newton over the first metre is worth 94 ms; over the last metre 1.7 ms.

### Why car A needs 1.194 s [D]

* Pace: 0.882 s at its top speed (22.7 m/s), +196 ms getting up to speed, +115 ms slowing down after 6.6 m.
* Losses: 0.906 s with this thrust and mass alone, +232 ms air drag, +51 ms spinning up the wheels, +5 ms running resistance. Half of the drag loss appears after 15 m.
* Energy: 27.9 J of thrust work = 17.8 J drag + 8.4 J motion at the line + 0.7 J wheels + 0.7 J carried off by the gas + 0.35 J resistance. The jet carries 79 J.

### Why car B is 103.2 ms faster [D]

Air drag −90.1, mass −8.1, wheel inertia −3.8, start grade −1.1, wheel diameter −0.2 ms. The sum is exact. One-at-a-time changes give −103.3 ms: the inputs barely interact here.

## Four questions, answered with numbers

### 1. How much of the 34 ms average miss could be input uncertainty?

Average miss that a perfect model would still show against the measured references, with their repeatability (3.8-25.7 ms, manuscript Table 3 [P]) included:

| Doubt counted | Finish-time doubt | Expected average miss |
|---|---:|---:|
| Only the references' repeatability [P] | 0 | 12.6 ms |
| + Table 1 means: gas 0.12 g, opening 0.014 mm [P] | 10.2 ms | 15.5 ms |
| + temperature 1 °C, volume 0.1 mL, air density 1 %, car data [A] | 15.6 ms | 18.4 ms |
| + CFD drag 10 % per car [A] | 32.2 ms | 29.2 ms |

* The published uncertainties explain under half of the miss. All of it needs a CFD error of about 12.6 % per car (one standard deviation). That is not far-fetched, and nobody has checked it.
* Shared doubt is 15.3 ms, so the +13.5 ms bias is not evidence against the model.
* The miss is not strong evidence for the model either. Giving every car the mean of the seven references misses by 38 ms (44 ms if each car is left out of its own mean). The rank correlation is 0.54, which seven cars reach by chance about one time in five.

### 2. What can the measurements identify?

Finish times fix one combination of thrust, burn length, drag and friction. Swapping the website's parts into the paper's model for car A, one group at a time:

| | Paper → website-like | Share of the change [D] |
|---|---|---:|
| Thrust curve | 0.73 s burn, 2.21 N s → 0.55 s, 2.06 N s | +35 ms |
| Drag area | 40.4 → 10.6 cm² | −296 ms |
| Constant force | 0.017 → 0.508 N | +262 ms |
| **Total** | 1.1936 → 1.1942 s | **+0.6 ms** |

**The two models agree only because two opposite differences of almost 0.3 s cancel.** At least one model is far off on both. The impulses are close to each other and to the published ~2.1 N s, so the open question is drag against friction more than thrust against friction.

* The paper's 0.985 N at 20 m/s is a drag area of 40 cm². `THRUST-MODEL.md` cites 6.3-10.7 cm² for World Finals cars (those sources were not reopened here). With 10.6 cm² the paper's model gives car A 1.013 s. The CFD set-up (units, full or half car, reference speed) should be checked first.
* A constant 0.50 N would hold the car on a grade of about 86 %. The measured start grade is 2.25 %. If that force is real, it exists only in the run: tether line, guides, or something that grows with thrust or speed.
* The advice depends on it. Car A with drag × 0.26 and 0.53 N of friction also needs 1.1936 s, but then 1 g is worth about 13 ms (not 9) and 1 % drag 0.9 ms (not 2.8).

### 3. Which measurement is worth the most?

Thrust, hole, drag and friction left open together over wide ranges [A], one car known to 12.5 ms. "Left" is the expected standard deviation after the measurement. Noise per run: 48 ms finish time, cartridge scatter from Table 1, 0.16 m/s gate speed [A]. Hours are estimates [A].

| Measurement | Hours | ms per g | ms per 1 % drag | drag factor | friction, N |
|---|---:|---:|---:|---:|---:|
| Now | | ±1.35 | ±1.13 | ±0.28 | ±0.20 |
| 8 more timed runs | 1.5 | 1.34 | 1.13 | 0.28 | 0.20 |
| Push the car at 4 m/s and time the coast, on the line | 1 | 1.22 | 1.09 | 0.28 | **0.03** |
| 8 runs with 20 g of ballast | 1.5 | **0.66** | 1.00 | 0.21 | 0.17 |
| Finish speed, 8 runs | 2 | 1.34 | 0.54 | 0.21 | 0.17 |
| Speeds at 14 m and 20 m, 8 runs: the loss only | 2.5 | 1.30 | 0.67 | 0.21 | 0.14 |
| Thrust stand, 4 cartridges | 10 | 1.23 | 0.66 | 0.21 | 0.16 |
| Wind tunnel, 5 % | 16 | 0.79 | 0.47 | 0.05 | 0.20 |
| **Push and coast + speeds at 14 m and 20 m** | 3.5 | **0.34** | **0.14** | **0.05** | **0.03** |

* **Do these two first.** After about 12 m the cartridge is empty, so the last metres of every race are a free coast-down test. The speed lost there barely depends on the cartridge (0.07 m/s scatter, against 37 ms in the finish time). Any first gate between 8 and 14 m works equally well.
* The push test is visible by eye. From 4 m/s with an empty cartridge, the paper's car A coasts 19.5 m; the low-drag, high-friction car with the same race time stops after 1.1 m.

### 4. Can seven cars a few milliseconds apart be ranked?

Not from eight runs. Runs of **each** car until the faster of two has the better mean with 95 % probability [D]. This is the chance of the right order, not a significance test: for a 5 ms gap a two-sided test at 5 % with 80 % power needs 252 runs at 20 ms of scatter and 1570 at 50 ms. The scatter of single runs read from the paper's Figure 7 is 10 to 75 ms per car, 52 ms pooled:

| True gap | scatter 20 ms | 35 ms | 50 ms |
|---:|---:|---:|---:|
| 2 ms | 542 | 1658 | 3382 |
| 5 ms | 87 | 266 | 542 |
| 10 ms | 22 | 67 | 136 |
| 20 ms | 6 | 17 | 34 |

* Seven cars 5 ms apart, 35 ms scatter, 8 runs each: the full order comes out right 1 % of the time, the winner 45 %. With 128 runs each: 40 % and 87 %.
* If the seven references were the true times, a repeat of the same event would give the same full order 15 % of the time, and the same winner 80 %.
* The model cannot do it by calculation either. A 5 ms order at 95 % needs each car's own doubt below 2.1 ms, that is drag known to 0.8 %.
* Table 1 predicts most of the scatter. One cartridge instead of the mean (opening s = 0.086 mm, gas s = 0.23 g) moves the time by 35 ms: 31 from the opening, 16 from the gas. The scatter implied by the references is about 48 ms. The opening figure is an upper limit, because it includes the photograph's error.

## Ideas, ranked

1. **Coast-down from every race.** Two gates in the last 12 m: M (v₁² − v₂²) / 2Δx = F + c v². Effect: the 262 ms and 296 ms shares above stop being interchangeable. Needs: two gate pairs, push test. Validate: predict the time of a car with a drag plate. Effort S. Risk: line friction may differ between push and race.
2. **Weigh every cartridge before and after the run, and measure its hole.** Regress time on both. The model predicts −70 ms per g of filled mass and −366 ms per mm. If Table 1's spread is real, scatter falls from 48 to 33 ms and the runs needed halve. Validate: sign and size of the two slopes. Effort S. Risk: the photo error hides the hole's effect.
3. **Plan choice that survives the open physics.** Race each plan of `improve.py` over all draws of `measurements.py` that fit the known time; choose by worst or mean regret. Today 1 g lighter beats 5 % less drag in 42 % of those draws, so the order of the advice is open. Effort S. Needs nothing new.
4. **One joint fit of all cars.** Shared thrust, hole and friction, one CFD error per car, runs with cartridge scatter; sample with `ensemble.py`. Splits the 13.5 ms bias from the 32 ms that is left without it. Validate: leave one car out, beat 44 ms (mean of the others). Effort M. Risk: seven cars are few; without idea 1 the prior decides.
5. **Explain a change of model, not only of car.** Shapley shares over model parts (thrust law, wall heat, friction law, drag law), as in question 2. Effect: ±300 ms shares behind a 0.6 ms total. Needs a common interface for thrust and force laws. Validate: shares add up. Effort M.
6. **Correct every timed run to 18 °C and the mean cartridge.** t₁₈ = t + 10.9 ms (T − 18) and the slopes of idea 2. A 3 °C day-to-day difference is 33 ms, as large as the whole average miss. Needs a thermometer on the cartridge. Validate: 10 °C against 25 °C runs. Effort S. Risk: the slope is unvalidated.
7. **Shape to time.** dt/dD = 286 ms per N at 20 m/s joins the adjoint of a flow solver or a table of surface forces, and gives ms per part of the body. 1 mN less drag is 0.29 ms. Validate: change one part, run the full chain. Effort L. Risk: CFD error (question 1) is far larger than the differences.
8. **Best place for the gates.** Maximise the expected gain of `Study.left` over gate positions. Already nearly flat between 8 and 14 m with the push test (left: 0.26-0.32 ms per g), so a coarse answer is enough. Effort S.
9. **First metre from video.** 94 ms per N make the launch the most sensitive place: a 0.1 N error in the thrust rise over the first metre is 9 ms. 240 frames per second give about 44 frames there. Validate against a thrust stand. Effort M. Risk: launcher contact is not in the model.
10. **Paired race plan.** Alternate the cars (ABBA) and split one cartridge batch evenly. Runs needed scale with the scatter left in the difference: removing a shared drift of 20 ms from 48 ms saves 17 % of the runs [A drift size]. Effort S.
11. **"Ghost car" view.** Plot the per-metre shares of `explain_difference` as stacked gaps along the track, with the sentences. Physics effect 0 ms; it is how a team sees that B's drag advantage is mostly earned after 15 m. Effort S.
12. **Trust-region warning.** Slopes hold for small changes only; compare the slope with a full race and warn when they differ by more than 1 ms. For A → B the interactions are 0.1 ms, so it matters for big changes. Effort S.
13. **Races on the GPU.** On paper: no state is shared between races, single precision changes the time by at most 0.003 ms (tested on the CPU), and the vapour nodes are the same for all. But one CPU core already runs about 100 000 races/s, and the biggest study foreseen here (idea 4, 10⁶ samples × 7 cars) takes about 70 s. Worth it only if a race becomes much dearer (pitch, tether, wall heat). Effort M. The speed-up was not measured.

## Not worth doing

* **Sobol' indices.** First order matches 20 000 full races within 3 %, so variance shares from the slopes are enough.
* **A discrepancy term learned by a Gaussian process.** Seven finish times cannot train it; it would hide the drag question.
* **More timed runs to settle the physics.** Doubt in the advice falls from ±1.35 to ±1.34 ms per g.
* **Ambient pressure and wheel diameter as separate studies.** 0.025 ms per 100 Pa (without its effect on air density) and 0.36 ms per 0.1 mm.
* **A local gradient optimiser.** Changes are made or not made; racing all 4096 plans of 12 changes takes under a second and cannot stop at a local optimum.
* **An uncertainty band as the headline.** Owner's decision; the numbers above stay in the technical output.

## Limits

* Doubts marked [A] are judgements. Table 1 gives sampling uncertainty only.
* Everything is conditional on the paper's isothermal model. Above about 20 °C with the nominal fill the cartridge is full of liquid; that case is handled and tested up to 30 °C.
* Shapley shares depend on which inputs are called separate: mass also moves the resistance, because the start-grade force is mass times grade.

## Sources

* E. Tatsis, *A Physics-Based Simulator for CO2-Powered STEM Racing Cars*, draft v6, 30 October 2026: Tables 1-3, sections 3, 5, 6.
* `docs/reference/THRUST-MODEL.md` and `docs/reference/SECONDARY-MODEL.md` in this repository: website model, stand curves (~2.1 N s, empty in ~0.5 s), shell volumes, drag areas, rules T3.6 and T7.5. Their own sources were not reopened.
* Methods, from general knowledge and not from an opened source: first-order propagation (GUM), Shapley value and the glove game, adjoint sensitivity, Bayesian experimental design. The code's checks do not rely on them.
* Tried without success: the UiTM paper on F1 in Schools drag (ir.uitm.edu.my/93573) and a ZHAW thesis (digitalcollection.zhaw.ch) did not load, so no drag figure is quoted from them.
