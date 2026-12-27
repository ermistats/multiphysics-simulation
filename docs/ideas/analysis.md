# Analysis: why a result is what it is, how sure it is, and what to change

27 December 2026. The car is ours, from its CAD file (`models/car.py`): 51 g without a cartridge, to the nearest gram, and 1.5 g for a wheel (weighed by its owner), 16.54 cm² of drag (computed by our wind tunnel, [cfd-sparse.md](cfd-sparse.md)), friction borrowed from another car. All times are from the paper's model, 1.040 s for our car. A number without a mark is computed. Published and assumed numbers say so.

## What was built

| Module (`src/sim4stem/analysis/`) | What it does | Check |
|---|---|---|
| `ensemble.py` | The paper's model for many cars at once. The paper's cartridge is one universal curve that hole, volume and fill only stretch and shift | Within 0.3 millionths of a second of the full solver from 5 to 20 °C |
| `sensitivity.py` | Exact slopes of the finish time in all 14 inputs, in two independent ways | The two ways agree to 1 part in a million; whole races and a car with a known formula agree as well |
| `explain.py` | One run: energy, pace, losses. Two cars: a fair split of their difference (Shapley values), at the line and at every metre. Sentences filled from the run | Energy closes to rounding; the parts add up; the split was checked on the published glove game |
| `uncertainty.py` | Doubt in the inputs to doubt in the time; runs needed to settle an order | Against 20 000 full races: within 3 % |
| `improve.py` | Races every combination of the changes you allow, within a budget and two rules (T3.6, T7.5) | Equal to racing the rivals one by one |
| `measurements.py` | Judges a measurement before it is made, by simulation | Repeating a known measurement gains nothing; a direct one pins its own quantity |

The user still gets one time. Doubt appears only in the technical output.

```bash
.venv/bin/python -m sim4stem explain
```

## Our car

**Expect a slower car on the track.** Real cars of this class are slower than our model says. At the 21 °C of the World Finals it gives our car 1.011 s, and the car that won the fastest-car award there needed 1.073 s in a normal run (median of 8, published by an unofficial site). The push of the cartridge is the first suspect. Every number below shares that doubt, but differences suffer less than finish times: the 3 g are worth 28 to 29 ms with either cartridge. More in [evidence.md](evidence.md).

**The car is 3.0 g too heavy, and that costs 28 ms.** It weighs 51 g to the nearest gram, so between 2.5 and 3.5 g too much or 23 to 32 ms; the rules ask for 48.0 at least (T3.6, published). At 48.0 g it would need 1.012 s instead of 1.040. That is worth as much as 31 % less drag, and no other change on this page comes near. Below 48.0 g nothing is gained, because the car must then carry ballast.

**The light wheels are worth 20 ms in the paper's model, and perhaps only 3 on the track.** At 1.5 g each they have an inertia of 1.66 g cm², against the 2.75 of the 2.5 g wheels that we had assumed before, in a car of the same weight. But in our model of the whole car (assumed grip, not validated) light wheels make the car weave more, and that eats most of the gain: see [mechanics.md](mechanics.md). The 3 g too much cost 31 ms there, so that advice stands. It is not known which parts the 1.5 g includes. If they are a wheel with its bearing, which is the most likely, the time moves by +2 to +6 ms; if they are a wheel with its still disc, by -12; if they are a bare wheel, by +15.

### Where its time goes

- **Pace.** 0.798 s at its top speed (25.0 m/s, at 8.3 m), plus 211 ms to get up to speed and 30 ms from slowing down. It crosses the line at 21.8 m/s.
- **Losses.** 0.922 s with its thrust and mass alone, plus 84 ms of air drag, 30 ms to spin up the wheels and 4 ms of friction. Half of the drag's loss appears after 15 m.
- **Energy.** 29.2 J of thrust work = 17.2 J of motion at the line + 10.1 J of drag + 0.8 J in the wheels + 0.8 J carried off by the gas + 0.4 J of friction. The jet itself carries 79 J.

### What each input is worth

The last column is car A of the paper, one of the two cars there with a measured time. The paper gives it 40 cm² of drag, and the column shows how the advice changes with that.

| Input | Our car | Paper's car A |
|---|---:|---:|
| Car mass | 9.2 ms per g | 9.1 |
| Air drag | 0.92 ms per 1 % (5.5 ms per cm²) | 2.82 |
| Start grade (friction) | 0.21 ms per 0.1 % (3.6 ms per degree of slope) | 0.30 |
| Wheel diameter, inertia fixed | -0.21 ms per 0.1 mm | -0.36 |
| Wheel inertia | 0.30 ms per 1 % | 0.51 |
| CO2 fill, total mass fixed | -6.0 ms per 0.1 g | -7.9 |
| Cartridge temperature | -9.8 ms per °C | -10.9 |
| Opening diameter | -4.3 ms per 0.01 mm | -3.7 |
| Cartridge volume | -1.6 ms per 0.1 mL | -2.2 |

One gram is worth as much as 10 % of drag on our car, and as 3 % on car A. A constant newton of extra force is worth 78 ms over the first metre and 0.6 ms over the last: **the start counts most.**

### Why a changed car is faster or slower

```bash
.venv/bin/python -m sim4stem compare --with mass=48 --with drag=0.45 --with inertia=2.5
```

This car is 3 g lighter, but it has 11 % more drag and heavier wheels. It is only 1.9 ms faster: -27.7 ms from the mass, +10.6 from the drag and +15.3 from the wheels. Most of the 3 g is lost again. The parts add up exactly. For changes of this size the inputs barely affect each other, so slopes are enough. For a very different car (5 g heavier, 40 cm²) the simple sum misses by 0.6 ms of 194.

## Four questions

### 1. How sure is 1.040 s?

One standard deviation of each doubt, in ms:

| Doubt | Our car |
|---|---:|
| Cartridge temperature: 1 °C (assumed) | 10 |
| Drag: 10 % (assumed; it still changes with the size of the wind tunnel's cells) | 9 |
| Mean opening: 0.014 mm (published) | 6 |
| Mean gas: 0.12 g (published) | 7 |
| Weight, given to the nearest gram: 0.5 g | 5 |
| Wheel inertia: 5 % (assumed) | 1 |
| Volume, air density, tilt test, wheel diameter (assumed) | under 2 each |
| **All together** | **17** |

Not in the table: which parts the 1.5 g of a wheel includes, -12 to +15 ms. **And all of this holds only if the paper's model is right. The real races say that it is not:** the gap to them is more than three times this doubt. Its cartridge alone may move the time by more ([cartridge.md](cartridge.md)).

**The paper's own check against measured times** is its seven cars. Its model misses them by 34 ms on average (published). A perfect model would still miss by 13 ms, because the measured times scatter, and by 16 ms with the published doubts of the cartridge. All 34 ms would need an error of about 13 % in the drag of each car, one standard deviation. That is possible, and nobody has checked it. Nor is the miss strong evidence for the model: giving every car the mean of the seven times misses by 38 ms.

### 2. Is it drag or friction?

A finish time fixes only one mixture of thrust, drag and friction. The paper's model has much drag and little friction, the website's the reverse. This table swaps the website's parts into the paper's model, one group at a time:

| | Paper to website | Our car, ms | Paper's car A, ms |
|---|---|---:|---:|
| Thrust curve | 2.21 N·s in 0.73 s to 2.06 N·s in 0.55 s | +10 | +35 |
| Drag area | 16.54 (car A: 40.4) to 10.6 cm² | -46 | -296 |
| Constant force | 0.017 to 0.508 N | +181 | +262 |
| **Total** | | **+146** | **+0.6** |

- **On car A the two models agree only by luck:** two opposite differences of almost 0.3 s cancel. At least one model is far off on both.
- **On our car they do not cancel.** The paper's model says 1.04 s and 22 m/s at the line, the website's 1.19 s and 15 m/s. **One timed race of our car decides which is closer.**
- A constant 0.50 N would hold our car on a slope of 83 %. It starts to roll at about 2.25 % (borrowed). If the force is real, it exists only in the race.
- The advice depends on the answer. With 10.6 cm² and 0.14 N of friction our car would need the same 1.040 s, but 1 % of drag would be worth 0.6 ms instead of 0.9.

### 3. Which measurement is worth the most?

Thrust, hole, drag and friction are left open together over wide ranges (assumed: drag 6.3 to 40 cm², from the least published for a World Finals car to the paper's car A, friction up to 0.7 N, thrust 0.8 to 1.3 times), for our car once its time is known to 12.5 ms. The table shows the doubt that is left, one standard deviation. Noise per run (assumed): 48 ms in the finish time, 0.16 m/s at a gate. Hours are guesses.

| Measurement | Hours | ms per g | ms per 1 % drag | drag, cm² | friction, N |
|---|---:|---:|---:|---:|---:|
| Now | | 1.00 | 0.74 | 9.6 | 0.20 |
| 8 more timed runs | 1.5 | 0.99 | 0.74 | 9.6 | 0.20 |
| Push the car at 4 m/s on the line and time the coast | 1 | 0.88 | 0.73 | 9.6 | 0.03 |
| 8 runs with 20 g of ballast | 1.5 | 0.60 | 0.69 | 8.0 | 0.18 |
| Speed at the line, 8 runs | 2 | 0.99 | 0.39 | 7.4 | 0.18 |
| Speeds at 14 m and 20 m, 8 runs: the loss only | 2.5 | 0.96 | 0.42 | 6.5 | 0.16 |
| Thrust stand, 4 cartridges | 10 | 0.86 | 0.49 | 7.5 | 0.17 |
| Real wind tunnel, 5 % | 16 | 0.67 | 0.26 | 0.8 | 0.20 |
| Push + speed at the line | 3 | 0.79 | 0.31 | 6.1 | 0.03 |
| **Push + speeds at 14 m and 20 m** | 3.5 | **0.50** | **0.24** | **1.7** | **0.03** |

- **Do the push and the two speeds first.** The cartridge is empty after about 11 m, so the last metres of every race are a free coast test. The speed lost there hardly depends on the cartridge (0.06 m/s of scatter, against 41 ms in the finish time).
- The push can be judged by eye. From 4 m/s with an empty cartridge our car rolls 24 m. With little drag and 0.14 N of friction it would stop after 4 m.
- How to do it: [TRACK-TESTS.md](../TRACK-TESTS.md).

### 4. Can cars a few milliseconds apart be ranked?

Not from eight runs. Runs of **each** car until the faster of two has the better mean with 95 % probability:

| True gap | scatter 20 ms | 35 ms | 50 ms |
|---:|---:|---:|---:|
| 2 ms | 542 | 1658 | 3382 |
| 5 ms | 87 | 266 | 542 |
| 10 ms | 22 | 67 | 136 |
| 20 ms | 6 | 17 | 34 |

- The scatter of single runs in the paper is 10 to 75 ms per car (read from its figure 7).
- Most of it can come from the cartridge. With the paper's cartridge, one cartridge instead of the mean moves our car by 39 ms: 37 from the opening and 12 from the gas (car A: 35 ms). The opening's part is an upper limit, because it includes the error of the photographs.
- The model cannot rank them by calculation either. A 5 ms order at 95 % needs the drag of each of two cars like ours to 2 %, with everything else known.
- The paper's two cars with a measured time show the size of the problem: car B was measured 27 ms faster than car A, and the model says 103 ms, of which 90 are drag.

## Ideas, ranked

1. **A coast test in every race.** Two gates in the last 12 m give M (v₁² − v₂²) / 2Δx = F + c v². *Check:* predict the time of a car with a drag plate. *Risk:* the line's friction may differ between push and race. *Effort* S.
2. **Weigh every cartridge and measure its hole.** The model predicts -51 ms per g of filled mass and -432 ms per mm. *Check:* sign and size of the two slopes. *Risk:* the photo's error hides the hole's effect. *Effort* S.
3. **Correct every run to 18 °C.** t₁₈ = t + 9.8 ms (T − 18). Three degrees from one day to the next are 29 ms. *Check:* runs at 10 and at 25 °C. *Effort* S.
4. **Choose changes that are right in every case.** Race each plan of `improve.py` over all cars of `measurements.py` that fit the known time. Today 1 g lighter beats 5 % less drag in 63 % of them, so the order of the advice is still open. *Effort* S.
5. **One fit of all cars together.** Shared thrust, hole and friction, one drag error per car. *Check:* leave one car out and beat 44 ms, the miss of the others' mean. *Risk:* seven cars are few. *Effort* M.
6. **Explain a change of model, not only of car,** as in question 2. *Effort* M.
7. **Shape to time.** Begun: a search over small changes of the real surface ([shape-search.md](shape-search.md)). One newton of drag at 20 m/s is worth 227 ms, so 1 mN is 0.23 ms. With the drag of each part from the wind tunnel this gives milliseconds per part. *Risk:* the wind tunnel's error is larger than most differences. *Effort* L.
8. **The first metre from video.** An error of 0.1 N there is 8 ms. At 240 frames a second there are 44 frames. *Risk:* the launcher's contact is not in the model. *Effort* M.
9. **Paired races.** Alternate the cars (A B B A) and split one batch of cartridges evenly. *Effort* S.
10. **A ghost car.** Draw the gap between two cars along the track, split by cause. *Effort* S.

## Not worth doing

* **Splitting the variance in finer ways (Sobol' indices).** Slopes match 20 000 full races within 3 %.
* **A correction learned from the misses.** Seven finish times cannot teach it, and it would hide the question of drag.
* **More timed runs to settle the physics.** Doubt in the advice falls from 1.00 to 0.99 ms per g.
* **Ambient pressure and wheel diameter as studies of their own.** 0.02 ms per 100 Pa and 0.21 ms per 0.1 mm.
* **A search that follows slopes.** Changes are made or not made; racing all 4096 combinations of 12 changes takes under a second.
* **Races on the GPU.** One processor core runs tens of thousands of races a second.
* **An uncertainty band as the headline.** Owner's decision; the doubts stay in the technical output.

## Limits

* Assumed doubts are judgements. The paper's Table 1 gives sampling uncertainty only.
* Everything here rests on the paper's cartridge. Above about 20 °C with the usual fill the cartridge is full of liquid; that case is handled and tested up to 30 °C.
* The split depends on which inputs are called separate: mass also moves the friction, because that force is mass times grade.

## Sources

* E. Tatsis, *A Physics-Based Simulator for CO2-Powered STEM Racing Cars*, draft v6, 30 October 2026: Tables 1-3, sections 3, 5, 6.
* [THRUST-MODEL.md](../reference/THRUST-MODEL.md) and [SECONDARY-MODEL.md](../reference/SECONDARY-MODEL.md): website model, stand curves (about 2.1 N·s, empty in about 0.5 s), shell volumes, drag areas, rules T3.6 and T7.5. Their own sources were not reopened.
* Methods, from general knowledge and not from an opened source: first-order propagation of doubt (GUM), Shapley value and the glove game, adjoint sensitivity, Bayesian design of experiments. The code's checks do not rely on them.
* Tried without success: the UiTM paper on F1 in Schools drag (ir.uitm.edu.my/93573) and a ZHAW thesis (digitalcollection.zhaw.ch) did not load, so no drag figure is quoted from them.
