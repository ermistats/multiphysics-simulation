# Mechanics: the car as a real body

27 December 2026. The car is ours, from its CAD file (`models/car.py`). Its weight (48.0 g), balance and friction are still assumed, and its drag area (16.54 cm²) is computed by our wind tunnel, the best number so far and not a converged one ([cfd-sparse.md](cfd-sparse.md)). A number without a mark is computed with that car. Published and assumed numbers say so. Nothing here was measured by us.

**Question:** is a point mass with one constant resistance good enough? **For this car, nearly.** With good bearings and the assumed grip, everything that the point mass leaves out changes the time by less than 1 ms with the paper's thrust (+0.2) and by -4 ms with the website's: the skid at the start saves about what bearings and line cost. With everything at its worst at once it is +54 and +43 ms.

## What was built

`src/sim4stem/mechanics/`, numpy and scipy only.

| File | What it does |
|---|---|
| `vehicle.py` | Planar car: forward motion, two axles that roll or slide, axle loads, pitch, rear axle in the air and landing. Hard contact, integrated between the moments of change |
| `resistance.py` | Plain bush, ball bearing (Palmgren), a published wheel spin-down, windage, contact hysteresis, toe scrub, joints in the track, a measured c0 + c1 v + c2 v² |
| `tether.py` | Taut line on two guides with play: pull, friction, sag, weight lifted off the track |
| `lateral.py` | Drift, yaw and weave of the guided car, with the friction shared between spin-up and steering |
| `body.py` | The whole car in space, all motions and contacts together |
| `bench.py`, `track.py` | Turn coast times into forces with their errors; what any test can tell ([how to test](../TRACK-TESTS.md)) |
| `study.py` | The tables below |

```bash
.venv/bin/python -m sim4stem effects
```

It takes about a minute. Add `ranking`, `launch`, `force` or `bench` for one part.

**Checks** (`tests/test_mechanics.py`, `tests/test_body.py`). With the extras off, the finish times equal the simple solver's within 2e-9 s. Friction and load limits hold at every instant of nine races. Exact answers from theory come back: sliding launch, lift-off thrust, the energy of the weave, the swing on the line, von Karman's disc, Hertz contact, the shock of a joint, a coast. The published spin-down curve comes back from its torque.

## What each effect costs

"Paper" is the paper's model, 1.032 s. "Website" is the website's thrust and drag area (scale 1.2173, 10.6 cm²) with the small friction of a tilt test, 0.995 s. The last column is the constant force that would cost the same time there. Positive is slower, and a dash means that the effect saves time. The cases are assumed unless the line says otherwise.

| Effect: low / high case | Paper, ms | Website, ms | Same as, N |
|---|---:|---:|---:|
| Ball bearings with wheel windage: best / light machine oil (published rig) | +6 / +24 | +6 / +26 | 0.02 / 0.10 |
| Wheels slide at launch, grip 0.4 / 0.2, with the thrust unloading the rear axle | -3 / -15 | -5 / -19 | - / - |
| The same with equal axle loads | 0 / -15 | -4 / -19 | - / - |
| Weave against the line, wheel grip 0.15 / 0.5 at guide friction 0.3 | +3 / +18 | +4 / +18 | 0.02 / 0.07 |
| The same at wheel grip 0.3, guide friction 0.15 / 0.5 (quoted by teams; not checked by us) | +2 / +6 | +2 / +7 | 0.01 / 0.03 |
| Track joints every 2 m, step 0.1 / 0.5 mm | +1 / +14 | +1 / +14 | 0.00 / 0.05 |
| Ball bearings alone (Palmgren), oil of 10 / 100 mm2/s | +2 / +11 | +2 / +11 | 0.01 / 0.04 |
| Plain bush on a 3 mm shaft, friction 0.05 / 0.25 | +1 / +5 | +1 / +5 | 0.00 / 0.02 |
| Cartridge pointing 2 deg down / up, no weave | +4 / -4 | +4 / +2 | 0.02 / 0.01 |
| Rear lift area -5 / +5 cm2, no weave | +2 / -3 | +2 / -4 | 0.01 / - |
| Line picked 1 / 5 mm off the track | +2 / +4 | +2 / +4 | 0.01 / 0.01 |
| Running friction 0.3 / 1.5 of the incline value | -3 / +2 | -3 / +2 | - / 0.01 |
| Thrust line 30 / 40 mm high instead of 34, no weave | 0 / -3 | 0 / +2 | 0.00 / 0.01 |
| Toe 0.25 / 2 deg on every wheel, scrub only | 0 / +2 | 0 / +2 | 0.00 / 0.01 |
| Guides holding the line 1.5 / 5 mm too high | 0 / +2 | 0 / +2 | 0.00 / 0.01 |
| Wheel windage, smooth disc | +1 | +1 | 0.01 |
| Rolling hysteresis, hard / rubbery track | 0 / 0 | 0 / 0 | 0.00 / 0.00 |
| **All at once, nominal:** grip 0.3, guide friction 0.3, best bearings | 0 | -4 | - |
| **All at once, worst:** grip 0.5, guides 0.5, light oil, 0.5 mm joints, 2 deg toe | +54 | +43 | 0.15 |

On the paper's car A, with the balance that was assumed before we had a CAD file, the two last lines were +20 and +135 ms. The difference is the balance: see the weave.

### The start: the wheels skid, and that saves time

- To roll without slipping the wheels need a friction coefficient of 0.45 with the paper's thrust and 0.76 with the website's. Published tables give 0.2 to 0.4 for hard plastics. Nobody has measured these wheels on a real track.
- Friction between wheel and track only moves momentum from the car to its wheels. Until they are spun up, a sliding car is ahead. So a skid is worth 3 to 19 ms at grip 0.4 to 0.2: a gain, not a loss.
- **The rear wheels stay on the track.** The thrust passes above the centre of mass and presses the nose down. It would take 9.7 N to lift the rear axle; the paper's thrust peaks at 5.2 N and the website's at 8.7 N. The rear axle keeps at least 0.20 N and 0.06 N of its 0.63 N.
- But it keeps too little to spin up at once: over the first metre a rear wheel turns 53 % (paper) or 16 % (website) of what a rolling wheel would. **A mark on a rear wheel and a phone at 240 frames a second can tell which thrust is right.**
- Lighter rims are worth less than the paper's model says. 1.5 g more rotating mass costs 13.8 ms if the wheels roll and 6.2 ms if they slide (website: 14.7 and 5.9). A published track test points the same way: at equal car mass, 1.28 g wheels ran 1.182 s and 0.80 g wheels 1.185 s. No scatter was given, so it is only a hint.

### The weave

A rear axle that slides has little sideways grip. The car wants to turn round, the guides on the line hold it, and it swings between them.

| Weave, ms (`body.py`, mean of three crooked cars, assumed) | Paper | Website |
|---|---:|---:|
| Grip 0.3, guide friction 0.3 | +4 | +4 |
| Guide friction 0.15 / 0.5 | +2 / +6 | +2 / +7 |
| Wheel grip 0.15 / 0.5 | +3 / +25 | +5 / +24 |

- The car swings by about 1.5 degrees and up to 43 mm to the side, and presses on the guides with 0.05 N on average.
- **Our car weaves less than a car with its weight in the middle.** The CAD file puts the centre of mass of the loaded car 115 mm behind the front axle of a 138 mm wheelbase. So the rear wheels stay loaded and steer. With an earlier guess of the balance, before we had the CAD file, the rear axle left the track and the weave cost 7 times as much.
- With grip 0.5 the cost is 7 times higher. Clean, soft wheels are not free.
- Skid and weave together at grip 0.2 / 0.3 / 0.4: -13 / -2 / +9 ms (website: -15 / -5 / +5). Dust on wheels or track could therefore make a good part of the 20 to 50 ms between runs (published). This is a guess to test.
- **Not validated.** A published portfolio reports a race model of its own where guide friction from 0.15 to 0.5 costs 36 ms. Here it costs 4 ms. Both are models.
- The air on a car that points off its path is not in these numbers. `body.py` has a place for it. The earlier numbers came from a car that is no longer used. New ones for our car are in [air-forces.md](air-forces.md).

### The front axle is light

At rest with a full cartridge the front wheels carry 0.13 N and the rear ones 0.63 N; when the gas has left, 0.15 and 0.54 N (from the CAD file, with assumed densities).

In the wind tunnel the air lifts the front of the car. At speed it takes 10 cm² times the dynamic pressure off the front axle ([cfd-sparse.md](cfd-sparse.md)): 7 cm² of lift, and 3 because the drag acts above the road (assumed 25 mm) and tips the car back. Without thrust, that is more than the front wheels carry above about 15 m/s, and the car goes faster than that.

**So in the model the front wheels leave the track,** at 25 m/s, 0.34 s after the start, when the thrust fades. They stay up to the finish, with the nose at most 2.2 degrees high, held by the guides. (The cartridge here is the one fitted to the stand; with the paper's it is 0.45 s.) With 70 % of that lift it still happens, with 60 % hardly or not at all. The model's car then gets 5 to 6 ms faster, but do not count on that: the drag was computed for a level car.

How sure is the lift? The forces on the surface add up to 0.2 %, but **no measurement confirms it.** An independent review puts the 10 cm² at ±2, mostly because of how the thin wedges under the wheels are closed. The balance rests on assumed densities.

*Check:* a phone on the floor beside the track ([TRACK-TESTS.md](../TRACK-TESTS.md), test 4). *Before that:* put each axle on scales.

### Can friction be 0.50 N, as the website says?

The website adds a constant 0.504 N to every high-school car, fitted to race times. A tilt test gives 0.017 N, 29 times less.

- **What is far too small.** The whole car weighs 0.76 N at the start and 0.68 N when empty. Four *locked* wheels that slide at friction 0.3 would give 0.20 to 0.23 N. For 0.50 N they would need a coefficient of 0.7. That rules out bearings, rolling, toe and starting friction together.
- **What can add to it.** The guides, because they feel the line (9.8 N) and not the weight; poor bearings at speed; steps between track pieces. Everything at its worst at once comes to 0.15 N. That is one bad case, not an upper limit.
- **What is more likely.** Too little drag, too much thrust, or both. The two cars of the paper with a measured time show it, because only a measured time can say what force is missing:

| Force that the website's model needs, at thrust scale 1.2173 | 10.6 cm² | 15 cm² | 20 cm² | the paper's own drag |
|---|---:|---:|---:|---:|
| Car A (measured 1.1358 s) | 0.401 N | 0.317 N | 0.220 N | none, already 68 ms too slow (40.4 cm²) |
| Car B (measured 1.1090 s) | 0.377 N | 0.289 N | 0.189 N | 0.056 N (26.6 cm²) |

At thrust scale 1.1 and 10.6 cm² they need only 0.12 and 0.09 N.

### How far `body.py` can be trusted

17 equations: position, three angles, their rates, four rim speeds and the gas. A race takes about half a second.

- Held straight, it gives the planar model's time within 0.1 ms.
- Contact stiffness from 2e4 to 4e5 N/m and damping from 0.1 to 0.4 (assumed) move the time by less than 0.1 ms.
- Energy closes to 0.01 %.
- An independent review found that the first version gave a spinning wheel its full sideways grip as well. That is repaired. The reviewer's own model gave the same range for the weave on the paper's car A.

## Tests on the track, and the precision they need

5 ms of race time is:

| Quantity | Paper | Website with its 0.504 N |
|---|---:|---:|
| Constant force | 0.019 N | 0.010 N |
| Drag area | 0.9 cm² | 0.5 cm² |
| Thrust | 0.6 % | 0.3 % |
| Rotating inertia | 10 % | 7 % |
| Mass | 0.5 g | 0.3 g |

A change of 0.04 in guide friction is worth 0.5 ms on our car, and 0.02 in wheel grip 3 ms.

| Test | Gives | What it can tell |
|---|---|---|
| Two filmed coasts on the line with an empty cartridge, from 12 and 4 m/s, 240 frames/s, a mark every metre for 12 m | Friction and drag area | One pair: ±6 ms of race time (paper) or ±10 (website). Five pairs: ±3 / ±5 ms, drag area ±0.7 / ±0.8 cm². The fast coast alone is useless: ±73 ms |
| Speed at the finish, two gates 1 m apart, ±0.1 m/s | **Separates high drag from high friction** | 22.0 m/s at the line with our drag, 15.5 with 40 cm². With the time (±5 ms) and a known drag area: thrust ±1 %, force ±0.02 N |
| Video from above, as much of the track as fits | Weave | Predicted for the three crooked cars: 1.3 to 1.7 degrees, and 12 to 33 mm to the side in the first 10 m, up to 43 mm later. How much and where depends on how crooked the car is, which is assumed |
| Marked rear wheel, first metre, 240 frames/s, from the side | Slip, thrust | Predicted 53 % (paper) or 16 % (website) of a rolling wheel |
| Tilt a piece of track with the wheels taped | Wheel grip | 0.5 degrees is 0.01 in grip, 1.3 ms |
| Wheel spin-down | Bearing and windage | ±20 % of the time to stop is enough: 1 to 5 ms |
| Tilt test of the whole car (the paper's) | Force at walking speed | ±0.1 % grade is 0.2 ms: precise, but blind to losses that grow with speed. The best published wheels lose 0.0002 N at 1 m/s and 0.025 N at 20 m/s (light oil 0.105 N) |

## What is assumed

- **The car:** densities, and so the balance and the wheels' inertia; the drag's height (25 mm); the friction, borrowed from another car's tilt test. Geometry is from the CAD file: wheelbase 138.0 mm, thrust line 34.0 mm, tracks 52.6 and 57.0 mm.
- **The line:** 9.8 N (1 kg, published Greek rules), 0.8 mm nylon, 3 mm holes 145 mm apart (from the CAD file), anchors 1 m before and 3 m after (assumed).
- **Speed:** the published spin-down starts at 10,500 turns a minute. The race reaches 17,000 and is extrapolated with the same formula.
- **Wheel windage** may already be in a drag computed with turning wheels. Do not count it twice.

## Ideas, ranked

1. **Weigh the car, each axle and one wheel of each kind.** The balance decides skid, weave and whether the front lifts. Two grams are worth 18 ms. *Effort* S.
2. **One fit for thrust and resistance.** Coasts, finish speed and filmed races together (`sim4stem track` does the coasts and the speed). *Why:* a filmed race alone leaves ±0.14 N; with coasts it is a few thousandths. *Risk:* cartridges scatter, so each race needs its own thrust. *Effort* M.
3. **Advice on wheels that knows about sliding.** The rolling model overstates lighter wheels by a factor of 2.2. *Needs:* grip. *Check:* the same car with two wheel sets, 10 runs each. *Effort* S.
4. **Grip as the cause of scatter.** Grip 0.2 to 0.4 moves the time by 21 ms. *Check:* two sets of runs, with wiped and unwiped wheels. *Effort* S.
5. **Bearing loss from a team's own spin-down.** Worth 6 to 24 ms between the published cases. *Needs:* a tachometer or the sound of the wheel. *Effort* S.
6. **The real track.** Measure the steps at the joints with a feeler gauge. Up to 14 ms, and it grows with the square of the step. *Effort* M.
7. **Drag and lift of a car that runs nose up.** Two more runs of the wind tunnel, at 1 and 3 degrees. Only if a video shows the front wheels in the air. *Effort* M.
8. **Push at the start.** Starting pin and seal push the car sideways a little. A crooked start is worth 1 to 3 ms here. *Effort* S.

## Not worth doing

- **Rolling hysteresis of hard wheels:** 0.01 ms on a hard track, 0.3 ms on a rubbery one.
- **Toe as scrub alone:** 2 ms at 2 degrees.
- **A separate sticking phase at the start:** the thrust passes the starting friction in the first thousandth of a second.
- **Waves in the line:** the car runs at about a fifth of their speed, so forces change by about 4 %.
- **A general multibody engine:** its contact constants would be new unknowns.

## Sources

Opened for this work:

* Engineering portfolio of a World Finals team, already listed in `docs/reference/THRUST-MODEL.md` (Sources): spin-down formula, inertia 402.583e-9 kg m2 and radius 14.2 mm; spin times 117.17 s (factory lubricant), 27.84 s (light machine oil), 73.20 s (a week in open air), 34.34 s (sawdust); guide friction 0.15 / 0.3 / 0.5 and its 36 ms; the two wheel sets on the track.
* Stammler, M. et al. (2018), *Wind Energ. Sci.* 3, 97: Palmgren's friction torque below 2000 mm2/s rpm. https://wes.copernicus.org/articles/3/97/2018/wes-3-97-2018.pdf
* ZKL, limiting speeds and friction: exponent 2/3 for the lubricant torque, M = 0.5 mu P d, mu = 0.0015 for ball bearings. https://www.zkl.cz/de/produkty/obecne-informace-pro-konstruktery/6-mezni-otacky-a-vibrace
* Schaeffler, friction and increases in temperature: the limit nu n = 2000 and f0 = 1.1 for light deep groove series. https://medias-at.schaeffler.com/en/friction-and-increases-in-temperature
* NHBB, starting torque of miniature bearings: at most 1,500 mg mm (15 micro-N m) at 75 g thrust load for the smallest sizes. The tilt test's friction equals 61 micro-N m per wheel, so it is not bearing friction alone. https://www.nhbb.com/knowledge-center/engineering-reference/miniature-instrument-bearings/starting-and-running-torque
* Engineering ToolBox, friction coefficients (nylon on steel 0.4, nylon on nylon 0.15-0.25, polyethylene on steel 0.2; mostly static). https://engineeringtoolbox.com/friction-coefficients-d_778.html
* Wikipedia, von Karman swirling flow: torque of a disc, 1.94 on both faces (solved again in the tests). https://en.wikipedia.org/wiki/Von_K%C3%A1rm%C3%A1n_swirling_flow
* 2025 Australian Technical Regulations, Development and Professional classes: guide hole at least 3 mm, guides at least 120 mm apart, one toward the front and one toward the rear. https://rea.org.au/wp-content/uploads/2025-Australian-Technical-Regulations-v2.0-Dev-Pro-Classes.pdf
* The manuscript (draft v6): inputs and measured times of its cars A and B. `docs/reference/SECONDARY-MODEL.md`: the website's force, shapes and drag area.

Derived here from textbook mechanics, no source opened: Hertz line contact with hysteresis, Euler-Eytelwein friction, taut-string forces, creep-limited friction, the joint shock.
