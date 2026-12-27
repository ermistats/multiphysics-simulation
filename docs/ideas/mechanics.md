# Mechanics: the car as a real body

Question: is a point mass with one constant resistance good enough? Answer: for the bearings, the rolling and the pitch, nearly (each below about 10 ms with good parts). For the guides on the tether line, probably not: the model predicts 5-55 ms there, and one overhead video can confirm or reject it. None of it is a likely source of the website model's 0.50 N: a nominal car reaches 0.02 N, and every effect here at its worst at the same time 0.31 N.

**Corrected on 26 December 2026 after an independent review.** The first version gave a wheel that was being spun up its full sideways grip as well, which made the weave 6 to 28 ms too expensive. All numbers below are recomputed. The reviewer's own model, with every motion solved together, gives +16 to +55 ms (paper) and +4 to +14 ms (website) for the weave.

## What was built and what it showed

`src/sim4stem/mechanics/`, numpy and scipy only.

| File | What it does |
|---|---|
| `vehicle.py` | Planar car: forward motion, two axles that roll or slide, axle loads, pitch, rear axle in the air and landing. Hard contact, integrated between the moments of change |
| `resistance.py` | Plain bush, ball bearing (Palmgren), a published wheel spin-down, windage, contact hysteresis, toe scrub, joints in the track, a measured c0 + c1 v + c2 v^2 |
| `tether.py` | Taut line on two guides with play: pull, friction, sag, weight lifted off the track |
| `lateral.py` | Drift, yaw and weave of the guided car, with the friction shared between spin-up and steering |
| `body.py` | The whole car in space, all motions and contacts together, with the air of a yawed car (see below) |
| `bench.py` | Turns coast times into forces with their errors; what any test resolves |
| `study.py` | The tables below: `PYTHONPATH=src .venv/bin/python -m sim4stem.mechanics.study` (about 2 min; or name `ranking`, `launch`, `force`, `bench`) |

**Checks** (`tests/test_mechanics.py`, 44 tests, 20-40 s). With the extras off, the finish times of cars A and B equal the existing solver's within 2e-9 s, and the table thrust agrees with `fastrace` within 2 microseconds. Friction and load limits hold at every instant of nine races. Against theory: exact sliding launch and sliding under braking, grip limit and lift-off thrust; energy balance of the car on its front axle; energy balance of the weave; swing frequency on the line; drift of crooked axles; minimum-energy string; capstan law and catenary; von Karman's disc solved again; Hertz contact integrated; joint shock against an oscillator; closed-form coast. The published spin-down curve comes back from its torque. The fitted coast errors match the scatter of 30 noisy fits.

### Ranking on car A (derived; ranges assumed unless noted)

"Paper" is the paper's model, 1.1936 s. "Website" is the website's propulsion (scale 1.2173, drag area 10.6 cm2) with the 0.0174 N of the incline test instead of its 0.504 N, 1.0101 s. The last column is the constant force that costs the same time there. Positive is slower.

| Effect: low / high case | Paper, ms | Website, ms | Same as, N |
|---|---:|---:|---:|
| Weave against the line, wheel grip 0.15 / 0.5 at guide friction 0.3 | +6 / +54 | +5 / +41 | 0.02 / 0.14 |
| The same, guide friction 0.15 / 0.5 (quoted by teams; not checked by us) | +13 / +43 | +7 / +25 | 0.03 / 0.09 |
| Ball bearings with wheel windage: best / light machine oil (published rig) | +7 / +31 | +6 / +26 | 0.02 / 0.09 |
| Track joints every 2 m, step 0.1 / 0.5 mm | +1 / +22 | +1 / +15 | 0.00 / 0.05 |
| Ball bearings alone, Palmgren, 10 / 100 mm2/s | +3 / +16 | +3 / +12 | 0.01 / 0.04 |
| Wheels slide at launch, equal axle loads, grip 0.4 / 0.2 | 0 / -9 | -5 / -20 | negative |
| The same with the thrust unloading the rear axle | -8 / -13 | -10 / -19 | negative |
| Plain bush on a 3 mm shaft, friction 0.05 / 0.25 | +2 / +7 | +1 / +5 | 0.00 / 0.02 |
| Line picked 1 / 5 mm off the track | +2 / +6 | +2 / +4 | 0.01 / 0.01 |
| Cartridge 2 deg down / up, no weave | +4 / +5 | -2 / +7 | below 0.03 |
| Thrust line 30 / 40 mm instead of 35, no weave | +4 / +5 | -3 / +8 | below 0.03 |
| Rear lift area -5 / +5 cm2, no weave | +3 / -2 | +3 / -5 | 0.01 |
| Running friction 0.3 / 1.5 of the incline value | -5 / +3 | -3 / +2 | 0.01 |
| Toe 0.25 / 2 deg on every wheel, scrub only | 0 / +3 | 0 / +2 | 0.01 |
| Guides holding the line 1.5 / 5 mm too high | 0 / +2 | 0 / 0 | 0.00 |
| Wheel windage, smooth disc | +2 | +1 | 0.01 |
| Rolling hysteresis, hard / rubbery track | 0.0 / +0.4 | 0.0 / +0.3 | 0.00 |
| **All at once, nominal:** grip 0.3, guide friction 0.3, best bearings | +20 | +7 | 0.02 |
| **All at once, worst:** grip 0.5, guides 0.5, light oil, 0.5 mm joints, 2 deg toe | +135 | +100 | 0.31 |

The nominal losses are partly paid back by the sliding wheels.

### Do the wheels skid at launch? Yes, and it saves time

* Rolling without slip needs a friction coefficient of m_rot a / (m g) = 0.43 with the paper's thrust and 0.77 with the website's, averaged over both axles. Tables give about 0.2-0.4 for hard plastics (the real wheel on the real track: unmeasured).
* Friction between wheel and track only moves momentum from the car to its wheels. Both launches end at v = impulse / (m + m_rot), and until then the sliding car is ahead. The exact solution is a test. So a skid is worth 0 to -20 ms, not a loss.
* The thrust passes above the centre of mass and presses the nose down. With the assumed chassis the rear axle lifts at 5.8 N with a full cartridge and at 5.2 N once 4 g have left. The paper's thrust (peak 5.21 N) only just reaches this: 0.11 s in the air, 0.2 deg. The website's (peak 8.7 N) gives 0.23 s and 2.7 deg, 6 mm at the rear axle. A side video tells which thrust is right.
* A rear wheel with so little load hardly turns: 11 % (paper) or 3 % (website) of a rolling wheel over the first metre.
* Lighter rims are therefore worth less than the paper's model says: 1.5 g of rotating mass costs 13.5 ms rolling and 9.3 ms sliding (website propulsion: 14.7 and 8.4 ms). A published track test points the same way: at equal car mass, 1.28 g wheels ran 1.182 s and 0.80 g wheels 1.185 s (no scatter given, so it is only a hint).

### The weave

A rear axle that slides or floats has no sideways grip, while the front one is overloaded. The car then wants to turn round, the guides hold it, and it swings between them: about 3 deg of yaw, 25-40 mm of sway, 0.18 N (paper) or 0.17 N (website) mean load on the guides. Times friction 0.3 this is +25 / +15 ms.

* It hardly depends on how crooked the car is: the three assumed misalignments differ by 1 ms. It depends on grip and guide friction.
* If the wheels never slid or unloaded it would be 7 / 6 ms. Lowering the thrust line from 35 to 30 mm cuts it to 13 / 8 ms.
* Skid and weave together over grip 0.2 / 0.3 / 0.4: -5 / +16 / +33 ms (website: -11 / +6 / +22). Dust on wheels or track could make a large part of the 20-50 ms between runs. This is a hypothesis.
* **Not validated.** Left out of `lateral.py`: the air on a yawed car (it is in `body.py`, below) and sideways friction in the guides. The chassis numbers are assumed. A published portfolio reports a race model of its own where guide friction 0.15 -> 0.5 costs 36 ms; here it costs 30 / 18 ms. That is another model, not a measurement.

### The website's 0.50 N

**What is far too small.** All the car's weight is 0.77 N at the start and 0.69 N when empty. Four *locked* wheels sliding at friction 0.3 give 0.21-0.23 N, at 0.5 about 0.37 N; 0.50 N would need a coefficient of 0.7. So bearings, rolling, toe, pitch and starting friction are excluded together, not one by one. The incline test itself gives 0.0174 N, 29 times less.

**What can add to it.** The guides, because they feel the line (9.8 N) and not the weight: up to about 0.14 N with bad guides or high grip. Poor bearings at speed: up to about 0.1 N. Joints: up to 0.05 N if the steps are 0.5 mm. A car with every effect at its worst at once reaches 0.31 N, a nominal one 0.02 N. That is one bad corner, not an upper limit: a slacker line, joints every metre or a centre of mass further forward add to it. Friction alone is therefore implausible for all seven cars, not impossible.

**What most likely is behind it.** The force was fitted with a drag area of 10.6 cm2 for every car. The paper's CFD inputs (0.648-1.148 N at 20 m/s) are 26.6-47.0 cm2. The website's own speed-squared version of the force, 10.6 + 25.2 = 35.8 cm2, falls inside that range.

| Force needed at thrust scale 1.2173 | 10.6 cm2 | 15 cm2 | 20 cm2 | the car's own CFD value |
|---|---:|---:|---:|---:|
| Car A (measured 1.1358 s) | 0.401 N | 0.317 N | 0.220 N | none, already 68 ms too slow (40.4 cm2) |
| Car B (measured 1.1090 s) | 0.377 N | 0.289 N | 0.189 N | 0.056 N (26.6 cm2) |

At thrust scale 1.1 the 10.6 cm2 cars need only 0.12 and 0.09 N. So 0.50 N looks like missing drag, too much thrust, or both, and not like friction. Which drag is right is open: published World Finals cars have 6.3-10.7 cm2, a quarter of the paper's inputs, so the CFD inputs deserve a check as well.

### One body in space

`body.py` solves everything together: 17 equations for the position, the three angles, their rates, four rim speeds and the gas. Each wheel stands on a contact spring and has one friction for driving and steering. A race takes about half a second.

* **It agrees with the planar model.** Held straight, car A's time differs by 0.1 ms (paper) and 0.8 ms (website, where the rear wheels land from 6 mm).
* **It does not rest on the springs.** Contact stiffness from 2e4 to 4e5 N/m and damping from 0.1 to 0.4 move the time by less than 0.1 ms.
* **Energy closes** to 0.2 % while the car spins and slides. In the air the wheels' spin makes the car nutate at the exact rate.

| Weave, ms | Paper | Website |
|---|---:|---:|
| Grip 0.3, guide friction 0.3 | +28 | +13 |
| Guide friction 0.15 / 0.5 | +14 / +49 | +6 / +23 |
| Wheel grip 0.15 / 0.5 | +5 to +9 / +53 to +56 | +2 to +6 / +38 |
| Without the shift of load between left and right (wheels 400 mm apart) | +19 | +10 |
| Without the wheels' gyroscopic effect | +30 | +14 |

**With the air of a yawed car** (27 December, computed in the wind tunnel on a generated car that is no longer used, and borrowed until the real one is run, for cars A and B: `cfd/yaw.py`, [cfd.md](cfd.md)). It pushes to the side that the nose is on, turns the nose further, resists the turning and adds drag:

| ms, mean of 12 crooked starts, thrust fitted to the stand | Car A | Car B |
|---|---:|---:|
| Side force / yaw moment / extra drag, each alone | +1.1 / +4.1 / +0.9 | +0.8 / +3.5 / +0.6 |
| Resistance to turning alone | -3.0 | -3.2 |
| All together | +1.9 | +1.1 |

The moment widens the swing by 12 %, the resistance to turning takes it back. `Shape` had no place for that resistance, and without it the air would seem to cost car A 6.8 ms. It has one now (`yaw_damping_cm4`), and the moment belongs to a stated point (`yaw_about_mm`) instead of a centre of mass that moves.

The rear wheels bounce twice before they settle. Without a line, a car that starts 0.01 deg crooked turns right round: the guides are what keeps it going forward.

### Bench tests and the precision they need

One quantity at a time, 5 ms of race time is:

| Quantity | Paper | Website, calibrated |
|---|---:|---:|
| Constant force | 0.013 N | 0.009 N |
| Drag area | 0.7 cm2 | 0.5 cm2 |
| Thrust | 0.5 % | 0.3 % |
| Rotating inertia | 10 % | 6 % |
| Mass | 0.5 g | 0.3 g |

Guide friction +-0.04, wheel grip +-0.02 and bearing loss +-70 % also cost 5 ms each (from the ranking).

| Test | Gives | What it resolves |
|---|---|---|
| Two filmed coasts on the line with an empty cartridge, from 12 and 4 m/s, 240 fps, a mark every metre for 12 m | c0, c1, drag area (`bench.fit_coast`) | One pair: +-6 ms (paper) or +-11 ms (website) of race time. Five pairs: +-3 / +-5 ms, drag area +-0.5 / +-0.9 cm2. The fast coast alone is useless: +-41 / +-175 ms even with c1 = 0 |
| Speed at the finish, two gates 1 m apart, +-0.1 m/s | **Separates thrust from friction** | With the time (+-5 ms) and a known drag area: thrust scale +-0.013, force +-0.023 N |
| One race filmed past marks every metre, 240 fps | Thrust scale, force, drag area together | +-0.010, +-0.13 N, +-6 cm2: not enough without the coasts |
| Video from above, 2-5 m | Weave | Predicted 2-4 deg and 30-60 mm: yes or no in one run |
| Marked rear wheel, first metre, 240 fps, from the side | Sliding, lift-off, thrust | Predicted 3-11 % of a turn-for-turn wheel; rear axle 0.4 mm (paper) or 6 mm (website) up |
| Tilt a plate of track with the wheels taped | Wheel grip | 0.5 deg is 0.01 in grip, 2 ms |
| Guide pulled along a tensioned line under a 100 g side load, kitchen scale | Guide friction | +-4 g is +-0.04, 5 ms |
| Pull the car slowly on its line, then without it | Static guide friction | 1 g is 0.01 N, 4-5 ms. Does not see the weave |
| Wheel spin-down | Bearing plus windage | +-20 % of the time to stop is enough: 1-6 ms |
| Incline test (the paper's) | Force at walking speed | +-0.1 % grade is 0.3 ms: precise, but blind to losses that grow with speed. The best published wheels lose 0.0002 N at 1 m/s and 0.025 N at 20 m/s (light oil 0.105 N) |

### Assumptions that matter

* Chassis: wheelbase 130 mm; car without cartridge 62 mm behind the front axle and 20 mm high; cartridge 100 mm behind; thrust line 35 mm. The block of `docs/ideas/geometry.md` has 63.1 and 21.5 mm. The lift-off thrust is very sensitive to them.
* Line: 9.8 N (1 kg, Greek rules, from `docs/reference/THRUST-MODEL.md`), 0.8 mm nylon, 3 mm holes 130 mm apart, anchors 1 m before and 3 m after. An unsupported line of 24 m would sag 41 mm, so it lies on the track.
* The published spin-down starts at 10,500 rpm; the race reaches 15,000 rpm and is extrapolated with the same formula. The light-oil case is the same curve scaled by the ratio of spin times. Palmgren (one 3 x 7 mm bearing, 15 mm2/s) plus a smooth disc gives 5.1e-5 N m at 10,000 rpm, the same as the published curve, but three times too much at 3,000 rpm.
* Wheel windage may already be in a CFD drag with rotating wheels: do not count it twice.

## Ideas, ranked

Costs in ms are for car A, from the runs above unless stated.

1. ~~Yaw aerodynamics in the weave~~ **Done** in `body.py` (above): 1 to 2 ms, 5 at most, because its parts cancel. *Still to check:* overhead video, yaw and sway against time.
2. **One estimator for thrust and resistance.** Least squares over coasts, finish speed and filmed races together, p = (thrust scale, c0, c1, c2, grip). *Why:* decides the paper-or-website question; the force error falls from +-0.13 N to a few mN once coasts are added. *Needs:* the tests above. *Check:* leave one race out. *Effort* M. *Risk:* cartridges scatter by several per cent, so each race needs its own thrust scale.
3. **Coast-down tool for teams.** Marks and times in, forces and race-time error out. `fit_coast` and `Measured` exist; a command and a one-page protocol are missing. *Why:* replaces the incline proxy, which misses +7 to +31 ms of bearing loss. *Check:* synthetic data (done), then a car with added weights. *Effort* S. *Risk:* the line and the 4 m/s launch must be repeatable.
4. **Chassis from the 3D model.** Feed the centre of mass, wheelbase and chamber angle of `geometry/car.py` into `Chassis`, and map the lift-off thrust T* = m g b / (h_T' - h' m / (m + m_rot)). *Why:* 5 mm of thrust height is worth 5 ms (paper) or 15 ms (website). *Check:* side video. *Effort* S. *Risk:* the CAD density.
5. **Wheel-inertia advice that knows about sliding.** d(time)/dI for each axle with measured grip. *Why:* the rolling model overstates lighter wheels by 45-75 %. *Needs:* grip. *Check:* the same car with two wheel sets, 10 runs each. *Effort* S. *Risk:* 4 ms is hard to see in the scatter.
6. **Grip as the cause of scatter.** Draw grip and guide friction per run and compare the spread with repeat runs. *Why:* grip 0.2 to 0.4 moves the time by 33-37 ms. *Needs:* tilt tests before and after cleaning. *Check:* two sets of runs, wiped and unwiped wheels. *Effort* S. *Risk:* the cartridge scatter hides it.
7. **Bearing loss fitted from a team's spin-down.** Fit I dw/dt = -(M0 + k1 w + k2 w^1.5) to a tachometer or audio track. *Why:* +7 to +31 ms between published cases. *Check:* the same wheel with a ring of known inertia. *Effort* S. *Risk:* the unloaded wheel misses load friction (below 1 ms for ball bearings).
8. **Real track profile.** Replace the assumed joints with a measured z(x) and integrate m z'' = k (z_track - z) with contact loss. *Why:* 1-22 ms, growing with the square of the step. *Needs:* feeler gauge at each joint. *Check:* accelerometer on a rolling car. *Effort* M. *Risk:* contact stiffness, assumed 5e5 N/m.
9. **Pitch and drag together.** CdA(theta) and lift(theta) from CFD in the airborne phase. *Why:* 2.7 deg nose down for 0.23 s; 1 % of drag is 2.8 ms over the whole race, less here. *Check:* side video for the angle. *Effort* M.
10. **Wheel run-out.** A rim that is e off centre leaves the track when e w^2 exceeds load / mass, for e = 0.05 mm above roughly 6 m/s. *Why:* the energy lost is only about 1 ms (hand estimate: m (e w)^2 / 2 per turn), but it takes away grip. *Needs:* dial gauge. *Check:* sound spectrum of a coast. *Effort* M.
11. **Guide friction against speed and load.** mu(v, P) for polymer, ceramic and titanium on nylon at 5-20 m/s, 0.1-1 N. *Why:* 0.04 of friction is 5 ms, and the published values have no stated speed. *Needs:* a line around a motor-driven disc. *Effort* S.
12. **Launch disturbance.** Starting pin, seal and cartridge offset as a first impulse in y and yaw. *Why:* the sideways start changes the weave by up to 9 ms (0.001 deg against 0.2-0.3 deg). *Check:* overhead video of the first metre. *Effort* S.
13. **Moving line.** Waves T y_xx - lambda y_tt = P(t) delta(x - v t). *Why:* the car runs at 0.17 of the wave speed, so forces change by about 3 %: 1 ms. *Effort* M. Worth it only for a slack line (below 1 N the car approaches the wave speed).

## Not worth doing

* **Rolling hysteresis of hard wheels:** 0.01 ms on a hard track, 0.4 ms on a rubbery one.
* **Toe as scrub alone:** below 3 ms at 2 deg. Its effect on the weave is included.
* **A separate stick phase at the start:** the thrust passes the starting friction (0.0174 N) in the first millisecond. The starting-or-running question of the paper is worth -5 to +3 ms; the losses that grow with speed matter more.
* **Axle loads for their own sake:** with equal friction front and rear, load transfer costs exactly nothing (tested) until a wheel slides or lifts.
* **Gyroscopic moments:** they shift load between left and right (about 0.03 N at 1 rad/s of yaw) and leave the sum unchanged.
* **A general multibody engine:** contact stiffness and damping would be new unknowns, and exact switching gives the answer in under a second.

## Sources

Opened for this work:

* Engineering portfolio of a World Finals team, already listed in `docs/reference/THRUST-MODEL.md` (Sources): spin-down formula, inertia 402.583e-9 kg m2 and radius 14.2 mm; spin times 117.17 s (factory lubricant), 27.84 s (light machine oil), 73.20 s (a week in open air), 34.34 s (sawdust); guide friction 0.15 / 0.3 / 0.5 and its 36 ms; the two wheel sets on the track.
* Stammler, M. et al. (2018), *Wind Energ. Sci.* 3, 97: Palmgren's friction torque below 2000 mm2/s rpm. https://wes.copernicus.org/articles/3/97/2018/wes-3-97-2018.pdf
* ZKL, limiting speeds and friction: exponent 2/3 for the lubricant torque, M = 0.5 mu P d, mu = 0.0015 for ball bearings. https://www.zkl.cz/de/produkty/obecne-informace-pro-konstruktery/6-mezni-otacky-a-vibrace
* Schaeffler, friction and increases in temperature: the limit nu n = 2000 and f0 = 1.1 for light deep groove series. https://medias-at.schaeffler.com/en/friction-and-increases-in-temperature
* NHBB, starting torque of miniature bearings: at most 1,500 mg mm (15 micro-N m) at 75 g thrust load for the smallest sizes. The incline test of car A equals 61 micro-N m per wheel, so it is not bearing friction alone. https://www.nhbb.com/knowledge-center/engineering-reference/miniature-instrument-bearings/starting-and-running-torque
* Engineering ToolBox, friction coefficients (nylon on steel 0.4, nylon on nylon 0.15-0.25, polyethylene on steel 0.2; mostly static). https://engineeringtoolbox.com/friction-coefficients-d_778.html
* Wikipedia, von Karman swirling flow: torque of a disc, 1.94 on both faces (solved again in the tests). https://en.wikipedia.org/wiki/Von_K%C3%A1rm%C3%A1n_swirling_flow
* 2025 Australian Technical Regulations, Development and Professional classes: guide hole at least 3 mm, guides at least 120 mm apart, one toward the front and one toward the rear. https://rea.org.au/wp-content/uploads/2025-Australian-Technical-Regulations-v2.0-Dev-Pro-Classes.pdf
* The manuscript (draft v6): inputs and measured times of cars A and B. `docs/reference/SECONDARY-MODEL.md`: the website's force, shapes and drag area.

Derived here from textbook mechanics, no source opened: Hertz line contact with hysteresis, Euler-Eytelwein friction, taut-string forces, creep-limited friction, the joint shock.
