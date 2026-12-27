# The air's side force, and the drag of the jet

27 December 2026, for the real car as weighed (51.0 g, wheels 1.5 g). Numbers are computed unless marked published, estimated or assumed. Nothing here was measured by us. **Neither effect is in the headline race time.**

| | Costs our car |
|---|---:|
| Air on the car while it points off its path | **about 0 to 4 ms** |
| Drag that the jet adds | **about 1 to 10 ms** |

Both slow the car. The model is already faster than the best cars at real races, and neither effect is large enough to explain that.

## 1. The car that points off its path

**The air pushes the car to the side its nose is on and turns the nose further. The numbers below give +3.7 ms.**

**Method.** The weaving car points up to 3.8° off its path (1.7° rms). It was flown in the fine tunnel (`cfd/sparse.py`) at 20 m/s with a moving road, rolling wheels and 1 mm cells. The car is turned, not the wind: walls stand where the CAD's triangles are, so a turned car keeps its shape. For turning, the car was bent, so that each station meets the air at the angle it has in a turn.

| Nose to the left | CdA, cm² | Side force / q, cm² | Moment / q, 75 mm behind the front axle, cm³ |
|---|---:|---:|---:|
| 0° | 19.49 ± 0.03 | -0.06 ± 0.05 | +1.0 ± 0.4 |
| 3° | 19.60 ± 0.03 | +3.15 ± 0.08 | +19.3 ± 0.7 |
| 6° | 20.70 ± 0.03 | +6.34 ± 0.06 | +33.3 ± 0.6 |
| Bent, 0.6 rad per metre | 19.45 ± 0.05 | +1.67 ± 0.07 | -31.4 ± 0.6 |

The ± is the time average's error alone.

| Used in the race (`cfd/yaw.py`) | Value | Range |
|---|---:|---|
| Side force per degree, 10 mm above the track | 1.07 cm² | 1.07 to 1.17 |
| Moment per degree | 6.1 cm³ | 3.8 to 6.1 |
| Extra drag, 1 + k angle² (rad) | k = 2.1 | 2 to 6 |
| Resistance to turning | 5400 cm⁴ | 5400 to 5950 |
| Side force of turning, to the inside | 288 cm³ | ± 14 |

- **The values come from 0 and 3°,** the angles that the race reaches. Drag and moment do not follow one curve up to 6°. Flights at 2 and 4° would settle them.
- **The bent car reads 5 to 10 % too little resistance to turning,** because bending also shifts the drag of each part. That is given as a range, not added.
- **All of it belongs to the point 75 mm behind the front axle.** The race takes the angle and the speed there. The centre of mass is 33 to 39 mm further back and has another path in a turn.

**In the race,** mean of 12 crooked starts, every other layer on:

| Part, each alone | Cost, ms |
|---|---:|
| Where the plain drag acts: it pushes a turned car across | +0.5 |
| Side force | +3.3 |
| Moment | +3.7 |
| Extra drag | +0.2 |
| Resistance to turning | -4.4 |
| Side force of turning | +1.0 |
| **All together** (+3.1 to +4.6 between starts) | **+3.7** |

| What moves the +3.7 | Cost, ms |
|---|---:|
| The missing resistance to turning, 5 to 10 % | 3.4 to 3.2 |
| Moment as low as with 2 mm cells | 2.0 |
| Side force at the top of its range | 4.1 |
| The paper's thrust instead of the stand's | 3.4 |
| **The tunnel's lift: the front wheels are up for 65 % of the time** | **0.5** |

Grip, guide friction and crookedness are assumed. The crooked starts alone spread the finish time by 9 ms.

**The drag's height.** `models/car.py` still assumes 25 mm. The present flight puts the drag at 17 mm, from a surface map that holds 14.2 of the 16.5 cm². The numbers above use 17 mm, because the height of the side force was read from flights too, and correcting one without the other misleads. With 17 mm everywhere the weave costs 20.9 ms instead of 19.7, and the full model's race takes 1.0317 s instead of 1.0307. The long flight of tonight will set the height.

**Trust.** Cells of 1 mm are coarse: they read a drag of 19.5 cm² where the fine flight has 16.5. The air's momentum gives 19.1, and single sections miss by up to 3.4 %, more than the 2 % we allow. The discs in the wheels were flown spinning, and on the car they stand still. This tunnel has not been compared with a published body at an angle. Signs, places and heights are checked against single fins worked out by hand (`tests/test_body.py`, `tests/test_yaw.py`).

**Other cars.** `full.simulate(crosswise=True)` refuses a car that is not ours, unless its `Shape` brings its own numbers.

## 2. The jet

**The jet adds drag while it burns, about 1 to 10 ms. Nobody has measured such a jet near the cartridge's 50 bar.**

**Method.** No jet was flown. Craven tested a cylinder with a jet in its flat back (published: Note 60, 1957, and Report 129, 1960, College of Aeronautics). The added drag is about c √(S q T), with T the thrust and S the flat back, 5.11 cm² on our car with the cartridge included. The narrowing sides are left out, because his tapered tail hardly felt the jet.

| Reading of the published tests | c | Cost, ms |
|---|---:|---:|
| Highest pressures tested, jet starting 14.5 mm behind the back (estimated: 38 % of the pull is left) | 0.025 × 0.38 | 0.9 |
| Report 129, choked jet, its curve followed point by point | 0.043 to 0.070 | 4.5 to 6.5 |
| Report 129, choked jet, one middle value (`jet.K_CM`) | 0.06 | 5.9 |
| Note 60's own rule: the drag stays constant once the jet is choked | | 4 to 5 |
| Highest pressures tested, upper end | 0.097 | 9.5 |
| Note 60, choked jet, its c carried on to 50 bar | 0.12 to 0.13 | 12 to 13 |
| Jet slower than sound | 0.165 | 16 |

- **The two reports disagree.** At the same thrust a choked jet pulls 22 to 34 % less than a slower one in Note 60, and three times less in Report 129. Report 129's pressures add up to twice the drag it draws, yet its own wake measurements agree with the drawing. Which is right is open.
- **The 12 to 16 ms are left out of the range.** The first carries c past the pressure where Note 60 itself says that the drag stops growing. The second is for a jet that is not choked, and ours is.

| What is extrapolated | From, in the tests | To, on our car |
|---|---:|---:|
| Pressure behind the hole, over the air's | up to about 5 (Note 60) and 6.7 (Report 129) | about 50 |
| Thrust over the wind's push on the back, T / (q S) | about 8 to 65 | 363 at a quarter of the impulse, 92 at half, 38 at three quarters, 8 at 95 % |
| Hole's width over the back's | 0.19 | about 0.05 |
| Hole behind the flat back | 0 mm | 14.5 mm |

## What to do with it

- Print both ranges beside the headline as "not included". The jet added drag in all of Craven's tests.
- **The side air hangs most on the front wheels:** film whether they lift. If they do, it hardly costs anything.
- **Only a test settles the jet:** fire a cartridge in the car on a stand in front of a fan, with a pressure tap in the flat back.

## How to rerun

```bash
.venv/bin/python -m sim4stem.cfd.yaw 1 --rates 0.6             # the four flights: 12 min of GPU
.venv/bin/python -m sim4stem.cfd.yaw 1 --angles 2 4            # the angles that are missing: 6 min
.venv/bin/python -m sim4stem.cfd.yaw 0.5 --angles 0 3          # finer cells: about 15 min per angle (estimated)
.venv/bin/python -m sim4stem.cfd.yaw                           # what the side air costs, 2 min
.venv/bin/python -m sim4stem.cfd.jet                           # what the jet costs, by each reading
```

Flights are kept in `out/pf42/yaw_<cell>mm.npz`; copy the rows into `READINGS`, `TURNING` and `TURNING_SIDE` in `cfd/yaw.py`.
