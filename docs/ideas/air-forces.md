# The air's side force, and the drag of the jet

27 December 2026, for the real car. Numbers are computed unless marked published, estimated or assumed. Nothing here was measured by us. **Neither effect is in the headline race time.**

## 1. The car that points off its path

**The air pushes the car to the side its nose is on and turns the nose further. That costs our car 2.2 ms.**

**Method.** The weaving car points up to 2° off its path. It was flown in the fine tunnel (`cfd/sparse.py`) at 20 m/s with a moving road, rolling wheels and 1 mm cells, 7.5 to 9 car lengths averaged. The car is turned, not the wind: walls stand where the CAD's triangles are, so a turned car keeps its shape, and road, inlet and sides stay as they are. For the air's resistance to turning the car was bent, so that each station meets the air at the angle it has in a turn.

| Nose to the left | CdA, cm² | Side force / q, cm² | Moment / q, 75 mm behind the front axle, cm³ |
|---|---:|---:|---:|
| 0° | 19.49 ± 0.03 | -0.06 ± 0.05 | +1.0 ± 0.4 |
| 3° | 19.60 ± 0.03 | +3.15 ± 0.08 | +19.3 ± 0.7 |
| 6° | 20.70 ± 0.03 | +6.34 ± 0.06 | +33.3 ± 0.6 |
| Bent, 0.6 rad per metre | 19.45 ± 0.05 | +1.67 ± 0.07 | -31.4 ± 0.6 |

The ± is the time average's error alone. At 0° the moment is 2.5 of these errors from zero, 3 % of its value at 6°. A second flight at 0°, in 16 bits, gave 0.0 ± 0.6.

| In `cfd/yaw.py` | Value | Range |
|---|---:|---|
| Side force per degree | 1.07 cm² | 1.07 to 1.17 |
| Moment per degree | 5.4 cm³ | 3.8 to 6.1 |
| Extra drag, 1 + k angle² (rad) | k = 6.0 | 2 to 6 |
| Resistance to turning | 5400 cm⁴ | 4100 to 5400 |

The ranges come from the 3° flight alone, a rough 16-bit trial with 2 mm cells, and adding up the side force station by station.

**In the race,** mean of 12 crooked starts with every other layer on: side force alone +1.5 ms, moment +1.3, extra drag +0.3, resistance to turning -0.2, **all together +2.2** (-0.5 to +2.7 between starts). Changing one coefficient at a time by 20 to 100 % gives +1.6 to +3.0. Grip, guide friction and crookedness are assumed, and the crooked starts alone spread the finish time by 6.1 ms.

**Trust.** Cells of 1 mm are coarse: they read a drag of 19.5 cm² where the fine flight has 16.5. The air's momentum gives 19.1, and single sections miss by up to 3.4 %, more than the 2 % we allow. The side force is the firmest number. The moment is the weakest: with 2 mm cells it falls by a third. Signs are checked with a fin whose push agrees with thin-wing theory. This tunnel has not been compared with a published body at an angle.

## 2. The jet

**The jet adds drag while it burns. That costs our car 5.8 ms, and this number is an extrapolation.**

**Method.** No jet was flown. In published tests (Craven 1957 and 1960: a cylinder with a jet in its flat back) the added drag is c √(S q T), with T the thrust and S the flat back. Our car's flat back is 5.11 cm², cartridge included. c is 0.06 for a choked jet and 0.165 for a slower one. The cartridge's hole is choked, so 0.06 is the best choice. The body's narrowing sides (2.1 cm²) are left out, because Craven's tapered tail hardly felt the jet.

| What is extrapolated | From, in the tests | To, on our car |
|---|---:|---:|
| Thrust over the wind's push on the back, T / (q S) | 10 to 60 | 355 at a quarter of the thrust, 90 at half, 37 at three quarters, 8 at 95 % |
| Pressure behind the hole | up to 4.6 bar | about 50 bar |
| Hole's width over the back's | 0.19 | about 0.05 |
| Hole behind the flat back | 0 mm | 14.5 mm |
| Cp on the back without a jet | -0.17 | -0.10 |

44 % of the jet's effect falls inside the tested range of T / (q S), 30 % above it and 26 % below. The cylinder also had no wheels, wing or road round it.

| What could move the 5.8 ms | Cost, ms |
|---|---:|
| **c of the slower jet: this input decides** | **16.3** |
| Jet starting 14.5 mm behind the back (estimated, a line of sinks) | 2.2 |
| Narrowing sides counted as flat back | 7.0 |
| Pull held constant above the tested range | 5.1 |
| The stand's thrust curve | 5.4 |
| Drag area 15.5 instead of 16.5 cm² | 5.8 |

**Is the published shape close enough? For the sign and for "some milliseconds", yes. For the number, no.** c was read off Craven's figures when `jet.py` was first written; the archives did not open today for a second reading.

## Recommendation

- **Side force and moment:** keep them as the optional layer `full.simulate(crosswise=True)`.
- **Jet:** leave it out, but print "about +6 ms, not included" beside the headline. It added drag in all of Craven's tests, so without that line the forecast looks faster than it is.
- **To settle the jet:** fire a cartridge in the car on a stand in front of a fan, with a pressure tap in the flat back.

## How to rerun

```bash
.venv/bin/python -m sim4stem.cfd.yaw 1 --rates 0.6      # 0, 3, 6 degrees and the bent car: 12 min of GPU
.venv/bin/python -m sim4stem.cfd.yaw 0.5 --angles 0 3   # the next step: about 15 min per angle (estimated)
.venv/bin/python -m sim4stem.cfd.yaw                    # the cost in the race, 1 min
.venv/bin/python -c "from sim4stem.cfd import jet; from sim4stem.models import car, paper; print(jet.cost(car.CAR, paper.cartridge(), jet.K_CM))"
```

Flights are kept in `yaw_<cell>mm.npz`, in the folder of `out/` that has the name of the car's own; copy the rows into `READINGS` and `TURNING` in `cfd/yaw.py`.
