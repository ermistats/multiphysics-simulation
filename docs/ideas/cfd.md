# 3D aerodynamics on the GPU

27 December 2026 (first version 26 December, on one uniform grid). Every number is marked published, computed (by this solver or by the engine's paper model) or assumed. Nothing here was measured by us.

## What was built and what it showed

`src/sim4stem/cfd/` is a three-dimensional lattice Boltzmann wind tunnel that runs on the Mac's GPU through Metal.

| File | Role |
|---|---|
| `kernels.metal` | D3Q27 cumulant collision, one copy of the flow in memory, walls, inlet, outlet, forces, seams between grids |
| `lattice.py` | The solver on one grid: walls that move or spin, body force, momentum-exchange forces and moments |
| `nested.py` | `NestedLattice` and `NestedTunnel`: grids inside grids, each with half the cell and half the time step |
| `tunnel.py` | `WindTunnel(solid, cell, ...)`: voxel body in, drag, lift, side force, moments and their part-by-part split out. `yaw_deg` turns the air and the road, `jet` blows out of the back |
| `yaw.py` | The air on a car that points off its path, in the form that `mechanics/body.py` uses |
| `jet.py` | What the cartridge's jet does to the drag, and what that costs in the race |
| `shapes.py` | Original test bodies: sphere, box, the generic Ahmed car, a block car with four rolling wheels |
| `validation.py` | Every check below: `python -m sim4stem.cfd.validation` with `analytic`, `sphere`, `cube`, `ahmed`, `wheel`, `cars`, `storage`, `speed`, `seams`, `nested-sphere`, `nested-ahmed`, `nested-wheel`, `test-car`, `yaw`, `nested-yaw`, `plate`, `base-jet`, `blowing` or `jet` |

**In short**

- With fine cells only near the body, the sphere now agrees with published drag to within 3 % from Re 100 to 10 000 (it was 3-9 % high), and the published 9.5 % gain of a hollow base comes out at 9.0 ± 1.5 %.
- The small Ahmed car, close to our cars in size and speed, reads 19 % too high at 0.5 mm cells. It read 67 % too high on the uniform grid. It is still falling with every refinement, so the solver does not give an absolute drag to better than about 20 % on a car with a round nose.
- The plain test car reads 23.7 cm² at 0.5 mm. The solver's known errors on such a body are upwards (air reattaching too late at round edges, too much drag from rolling wheels), so the true value is more likely 17-24 cm². **The 18.8 cm² reported on 26 December was wrong**, because that grid had lost most of the wheels.
- A car that points off its path is pushed to that side and turned further, but the air also resists the turning. On the weaving car the four effects nearly cancel: 1 to 2 ms, 5 at most. The side force agrees with a published body within 5 %, the yaw moment could not be checked.
- The jet adds drag while it burns, worth 8 to 23 ms to car A. The range comes from published measurements; the solver's jets of 8 and 12 mm land inside it and cannot narrow it.
- The paper's 40.4 cm² for car A is outside anything found here for a car of this size. It would need a drag coefficient of 1.3 on the test car's frontal area; a cube has 1.05.

### How the grids join

Each inner grid keeps the lattice speed, so sound and Mach number are the same everywhere. Two layers of inner cells are filled from the outer grid and one ring of outer cells from the inner grid, once per outer step. The filling is the compact quadratic interpolation of Kutscher, Geier & Krafczyk (2018, equations 79 to 103): eight velocities fix the trilinear part, and the strain rates carried by the stresses fix the squares.

One change to the published scheme was needed. It restarts the third-order cumulants from zero at the seam. With the relaxation rates used here they live for many steps, and dropping them made a thin channel flow run 2-4 % too fast. They are now carried across, scaled like second derivatives, and the error is 0.1 %.

| Check of the seam | Result (computed) |
|---|---|
| Decaying vortex across 3 grids, 32 and 64 cells | second order (2.1-2.5) in every grid; the errors of the uniform grid or less |
| Channel, seam along the flow, 8 / 16 / 32 cells | 0.37 / 0.09 / 0.05 % |
| Channel, seams across the flow, 8 / 16 / 32 cells | 0.53 / 0.11 / 0.01 % |
| Flow through two seams at viscosity 0.002, against exact | 1.001 (1.025 with the published restart) |
| Sound pulse through a finer slab | 0.13 % comes back |
| Mass | 7 × 10⁻⁶ of the pulse's mass; a closed turbulent box drifts by 0.04 % in ten turnovers, against 10⁻⁹ on one grid. Nearly conserved, not exactly |

### Speed and memory (computed, Apple M4 Pro, 16 GPU cores)

| Storage | Million cell updates per second | GPU memory per cell |
|---|---:|---:|
| 32-bit | 1070-1110 | 110 bytes |
| 16-bit | 1910-1980 | 56 bytes |

This is open air on one 5.7 million cell grid with the GPU to itself. Nested runs reached 700-1400 million per second in 16-bit. The 16-bit storage changes drag by about 1 % (Ahmed car at 2 mm: 0.611 against 0.603), so compare only runs with the same storage.

### Validation, old and new

| Case | Published | One uniform grid (26 December) | Nested, same fine cell | Nested, finer |
|---|---:|---:|---:|---:|
| Sphere, Re 100 | 1.084-1.10 | 1.131 (24 cells across) | 1.127 | **1.099** (48 cells, wide tunnel) |
| Sphere, Re 300 | 0.655-0.683, side force 0.060-0.071 | 0.664, no side force yet | 0.679 ± 0.003, side force 0.068 | |
| Sphere, Re 1000 | 0.471-0.478 | 0.514 ± 0.012 (24) | 0.516 ± 0.012 | **0.476 ± 0.007** (48, wide) |
| Sphere, Re 10 000 | 0.39-0.41 (correlations of Morrison and of Clift) | 0.431 (24) | 0.439 ± 0.003 | **0.406 ± 0.001** (48, wide) |
| Ahmed car, 261 mm, 13.6 m/s | 0.412 ± 0.002 | 0.689 (3.5 mm) | 0.680 ± 0.006 | 0.611 (2 mm), 0.547 ± 0.007 (1 mm), **0.491 ± 0.005** (0.5 mm) |
| - of which on the base | 0.189 | 0.196 | 0.224 | 0.224, 0.216, 0.208 |
| - of which on the nose | not given | 0.369 | 0.339 | 0.267, 0.213, 0.148 |
| Hollow base, 0.33 heights deep | -9.5 % (another solver, Re 400 000) | -1.5 ± 0.7 % (3.5 mm) | | **-9.0 ± 1.5 %** (1 mm) |
| Cube, Re 10 000 | 1.05 | 1.055 / 1.023 (16 / 24 cells) | 1.027 ± 0.008 (24, wide) | 1.038 ± 0.019 (48, wide) |
| Rolling against still wheel | about -20 % (computed by others, high Re); lower "post critical" (measured) | +12 % (24 cells, Re 530 000) | +15 % (60 cells) | **+9 ± 2.5 %** (120 cells, Re 37 000) |

- The ± is the time-averaging error only. Two readings with ± 0.005 make a difference of ± 1.5 % on the Ahmed car.
- The wide tunnel has 0.5 % blockage; the first two sphere columns have 1.5-1.7 %, which was worth about 3 % of drag.
- Exact flows on one grid (vortex, channel, spinning cylinder) are second order or within 1.6 %, as before.
- On the 2 mm Ahmed car, moving the seams outwards changes drag by +0.3 %, 32-bit storage by -1.3 %, and half the lattice speed by -0.3 %. The cell size is what matters.
- The Ahmed paper does not say what nose radius it used, how thick the floor's boundary layer was, or whether the drag of the four legs (0.09-0.10 here) was taken off. So the target itself is uncertain by up to about 20 %. Nothing was adjusted to come closer to it.

**What still limits it.** The error on the Ahmed car sits on the nose. The air separates at the rounded edge and reattaches too late, because the boundary layer there is a few tenths of a millimetre thick. Each halving of the cell takes about 0.06 off the drag, from 2 mm to 0.5 mm alike, so there is no sign yet of where it stops. Reaching the measured value on this trend would need cells near 0.2 mm, about 16 times the cells and 40 times the time of the 0.5 mm run (30 minutes).

### The test car of `geometry/testcar.py`

A plain original car, 224 mm long with its cartridge, 30.8 cm² of frontal area, no halo and no tether guides. Speed 20 m/s, moving road, rolling wheels.

| Cell | CdA, true wheels | CdA, wheels filled to solid discs |
|---:|---:|---:|
| 3 mm | 18.2 (a quarter or less of the wheels present) | 26.9 |
| 2 mm | 20.4 or 28.4, depending on how finely the rims were sampled | 27.4 |
| 1 mm | 24.3 or 25.9, likewise | 22.1 |
| 0.5 mm | **23.7** | not run |

- Averaging errors are 0.04-0.14 cm². At 0.5 mm the body holds 11.6 cm² and the four wheels 12.2 cm².
- **An honest error.** Refining from 1 to 0.5 mm took off 0.6-2.2 cm², and on the Ahmed car the same trend was not finished. The Ahmed car at 0.5 mm read 19 % too high, which would make this one 19.9. Rolling the wheels adds 4.2 cm² at 1 mm (25.9 against 21.7 with wheels and road still), and that effect has the wrong sign against published wheel tests. Taking off both gives 17. So: 23.7 computed, 17-24 likely. This range is a judgement from those checks, not a confidence interval.

### The car that points off its path

The weaving car points up to 3 degrees off its path. `mechanics/body.py` had places for a side force, a yaw moment and extra drag, all zero until now. They are computed here on the generated test car with 1 mm cells near it, 20 m/s, moving road and rolling wheels.

**What is turned.** The air and the road together, not the car. Seen from a car whose nose is 3 degrees to the left of its path, both come at it from 3 degrees to the right, as one. So the car keeps exactly the same cells at every angle, its wheels still turn in their own planes, at U cos(yaw) / r, and mirrored angles have mirrored flows. A car turned in the cells would lose other parts of its thin rims at each angle, and that alone was worth 8 cm² at 2 mm. The sides of the tunnel are open to each other, because the air now crosses them.

| Nose to the left of the path | CdA along the path, cm² | Side force / q, cm² | Yaw moment / q, cm³ |
|---:|---:|---:|---:|
| -6° | 25.24 ± 0.05 | -4.55 ± 0.10 | -26.4 ± 0.5 |
| -3° | 24.56 ± 0.08 | -2.21 ± 0.23 | -13.5 ± 0.9 |
| 0° | 24.15 ± 0.09 | +0.26 ± 0.21 | +1.3 ± 0.7 |
| +3° | 24.35 ± 0.07 | +2.27 ± 0.09 | +13.7 ± 0.4 |
| +6° | 25.07 ± 0.08 | +5.29 ± 0.14 | +25.0 ± 0.5 |

All computed. The side force is to the side that the nose is on. The moment is about the point of the centre line 75 mm behind the front axle, near the loaded car's centre of mass, and it turns the nose further. The ± is the time average's error only. At 0° side force and moment are zero within two of these errors. The two readings at 6° differ by 15 % in side force and 5 % in moment, several times their ±, so the wake drifts for longer than the nine car lengths that were averaged.

| Coefficient for `body.py` | Value (computed) | How far to trust it |
|---|---:|---|
| Side force area, per radian | 45 ± 3 cm² | Same method on a published body: -1 and +4 % |
| Yaw moment volume, per radian, about 75 mm | 248 ± 40 cm³ | Moves with the grid (next table); no published value for a body that can be built here |
| Extra drag, 1 + k angle² | k = 3.8 ± 0.4 | The published body gains almost twice as much |
| Resistance to turning | 3280 ± 50 cm⁴ | Two ways agree within 7 % (below) |

The grid's effect, from the mean of both sides at 6°:

| Cells near the car | CdA at 6°, cm² | Side force area per radian, cm² | Yaw volume per radian, cm³ |
|---:|---:|---:|---:|
| 1.5 mm | 26.8 | 52 | 158 |
| 1 mm | 25.2 | 47 | 245 |
| 0.7 mm | 25.0 | 49 | 212 |

The side force holds within 10 %. The yaw moment is the difference of large pushes on the front and the back of the car, and moves by 40 % between grids, not in one direction. So take 248 as 210 to 250; that is worth 0.5 ms.

**Checked against a published body.** Fan, Parezanović & Cadot (2022) measured a square-backed body, 560 × 180 × 200 mm, 20 mm over a fixed floor, at 16 m/s. Their forces are along and across the body. The published numbers were read off the colours of their figure 13, good to about ± 0.02 in side force.

| At 5° | Published | 4 mm cells | 2 mm cells |
|---|---:|---:|---:|
| Side force coefficient | 0.43 | 0.424 ± 0.004 | 0.448 ± 0.007 |
| Gain of drag against 0° | +0.041 | +0.027 | +0.023 |
| Gain of base suction against 0° | +0.050 | +0.027 | +0.026 |
| (Drag at 0°) | (0.325) | (0.556) | (0.481) |

- **The side force agrees within 5 %.** It comes from the pressure on the nose and flanks, which does not wait for the grid as drag does.
- **The extra drag is too small by about half,** and the drag itself is half too high on these cells, for the reason known from the smaller Ahmed car: the nose.
- **For the yaw moment no published value was found that could be repeated here.** The nearest is a 234 mm model of a station wagon at 18.5 m/s (Tsubokura et al. 2010; its shape is not public): 0.011 N m measured at 10°, which is about 300 cm³ per radian. It has the same sign and size as the test car's 248. That makes the value plausible, not validated.

**The form in `body.py`.** Signs and arms were checked by a separate calculation on paper (`tests/test_body.py`), and two things were missing:

- A place for the moment. It was taken about the centre of mass, which moves 2.7 mm forward as the gas leaves. It now belongs to a stated point, and the force across the car carries it to the centre of mass. Drag is part of that force: a car turned by 3° is pushed sideways by D sin 3° as well. Worth 0.1 to 0.3 ms.
- **The air's resistance to turning, which is as large as the rest.** While the car swings, its nose moves sideways and meets the air at another angle than its tail. The tunnel cannot turn the air, so the car was bent into a parabola instead, which gives every station the angle it has in the turn. Bent both ways it reads 3280 ± 50 cm⁴. Adding up the side force of the straight car station by station gives 3050 to 3200. Without this term the air would seem to cost car A 6.8 ms, with it 1.9 ms.

**What the air does to the weave** (car A and car B of the paper with every other layer on, mean of 12 crooked starts; grip, guide friction and balance assumed; the test car's coefficients borrowed for both cars, whose shapes are not here):

| | Car A, ms | Car B, ms |
|---|---:|---:|
| Extra drag alone | +0.9 | +0.6 |
| Side force alone | +1.1 | +0.8 |
| Yaw moment alone | +4.1 | +3.5 |
| Resistance to turning alone | -3.0 | -3.2 |
| **All together** | **+1.9** | **+1.1** |
| All together, the paper's thrust instead of the stand's | +1.0 | +0.7 |

- **The yaw moment feeds the weave, side force and resistance to turning calm it.** In car A the moment puts 0.15 mJ into the swing, the other two take out 0.22 and 0.34 mJ. So on balance the air damps the weave, the swing stays as wide as without air (1.2° on average), and the time is lost to the extra drag and to guides that press 2 % harder.
- Changing the moment by 20 %, the resistance to turning by 30 % or doubling the extra drag, one at a time, moves the result between +1.3 and +3.0 ms for car A and between +0.2 and +2.3 ms for car B; guide friction from 0.15 to 0.5 moves car A's between +1.6 and +2.3 ms. The worst combinations give 0 and +5 ms for car A, -1 and +4 ms for car B. So the air is worth a few milliseconds at most here, against 16 to 20 ms for the weave as such.
- The swing is slow for the air: one weave takes about 3.5 m, 16 car lengths, so steady readings are enough.

![A car that points off its path: side force, moment, weave and what each part costs](../images/yaw.png)

The picture averages three crooked starts, the table twelve; the parts differ between them by up to 0.7 ms, the sum by 0.2 ms.

### Drag with the jet on

The gas leaves through the back of the car while the car gains its speed, and no drag number so far includes that. **In short: the jet adds drag, never takes any off. It costs car A between 8 and 23 ms, and the low end is the likelier one.** This is a range and not a number, because the answer depends on how the jet starts to mix, which this solver cannot compute for a real CO2 jet.

**What is counted where**

| | Contains | Where |
|---|---|---|
| Thrust T | Momentum flux of the gas at the hole and its pressure above the still air's | Cartridge model. The hole is choked, so what happens behind the car does not change it |
| Drag, jet off | Pressure and friction on every outer wall, the cartridge's end included | Any CFD or coast test |
| Drag of the jet | The same walls with the jet on, less the line above | New: `cfd/jet.py` |

In the simulation the push on the nozzle's cells is T once more. It is kept apart (`part_force[-1]`) and never enters the drag; a test holds it to ρu²A within 8 %. A real hole is 1.3 mm wide and the simulated nozzle is not, so the round end of the cartridge is counted as wall in both runs, at the pressure of the body's rear face.

**The jet that is simulated.** The solver cannot run a sonic jet of CO2 and dry ice. But some distance from its hole a jet in air is known by its push alone: it draws in about 0.28 √(ρT) kg/s per metre of length, whatever it is made of (Ricou & Spalding 1961, from memory). So the hole is replaced by a wider and slower jet of air with the same push. Air as wide as 2ṁ/√(πρT) also carries the same mass; with the paper's cartridge that is 11 mm at the start, 8 mm half way through the thrust and 4 mm near its end (derived).

**The law.** With C = T / q, an area like CdA, the jet adds CdA in proportion to √C, so its drag is k √(qT) with one length k. That holds for the car over a factor of ten in C, and a published theory for a jet in a flat base says the same. C is 1900 cm² when a quarter of the impulse is spent, 490 at half, 210 at three quarters and 30 at the end (car A, derived).

| Test car, computed | C, cm² | CdA added, cm² | k, cm |
|---|---:|---:|---:|
| 2 mm cells, 12 mm jet | 63 / 208 / 632 | 2.0 / 3.45 / 6.6 (± 0.25 / 0.1 / 0.5) | 0.24 ± 0.01 |
| 1 mm cells, 12 mm jet | 191 | 4.1 ± 0.5 | 0.29 ± 0.04 |
| 1 mm cells, 8 mm jet | 211 | 5.0 ± 0.5 | 0.35 ± 0.03 |
| 2 mm cells, 16 mm jet | 237 | 7.4 ± 0.5 | 0.48 ± 0.03 |

Only the point at C = 208 is a long average, 36 car lengths. Before that, three short repeats of it had read 2.9, 3.0 and 3.7: the averages began before the flow had settled, and one stored the flow in 16 bits, which shifts drag by more than 1 cm² at so low a lattice speed. The other points are still short runs, and their ± is the spread of such repeats.

**The answer depends on the choice of jet more than on the physics.** Four jets with the same push differ by a factor of 2, in no order of width. The grid seems to be worth about 20 %, but the short runs are not good enough to say. The edge of a jet is a cell or two thick on the lattice and pulls at the cartridge beside it, which is why the 16 mm jet, one cell from the cartridge's rim, reads most. A quarter of the added drag at 1 mm is on the wheels, mostly the rear ones, and the rest on the body.

**Checked against published bodies**

| Case | Published | Computed |
|---|---:|---:|
| Round plate 69.5 times the nozzle's area, jet into still air: pull on the plate over T | 0.009 for a clean jet, 0.013 to 0.033 for rough ones; another laboratory 0.004 | 0.0083 and 0.0093 (8 cells across the nozzle, two sizes of room), 0.0070 (12 cells) |
| Cylinder with a flat base (Craven 1957, 1960), base drag coefficient without jet | 0.16-0.17 | 0.169 |
| The same, subsonic jet with T = 7.2 qS | 0.63 | 0.375 |
| T = 17.9 qS | 0.90 | 0.448 |
| T = 17.9 qS, but a choked jet with pressure left | 0.33-0.35 | cannot be run |
| Ahmed car, 261 mm, blowing slowly out of a tenth of the base (flow 0.0244 U w h): base drag | 0.189 → 0.165 (-12 %) | 0.224 → 0.207 (-8 %) at 2 mm, **0.217 → 0.188 (-14 %)** at 1 mm |
| The same, whole drag | -5 % | -1.1 ± 0.5 % at 2 mm, **-3.3 ± 1.3 %** at 1 mm |

- **Slow blowing out of a base comes out right at 1 mm.** So the bookkeeping and the wake are sound; what fails is the edge of a fast jet.
- **With a fast jet the sign and the order of size are right, the number is not.** With a jet in a flat base the solver finds about 40 % of the measured gain in drag for a subsonic jet, and 1.4 times that of a choked one.
- **The measurements themselves say why there is no single number.** At the same push a choked jet that leaves with more than the air's pressure adds only a third of what a subsonic jet adds: it starts to mix further back. The cartridge's jet is choked, at 50 bar where Craven had 4.6 at most, so the choked line is the likelier one, and still an extrapolation.
- **It could be less than 8 ms.** The cartridge ends 15 mm behind the flat back of the car, where Craven's nozzle was flush with it, and a jet at 50 bar mixes later still. Neither end of the range is a strict bound. Only the sign was the same in all of Craven's tests and in every run at speed. Slow blowing does lower drag, but the cartridge blows that slowly only in its last milliseconds.

**In the race** (paper's equations, thrust history of each cartridge model; the test car's base, 26 × 26 mm, borrowed for both cars)

| k from | k, cm | Car A, ms | Car B, ms |
|---|---:|---:|---:|
| Craven, choked jet, scaled with √(base area) | 0.16 | +8 | +7 |
| This solver, jets of 8 and 12 mm | 0.24-0.35 | +13 to +19 | +11 to +17 |
| Craven, subsonic jet | 0.43 | +21 to +23 | +19 to +20 |

- At C = 210 cm² the range is 2 to 6 cm² on top of the test car's 24.
- The effect grows with the square root of the base area round the jet. A back that tapers to the cartridge avoids most of it: on Craven's tapered and elliptic tails the jet added 0.03 and 0.10 to the drag coefficient, on the flat base 0.95 (T = 40 qS). That is the one piece of design advice here, and it rests on a measurement.
- It is not a layer of `sim4stem full`: a range is not a prediction. It makes car A, which the full model has 80 ms too slow, slower still.
- A thrust curve from a stand already holds the pull on the cartridge itself, but not on the car.
- Discarded: a run of the car at rest. The tunnel is then a closed room that the jet stirs, and the stirred air moved the car more than the jet's pull. At rest the law gives no drag, while the plate above is held back with 0.4 to 0.9 % of T. The runs up to C = 630 cm² leave room for only 0.1 ± 0.1 % of T beside the law. Craven's choked points fit 0.6 % of T with a smaller k (0.05 cm) just as well, and that costs car A 9 ms instead of 8.

![The air behind the car with the jet off and on, and the drag that the jet adds](../images/jet.png)

### Is the paper's 40.4 cm² right?

This solver cannot settle it, because car A's shape is not here. What can be said:

- 40.4 cm² on 30.8 cm² of frontal area is a drag coefficient of 1.31. The cube, face on, has 1.05 (published) and 1.03-1.04 (here). A blunt block car with four exposed wheels reads 28-30 cm² at 2-3 mm, and those grids read high.
- With the test car's coefficient of 0.77 (computed), 40.4 cm² needs 52 cm² of frontal area.
- The solver has read high on every round body with a published drag; on the cube it is 1-3 % low. A correct value for a car like the test car is therefore unlikely to be above 24 cm².
- So the external CFD behind 0.985 N at 20 m/s should be checked first: half or full car, units, reference speed, frontal area. If car A had 17-24 cm², the paper's model would finish 146-106 ms earlier (1.048-1.088 s instead of 1.194 s), and the race times would then need a loss that the model does not have.

### The rolling wheel

A plain disc 0.46 diameters wide on the road, computed with nested grids:

| Reynolds number on diameter | Cells across | Still | Rolling | Difference |
|---|---:|---:|---:|---:|
| 530 000 | 60 | 0.879 ± 0.015 | 1.009 ± 0.008 | +15 % |
| 530 000 | 120 | not run | 0.999 ± 0.010 | |
| 37 000 (our cars at 20 m/s) | 60 | 0.868 ± 0.020 | 1.013 ± 0.006 | +17 % |
| 37 000 | 120 | 0.922 ± 0.023 | 1.006 ± 0.006 | +9 % |

- **At high Reynolds number the sign is still wrong.** Diasinos, Barber & Doig (2015) computed nearly 20 % less drag when the wheel turns, and Rajaratnam & Walker (SAE 2019-01-0647) measured less at "post critical" Reynolds numbers.
- **At our cars' Reynolds number no published test was found**, so the +9 % is neither confirmed nor refuted. The rolling value no longer changes with the grid; the still one does.
- The size of the contact patch matters. Diasinos et al. report up to 52 % difference in lift from how it is modelled. Here it is closed where the gap is under one cell.

### Can differences between shapes be trusted?

- **At 1 mm, better than before.** The hollow base is the one shape change with a published answer that was tried, and it went from a sixth of the effect at 3.5 mm to the published value, within the averaging error, at 1 mm.
- **At 2-3.5 mm, order only.** The table below is from uniform grids and stands with that caution.

| Block car, CdA in cm² | 3.33 mm | 2.5 mm | 2.0 mm |
|---|---:|---:|---:|
| Block car | 30.3 | 28.4 | 29.3 |
| Wedge nose | 26.5 (-12 %) | 24.3 (-15 %) | 24.4 (-17 %) |
| Tapered tail | 29.8 (-2 %) | 27.8 (-2 %) | 28.7 (-2 %) |
| Body 6 mm wider (nearly closes the gap to the wheels) | 27.6 (-9 %) | 25.5 (-10 %) | 27.0 (-8 %) |
| No wheels | 13.4 (-56 %) | 11.2 (-60 %) | 12.1 (-59 %) |

With the Smagorinsky model on, the wedge's gain at 3.33 mm falls from 12 to 7 %; with Re / 10 it is 13 %, with staircase walls 15 %.

- **Rule for use:** compare shapes at 1 mm or finer, same storage and grids, and quote no difference under about 3 %. Lift and pitching moment are not validated.

In race time (computed with the paper model, car A, CdA 40.4 cm²): 1 % of drag is 2.8 ms and 1 cm² is 7.0 ms.

### Mistakes found on the way, worth remembering

- **Thin walls fall between cells.** The test car's rims are 0.8 mm. At 2 mm the grid held a quarter of the front wheels' frontal area and a fifth of the rear wheels', so the 18.8 cm² reported on 26 December was for a car without most of its wheels. The tunnel now warns when a wheel loses more than a fifth of its frontal area.
- **A road moving with the air was unstable.** The usual moving-wall term, 6 w c·u, is not Galilean invariant. The wall now reflects in its own frame, and a test holds the air uniform to 0.02 % of the wind speed.
- **Rolling wheels pumped air under themselves.** In the last cell-high wedge between wheel and road, pressure reached 20 times the dynamic pressure. The contact patch is now closed. The problem is real and not only numerical: lubrication theory gives an infinite drag for a perfect cylinder rolling in contact (Terrington, Thompson & Hourigan 2025), so the size of the contact patch is part of the answer.
- **Cells whose centre is almost on a wall diverged beside a spinning wheel.** They now count as 0.1 cell away.
- **The test car's mask was not the same on both sides.** Where a face passes exactly through cell centres, the voxeliser's rule for ties gave the cells to one side only: 48 lattice cells at 2 mm, 11 700 at 1 mm with a mask 3 times finer, none at the 1 mm (2 times finer) and 0.5 mm of the results above. `flow_grid` now gives such cells to both sides. It showed as a yaw moment at zero yaw.
- **Drag moves with the lattice speed on coarse cells.** At 2 mm the test car reads 26.7 cm² at a lattice speed of 0.1 or 0.033, 25.4 at 0.018 and 23.2 at 0.0105. Runs with a jet need such low speeds, so each has its own run without one.
- **At a low lattice speed the outlet lifts the pressure everywhere.** It lets sound out by tying pressure to the outflow, and a jet adds outflow: 0.2 to 0.55 of the dynamic pressure here. A closed body does not feel it, a base pressure read on its own does.
- **Wall functions were tried and left out.** The Werner-Wengle law lowered the Ahmed drag at 5 mm cells but did not cure the nose, and frictionless walls let the air wrap round the sharp tail.

## Ideas, ranked

Effects are on car A with the paper model unless stated.

### 1. Measure one car's CdA
- **Method:** pull a car's mass and speed down a track with no cartridge, dv/dt = -(½ρ CdA v² + R)/m_eff, or hang it on a load cell in a small wind tunnel at 10-20 m/s.
- **Why:** 1 cm² is 7 ms, and the solver's error on a car is still 3-5 cm². It would settle the 40.4 cm² question in an afternoon. It also separates drag (∝ v²) from friction (constant), which finish times cannot.
- **Needs:** light gates or a video at 240 frames per second, or a 5 N load cell. **Validate:** a sphere or cube of the same size first. **Effort:** M. **Risk:** drag is only 0.2-1 N, so vibration and the line guides matter.

### 2. Finest cells on the nose and wheels only
- **Method:** let a seam cut through the body, so that a fourth and fifth grid can cover just the rounded nose and the front wheels at 0.25 and 0.12 mm. The seam's cubes then need the wall treatment that the road already has.
- **Why:** the remaining 19 % on the Ahmed car sits on the nose. On the test car 19 % of drag is about 26 ms in the race. Covering the whole body at 0.2 mm would take 40 times the 0.5 mm run.
- **Validate:** the same Ahmed car, then a sphere cut by a seam. **Effort:** M. **Risk:** the drag may level off above the measured value, which would point to the unknown legs and nose radius.

(The nested grids that were idea 2 on 26 December are built; results above.)

### 3. A wall-stress model that knows sharp edges
- **Method:** impose the stress of a wall law on a short running average, switch it off where 1/|∇²d| is under about 3 cells (d = wall distance), and take the speed from the second cell.
- **Why:** friction is 5-15 % of a car's drag (derived from flat-plate laws), and round-nose separation is worth far more: tens of ms. **Validate:** flat plate, then sphere and Ahmed car together. **Effort:** M-L.
- **Risk:** three versions failed on one grid. A turbulent wall law is also wrong where the real layer is laminar.

### 4. Narrow the range of the jet's drag
- **Method:** hang the car behind a load cell or on a pendulum in front of a fan, with a real cartridge or compressed air through a 1.3 mm hole, and read the pressure at the flat back with and without the jet.
- **Why:** 8 to 23 ms is the widest range left in the drag, and a choked jet at 50 bar has no published base pressure that was found. **Needs:** a pressure tap and a sensor of 10 Pa. **Effort:** M. **Risk:** the discharge lasts half a second.

(The computed part of idea 4 of 26 December is done; results above.)

### 5. A drag map in milliseconds
- **Method:** Δt_i = (∂t/∂CdA) ΔCdA_i, with ΔCdA_i the sum of `Reading.load` over each region (nose, floor, wheels, base), drawn on the car.
- **Why:** it answers "why is this car slow" and shows where to work. On the block car, taking the wheels off removes about 60 % of the drag. **Effort:** S; the data already come out. **Risk:** false precision, so show shares and not CdA.

### 6. Wheels and their gaps
- **Method:** sweep wheel width, gap to the body, covers and body width at the wheels.
- **Why:** on the test car the wheels hold half of the drag at 0.5 mm, and on the block car removing them cut it by 56-60 %. A tenth of a half is 5 % of drag, about 14 ms. **Needs:** 0.5 mm cells for thin rims. **Validate first:** a rolling wheel at Re 37 000 in a small tunnel, because no published test was found there and the sign is wrong at high Re. **Effort:** M. **Risk:** wheel flow is very sensitive to rim detail.

### 7. Grid extrapolation with a stated error
- **Method:** three grids per shape, fit CdA(h) = CdA_0 + C h^p, and report the spread as the error.
- **Why:** it replaces a hand-made rule with a number for each comparison. **Effort:** S. **Risk:** the test car is not monotonic (26.9, 27.4, 22.1 with filled wheels) and the Ahmed car falls by the same step each time, so p is close to zero and the fit has no limit. Saying so is the useful output.

### 8. Overnight sweeps with common noise
- **Method:** queue 20-50 variants at 1 mm with nested grids, about 4 min each, same start noise, and test paired differences.
- **Why:** time-averaging error is 0.3-0.7 % of drag, 1-2 ms, so noise is not the limit. **Needs:** the voxeliser in `geometry`. **Effort:** S. **Risk:** precise but biased rankings; check the winner at 0.5 mm.

### 9. Floor gap study
- **Method:** same car at 2, 4, 6 and 8 mm, with at least 4.5 cells in the gap (the website's 2D tunnel needed that for grids to agree within 2 %).
- **Why:** 5 mm needs 1.1 mm cells, which nested grids now allow. Ride height is free to change on a real car. **Effort:** S, about 4 min a run. **Risk:** none beyond time.

### 10. Head, tail and side wind
- **Method:** `yaw_deg` now turns the inflow; use the angle atan(w/v) and the air speed in the race model, with the road left straight.
- **Why:** 0.3 m/s of head wind costs 9.2 ms and the same tail wind gains 8.8 ms. Air moving in the hall could be part of the 20-50 ms scatter between runs. **Needs:** an anemometer at the track. **Effort:** S for the race model, S for the tunnel. **Risk:** the wind in a hall is not uniform.

### 11. Tether line and eyelets
- **Method:** drag of a cylinder along and across the wind as a separate term, since both are far thinner than a cell.
- **Why:** two 5 mm eyelets facing the wind with Cd 1.1 are 0.2-0.3 cm², about 2 ms (assumed sizes). **Effort:** S. **Risk:** small; the line's friction is probably larger.

### 12. The launch, unsteady
- **Method:** let the inlet speed follow v(t) and add the frame's body force, -dv/dt.
- **Why:** the wake needs several car lengths to form, and the added mass of the air is of order 0.1-0.3 g, worth 0.9-2.7 ms. **Validate:** a sphere started impulsively. **Effort:** M. **Risk:** sound from the changing inlet.

### 13. Shape search on ratios
- **Method:** 6-10 shape parameters, 60 runs, a Gaussian-process model with the grid spread as its noise, then the best candidate rerun at 1 mm.
- **Why:** 10 % of drag is 28 ms. **Effort:** M. **Risk:** an optimiser exploits solver errors first, and round noses are exactly where this one is wrong. Only after idea 1, with the best candidates rerun at 0.5 mm.

### 14. The same solver in the browser
- **Method:** port the kernels to WebGPU for the site's wind tunnel, at 3-4 mm cells.
- **Why:** it replaces a 2D tunnel that has no wheels, and wheels are over half the drag here. **Effort:** L. **Risk:** students would read the CdA as true; show pictures and ratios only.

## Not worth doing

- **CdA that depends on speed.** If CdA followed v^-0.1 or v^-0.2, car A would change by 1.0 or 2.1 ms. Below what any of this can resolve.
- **Lift in the rolling resistance.** ±10 cm² of lift area moves the race by 1.6 ms.
- **Tuning the Smagorinsky constant.** 0 and 0.1 differ by about 3 % on the sphere, the cube and the block car, although the wedge's gain falls from 12 to 7 %. It is off by default, because the collision's own limiter already keeps the runs stable.
- **D3Q19 to save time.** It would allow cells about 9 % smaller for the same run time, and it gives up the symmetry that round wakes need.
- **More digits.** 32-bit against 16-bit storage moves drag by 1 % or less; the resolution error is up to tens of per cent.
- **Fitting CdA to this solver, or correcting it with one factor.** At 0.5-1 mm the error is 1-3 % on a cube and 19-33 % on a round nose, so no single factor exists.

## Sources

Opened and read for the number given:
- Sphere, Re 100-300: table 5 of arXiv:1604.01814 (its own values and those of six other studies).
- Sphere, Re 1000, 3700 and 5000: tables 6 and 7 of arXiv:2612.00777.
- Cube: figure in MIT OpenCourseWare 16.01, `f10drag_sp.pdf`, "Drag coefficient of various 3-dimensional bodies", Re 10⁴-10⁶. The figure says some values were taken on a tunnel floor.
- Ahmed body at 261 mm: arXiv:2504.01231, table 1.
- Hollow base: Lucas et al., *J. Fluid Mech.* (2017), abstract, Cambridge product 6A95D1EFD6CD876C850A6E22C0846D7C.
- Walls, outlet and the sphere correlations at Re 10 000 (their equations K.1 and K.9, evaluated here: 0.405 and 0.394): Geier, Schönherr, Pasquali & Krafczyk, *Comput. Math. Appl.* 70 (2015) 507-547, doi:10.1016/j.camwa.2015.05.001.
- Cells needed for the drag crisis, limiter: Geier, Pasquali & Schönherr, part II, *J. Comput. Phys.* (2017), doi:10.1016/j.jcp.2017.07.004.
- In-place streaming: Lehmann, *Computation* 10 (2022) 92, doi:10.3390/computation10060092. Half precision: Lehmann et al., arXiv:2112.08926.
- Compact interpolation at the seams: Kutscher, Geier & Krafczyk, "Multiscale simulation of turbulent flow interacting with porous media", *Computers & Fluids* (2018), author copy at tu-braunschweig.de (SFB 880). The same scheme: Qi, Klimach & Roller, arXiv:1601.06984.
- Relaxation rates of the third- and fourth-order cumulants: read in the open lbmpy code (commit 9645d493, file `fourth_order_correction.py`), which cites Geier, Pasquali & Schönherr (2017), part I, doi:10.1016/j.jcp.2017.05.040. All five formulas agree with the ones used here. The paper itself is not open and was not read.
- Rolling against still wheel: abstracts of Diasinos, Barber & Doig, *J. Wind Eng. Ind. Aerodyn.* 146 (2015) 90-101 (digitalcommons.calpoly.edu/aero_fac/151) and of SAE 2019-01-0647.
- Side force, drag and base suction of a square back in yaw: figure 13 of Fan, Parezanović & Cadot, *J. Fluid Mech.* 942 (2022) A22, doi:10.1017/jfm.2022.382, open access. Values read off its colour scale by program.
- Yaw moment of a station wagon model: figure 6 of Tsubokura et al., *Int. J. Heat Fluid Flow* 31 (2010) 1075-1086, author copy at hdl.handle.net/2115/49221.
- Jet out of a flat base, a tapered and an elliptic tail in a subsonic stream: A. H. Craven, College of Aeronautics Note 60 (1957), figures 4a and 7, and Report 129 (1960), figures 3 and 5, both at repository.tudelft.nl.
- Pull of a jet on the plate it leaves: figures 5, 6 and 8 of Margason, NASA TM 100032 (1987), which shows the data of Gentry & Margason (1966) and of Kuhlman et al.
- Slow blowing out of a base: tables 1 and 3 and text of arXiv:2504.01231, the paper used above for the 261 mm Ahmed car.
- Infinite drag of a cylinder rolling in true contact: Terrington, Thompson & Hourigan, *J. Fluid Mech.* 1010 (2025) A15, doi:10.1017/jfm.2025.329.
- 2D tunnel: the website's own `docs/WIND-TUNNEL.md`.

Used from memory, not opened: Werner & Wengle (1993); the flat-plate thickness and friction laws; Ricou & Spalding (1961) on what a jet draws in (two later papers found give 0.23 to 0.28 for the constant). Two theses and a data set with yaw moments of square-backed bodies exist (Alberta 2021, Loughborough 2020), but could not be opened.
