# 3D aerodynamics on the GPU

27 December 2026 (first version 26 December, on one uniform grid). Every number is marked published, computed (by this solver or by the engine's paper model) or assumed. Nothing here was measured by us.

## What was built and what it showed

`src/sim4stem/cfd/` is a three-dimensional lattice Boltzmann wind tunnel that runs on the Mac's GPU through Metal.

| File | Role |
|---|---|
| `kernels.metal` | D3Q27 cumulant collision, one copy of the flow in memory, walls, inlet, outlet, forces, seams between grids |
| `lattice.py` | The solver on one grid: walls that move or spin, body force, momentum-exchange forces and moments |
| `nested.py` | `NestedLattice` and `NestedTunnel`: grids inside grids, each with half the cell and half the time step |
| `tunnel.py` | `WindTunnel(solid, cell, ...)`: voxel body in, drag, lift, side force, pitching moment and their part-by-part split out |
| `shapes.py` | Original test bodies: sphere, box, the generic Ahmed car, a block car with four rolling wheels |
| `validation.py` | Every check below: `python -m sim4stem.cfd.validation` with `analytic`, `sphere`, `cube`, `ahmed`, `wheel`, `cars`, `storage`, `speed`, `seams`, `nested-sphere`, `nested-ahmed`, `nested-wheel` or `test-car` |

**In short**

- With fine cells only near the body, the sphere now agrees with published drag to within 3 % from Re 100 to 10 000 (it was 3-9 % high), and the published 9.5 % gain of a hollow base comes out at 9.0 ± 1.5 %.
- The small Ahmed car, close to our cars in size and speed, reads 19 % too high at 0.5 mm cells. It read 67 % too high on the uniform grid. It is still falling with every refinement, so the solver does not give an absolute drag to better than about 20 % on a car with a round nose.
- The plain test car reads 23.7 cm² at 0.5 mm. The solver's known errors on such a body are upwards (air reattaching too late at round edges, too much drag from rolling wheels), so the true value is more likely 17-24 cm². **The 18.8 cm² reported on 26 December was wrong**, because that grid had lost most of the wheels.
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

### 4. Drag with the cartridge jet on
- **Method:** a patch of outflow at the nozzle with the jet's momentum flux (not its speed, which is sonic), and compare base pressure with it off.
- **Why:** the jet leaves through the base while the car gains nearly all its speed. If it changed drag by ±20 % while thrust lasts, the race would change by ∓41 ms (the 20 % is assumed). The race model uses one CdA for the whole run.
- **Needs:** thrust curve (have it). **Validate:** published base-blowing data such as arXiv:2504.01231. **Effort:** M. **Risk:** a weakly compressible solver cannot carry a sonic CO2 jet.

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
- **Method:** turn the inflow by atan(w/v) and use the air speed in the race model.
- **Why:** 0.3 m/s of head wind costs 9.2 ms and the same tail wind gains 8.8 ms. Air moving in the hall could be part of the 20-50 ms scatter between runs. **Needs:** an anemometer at the track. **Effort:** S for the race model, M for the tunnel (periodic sides). **Risk:** the wind in a hall is not uniform.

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
- Infinite drag of a cylinder rolling in true contact: Terrington, Thompson & Hourigan, *J. Fluid Mech.* 1010 (2025) A15, doi:10.1017/jfm.2025.329.
- 2D tunnel: the website's own `docs/WIND-TUNNEL.md`.

Used from memory, not opened: Werner & Wengle (1993); the flat-plate thickness and friction laws.
