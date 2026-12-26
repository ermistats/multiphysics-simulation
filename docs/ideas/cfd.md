# 3D aerodynamics on the GPU

26 December 2026. Every number is marked published, computed (by this solver or by the engine's paper model) or assumed. Nothing here was measured by us.

## What was built and what it showed

`src/sim4stem/cfd/` is a three-dimensional lattice Boltzmann wind tunnel that runs on the Mac's GPU through Metal.

| File | Role |
|---|---|
| `kernels.metal` | D3Q27 cumulant collision, one copy of the flow in memory, walls, inlet, outlet, forces |
| `lattice.py` | The solver in lattice units: walls that move or spin, body force, momentum-exchange forces and moments |
| `tunnel.py` | `WindTunnel(solid, cell, ...)`: voxel body in, drag, lift, side force, pitching moment and their part-by-part split out |
| `shapes.py` | Original test bodies: sphere, box, the generic Ahmed car, a block car with four rolling wheels |
| `validation.py` | Every check below: `python -m sim4stem.cfd.validation sphere` (or `analytic`, `cube`, `ahmed`, `wheel`, `cars`, `storage`, `speed`) |

**In short:** the solver is correct where the flow is resolved, and within 3 to 13 % on a cube and a sphere 24 cells across, up to Re 10 000. On a car-like body with a round nose, at our cars' Reynolds number, it reads 67 % too high. **Do not put its CdA in the race model.** It can order shapes that differ by more than about 10 %, but it recovered only a sixth of one published 9.5 % effect.

### Speed and memory (computed, Apple M4 Pro, 16 GPU cores)

| Storage | Million cell updates per second | GPU memory per cell |
|---|---:|---:|
| 32-bit | 1070-1110 | 110 bytes |
| 16-bit | 1910-1980 | 56 bytes |

This is open air on a 5.7 million cell grid with the GPU to itself. Memory includes cell flags and wall distances. The 16-bit storage changes the sphere's drag by +1.0 % at Re 100 and by nothing measurable at Re 10 000 (0.471 ± 0.003 against 0.473 ± 0.001), so compare only runs with the same storage.

### Validation

| Case | Computed | Reference | Error |
|---|---:|---:|---:|
| Decaying vortex (Taylor-Green), 16 / 32 / 64 cells | 1.6 % / 0.40 % / 0.09 % | exact | order 2.0-2.1 |
| Plane channel (Poiseuille), 8 / 16 / 32 cells | 0.09 % / 0.018 % / 0.006 % | exact | order 1.6-2.3; 32 cells is near rounding |
| Torque on a spinning cylinder in a fixed one, radius 6 / 12 / 24 cells, staircase walls | 1.001 / 1.011 / 1.016 | 1 | up to 1.6 %, not falling |
| Sphere, Re 100, 10 / 16 / 24 cells across | 1.188 / 1.141 / 1.131 | 1.084-1.10 | +9 / +5 / +4 % |
| Sphere, Re 300, 16 / 24 cells | 0.685 / 0.664 | 0.655-0.683 | at the top of the range / inside it |
| Sphere, Re 1000, 16 / 24 cells | 0.532 ± 0.005 / 0.514 ± 0.012 | 0.471-0.478 | +12 / +8 % |
| Sphere, Re 10 000, 16 / 24 cells | 0.473 ± 0.001 / 0.431 ± 0.001 | 0.38-0.40 (Re 3700-5000) | +18 / +8 % or more |
| Cube, face on, Re 10 000, 16 / 24 cells | 1.055 ± 0.004 / 1.023 ± 0.022 | 1.05 | +0.5 / -3 % |
| Small Ahmed car, 261 mm, Re 236 000 on length, 50 / 75 cells long | 0.693 ± 0.002 / 0.689 ± 0.003 | 0.412 ± 0.002 | **+67 %** |
| The same with a hollow base 0.33 heights deep | -1.0 ± 0.9 % / -1.5 ± 0.7 % | -9.5 % (another solver, Re 400 000) | **a sixth of it** |
| Single wheel on the road, Re 530 000, rolling against still, 15 / 24 cells | +3 / +12 % drag | lower when rolling (SAE 2019-01-0647, "post critical" Re) | **wrong sign** |

- The ± is the time-averaging error only.
- Blockage is 1.6-2.1 % for the sphere and cube and 3.7-3.9 % for the Ahmed car, between frictionless walls. At Re 100 a tunnel twice as wide lowers the sphere from 1.188 to 1.155, so about 3 % of each sphere value is the tunnel.
- Published sphere correlations differ from each other by up to 20 % between Re 2000 and 100 000 (Geier et al. 2015).
- The Ahmed experiment is the best match we found to a STEM car: 261 mm long, 13.6 m/s. The paper does not give its nose radius, leg positions or floor boundary layer, so those are assumed. They are unlikely to explain a factor of 1.7.

**Why the round nose fails.** Splitting the surface force of the 75-cell run (`Reading.points`, `Reading.load`) gives 0.196 on the base, where the experiment has 0.189, then 0.10 on the legs, 0.02 on the sides and 0.37 on the nose. In a development run with frictionless walls, which keep the flow attached there, the nose gave 0.05. The air separates at the rounded edge, because the nose radius is only 5-7 cells and the real boundary layer there is a fraction of one cell. A cube has no such problem: its sharp edges fix the separation.

### Can a 200 mm car at 20 m/s be run?

Yes, at its real Reynolds number of 267 000, but not resolved. The viscosity is right; the thin layer at the wall is not.

| Cell | Cells | Memory, 16-bit | Time, 20 car lengths of air | Cells in a 5 mm floor gap |
|---:|---:|---:|---:|---:|
| 2.5 mm | 2.8 M | 0.16 GB | 0.4 min | 2 |
| 2.0 mm | 5.5 M | 0.31 GB | 1 min | 2.5 |
| 1.5 mm | 13 M | 0.73 GB | 3 min | 3.3 |
| 1.0 mm | 44 M | 2.5 GB | 16 min | 5 |
| 0.5 mm | 353 M | 20 GB | 4 h | 10 (does not fit) |

Times are derived from the free-GPU speed above; runs took up to three times longer while another program used the GPU. Runs were made at 3.33, 2.5 and 2.0 mm only.

Left unresolved, at any cell size that fits:
- the boundary layer: laminar thickness 5x/√Re_x = 0.6 mm at 20 mm from the nose, 1.4 mm at mid-length, 1.9 mm at the tail (derived), so one cell or less;
- hence laminar separation, transition and reattachment on round noses, wheels and wing edges, and the skin friction;
- wings and fins thinner than about two cells, axles, eyelets, the tether line, and slots beside the wheels.

### Can differences between shapes be trusted?

Block car of `shapes.py` (not a real car), moving road, rolling wheels. CdA in cm², change against the block in brackets:

| Shape | 3.33 mm | 2.5 mm | 2.0 mm |
|---|---:|---:|---:|
| Block car | 30.3 | 28.4 | 29.3 |
| Wedge nose | 26.5 (-12 %) | 24.3 (-15 %) | 24.4 (-17 %) |
| Tapered tail | 29.8 (-2 %) | 27.8 (-2 %) | 28.7 (-2 %) |
| Body 6 mm wider (nearly closes the gap to the wheels) | 27.6 (-9 %) | 25.5 (-10 %) | 27.0 (-8 %) |
| No wheels | 13.4 (-56 %) | 11.2 (-60 %) | 12.1 (-59 %) |

Averaging errors are 0.05-0.25 cm². At 3.33 mm the model's own settings were changed too:

| Change against the block | As above | Smagorinsky 0.1 | Re / 10 | Staircase walls |
|---|---:|---:|---:|---:|
| Wedge nose | -12 % | -7 % | -13 % | -15 % |
| Tapered tail | -2 % | -3 % | -3 % | 0 % |

- **Repeatable:** every change kept its order on all three grids, and the block car itself moved by only 7 %. The wedge's gain lies anywhere between 7 and 17 %, depending on grid and settings.
- **Repeatable is not the same as right.** The one shape change that could be checked against a published value, the hollow base, came out at -1.5 % instead of -9.5 %, in two consistent runs. Effects that depend on the layer of air leaving the body are damped.
- **So:** use the order of two shapes only when they differ by more than about 10 % on at least two grids, and the difference is in their blunt shape (frontal area, wheels, a bluff nose). Its size is indicative only. Round noses, base details and anything smaller are not to be trusted.
- **Wheels:** not validated. Rolling wheels and a moving road raise the block car's drag from 23.8 to 30.3 cm² at 3.33 mm. A single rolling wheel also reads more drag than a still one here, and published tests say less.
- **Lift and pitching moment:** not validated. The block car's lift changes by half between grids.
- **Never quote a CdA**, and keep storage, grids and settings the same for every shape compared.

**A hint about the paper's 40 cm².** The plain test car of `geometry/testcar.py` (no halo, no tether guides), voxelised and run at 2 mm, reads 18.8 cm² here. This solver read too high on the one car-like body with a measured drag. So the 0.985 N at 20 m/s (40 cm²) used for car A deserves a check of its CFD set-up: half or full car, units, reference speed. This is a hint, not evidence, because the two cars are different shapes.

In race time (computed with the paper model, car A, CdA 40.4 cm²): 1 % of drag is 2.8 ms and 1 cm² is 7.0 ms. An error of 50 % in drag is worth 156 ms, more than the paper model misses by.

### Mistakes found on the way, worth remembering

- **A road moving with the air was unstable.** The usual moving-wall term, 6 w c·u, is not Galilean invariant. At low viscosity, 1 % noise beside the road grew to twice the wind speed. The wall now reflects in its own frame, and a test holds the air uniform to 0.02 % of the wind speed.
- **Cells whose centre is almost on a wall diverged beside a spinning wheel.** They now count as 0.1 cell away. Calling them solid instead also cured it, but raised the sphere at Re 10 000 from 0.43 to 0.52.
- **Rolling wheels pumped air under themselves.** In the last cell-high wedge between wheel and road, pressure reached 20 times the dynamic pressure, and a single wheel read 50 % too much drag against a still one. The contact patch is now closed, and a test guards it.
- **Wall functions were tried in development runs and left out.** The Werner-Wengle law, imposed through a slip velocity, lowered the Ahmed drag from 0.70 to 0.59 at 50 cells but did not cure the nose separation. An earlier form made the sphere too low at Re 10 000 (0.30), and the law was unstable once the slip could exceed the air speed. Frictionless walls kept the nose attached but let the air wrap round the sharp tail.

## Ideas, ranked

Effects are on car A with the paper model unless stated.

### 1. Measure one car's CdA
- **Method:** pull a car's mass and speed down a track with no cartridge, dv/dt = -(½ρ CdA v² + R)/m_eff, or hang it on a load cell in a small wind tunnel at 10-20 m/s.
- **Why:** 1 cm² is 7 ms, and no solver in this project has an error that small. It also separates drag (∝ v²) from friction (constant), which finish times cannot.
- **Needs:** light gates or a video at 240 frames per second, or a 5 N load cell. **Validate:** a sphere or cube of the same size first. **Effort:** M. **Risk:** drag is only 0.2-1 N, so vibration and the line guides matter.

### 2. A finer grid only near the car
- **Method:** two or three nested lattices, each with half the cell and half the step, joined by the compact second-order interpolation of Geier et al. (2015).
- **Why:** 0.5 mm cells at the car for about 35 M cells instead of 353 M (derived). This is the only honest way to better absolute drag; the published drag-crisis runs used 410-640 cells across a sphere.
- **Needs:** nothing new. **Validate:** sphere Re 1000-10 000, then the 261 mm Ahmed car. **Effort:** L. **Risk:** in-place streaming at the seams; a run takes 10-30 min.

### 3. A wall-stress model that knows sharp edges
- **Method:** impose the stress of a wall law on a short running average, switch it off where 1/|∇²d| is under about 3 cells (d = wall distance), and take the speed from the second cell.
- **Why:** friction is 5-15 % of a car's drag (derived from flat-plate laws), and round-nose separation is worth far more: tens of ms. **Validate:** flat plate, then sphere and Ahmed car together. **Effort:** M-L.
- **Risk:** three versions failed here. A turbulent wall law is also wrong where the real layer is laminar.

### 4. Drag with the cartridge jet on
- **Method:** a patch of outflow at the nozzle with the jet's momentum flux (not its speed, which is sonic), and compare base pressure with it off.
- **Why:** the jet leaves through the base while the car gains nearly all its speed. If it changed drag by ±20 % while thrust lasts, the race would change by ∓41 ms (the 20 % is assumed). The race model uses one CdA for the whole run.
- **Needs:** thrust curve (have it). **Validate:** published base-blowing data such as arXiv:2504.01231. **Effort:** M. **Risk:** a weakly compressible solver cannot carry a sonic CO2 jet.

### 5. A drag map in milliseconds
- **Method:** Δt_i = (∂t/∂CdA) ΔCdA_i, with ΔCdA_i the sum of `Reading.load` over each region (nose, floor, wheels, base), drawn on the car.
- **Why:** it answers "why is this car slow" and shows where to work. On the block car, taking the wheels off removes about 60 % of the drag. **Effort:** S; the data already come out. **Risk:** false precision, so show shares and not CdA.

### 6. Wheels and their gaps
- **Method:** sweep wheel width, gap to the body, covers and body width at the wheels.
- **Why:** removing the wheels cut drag by 56-60 %, and nearly closing the gap beside them by 8-10 %, on every grid. A tenth of the wheels' share is 6 % of drag, about 17 ms. **Needs:** 1 mm cells for the gaps. **Validate first:** published isolated-wheel tests, rolling against still, because the sign is wrong today. **Effort:** M. **Risk:** wheel flow is very sensitive to rim detail.

### 7. Grid extrapolation with a stated error
- **Method:** three grids per shape, fit CdA(h) = CdA_0 + C h^p, and report the spread as the error.
- **Why:** it replaces a hand-made rule with a number for each comparison. **Effort:** S. **Risk:** the block car above is not monotonic (30.3, 28.4, 29.3), so the fit can fail; saying so is the useful output.

### 8. Overnight sweeps with common noise
- **Method:** queue 20-50 variants at 1.5 mm, 3 min each, same start noise, and test paired differences.
- **Why:** time-averaging error is 0.3-0.7 % of drag, 1-2 ms, so noise is not the limit. **Needs:** the voxeliser in `geometry`. **Effort:** S. **Risk:** precise but biased rankings; use only with ideas 1 or 7.

### 9. Floor gap study
- **Method:** same car at 2, 4, 6 and 8 mm, with at least 4.5 cells in the gap (the website's 2D tunnel needed that for grids to agree within 2 %).
- **Why:** 5 mm needs 1.1 mm cells; every floor result above has fewer. Ride height is free to change on a real car. **Effort:** S with idea 2, otherwise 15 min a run. **Risk:** none beyond time.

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
- **Why:** 10 % of drag is 28 ms. **Effort:** M. **Risk:** an optimiser exploits solver errors first, and round noses are exactly where this one is wrong. Only after ideas 1 and 2.

### 14. The same solver in the browser
- **Method:** port the kernels to WebGPU for the site's wind tunnel, at 3-4 mm cells.
- **Why:** it replaces a 2D tunnel that has no wheels, and wheels are over half the drag here. **Effort:** L. **Risk:** students would read the CdA as true; show pictures and ratios only.

## Not worth doing

- **CdA that depends on speed.** If CdA followed v^-0.1 or v^-0.2, car A would change by 1.0 or 2.1 ms. Below what any of this can resolve.
- **Lift in the rolling resistance.** ±10 cm² of lift area moves the race by 1.6 ms.
- **Tuning the Smagorinsky constant.** 0 and 0.1 differ by about 3 % on the sphere, the cube and the block car, although the wedge's gain falls from 12 to 7 %. It is off by default, because the collision's own limiter already keeps the runs stable.
- **D3Q19 to save time.** It would allow cells about 9 % smaller for the same run time, and it gives up the symmetry that round wakes need.
- **More digits.** 32-bit against 16-bit storage moves drag by 1 % or less; the resolution error is up to tens of per cent.
- **Fitting CdA to this solver, or correcting it with one factor.** The error is 3 % on a cube and 67 % on a round nose, so no single factor exists.

## Sources

Opened and read for the number given:
- Sphere, Re 100-300: table 5 of arXiv:1604.01814 (its own values and those of six other studies).
- Sphere, Re 1000, 3700 and 5000: tables 6 and 7 of arXiv:2612.00777.
- Cube: figure in MIT OpenCourseWare 16.01, `f10drag_sp.pdf`, "Drag coefficient of various 3-dimensional bodies", Re 10⁴-10⁶. The figure says some values were taken on a tunnel floor.
- Ahmed body at 261 mm: arXiv:2504.01231, table 1.
- Hollow base: Lucas et al., *J. Fluid Mech.* (2017), abstract, Cambridge product 6A95D1EFD6CD876C850A6E22C0846D7C.
- Walls, outlet and sphere correlations: Geier, Schönherr, Pasquali & Krafczyk, *Comput. Math. Appl.* 70 (2015) 507-547, doi:10.1016/j.camwa.2015.05.001.
- Cells needed for the drag crisis, limiter: Geier, Pasquali & Schönherr, part II, *J. Comput. Phys.* (2017), doi:10.1016/j.jcp.2017.07.004.
- In-place streaming: Lehmann, *Computation* 10 (2022) 92, doi:10.3390/computation10060092. Half precision: Lehmann et al., arXiv:2112.08926.
- Rolling against still wheel: abstract of SAE 2019-01-0647, saemobilus.sae.org.
- 2D tunnel: the website's own `docs/WIND-TUNNEL.md`.

Used from memory, not opened: the relaxation rates of Geier, Pasquali & Schönherr (2017), part I, doi:10.1016/j.jcp.2017.05.040 (the vortex, channel and sphere checks above test them); Werner & Wengle (1993); the flat-plate thickness and friction laws.
