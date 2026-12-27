# Geometry: from a car's 3D model to the engine

## What was built and what it showed

`src/sim4stem/geometry/` reads a Blender, STL or OBJ file and returns what the shape alone can say. numpy and scipy only.

| File | What it does |
|---|---|
| `mesh.py` | Binary and ASCII STL, OBJ; welding; open, non-manifold, wrongly wound, flat and duplicate faces; separate bodies, cavities, bodies inside bodies |
| `measure.py` | Exact volume, centre of mass and second-moment tensor (divergence theorem); section areas; silhouette; clipping |
| `voxel.py` | `solid[nx, ny, nz]` with origin and cell size. A ray through an edge is counted once. Meshes with holes are filled by a vote of the three axes |
| `car.py` | Unit, wheels, axes, track plane, cartridge chamber, masses, wheel inertia, axle loads at launch, grid for the flow solver, the engine's `Car` |
| `rules.py` | 31 limits of the World Finals 2026 Technical Regulations, measured on the mesh |
| `design.py` | Value of each face in ms per millimetre; what a ball-nose cutter cannot reach |
| `distance.py` | Signed distance from points to a closed surface, exact for its facets |
| `versions.py` | Two versions of a car: where the surface moved, by region, and what each region is worth |
| `lightest.py` | What of the body the rules ask for, a lower bound of its mass, and what the rest is worth per gram |
| `blend.py` | A Blender file, read by Blender itself without a window and with the file's own scripts switched off; its true size from its holes and edges |
| `own.py` | Where your own car is found, and its analysis kept beside it |

The checks below use a block on wheels from `tests/known_solids.py`, whose volumes and wheel inertias are known in closed form. It is a measuring piece, not a car.

```bash
.venv/bin/python -m sim4stem.geometry car.stl --density body=0.19 --weighed wheel=1.75 --drag 0.985 --incline 2.25
```

**What the mesh cannot give.** Drag, the start-of-motion incline, the cartridge and every mass or density. `engine_car()` has no defaults for drag and incline and refuses to run without masses; the report lists what is missing and how to measure it. An STL also has no unit: the unit is chosen from the car's length (0.14-0.27 m fits only one of mm, cm, inches, m) and the report always says so.

### Checks against something independent

| Quantity | Reference | Difference |
|---|---|---|
| Volume of 18 bodies, inertia of 4 wheels | closed form for the drawn facets | below 1e-12 relative (1e-6 after a 32-bit STL file) |
| Tensor of a skewed ellipsoid | trimesh | below 1e-8 relative |
| Same car in 6 file orientations | itself | centre of mass within 1e-9 m |
| Section areas along the car, summed | volume | below 1e-4 |
| Voxel volume, the block, 1.0 / 0.5 / 0.25 mm cells | exact volume | -0.4 / -0.3 / +0.3 % |
| Silhouette, 1.0 / 0.2 / 0.1 mm lines | 0.02 mm lines | -1.4 / -0.1 / 0.0 % |
| Axle loads | force and moment balance written out about another point | below 1e-9 N m |
| Skin value of thinning the rims by 0.1 mm | the car built again | within 3 % |
| Cutter residue in a square groove | 2 r^2 (1 - pi/4) | -19 / -9 / -5 % at 0.25 / 0.125 / 0.0625 mm: first-order in the cell |

Time: 0.5 s for the block (11 k triangles), 7 s for the same block with 695 k triangles, 1-2 s for the rules (busy M-series Mac).

### The real car

A complete car for the World Finals class from its CAD file: 17 parts, 5.3 million triangles, read in 11 s and analysed in 20.

**Its size had to be found first.** The file is drawn 2.6755 times too large. No unit gives that factor; the nearest, inches read as centimetres (2.54), would have made every length 5 % and every area 11 % too large, and the wheelbase 145 mm, which the rules forbid. `find_scale` tries every scale at which the car has a legal length and counts how many of its 349 round holes and edges come out within 0.004 mm of a multiple of 0.5 mm: 14 % at the best scale, 1.2 % at a typical other one. Repeats on the drawing at different sizes agree within 0.02 %. What was not used to find it then agrees:

| Computed from the mesh at that scale | Value |
|---|---:|
| Cartridge in the file, length (the rules: 65.0 ± 0.5) | 65.0 mm |
| Chamber: diameter, depth, height above the track | 18.50, 50.5, 34.0 mm |
| Wheels: diameter, width front and rear | 28.50, 13.5, 17.5 mm |
| Wheelbase | 138.0 mm |
| Halo | 50.0 x 25.0 mm |
| Clearance under the floor (the rules: at least 1.5) | 1.55 mm |
| Frontal area | 23.4 cm2 |

**Against the 2026 rules** 34 of the 36 limits that a mesh can show are met. The wall round the chamber reads 2.995 mm where 3.0 is asked, which is the accuracy of the triangles. The front wing's leading edge, in the middle of the car and 11 mm above the track, reaches 41.4 mm ahead of plane A where 40 is allowed (T8.2). The mass cannot be told: the file has no densities.

### Findings

On the block with assumed densities (body 0.19, wheels 1.15, axles 1.6, printed parts 1.0 g/cm3; 49.5 g) and car A's drag and friction:

1. **The rear wheels are close to lifting at launch.** The thrust passes above the centre of mass and turns the nose down. At rest the rear axle carries 0.55 N; at the paper's 5.21 N peak only 0.18 N. It reaches zero at 7.7 N. The website's 8 g model peaks at 8.72 N at 55 ms (18 C, efficiency 1.2173) and stays above 7.7 N for about 0.08 s, so on this car the two thrust models disagree about something a camera can see. Quasi-static, without the tether line and without air: derived, not measured.
2. **The chamber angle decides it.** Within the legal -3 to +3 degrees (T5.4) the lifting thrust goes from 4.6 N (opening low) to 23.8 N (opening high). One degree up moves it from 7.7 to 10.0 N, for 0.015 % less forward thrust.
3. **Facets cost inertia.** An n-sided wheel loses about (2 pi/n)^2 / 3 of its inertia: 2.3 % at 24 facets, 0.6 % at 48. On car A that is 1.2 and 0.3 ms of false speed. The report warns below 48.
4. **A wrong CAD density costs more than anything in the geometry.** 10 % on the wheels' density is 5.1 ms on car A. Weigh one wheel and give `--weighed wheel=...`: I = k m r^2, and k comes from the shape alone.
5. **The mass left by the cutter does not matter.** On the test body, cut from left and right with a 6.35 mm ball, 0.01 g stays: 0.1 ms. 100 mm of square inner corner holds 0.04 g, 0.4 ms. The value of the function is to show *where* the shape cannot be made.

### Engine slopes used for the estimates (car A, paper's model, central differences)

9.10 ms per g of car mass; 9.02 ms per g of sum I/r^2; 2.86 ms per 0.01 N of reference drag (2.8 ms per 1 %); 0.30 ms per 0.1 % of incline.

One millimetre on the block (mass and inertia computed by building it again; the drag column assumes the drag coefficient stays, which only a flow calculation can confirm; below 48.0 g the saved mass must go back as ballast):

| Change | Mass, g | Rotating mass, g | Time by mass and inertia, ms | By frontal area at fixed Cd, ms |
|---|---|---|---|---|
| Deck 1 mm lower | -0.32 | 0 | -2.9 | -1.3 |
| Pods 0.5 mm narrower each side | -0.27 | 0 | -2.4 | -1.7 |
| Rims 0.1 mm thinner | -0.52 | -0.47 | -9.0 | 0 |
| Wheel discs 0.1 mm thinner | -0.24 | -0.12 | -3.2 | 0 |
| Wheels 28.0 instead of 28.4 mm | -0.13 | -0.09 | -2.0 | -0.4 |
| Wheelbase 1 mm shorter | -0.15 | 0 | -1.4 | 0 |
| Chamber 1 mm lower | 0 | 0 | 0 (only the axle loads change) | 0 |

### Regulations: what was confirmed

Read in the official PDF (World Finals 2026 Technical Regulations, 10 February 2026). All five earlier notes are right: T3.5 height at most 65.0 mm with a cartridge, T3.6 at least 48.0 g without one, T5.2 thrust line 30.0-40.0 mm, T7.3 wheelbase 120.0-140.0 mm, T7.5 wheel diameter 28.0-32.0 mm. Added from the same document: T2.7.2, T3.4, T3.7, T4.2, T5.1, T5.3-T5.6, T7.1, T7.2, T7.4, T7.6, T7.9-T7.11, T8.2, T8.5, T9.4.2. No check has an unconfirmed wording; the shapes of T4.2 and T7.9 exist only as figures and were read from them. Not measured, with the reason in `rules.NOT_MEASURED`: halo (T4.4), tether guides (T6), wheel supports (T7.12), wing sizes and clear air (T8.6, T8.7, T9.5, T9.6). 2027 and national rules were not found. A result is a measurement of a model, never "legal" or "illegal".

Limits of the method: four wheels must be separate closed bodies; bodies that overlap are counted twice (the voxeliser reports the volume); an axle that turns with its wheels, and the inner ring of a bearing that does not, must be handled by the user.

## Ideas, ranked

Effects are on car A with the slopes above unless stated.

**1. Launch-load test that separates the thrust models.** Film the rear wheels at 1000 frames/s or more for the first 0.1 s, on one car with known centre of mass, with the chamber level and with the opening 2 degrees up. The axle-load equations in `car.py` turn "lifted from t1 to t2" into a lower bound on thrust in that window. Matters because the open question (5.2 or 8.7 N peak) cannot be settled by finish times. Needs: mass, balance point, video. Validation: a load cell under the cartridge in the same week. Effort S. Risk: the tether guides may hold the car down; measure their free play.

**2. Scales and mesh together.** Unknown densities rho_b, known volumes V_b: weighed parts give rho_b = m_b / V_b, the whole car gives sum rho_b V_b = m; solve the rest by least squares and show the residual. The balance point (car on a knife edge) adds a second equation. Effect: removes a 5 ms error per 10 % of wheel density and finds glue, paint and forgotten parts. Needs: a 0.01 g scale. Validation: predicted against weighed total. Effort S; `weighed=` already covers single parts. Risk: with few weighings the split between parts is not unique; show it as such.

**3. Lightest body inside the rules.** Mark the cells that must stay: the best virtual cargo position (already found), the chamber plus 3 mm, halo pocket, axle seats, a minimum wall; everything else is removable. The mass of the kept set is a lower bound, and `skin` ranks the rest by ms per millimetre. Effect: -9.1 ms per g until 48.0 g; 1 mm off the block's deck is -2.9 ms. Needs: block density (its official drawing holds 703 cm3, so weigh a block and divide). Validation: machine and weigh. Effort M. Risk: strength; see 6.

*Built* (`lightest.py`). On the block, at an assumed 0.19 g/cm3: chamber wall 11.2 cm3, cargo 19.5 cm3, axle seats 0.4 cm3 (3 mm, assumed), together 31.1 of 166.7 cm3 or 5.9 of 31.7 g; 16.0 g if today's outside also stays with an assumed 3 mm skin. The car needs only 1.52 g less to be at 48.0 g (13.9 ms), so the body does not limit its mass: moving a gram from a rim into the body still saves 9.0 ms. All body grams are worth 9.10 ms in the paper's race; the balance (planar car, assumed grip) spreads them from 8.9 (ahead of the front axle) to 9.4 (above the chamber). Two readings of the rules: the 3 mm of T5.5 also goes round the closed end, as its figure shows, and the cargo is solid. The halo pocket is not in the file and not counted.

**4. Mesh to drag to time.** `flow_grid(cell)` already gives the solver's mask, wheels and a filled-in cartridge. Missing: a run at three cell sizes, extrapolation, and CdA passed on with its error. Effect: 1 % of drag is 2.8 ms; at fixed Cd 1 cm2 of frontal area is 9 ms. Needs: GPU time. Validation: one shape in a wind tunnel or a coast-down. Effort M. Risk: 0.8 mm rims are 1-2 cells thick at 0.5 mm.

**5. Coat of paint.** m = rho_p t A with A from the mesh. The test body has 232 cm2 outside the chamber: 0.05 mm at an assumed 1200 kg/m3 is 1.4 g and 12.7 ms, 0.1 mm is 25 ms. Needs: the body weighed before and after painting. Validation: that weighing. Effort S. Risk: foam soaks up primer, so t is an effective thickness.

*Built* as one line of `sim4stem lightest` (`design.paint`): 0.28 g and 2.5 ms for every 0.01 mm on the block, at an assumed 1.2 g/cm3.

**6. Wall-thickness map.** For each face, the largest sphere that touches it from inside: the distance transform of the voxels, then its maximum along the inward normal. Colour below a limit, and use the same routine for the 3.0 mm zone of T5.5, now measured only in planes across the car. No direct ms; it bounds ideas 3 and 9. Needs: a bending test of the foam. Validation: spheres, plates, wedges. Effort S. Risk: the grid limits it to about half a cell.

**7. Two versions of a car as a coloured difference.** Put both in the axle frame, compute the signed distance d_i from each face of A to B (closest point on triangles through a cell grid), colour it, and split the time: dt = sum g_i d_i with g from `skin`, plus the drag change from two flow runs. Effect: explains every ms of a redesign by region; the rim test above agreed to 3 %. Needs: two files. Validation: the parametric car changed one dimension at a time. Effort M. Risk: large changes are not linear; report the remainder.

*Built* (`versions.py`), with volumes from cells whose share along the moved direction is exact instead of g_i d_i, so large changes need no linearisation. A deck 1 mm lower, pods 0.5 mm wider on each side and rims 0.1 mm thinner: -2.9, +2.4 and -9.0 ms, in all -9.51 ms, 0.003 ms off the full rerun. Region volumes are within 1.2 % of closed forms, their sum within 0.1 %. The planar car puts the shift of the balance at -0.03 ms and the whole change at -8.8 ms. Limits: bodies are paired by place, so a file that joins or splits bodies shows material removed here and added there; moves below 0.02 mm count as none; wheels are one region each.

**8. Wheels out of a united mesh.** Many exports are one body. Let the outward faces vote for axles as the chamber's walls do now (centre = c - r n), then cut the mesh at the wheel's side planes and close the cuts. Effect: none on time, but today such files are refused. Validation: a boolean union of the block. Effort M. Risk: the hub-axle boundary is a choice, worth about 1 % of I.

**9. Section-area curve and its kinks.** A(x) from `section_areas`, its slope and curvature; r_e = sqrt(A/pi), local closing angle atan(-dr_e/dx). Flag the steepest closing and every jump in slope. On the block: maximum 2462 mm2 at 97 mm, steepest closing -241 mm2/mm at 106 mm, right behind the pods. Effect: unknown until compared with flow runs; it is a cheap guide to where the air may separate, not a drag number. Needs: drag of each tail from idea 4. Validation: flow runs of a family of tails. Effort S. Risk: wheels and wings upset the simple picture.

**10. Facet correction.** The number of facets n of each running surface is known, so divide I by f (2 + cos(2 pi/n)) / 3 with f = sin(2 pi/n) / (2 pi/n), and the volume by f. Effect: +1.2 ms at 24 facets, +4.5 ms at 12. Needs: nothing. Validation: closed-form annulus (already in the tests). Effort S. Risk: holes in the disc have their own facets; only the rim is corrected.

**11. Wheel balance.** `run_out` is the distance e of the centre of mass from the axle; the rotating force is m e (v/r)^2. For a 1.73 g wheel at 22.7 m/s: 0.25 N at e = 0.05 mm, more than the 0.2 N the wheel carries. So a drilled or logo-cut wheel can hop. Effect on time unknown. Needs: a balance test of real wheels on a needle. Validation: vibration of a free-spinning wheel against e. Effort S. Risk: bearing play may be larger than e.

**12. STEP files without a heavy dependency.** STEP part 21 is plain text: numbered entities that refer to each other. A small reader could take only names, units, assembly positions and the plane, cylinder and cone faces: enough for exact wheel diameters, axles, chamber and wheelbase, without facets. Full volumes need trimmed spline surfaces; do not write that. Effect: removes the unit guess and idea 10. Validation: the same assembly as STEP and STL. Effort M for the subset, L beyond. Risk: every CAD program writes different entities. In a browser occt-import-js reads STEP through OpenCascade (LGPL-2.1).

**13. Browser version.** All of `mesh.py`, `measure.py` and `car.py` is array code with one eigenvalue problem (3x3) and connected components, so it ports to typed arrays in a worker: weld by hash map, components by union-find. The file never leaves the pupil's computer, which avoids storing team CAD. Python needs 0.5 s for 11 k triangles, so speed is not a concern. No effect on time. Needs: nothing new. Validation: the same closed-form car, same numbers in both languages. Effort M. Risk: voxels and flow would need WebGPU, which not every school computer has.

**14. Cutter study beyond the ball.** Add flute length, holder width, the number of set-ups and the rest-material map for each; `uncut` already gives the last one for the six sides. Effect on time 0.1-0.4 ms, so it is a manufacturing check only. Needs: the team's cutter list. Validation: a test block machined and measured. Effort M. Risk: each workshop's machine differs.

**15. Scan of the finished car.** Align a 3D scan to the CAD by the four wheels and report the real frontal area, warp and thickness of paint. Effect: whatever the workshop changed; 0.5 mm more on each pod is about 4 ms. Needs: a scanner with 0.1 mm error. Validation: gauge blocks. Effort L. Risk: scans are open and noisy, so the exact integrals no longer apply; the voting voxeliser would.

## Not worth doing

* **Shaping the nose for the timing beam.** The beam is about 7 mm above the track (appendix i of the technical regulations), and a car whose foremost point is at that height finishes earlier, but 1 mm is 0.065 ms.
* **Finer silhouettes.** Going from 0.1 to 0.02 mm lines changes nothing (30.739 cm2 both).
* **Exact boolean union of overlapping bodies.** Complex and fragile; the voxeliser already measures the overlap, and the right repair is in the CAD file.
* **trimesh or a CAD kernel in the core.** It is used in the tests as an independent check. The reader, the repairs and the integrals are about 500 lines.
* **Pitch and yaw inertia in the race time.** Computed (pitch 1800, yaw 1833 g cm2), but the straight-line equations do not contain them. They matter for the start and for the tether line, not for the paper's model.
* **A lift or drag number from the shape alone.** Panel or flat-plate formulas on a blunt car with wheels would look exact and be wrong.

## Sources

* STEM Racing Ltd, *Aramco STEM Racing World Finals 2026 Singapore - Technical Regulations*, 10 February 2026, and *Competition Regulations, Revision 1*, 3 June 2026 (C1.7, C9.10, C9.12), both linked from https://www.stemracing.com/resources, opened 26 December 2026. Appendix ii gives the model block (223 x 65 x 50 mm, 18.10-18.15 mm bore 52 mm deep, 6 x 6 mm slot), appendix vi the cartridge (65.0 +- 0.5 mm, 28.9-29.4 g full).
* Solid angle of a triangle: formula as given at https://en.wikipedia.org/wiki/Solid_angle, which cites Van Oosterom and Strackee (1983), doi:10.1109/TBME.1983.325207 (paper itself not opened).
* occt-import-js, https://github.com/kovacsv/occt-import-js (formats and licence).
* STEP file structure: https://en.wikipedia.org/wiki/ISO_10303-21.
* Volume integrals by the divergence theorem, polygon moments, grey-scale closing: textbook results, derived again here and checked in `tests/test_geometry.py`.
* The density of the official block was not found (the manufacturer's data sheet refused the request), so none is built in.
