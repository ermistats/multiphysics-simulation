# Geometry: from a car's 3D file to the engine

27 December 2026. A number without a mark is computed from the mesh. Published and assumed numbers say so. Only two weights come from the real car: 51 g without a cartridge, to the nearest gram, and 1.5 g for a wheel, both weighed by its owner.

## What was built

`src/sim4stem/geometry/` reads a Blender, STL or OBJ file and returns what the shape alone can say. numpy and scipy only.

| File | What it does |
|---|---|
| `mesh.py` | Binary and ASCII STL, OBJ; welding; open, wrongly wound, flat and duplicate faces; separate bodies, cavities, bodies inside bodies |
| `measure.py` | Exact volume, centre of mass and second-moment tensor; section areas; silhouette; clipping |
| `voxel.py` | The car as a grid of solid cells. Meshes with holes are filled by a vote of the three axes |
| `car.py` | Unit, wheels, axes, track plane, cartridge chamber, masses, wheel inertia, axle loads at launch, grid for the flow solver, the engine's `Car` |
| `rules.py` | The limits of the World Finals 2026 Technical Regulations that a mesh can show |
| `design.py` | Value of each face in ms per millimetre; what a ball-nose cutter cannot reach |
| `distance.py` | Signed distance from points to a closed surface, exact for its facets |
| `versions.py` | Two versions of a car: where the surface moved, by region, and what each region is worth |
| `lightest.py` | What of the body the rules ask for, a lower bound of its mass, and what the rest is worth per gram |
| `blend.py` | A Blender file, read by Blender itself without a window and with the file's own scripts switched off; its true size from its holes and edges |
| `own.py` | Where your own car is found, and its analysis kept beside it |

```bash
.venv/bin/python -m sim4stem mesh car.blend --density body=0.16 --density wheel=0.603 --density '*=0.742' --drag 0.404 --incline 2.25
```

The densities make our car weigh 51.0 g and its four wheels 6.0 g. **Do not give `--weighed wheel=1.5` for a car like this one:** each of its wheels is drawn as two or three bodies, and the command gives the 1.5 g to every one of them. It says so in a note.

**What the mesh cannot give.** Drag, friction, the cartridge and every mass or density. The command refuses to guess them; its report lists what is missing and how to measure it. An STL also has no unit: the unit is chosen from the car's length, and the report always says so.

## The real car

A complete car for the World Finals class, from its CAD file: 17 parts, 5.3 million triangles without the cartridge, read in 11 s and analysed in 20 on a quiet Mac.

**Its size had to be found first.** The file is drawn 2.6755 times too large. No unit gives that factor. The nearest, inches read as centimetres (2.54), would have made every length 5 % and every area 11 % too large, and the wheelbase 145 mm, which the rules forbid. `find_scale` tries every scale at which the car has a legal length and counts how many of its 349 round holes and edges come out within 0.004 mm of a multiple of 0.5 mm: 14 % at the best scale, 1.2 % at a typical other one. Repeats on the drawing at different sizes agree within 0.02 %. What was not used to find it then agrees:

| From the mesh at that scale | Value |
|---|---:|
| Cartridge in the file, length (the rules: 65.0 ± 0.5) | 65.0 mm |
| Chamber: diameter, depth, height above the track | 18.50, 50.5, 34.0 mm |
| Wheels: diameter, width front and rear | 28.50, 13.5, 17.5 mm |
| Wheelbase | 138.0 mm |
| Halo | 50.0 x 25.0 mm |
| Clearance under the floor (the rules: at least 1.5) | 1.55 mm |
| Frontal area | 23.4 cm² |

**Against the 2026 rules** 34 of the 36 limits that a mesh can show are met. The other two:

- The wall round the chamber reads 2.995 mm where 3.0 is asked (T5.5). That is the accuracy of the triangles.
- **The front wing reaches 41.4 mm ahead of plane A where 40 is allowed (T8.2),** in the middle of the car, 11 mm above the track. Look at this one before the car is made.

**The outer discs hang too low.** In the file they sit on the axles and stand still. T7.10 allows wheel supports to cover a wheel, but T3.7 wants 1.5 mm of air under every part except the wheels, with a full cartridge in the car, at 10 points per millimetre, rounded up (2026 regulations, read at the source). The discs are 27.5 mm wide and hang 0.50 mm above the track. A disc of 25.5 mm would do, or one that turns with its wheel. Our own check still counts the discs as parts of the wheels and does not see this. The two axle parts have 1.55 mm, so they pass by 0.05.

The mass cannot be told from the file. On the scales the car has 51.0 g, and the rules ask for 48.0 at least (T3.6).

## What follows from the shape

The file has no densities. `weigh` in `models/car.py` gives them: each wheel gets the one that makes it 1.5 g, the body block 0.16 g/cm³ (assumed), and everything else the one that makes up the 51.0 g (0.74). The weights are real; how they are spread between body and parts is assumed. Times are from the paper's model with 16.54 cm² of drag: 1.040 s.

| | |
|---|---:|
| Body block | 131 cm³, 21.0 g |
| Centre of mass without a cartridge | 82 mm behind the front axle, 21.1 mm high |
| One front wheel, one rear wheel, as if the disc turned with it | 1.50 and 1.50 g, 1.69 and 1.63 g cm² |
| Load at rest with a full cartridge, front and rear | 0.13 and 0.66 N |
| Inertia in roll, pitch, yaw | 259, 2463, 2612 g cm² |

1. **The rear wheels stay down at launch, but not by much.** The thrust passes above the centre of mass and turns the nose down. At the paper's peak of 5.21 N the rear axle keeps 0.33 N, at the website's peak of 8.72 N only 0.11 N. It would lift at 10.5 N. (Full cartridge, before there is any air drag; what happens later is in [mechanics.md](mechanics.md).)
2. **The angle of the chamber decides it.** The rules allow -3 to +3 degrees (T5.4). With the opening one degree lower the rear wheels lift at 8.0 N, less than the website's peak; three degrees lower, at 5.5 N. One degree higher they hold to 15.1 N, for 0.015 % less forward thrust. In the file the chamber is level.
3. **The front axle is light:** a sixth of the car's weight. What that means at speed is in [mechanics.md](mechanics.md).
4. **The weight of the wheels matters more than their shape.** 10 % is 3.0 ms. Weigh one front and one rear wheel with their discs; the shape then gives the inertia. What the 1.5 g may mean is in [mechanics.md](mechanics.md).
5. **Facets cost inertia.** A wheel drawn with 24 flat facets loses 2.3 % of it, 0.7 ms of false speed; with 48 facets 0.2 ms. The report warns below 48. This car's wheels have 240.
6. **The body cannot be cut from its two sides alone.** With a 6.35 mm ball from left and right, 76 cm³ stay that must go. From left, right, top and bottom 0.2 g stay in the corners: 2 ms.

### What a change is worth

9.24 ms per g of car mass; 9.19 ms per g of rotating mass (I / r²) on top; 0.92 ms per 1 % of drag; 3.9 ms per cm² of frontal area if the drag coefficient stays, which only a flow calculation can confirm.

| Every face 0.1 mm further in | Mass, g | Time, ms |
|---|---:|---:|
| Wheels | -1.23 | -19.8 |
| Body block | -0.59 | -5.5 |
| All other parts | -2.42 | -22.4 |

**Read this with the rule in mind:** the car is 3.0 g over the 48.0 g that the rules ask for. The first 3.0 g count wherever they come from, 28 ms in all. After that a saved gram must go back as ballast, and counts only when it leaves a wheel: moved from a rim into the body it still saves 9.2 ms.

- **Paint.** The body has 337 cm² outside its chamber. Every 0.01 mm of paint weighs 0.40 g, 3.7 ms (paint of 1.2 g/cm³, assumed).
- **Wheel balance.** A front wheel whose centre of mass is 0.05 mm off its axle pulls with 0.23 N at top speed. It carries only 0.07 N at rest, so it would hop. In the file the wheels are true to 0.001 mm; a printed and drilled wheel may not be. Effect on time unknown.

### The lightest body

`sim4stem lightest`, without a file, answers for our car: 51.0 g (weighed), 3.0 g over the least mass, worth 28 ms. The densities are the assumed ones of `models/car.py`: body block 0.16 g/cm³, the other fixed parts 0.74.

**The open edges are hairline seams, not holes.** The body has 39 edges that do not match, 0.63 mm in all. They can hide at most 0.0001 % of its volume. A hole, or a crack wider than 0.05 mm, is still refused, with its place.

**What the rules ask for** is 31 of 131 cm³: the wall round the chamber (11.6) and the virtual cargo (19.5). That is a bound, not a plan.

**What a cutter can reach** is much less. Straight cuts from below with a 3 mm cutter, 3 mm walls (assumed), nothing under the halo, seen from above and the sides unchanged:

| Pocket | g | ms | Front axle at rest, mN (135 today) |
|---|---:|---:|---:|
| Under the chamber | 0.11 | 1.0 | +0.2 |
| Behind the cargo | 0.48 | 4.5 | -0.1 |
| Beside the cargo | 0.31 | 2.9 | -0.4 |
| In the side pods | 1.49 | 13.8 | -4.7 |
| Ahead of the cargo (two pockets; the picture leaves out the small one, 0.02 g) | 0.41 | 3.8 | -2.3 |
| **All** | **2.80** | **25.9** | **-7.3** |

With 2.5 mm walls it is 3.4 g, with 2 mm 4.2 g. The grams scale with the block's density: 2.1 g at 0.12 g/cm³, 3.5 g at 0.20.

![Where the grams can go, and what each does to the front axle](../images/car-grams.png)

Grams are worth the same within 2 % wherever they sit; the balance differs far more. 3 g out of the rear wing put 6.5 mN on the front axle, 3 g out of the front wing take 37 mN off it.

Not checked: strength, the air in the open pockets, and the rule for the block under the halo (T4.4).

`python -m sim4stem.figures.grams` draws the picture again.

## How the code was checked

The checks use a block on wheels from `tests/known_solids.py`, whose volumes and wheel inertias are known in closed form. It is a measuring piece for the tests, not a car, and no result uses it.

| Quantity | Reference | Difference |
|---|---|---|
| Volume of 18 bodies, inertia of 4 wheels | closed form for the drawn facets | below 1e-12 relative (1e-6 after a 32-bit STL file) |
| Tensor of a skewed ellipsoid | trimesh | below 1e-8 relative |
| Same block in 6 file orientations | itself | centre of mass within 1e-9 m |
| Section areas along the block, summed | volume | below 1e-4 |
| Volume in cells of 1.0 / 0.5 / 0.25 mm | exact volume | -0.4 / -0.3 / +0.3 % |
| Silhouette, 1.0 / 0.2 / 0.1 mm lines | 0.02 mm lines | -1.4 / -0.1 / 0.0 % |
| Axle loads | force and moment balance written out about another point | below 1e-9 N m |
| Value of thinning the rims by 0.1 mm | the block built again | within 3 % |
| Corner left by the cutter in a square groove | 2 r² (1 - pi/4) | -19 / -9 / -5 % at 0.25 / 0.125 / 0.0625 mm |
| Two versions of the block (`versions.py`): volume by region; time of all regions together | closed form; a full rerun | within 1.2 %; 0.003 ms of 9.5 |
| 0.05 mm of paint on the block's 232 cm² | area in closed form | within 0.1 % (1.4 g) |

**Limits.** Four wheels must be separate closed bodies. Bodies that overlap are counted twice; the cells report how much. An axle that turns with its wheels must be added by hand. `versions.py` pairs bodies by place, so a file that joins or splits bodies shows material removed here and added there.

**The rules** were read in the official PDF (World Finals 2026 Technical Regulations, 10 February 2026, published). The shapes of T4.2 and T7.9 exist only as figures and were read from them. Not measured, with the reason in `rules.NOT_MEASURED`: halo (T4.4), tether guides (T6), wheel supports (T7.12), wing sizes and clear air (T8.6, T8.7, T9.5, T9.6). 2027 and national rules were not found. A result is a measurement of a model, never "legal" or "illegal".

## Ideas, ranked

1. **Scales and mesh together.** Weighed parts give their densities, the whole car gives one more equation, the balance point on a knife edge another. Solve and show what is left over. *Why:* the balance is still assumed, and it finds glue, paint and forgotten parts. *Needs:* a 0.01 g scale. `--weighed` should then mean a whole wheel, not each body of it. *Effort* S.
2. ~~`lightest` for bodies with hairline seams~~ **Done.**
3. **Rear axle on video.** Film the rear wheels for the first 0.1 s with the opening two degrees low, where they lift at 6.5 N. The website's thrust would lift them, the paper's would not. *Risk:* the guides may hold the car down. *Effort* S.
4. **Wall-thickness map.** For each face the largest ball that fits inside, coloured below a limit. It shows where a lighter part would break. *Check:* spheres, plates, wedges. *Effort* S.
5. **Section areas and their kinks.** On this car the largest section is 13.9 cm² at 98 mm behind the front axle, and the steepest closing is at 189 mm, where the body ends round the cartridge. A cheap guide to where the air may let go, not a drag number. *Effort* S.
6. **Wheels out of a united mesh.** Many exports are one body and are refused today. *Effort* M.
7. **Wheel balance on a needle.** Vibration of a free-spinning wheel against its offset. *Risk:* the play of the bearing may be larger. *Effort* S.
8. **STEP files.** Plain text; a small reader could take names, units, positions and the plane and round faces: exact wheels, axles and chamber without facets. *Risk:* every CAD program writes different things. *Effort* M.
9. **Scan of the finished car.** Align a 3D scan to the CAD by the four wheels and report the real frontal area, warp and paint. *Needs:* a scanner good to 0.1 mm. *Effort* L.

## Not worth doing

* **Shaping the nose for the timing beam.** The beam is about 7 mm above the track (published, appendix i), and a car whose foremost point is at that height finishes earlier, but 1 mm is 0.05 ms.
* **Finer silhouettes.** Going from 0.1 to 0.02 mm lines changes nothing.
* **Exact union of overlapping bodies.** Complex and fragile; the cells already measure the overlap.
* **A CAD kernel in the core.** The reader, the repairs and the integrals are about 500 lines.
* **A lift or drag number from the shape alone.** Formulas for plates on a blunt car with wheels would look exact and be wrong.

## Sources

* STEM Racing Ltd, *Aramco STEM Racing World Finals 2026 Singapore - Technical Regulations*, 10 February 2026, and *Competition Regulations, Revision 1*, 3 June 2026 (C1.7, C9.10, C9.12), both linked from https://www.stemracing.com/resources, opened 26 December 2026. Appendix ii gives the model block (223 x 65 x 50 mm, 18.10-18.15 mm bore 52 mm deep, 6 x 6 mm slot), appendix vi the cartridge (65.0 +- 0.5 mm, 28.9-29.4 g full).
* Solid angle of a triangle: formula as given at https://en.wikipedia.org/wiki/Solid_angle, which cites Van Oosterom and Strackee (1983), doi:10.1109/TBME.1983.325207 (paper itself not opened).
* STEP file structure: https://en.wikipedia.org/wiki/ISO_10303-21.
* Volume integrals by the divergence theorem, polygon moments, grey-scale closing: textbook results, derived again here and checked in `tests/test_geometry.py`.
* The density of the official block was not found (the manufacturer's data sheet refused the request), so none is built in.
