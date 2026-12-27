# The first 3D wind tunnel

27 December 2026. **This solver has been replaced.** The drag and the pictures of our car now come from the one in [cfd-sparse.md](cfd-sparse.md). This page keeps what is still true and useful: how the first one works, what it was checked against, and why it was not good enough. Every number is computed by it unless marked published or assumed. Nothing here was measured by us.

## What it is

A lattice Boltzmann solver on the Mac's GPU (`src/sim4stem/cfd/`). Air is a grid of cells. In each cell 27 numbers say how much of it moves in which direction; at each step they collide and move on.

| File | Role |
|---|---|
| `kernels.metal` | The collision, walls, inlet, outlet and seams. The new solver uses the same collision |
| `lattice.py` | One grid: walls that move or spin, forces and moments |
| `nested.py` | Grids inside grids, each with half the cell and half the time step |
| `tunnel.py` | `WindTunnel`: a mask of solid cells in, drag, lift, side force and moments out, part by part |
| `yaw.py`, `jet.py` | The air on a car that points off its path, and the drag that the cartridge's jet adds |
| `shapes.py`, `validation.py` | Simple test bodies, and every check below |

```bash
.venv/bin/python -m sim4stem.cfd.validation analytic
```

Other names: `sphere`, `cube`, `ahmed`, `wheel`, `seams`, `nested-sphere`, `nested-ahmed`, `yaw`, `plate`, `base-jet`, `blowing` and more; without a name it lists them. They need a Mac's GPU, from half a minute to half an hour.

**Still in use for:** the page in the browser (`web/`), which runs the same scheme on one grid; yaw and jet; and as a check on the new solver.

## Why it was replaced

1. **Its walls are steps of cells.** At 1 mm the cells miss a quarter of a wheel's frontal area on our car, because the rim is thinner than a cell. The new solver puts each wall where the CAD file has it.
2. **It cannot afford fine cells.** They fill whole boxes, not only the surface. On a car-like body with a round nose (the Ahmed car, below) the drag was still 19 % too high at 0.5 mm and still falling.
3. **Its seams push on turbulent air.** Where fine and coarse cells meet, eddies smaller than a coarse cell are lost, and the air behind the body feels a push that is not there. The new solver's checks found this. The nested numbers for the Ahmed car, yaw and jet below may carry it; they were not run again.

Our car read 22.3 cm² in it at 1 mm cells. The new solver gives 16.54 cm².

## How the grids join

Two layers of inner cells are filled from the outer grid and one ring of outer cells from the inner grid, once per outer step, by the quadratic interpolation of Kutscher, Geier & Krafczyk (published, equations 79 to 103). One change was needed: they restart the third-order part of the flow from zero at the seam, which made a thin channel run 2 to 4 % too fast. Here it is carried across, and the error is 0.1 %.

## Checks

### Exact flows

| Check | Result |
|---|---|
| Decaying vortex, channel, spinning cylinder on one grid | second order, or within 2.4 % |
| Decaying vortex across 3 grids, 32 and 64 cells | second order in every grid |
| Channel with a seam along or across the flow, 8 / 16 / 32 cells | 0.37 / 0.09 / 0.05 % and 0.53 / 0.11 / 0.01 % |
| Sound pulse through a finer slab | 0.13 % comes back |
| Mass in a closed turbulent box with a seam | drifts by 0.04 % in ten turnovers; without a seam 10⁻⁹ |

### Bodies with a published drag

The ± is the error of the time average only. Re is the Reynolds number: speed times size over the air's viscosity.

| Drag coefficient | Published | One grid | Nested, finest |
|---|---:|---:|---:|
| Sphere, Re 100 | 1.084-1.10 | 1.131 | **1.099** |
| Sphere, Re 300 | 0.655-0.683 | 0.664 | 0.679 ± 0.003 |
| Sphere, Re 1000 | 0.471-0.478 | 0.514 ± 0.012 | **0.476 ± 0.007** |
| Sphere, Re 10 000 | 0.39-0.41 | 0.431 | **0.406 ± 0.001** |
| Cube, Re 10 000 | 1.05 | 1.055 / 1.023 (16 / 24 cells across) | 1.038 ± 0.019 |
| Ahmed car, 261 mm, 13.6 m/s | 0.412 ± 0.002 | 0.689 (3.5 mm cells) | 0.611 (2 mm), 0.547 (1 mm), **0.491 ± 0.005** (0.5 mm) |
| Hollow base on it: change of drag | -9.5 % | -1.5 ± 0.7 % | **-9.0 ± 1.5 %** (1 mm) |
| Rolling against still wheel | about -20 % (high Re) | +12 % | +9 ± 2.5 % (Re 37 000) |

- **Spheres and cubes are right to 3 %** with fine cells and a wide tunnel. A narrow tunnel (1.6 % blocked) added 3 %.
- **The Ahmed car is not.** The error sits on its round nose: the air lets go there and comes back too late, because its layer is a few tenths of a millimetre thick. The published paper does not say the nose's radius or whether the legs were taken off, so its value is itself uncertain by up to 20 % (assumed).
- **Changes of shape can be right when the drag is not.** The hollow base came out right at 1 mm.
- **The rolling wheel is open.** At high Reynolds number the sign is wrong. At our cars' number no published test was found.

### A body that points off its path

Fan, Parezanović & Cadot (2022, published) measured a square-backed body of 560 × 180 × 200 mm at 16 m/s. At 5 degrees:

| | Published | 4 mm cells | 2 mm cells |
|---|---:|---:|---:|
| Side force coefficient | 0.43 | 0.424 ± 0.004 | 0.448 ± 0.007 |
| Gain of drag against 0 degrees | +0.041 | +0.027 | +0.023 |

The side force agrees within 5 %; the extra drag is about half of what it should be. For the turning moment no published case was found that can be built here.

In the tunnel the air and the road are turned, not the car, so the car keeps the same cells at every angle. The air also resists the turning of a car that swings. The tunnel cannot turn the air, so the car is bent into a parabola, which gives every station the angle it has in the turn.

### A jet out of the back

| | Published | Computed |
|---|---:|---:|
| Round plate, 69.5 times the nozzle's area, jet into still air: pull on the plate over thrust | 0.009 for a clean jet, 0.004 to 0.033 in all | 0.008 and 0.009 (8 cells across the nozzle), 0.007 (12) |
| Cylinder with a flat base, base drag without a jet | 0.16-0.17 | 0.169 |
| The same, subsonic jet with T = 7.2 qS / 17.9 qS | 0.63 / 0.90 | 0.375 / 0.448 |
| The same, choked jet with T = 17.9 qS | 0.33-0.35 | cannot be run |
| Ahmed car blowing slowly out of a tenth of its base: base drag | -12 % | -8 % (2 mm), **-14 %** (1 mm) |

Slow blowing comes out right. With a fast jet the sign is right and the size is not: the solver finds about 40 % of the measured gain. The published data also say that a choked jet, like the cartridge's, adds only a third of what a slower one adds at the same push. So the drag of the jet rests on those measurements and not on this solver.

**The runs of a car in yaw and with a jet used a car that is no longer used. Their numbers are gone from this page.** New runs on our car are in [air-forces.md](air-forces.md).

## Speed

On an Apple M4 Pro one full grid runs 1070-1110 million cell updates a second in 32-bit storage and 1910-1980 in 16-bit, with 110 and 56 bytes per cell. 16-bit storage moves drag by about 1 %, so compare only runs with the same storage.

## If you use it

- Compare shapes at 1 mm cells or finer, with the same grids and storage. Quote no difference under 3 %.
- Do not quote its drag as true. Lift and pitching moment were not checked.
- Do not repair it with one factor. At 0.5 to 1 mm it is 1 to 3 % off on a cube and 19 to 33 % on a round nose.

## Is the paper's 40.4 cm² right?

That is the drag area of the paper's car A. Its shape is not here, so no wind tunnel of ours can answer. On our car's frontal area of 23.4 cm² it would be a drag coefficient of 1.7; a cube has 1.05 (published), and our car 0.71 in the new solver. So the calculation behind it should be checked first: half or full car, units, reference speed, frontal area.

## Mistakes worth remembering

- **Thin walls fall between cells.** An early run lost most of the wheels, and its low drag looked like good news. The tunnel now warns when a wheel loses more than a fifth of its frontal area.
- **A road that moved with the air blew up.** The usual formula for a moving wall depends on who is looking. The wall now reflects in its own frame.
- **Rolling wheels pumped air under themselves.** In the last thin wedge between wheel and road the pressure reached 20 times that of the wind. The contact patch is now closed. The problem is also a real one: a perfect cylinder rolling in contact has infinite drag in theory (published).
- **Walls almost on a cell's centre blew up beside a spinning wheel.** They now count as 0.1 cell away.
- **A symmetric car was not symmetric in cells.** Faces exactly on cell centres went to one side. It showed as a turning moment at zero yaw.
- **Drag moves with the lattice speed on coarse cells,** and at a low lattice speed the outlet lifts the pressure everywhere. A run with a jet needs its own run without one, at the same speed.
- **Averages began too early.** Three short runs of one case read 2.9, 3.0 and 3.7 where a long one gave 3.45.
- **Wall formulas were tried and left out.** They lowered the drag on coarse cells and did not cure the nose.

## Not worth doing

- **Drag that changes with speed.** If the drag area followed v^-0.1 or v^-0.2, our car would change by 0.7 or 1.4 ms.
- **Tuning a turbulence constant.** 0 and 0.1 differ by about 3 % on the sphere and the cube.
- **More digits.** Storage is worth 1 %, the cells tens of per cent.

Worth knowing instead: a head wind of 0.3 m/s in the hall costs our car 3 ms, and the same tail wind gains 3.

## Sources

Opened and read for the number given:
- Sphere, Re 100-300: table 5 of arXiv:1604.01814 (its own values and those of six other studies). Re 1000, 3700 and 5000: tables 6 and 7 of arXiv:2612.00777.
- Sphere at Re 10 000 (equations K.1 and K.9, evaluated here: 0.405 and 0.394), walls and outlet: Geier, Schönherr, Pasquali & Krafczyk, *Comput. Math. Appl.* 70 (2015) 507-547, doi:10.1016/j.camwa.2015.05.001. The limiter: Geier, Pasquali & Schönherr, part II, *J. Comput. Phys.* (2017), doi:10.1016/j.jcp.2017.07.004.
- Cube: figure in MIT OpenCourseWare 16.01, `f10drag_sp.pdf`, "Drag coefficient of various 3-dimensional bodies", Re 10⁴-10⁶. Some of its values were taken on a tunnel floor.
- Ahmed body at 261 mm, and slow blowing out of its base: arXiv:2504.01231, tables 1 and 3.
- Hollow base: Lucas et al., *J. Fluid Mech.* (2017), abstract, Cambridge product 6A95D1EFD6CD876C850A6E22C0846D7C.
- Storage in place: Lehmann, *Computation* 10 (2022) 92, doi:10.3390/computation10060092. Half precision: Lehmann et al., arXiv:2112.08926.
- Seams: Kutscher, Geier & Krafczyk, "Multiscale simulation of turbulent flow interacting with porous media", *Computers & Fluids* (2018), author copy at tu-braunschweig.de (SFB 880). The same scheme: Qi, Klimach & Roller, arXiv:1601.06984.
- Relaxation rates: read in the open lbmpy code (commit 9645d493, file `fourth_order_correction.py`), which cites Geier, Pasquali & Schönherr (2017), part I, doi:10.1016/j.jcp.2017.05.040. That paper is not open and was not read.
- Rolling against still wheel: abstracts of Diasinos, Barber & Doig, *J. Wind Eng. Ind. Aerodyn.* 146 (2015) 90-101 (digitalcommons.calpoly.edu/aero_fac/151) and of SAE 2019-01-0647.
- Square back in yaw: figure 13 of Fan, Parezanović & Cadot, *J. Fluid Mech.* 942 (2022) A22, doi:10.1017/jfm.2022.382. Values read off its colour scale, good to about ±0.02 in side force.
- Jet out of a flat base: A. H. Craven, College of Aeronautics Note 60 (1957), figures 4a and 7, and Report 129 (1960), figures 3 and 5, both at repository.tudelft.nl.
- Pull of a jet on the plate it leaves: figures 5, 6 and 8 of Margason, NASA TM 100032 (1987), which shows the data of Gentry & Margason (1966) and of Kuhlman et al.
- Drag of a cylinder rolling in true contact: Terrington, Thompson & Hourigan, *J. Fluid Mech.* 1010 (2025) A15, doi:10.1017/jfm.2025.329.
