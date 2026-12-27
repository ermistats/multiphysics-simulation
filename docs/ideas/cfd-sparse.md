# A wind tunnel with fine cells only at the surface

27 December 2026. Every number is marked published (with its source), computed (by this solver) or estimated. Nothing here was measured by us. "Old solver" is the one of [cfd.md](cfd.md).

## What was built

| File | Role |
|---|---|
| `cfd/sparse.metal` | Kernels for blocks of 8 × 8 × 8 cells: step, walls, seams, faces, statistics. Collision comes from `kernels.metal` |
| `cfd/sparse.py` | `SparseLattice` (blocks, seams, checkpoint) and `SparseTunnel` (a body in air, in metres) |
| `cfd/surface.py` | Where the triangles of the CAD cut the links between cells; pressure and friction on the surface |
| `cfd/sparse_checks.py` | The checks, the flights of the car and the files that the pictures are made from: `python -m sim4stem.cfd.sparse_checks ahmed 1`, `... car 0.25 --partly --start 1 --settle 3 --averaged 8 --tag second` |

- **Cells exist only where they are needed.** The finest grid is a shell round the surface. Each coarser grid wraps it with cells twice as large. Blocks inside the car do not exist.
- **Seams carry mass and momentum exactly,** beside the road and through a body's walls as well. Before every step, what is about to cross each coarse face of a seam is counted on both grids, from the populations themselves, and the coarse grid is given the difference.
- **Walls stand where the CAD is,** not at the nearest cell. The 13 bundles of lattice lines are drawn through the triangles, and each link knows how much of it lies in the air.
- **An edge thinner than a cell stays closed.** A link that is cut although both its ends are in air is a wall on both sides.
- **A gap thinner than a cell** is open where a cell's centre lies in it, and closed elsewhere. Air that nothing connects to the outside counts as solid.
- **Wheels** keep the shape they have and their skin slides along itself. The rim is round, so that is exact for it. The spokes keep their place, which is an approximation. **The outer discs stand still:** in the CAD file they touch the axles (within 0.01 mm) and are 0.5 mm away from the wheels. A body of a wheel that touches a fixed part and not the rolling one does not turn. Every flight before 27 December, 22:30, spun them, `second` included. Their friction is under 0.15 cm²; what their edge does to the pressure was flown at 1 mm: with still discs the car reads 19.18 ± 0.03 cm² instead of 19.42 ± 0.02, 1.2 % less, and its lift is 0.85 cm² smaller. The wheels themselves hardly change; the body and the rear wing feel it most. Between wheel and road the wedge is filled with cells at rest where it is lower than 0.25 mm or two cells, whichever is more.
- **No turbulence model.** The limiter of the collision takes out what the cells cannot hold. y+ is written out everywhere.
- **Statistics are added up on the GPU:** mean and products of velocity and pressure in every cell; pressure, its fluctuation and friction in every cell at a wall; force on every link that a wall cuts.
- **Friction** is the slope of the mean speed at the first cell plus what the gusts carry towards the wall (-u'v'). **Pressure** is what else the links feel. The sum is the links' own, exact force.

Speed (computed, Apple M4 Pro, one full box of 7 million cells, GPU to itself): 1075 million cell updates per second in 32-bit and 1890-1920 in 16-bit; the old solver's full box 1060 and 2020-2050. In real runs it was 600-700, because seams and wall cells take 40 % of the time. The car's second flight, with repaired seams, made 330.

**Where the time goes on the car** (1 mm, 1.4 million finest cells, 9 % of them at walls; each kernel clocked by itself): plain cells 34 %, cells at walls 25 %, filling the seams 23 %, counting and repaying what crosses them 16 %, the coarsest grid 2 %. A cell at a wall takes 12 ns against 1.5 ns for a plain one, and 7.5 of them go into fetching and storing its 27 numbers from scattered places.

- What was won on 27 December without changing a bit of any result: 1.08 times (median of 7 turns, 0.99 to 1.22, with another flight on the same GPU). Walls that stand still skip the terms for moving ones, a thin wall is known from the link and not looked up, and seams away from walls are filled by a kernel without wall code.
- Tried and not kept: stepping groups of 128 to 512 blocks together with their wall cells (no gain, or slower), and one kernel for both kinds of cells in blocks with walls (0.74 times the speed).
- 16-bit storage makes a full box 1.8 times faster, but the car only 1.0 times (median of 6 turns, 0.83 to 1.19). So on the car it costs precision and the balance for nothing.

## Checks

### Exact flows (computed against exact)

| Check | Result |
|---|---|
| Decaying vortex, one grid, 16 / 32 / 64 cells | error 2.38 / 0.59 / 0.15 %, nearly all from the start, whose stresses are missing |
| Its viscosity, read from the second half of the decay | -0.13 / -0.034 / -0.009 % |
| Small shear wave in thin air (viscosity 0.02), 8 / 16 / 32 cells long | viscosity off by -0.17 / -0.003 / +0.003 %: fourth order, as exact analysis of the collision gives. Until 27 December one coefficient was twice the right one, and it read +10.6 / +3.9 / +1.1 % |
| Decaying vortex with a finer box inside, 32 and 64 cells | outer grid 0.75 and 0.19 %, fine grid 0.70 and 0.15 %: second order. With the repayment switched off, the old seams' numbers (0.59 and 0.14, 0.50 and 0.13) |
| Finer grid shaped like an L or a ring, 64 cells | up to 0.21 % (L) and 0.19 % (ring) |
| Decaying vortex, one grid, 128 and 192 cells | 0.037 and 0.016 %, second order all the way. It once rose to 0.12 % at 192 cells: rounding pushed the air along, mended on 27 December |
| Channel 16 cells wide, wall at 6 places in a cell | velocity error 0.02 to 0.4 %; 1 to 2 % where the wall lies within 0.1 cell of a centre |
| Walls of a turned box against its planes | right to 0.0001 cell in the median, 0.001 for 99 % of the links |
| Friction map in channels 12 to 15 cells wide, shifted and tilted | 2 to 5 % low on average, up to 10 % low in single cells. The sum over the links is right to 0.6 % |
| Checkpoint | a resumed run gives the same forces and the same air to the last bit |
| Air shut in between tilted walls | leaks out at up to 0.2 % of the speed one cell from the wall. Not cured |

**The floor on the wall distance.** A wall closer than 0.1 cell to a cell's centre counts as 0.1 away, as in the old solver, because closer ones diverged beside spinning wheels. On the car this touches 10 % of the links at 1 mm cells and 13 % at 0.5 mm, and moves those walls by 0.04 and 0.06 cell on average.

### The seams (computed)

The old nested solver and the first version of this one interpolate the air's state across a seam. That is right in smooth air and wrong in a wake: the mean square of eddies smaller than a coarse cell pushes on the air, and that push was lost at the seam. The balance of the air's momentum between two sections of the tunnel showed it.

| Ahmed car, drag coefficient from the links / difference of the air's momentum from it (read before its account was mended, see below) | Interpolated seam | Repaired seam | One uniform grid |
|---|---:|---:|---:|
| 3 mm cells, two grids, seam 36 mm behind the base | 0.695 / -22 % | **0.669 ± 0.003 / -0.5 to -1.4 %** | 0.665 ± 0.003 / -1.4 to -1.9 % |
| 1.5 mm cells, three grids | 0.653 ± 0.005 / -25 % | 0.602 ± 0.004 / -2.3 to -3.3 % | |

- In a closed box of turbulence with a finer block in it, away from any wall, the mass now stays to 1 part in 10 million (before: gained 4 to 7 parts in 10 000).
- The price: the exact vortex stays second order, but its errors at 64 cells grow by a third round a box (0.19 and 0.15 % instead of 0.14 and 0.13 %) and to 0.21 % in the fine grid of an L.
- **Seams at the road and through walls** were counted only since the evening of 27 December (next section). Before, a seam on the road missed up to 5.4 % of the road's friction, and one through a body was not counted at all.
- Every run in 32-bit prints this balance and warns above 2 %. It also prints the wind ahead of the body at first and last, and the strongest tone in the drag. In 16-bit no balance is given: rounding still moves the air's momentum by up to 7 × 10⁻⁸ of itself in every step.
- **Finest cells on some walls only.** The seam then cuts across walls. On a sphere such grids read within 1.3 % of the uniform ones. A seam must keep away from turning parts and narrow gaps: one that ran through a front wheel blew up in two steps, and one across the cartridge's neck made jets of 4 times the wind. At a wall the filling may reach one cell beyond the air it knows. Where even that is impossible (0.5 % of the places on the car) the nearest cell's state is taken as it is.
- The old nested solver uses the same interpolation. Its numbers for the Ahmed car, the jet and the yaw in cfd.md can carry this fault. They were not rerun.

### Seams through walls (computed)

Three things were wrong where a seam meets a wall. Each was found by weighing a closed box: whatever momentum the air loses must be found on the walls.

- **The border.** The force on a wall was shared between the grids by eighths of cells, the air by whole coarse cells. In a storm over a road the two readings of the road's force differ by 8 to 10 %. Now both use the air's border.
- **The pressure on links that end in a wall.** They carry nothing across a seam. In still air under pressure their share would be missing, a different one on each grid, and the air would start to move. So each coarse cell at a seam adds that share with its own pressure, and the wall is charged with it. The charge is real: links on a flat wall read h/6 times the slope of the pressure along it, even in air at rest where nothing rubs (0.160 found after 3200 steps, 1/6 on paper).
- **Thin walls.** A cell that touches a wall thinner than a cell could not feed a seam, because the place that holds what it sent belongs to the cell on the other side. Its neighbours were extrapolated from the second row up. Now it keeps a copy, and every filled cell has its eight sources on its own side of the wall.

| Closed box, viscosity 0.0002, a seam through the middle | Missing before, of what the air loses | Now | One grid, no seam |
|---|---:|---:|---:|
| Road alone (viscosity 0.001) | 3.9 % | 0.00 % | 0.03 % |
| Ball | 17 % | 0.2 % | 0.3 % |
| Block standing on the road | 13 % | 0.6 % | 0.7 % |
| Plate 0.4 cells thick | 91 % | 0.02 % | 0.06 % |

| The plate in steady wind | Its drag, cell units | |
|---|---:|---|
| All of it in fine cells | 0.127 | the reference |
| Half of it, the old seam | 0.164 | 7 to 16 times the right load across it exactly at the seam (0.049, where the fine plate has 0.003 and the coarse one 0.007) |
| Half of it now | 0.129 | the load runs smoothly through |
| All of it in coarse cells | 0.147 | |

- **The price, in smooth flow.** Each wall face jumps by the staircase of its cells, so what is due at a wall is shared among the neighbouring cells of the seam. Flow through a round pipe that crosses two seams then has an error of 0.5 to 0.6 % in its speed at a radius of 9 cells and 0.2 % at 18, against 0.2 to 0.4 % and 0.04 to 0.09 % with seams that count nothing. It falls more slowly than with the square of the cell. In length of pipe that is 0.07 cells per seam.
- **The faults that were planted** in the new code (eight of them) are all noticed by the tests, and so is the one that no test saw before: third cumulants that are not rescaled at a seam.
- **A grid that ends inside a body.** The first flight of this on the car diverged after half a length. In narrow places beside the wheels a sheet of coarse cells was left between the seam and a wing's wall, next to fine cells that already step the same air. It was paid for all that crossed the seam, but nobody asked for its pressure, which ran away. Now clusters of cells that hold only solid count as present, and that air belongs to the fine grid alone. On pieces of the car at the same cells the density then stays within 0.12 for a whole length.
- **The car has flown with it:** 0.5 mm cells on wings, guides and edges, 1 mm elsewhere, 7 lengths, stable. It read 18.74 ± 0.05 cm² over the last 4 lengths. These cells are coarse, so that is a check of the solver and not a new drag. The balance read +0.5 to +3.9 % at four sections, 1.4 % on average, and missed the limit of 2 %.
- **The miss is in reading a section, not in the force.** The front wing with wheels and discs, with the car's own five grids, was put into a closed room, where nothing leaves and no section has to be read. There the walls take what the air loses within 0.07 %, with seams across the wing (-0.07 %), without (-0.05 %) and with rolling wheels (-0.07 %). In the open tunnel the first column of cells beside a finer grid reads 31 to 37 % off for this piece, with and without seams in the wing, and all columns further back agree with each other within 0.9 %. Runs now leave that first column out. By the four numbers of the car, the other three sections there read about +0.6 % on average.
- **A section is a small difference between two large flows.** The wind carries some 200 times the car's drag through the tunnel, so an error of 1 in 10 000 in that flow is 2 % of the drag. In the small rooms used for the pieces the sections read 2 to 5 % high for that reason. The 2 % limit is about as sharp as this check can be.

### Why the air's momentum disagreed with the links (computed)

Up to 27 December, 17:57, the links read 1 to 3 % above the air's momentum on every body, without any seam as well, and 6 % on the car. The three causes found were all in the account of the air:

- **Rounding pushed the air along.** The collision set the air's momentum anew instead of leaving it, and that sped the air up by 7 × 10⁻⁸ of itself in every step. The flow does not notice, but summed over a tunnel it hid 2 % of a sphere's drag. Now it is under 10⁻⁹.
- **What the air stores was guessed** from the wind ahead of the body. Now it is summed over all cells at the start and end of the average.
- **Cells that touch the road and a body** give to both, and their share of the road was in neither account. Now it is counted as the road's.

With all three mended, a sphere across three grids in a flow that is still starting closes to between 0.0 and +0.3 % at four sections. In a closed box with a block standing on the road, what the air loses is found on the block and the road within 0.3 %. A second reader of the code flew a plain rolling wheel: +0.7 to +2.1 % on one grid and -1.1 to +1.8 % on two with a seam, before that -4.5 %.

**Read the sections far behind the body.** 30 mm behind that wheel the air still reads up to 2.4 % high; further back it is within 1 %.

**The car closes too: between -1.6 and +0.5 % at four sections.** Shown at 1 mm with all three mended: the links read 19.41 ± 0.03 cm², the air 19.20. With the old collision and the rest mended it was between -3.8 and -0.7 %. The drag itself did not change: 19.43 ± 0.02 before, 19.41 ± 0.03 after.

**Suspected, not settled:** the force on the links of a rolling wall holds some momentum of the small mass that the wall takes up. On one plain wheel that is +0.06 cm² at 1.5 mm, -0.07 at 1 mm and +0.02 at 0.5 mm with its patch (computed by the second reader). It has no steady sign. At the car's cells it would be about +0.08 cm² for four wheels, 0.5 % of the drag.

**Every other balance in this document was read before these three were mended,** except where it says otherwise.

### A round cylinder with flat ends along the wind (computed, 32-bit)

The acceptance test: no floor, no support, every edge sharp. Measured with a model held by magnets at Re 1.0 × 10⁵ and 1.3 × 10⁵ (Fluids 10(2), 42, MDPI 2025): 1.07 and 0.76 for lengths of 1 and 2 diameters, extrapolated to no blockage; 1.13 and 0.79 at 2.2 %. Here Re 10⁵ and 0.46 % blockage, where a straight line between those gives 1.083 and 0.766.

| Length | 48 cells across | 96 cells | Measured, at 0.46 % |
|---:|---:|---:|---:|
| 1 | 1.084 ± 0.006 | 1.085 ± 0.007 | 1.083 |
| 2 | 0.785 ± 0.002 | 0.808 ± 0.002 | 0.766 |

Balance, before its account was mended: -1.6 to -2.5 % at length 1, -2.5 to -3.4 % at length 2. The tunnel of that experiment had less than 0.06 % turbulence (same source), so its air was as quiet as here. **Length 1 is right within its error. Length 2 is 2.4 % high at 48 cells and 5.4 % high at 96,** so it does not converge to the measured value. There the layer comes back to the side, and the drag hangs on where.

### Friction: a flat plate without thickness at Re 50 000 (32-bit)

Expected: 1.328 / √Re per side (Blasius), and 3.5 % more with the trailing edge's term 2.67 / Re^(7/8) (quoted from arXiv:2308.05272 as Melnik & Chow's result; seen in a search result, the paper itself could not be opened). McLachlan's abstract (osti.gov/biblio/6144625, computed up to Re 4000) says that this term holds only about half of the true excess. So the target is between about 1.035 and 1.06 (the upper end is estimated).

| Drag over Blasius | 250 cells | 500 cells | 1000 cells |
|---|---:|---:|---:|
| On a cell face | 1.130 | 1.075 | 1.060 (before a fault was mended that moved the others by 0.004 at most) |
| 0.3 cell off | 1.157 | 1.087 | |
| 0.5 cell off | 1.128 | | |
| Tilted by 3° together with the wind | 1.056 | 1.056 | |
| Tilted by 5° | 1.072 | | |

- **The same plate reads anywhere in a 10 % band at 250 cells and a 3 % band at 500.** At mid-plate the layer is then 4 and 8 cells thick.
- **Friction is good to about 5 % where the layer is 4 to 8 cells thick, and worse where it is thinner.** The thickness of the layer on the car, in cells, decides which one applies; it is printed with every run.
- **Sharp edges read too high.** The first 2 % of the plate read 2.45, 1.51 and 1.18 times Blasius at 250, 500 and 1000 cells.
- The tunnel's size does not matter (three times higher or longer ahead: 0.3 %).
- 16-bit storage adds 1.5 % at 250 cells.
- **The seams add drag here.** Where the plate's thin wake crosses into coarser cells the air gains mass, 0.5 % of U times the chord. With fine cells along the wake the plate reads 1.091 instead of 1.131. A coarse cell takes the value in the middle of its fine ones; taking their mean kept the mass but made the exact vortex ten times worse, so it was not kept. The repaired seams came later; the plate has not been repeated with them.
- Not found: why the tilted plates read less between 10 and 60 % of the length.

### Spheres (16-bit; 0.3 % blockage)

| Re | Published | 48 cells across | 96 cells |
|---:|---:|---:|---:|
| 100 | 1.084-1.10 | 1.109 (32-bit; 1.117 with 24) | |
| 1000 | 0.471-0.478 | 0.475 ± 0.003 | 0.477 ± 0.003 |
| 10 000 | 0.39-0.41 | 0.407 ± 0.001 | 0.408 ± 0.004 |

In 32-bit with 48 cells, Re 1000 gives 0.471 ± 0.001. All of these were flown with the old seams and have not been repeated.

The wake at Re 1000 needs about 60 diameters of air to settle: averages that began after 25 read 0.485 to 0.499. Sources as in cfd.md.

### The Ahmed car, 261 mm

The body most like our car that has published measurements: a box with a rounded front on four legs, as long as our car, in a wind of 13.6 m/s (our flights: 20 m/s).

| | Drag coefficient | Reversed flow, heights |
|---|---:|---:|
| First laboratory (published, arXiv:2504.01231) | 0.412 ± 0.002 | 1.36 |
| Second laboratory, the same body ([published 2024](https://www.cambridge.org/core/product/9A856F803DF6B903CDC98B3485C62B0B/core-reader)) | 0.375 | 1.49 |
| 3 mm cells (computed, repaired seams) | 0.669 ± 0.003 | |
| 1.5 mm | 0.602 ± 0.004 | |
| 1 mm (16-bit, 9 lengths averaged) | 0.520 ± 0.002 | 1.36 |
| 1 mm (32-bit, 8 lengths) | 0.509 ± 0.001 | |
| **0.5 mm** (16-bit, 8 lengths, 12.3 million cells) | **0.490 ± 0.004** | 1.40 |

**The solver reads 19 % above one laboratory and 31 % above the other,** at the cells and the length of our car. The two laboratories differ from each other by 10 %.

- **What falls with the cells is the front.** From 1 to 0.5 mm the pressure on the rounded nose goes from 0.174 to 0.133. Legs (0.092 and 0.091) stay, the base rises a little (0.213 to 0.221), friction rises from 0.034 to 0.047. The layer that lets go behind the rounding comes back to the roof at 57 mm instead of 75.
- **It does not look finished, and finer cells alone may not be enough.** If each halving of the cell halves the last step, the drag ends near 0.46, if it quarters it, near 0.48 (a guess at a trend from two flights, not a result).
- **How the excess is split between nose and base is not known.** It depends on where the pressure is counted from: the base reads 0.174 from the pressure beside the body, 0.221 from the resting air and 0.271 from the inlet, against 0.185 and 0.189 published, and neither paper says where its zero is. The total does not depend on it, nor do changes between flights.
- **What is not known about the measurements:** the radius of the nose (ours is that of the classical body, 25 mm), where the legs stand, whether their drag was taken off (the balance holds the body through them, so probably not), and how quiet the air was (under 1 % and under 0.5 % of turbulence; ours has none).
- **The account closes on this body:** at 1 mm in 32-bit the air's momentum gives 0.505 and the links 0.509, between -1.2 and -0.3 % at four sections. So the excess is no error of the force. The 16-bit flight read 0.011 more; the one at 0.5 mm has no 32-bit twin yet.
- Its left and right sides read the same drag on the rounded edge to 0.0001. A flight with finer cells on one side only can therefore tell very small differences.

**What it means for the 16.5 cm² of our car.**

- It may be concluded that this solver, at these cells, can read a body of this kind a fifth to a third too high, and that the reason is probably air that lets go behind a rounded front and comes back too late. Our car has such places. Its drag also still falls with the cells. So 16.5 is more likely too high than too low (a judgement).
- It may **not** be concluded that 16.5 is 19 to 31 % too high, and it must not be divided by 1.19 or 1.31. More than half of the car's drag is on its wheels, their discs and the patches under them (9.9 of 16.5 cm²), and nothing here tests a wheel. On the flat-faced cylinder, whose edges are sharp, the same solver reads 0 and 5 % high.
- A comparison of two shapes is safer than the drag itself, but not where the change is on a rounded front.

### A round nose, and how quiet the air is

A plate with a half-round nose at Re 3450 on its thickness (32-bit). The layer lets go where the nose meets the flat, turns turbulent and comes back. Published, all as quoted in section 4.1 of arXiv:1809.00866: friction turns forward again at 2.75 thicknesses in the measurement (less than 0.2 % turbulence), 2.69, 2.59 and 3.00 computed, and **3.90 computed in perfectly quiet air**. It is not certain from which point they count.

| Friction turns forward at, thicknesses behind the leading edge (from the end of the nose) | 20 cells | 40 cells |
|---|---:|---:|
| Quiet air, sound kept in the tunnel | 2.99 (2.49) | 2.76 (2.26) |
| Quiet air, sound swallowed at the faces | 3.84 (3.34) | 3.36 (2.86) |
| 0.2 % turbulence, sound swallowed | 3.46 (2.96) | 2.81 (2.31) |

- **Turbulence of 0.2 % shortens the bubble by 0.4 to 0.55 thicknesses here.** The direction is the published one. The quiet value is not reproduced at 40 cells: 3.36 against 3.90.
- **The tunnel used to keep sound.** Plane waves ran between the slip walls and the inlet with pressure swings of 0.095 of the dynamic pressure and shook the layer. In the runs of this table a strip along the faces swallowed them and left 0.004; it pulled the air back to the undisturbed wind. It is no longer used: it holds on to the state of the start, and on the Ahmed car it slowed the wind by 0.4 %. Now the inlet gives way to arriving sound instead (a tenth of the hard inlet's sound is left after 1000 steps, and the wind holds to 0.003 %). The car's early run had 0.004 without any strip, and its drag swings by only 0.3 around 16.65 cm².
- These runs had the old seams. They have not been repeated.
- On the Ahmed car at 1 mm, 0.2 % of turbulence moved the drag by -0.007 ± 0.007 (old seams): not the reason for its gap.
- **Gusts** are made in a slab ahead of the body: 128 waves of all directions, half to twice a stated length, that move with the air. Asked for 0.2 %, 0.18 % leaves the slab and 0.16 % is left 2.8 thicknesses further on, even in all three directions. They need 32-bit storage: 16 bits round 40 % of the push away.

### Friction where the layer is turbulent (computed)

On flat walls of the car that lie along the cells the links are exact. At 1 mm cells they feel 0.0042 and 0.0044 there. The slope of the mean speed gives 0.0014 and 0.0012, slope and gusts together 0.0034 and 0.0036. So the friction map reads about 80 % there, and at 1 mm the slope alone read a third. On edges thinner than a cell the links take pressure for friction: 0.024 to 0.035 on a front wing plate in steady air, where the slope gives 0.002. That is why friction is read at the cell and not from the links.

### Under a rolling wheel (computed; one plain wheel, 28.5 × 15 mm, 20 m/s)

| Wedge closed below | 0.5 mm cells | 0.25 mm cells |
|---|---:|---:|
| 1 cell | 1.265 ± 0.016 | 1.150 ± 0.019 |
| 2 cells (used) | 1.105 ± 0.012 | 1.052 ± 0.015 |
| 3 cells | 1.061 ± 0.011 | 1.074 ± 0.005 |
| 4 cells | 1.069 ± 0.007 | 1.065 ± 0.009 |

Where the wedge is one cell high the pressure jumps to 12 times the wind's, between two walls that both drive the air in. From two cells on it stays under 2.6. The size of the patch then moves the drag by ± 3 % and the lift between 0.72 and 0.79. The old solver has a milder form of the fault: on the car its links within 1 mm of the road hold 1.6 of 22.3 cm².

## The car

All computed, at 20 m/s, moving road, rolling wheels, quiet air, 32-bit.

**CdA 16.54 cm²** (second flight): 0.25 mm cells on the wings, the guides and the sharp edges of body, halo and helmet, 0.5 mm elsewhere, repaired seams, 19.1 million cells, 3 lengths to settle from a 1 mm start, 8 averaged, 79 minutes of GPU. ± 0.03 is the time average alone (halves 16.54 and 16.55). Over 23.4 cm² of frontal area that is a coefficient of 0.71.

| Drag area, cm² | Pressure | Friction | All | First flight (0.5 mm, old seams) | Lift, second flight (+ is up) |
|---|---:|---:|---:|---:|---:|
| Main body with its cartridge | 1.01 | 0.70 | 1.71 | 1.55 | +4.0 |
| Front wing | 1.58 | 0.22 | 1.80 | 2.09 | +1.8 |
| Rear wing | 0.24 | 0.09 | 0.33 | 0.79 | -1.5 |
| Halo and helmet | 0.79 | 0.07 | 0.86 | 0.89 | +1.7 |
| Front wheels with caps | 3.70 | 0.07 | 3.77 | 3.66 | +2.7 |
| Rear wheels with caps | 5.16 | 0.08 | 5.25 | 4.87 | +3.3 |
| Fixed parts inside the wheels | 1.03 | 0.09 | 1.12 | 1.10 | -2.1 |
| Line guides | 0.84 | 0.01 | 0.85 | 0.84 | -0.1 |
| Contact patches | 0.86 | 0.00 | 0.86 | 0.85 | +0.1 |
| **All** | 15.21 | 1.34 | **16.54** | 16.65 | +9.9 |

- **How good is it?** On bodies with a measurement the solver reads: a flat-faced cylinder of length 1, right within 0.2 %; of length 2, where the layer comes back to the side, 5.4 % high. The car has places of both kinds. No car has been compared with a measurement.
- **In doubt: the wings, the guides, the sharp edges and the lift of this flight.** Its 0.25 mm cells ended in the middle of thin walls, and there the solver put a false pressure on them (Seams through walls, above). How much that is worth on the car is not known. The odd changes against the first flight, such as the rear wing's lift from 0.0 to -1.5 cm², may be this fault. The first flight had no seam near a wall of the car, and a flight with 0.25 mm on the whole surface has none either. Until that one is in, take these parts as unknown, not as measured by the solver.
- **16.54 is the best number, not a converged one.** The drag still falls with the cells:

  | Cells | CdA, cm² | Seams, account of the air |
  |---|---:|---|
  | 1 mm | 19.41 ± 0.03 | repaired, mended |
  | 0.5 mm | 16.65 ± 0.02 | old seams |
  | 0.25 mm on part of the surface, 0.5 mm elsewhere | 16.54 ± 0.03 | repaired; flown before the account was mended |

  From 1 mm to the last one the front wing loses 1.4 cm², wheels, caps and patches 0.8, guides and rear wing 0.3 each. The small step between the last two is large changes that cancel: the wings lost 0.76 cm², the wheels and the body gained 0.65.
- **The air's momentum gave 15.58 cm² in that flight, 6 % less than the links.** It was flown before the three causes were mended. With them mended the car closes within 2 % at 1 mm (above). So most of the gap, about 0.9 of the 0.97 cm² (estimated), lies in the account of the air. The rest is open: this grid has seams that cut across walls, which were neither counted nor filled rightly then.
- The pressure map adds up to 12.8 cm², the links feel 14.3. The missing 1.6 cm² sit on edges that the map does not resolve. The parts' numbers come from the links. `along_<tag>.npz` holds the drag built up along the car from the links.
- Friction is 8 % of the drag. Half of it arises where the layer is under 1.8 cells thick, so it is not resolved.
- **Thin layers that have left the wall break up too slowly, and that is a likely reason why the drag still falls with the cells.** A laminar layer has about 1/3.8 of its printed thickness to its half-thickness when it leaves the wall. At 1, 0.5 and 0.25 cells to it, its waves grow at about 0.9, 0.65 and 0.3 of the right rate (computed by two readers, waves in two dimensions; where the layer lies within a cell moves this by up to 8 % at one cell and a third at a quarter). By the formula for a flat plate, after 10 mm of wall that is 0.3 at 0.5 mm cells, 0.65 at 0.25 mm and 0.9 at 0.125 mm. A layer that breaks up late comes back to the wall late. That the front wing sheds such layers is assumed, and what it does to the drag is not known until a patch with finer cells is flown. The long cylinder does not fit simply: it reads higher, not lower, with finer cells. y+ says nothing about this.
- The guides' 0.85 cm² on 0.80 cm² of shadow is a coefficient of about 1, plausible for thin rings; for their streamlined stands (5 to 6 cells of 0.5 mm thick, 10 to 12 of 0.25 mm) less was expected.

**Lift is not validated, and in doubt for the reason above.** Before that fault was known, the judgement was: trust its sign, and its size to about a third (a judgement: the car gave 10.5 and 9.9 cm² in two flights while the rear wing alone went from 0.0 to -1.5, and on the Ahmed car thicker grids moved lift by 14 %).

- Most of it is a weak suction over the 101 cm² of the body's top, and suction over the wheels.
- **The wedges under the wheels hide 6.5 cm² of tread,** counted as at the outlet's pressure. With the mean of the pressures just before and behind them (-0.30 in front, -0.16 at the rear) the lift would be 1.4 cm² lower, 0.85 of it at the front. That is a guess, not a correction.
- The body's floor 3 mm above the road gives only -0.4 cm². The 1.55 mm clearance belongs to the fixed parts inside the wheels.
- **The axle loads that a run prints (front -10.0, rear +0.1 cm² as downforce) hold the drag at the road,** as on a car driven at a steady speed. In a race inertia holds it near the centre of mass. The drag acts 17 mm above the road (from the map), so most of that leverage then vanishes: front -6.8, rear -2.1 cm² if it is held at 20 mm (height assumed; the map has 8.9 of the 9.9 cm²).

### What would tell next

**Checks that were planned and not made:** the thin wing SD7003 at 8° (its shape and tunnel are written in `sparse_checks.py`, `wing`, and were never flown), the Ahmed car at 1 and 0.5 mm with repaired seams, the long cylinder with finer cells or turbulence, and the sphere and plate series with repaired seams.

Flights at 10, 15 and 25 m/s, a full series of cells and an extrapolation were planned and not flown. The flight that would show how far 16.54 still is from its end is 0.25 mm on all of the surface. Both lines are estimates, scaled from the grids at 2, 1 and 0.5 mm and from the 330 million updates a second of the second flight, for 3 lengths to settle and 8 averaged:

| Flight | Cells | Memory of the GPU | Time of the GPU |
|---|---:|---:|---:|
| 0.25 mm on the whole surface, 0.5 mm in the wake | about 31 million | about 9 GB | about 2 h 40 min |
| 0.25 mm on the whole surface and in the wake | about 60 million | about 15 GB, too much for this Mac beside anything else | about 5 hours |

```
python -m sim4stem.cfd.sparse_checks car 0.25 --wake 0.5 --start 1 --settle 3 --averaged 8 --tag third
python -m sim4stem.cfd.sparse_checks car 0.25 --start 1 --settle 3 --averaged 8 --tag third
```

## Retracted

Numbers that were reported on the way and do not stand.

| Number | Why it is wrong |
|---|---|
| Plate, 0.3 cell off a face, 250 cells: 1.171 times Blasius | Two cells on either side of a wall thinner than a cell shared one storage place, and one could read what the other had just written. Without the fault: 1.157 |
| Plate, 0.3 cell off a face, 500 cells: 1.097 | The same. Without the fault: 1.087 |
| Plate: friction at 80 % of the length 1.68 times Blasius | The long sums included the impulsive start |
| "The plate's excess drag is explained by its sharp ends" | Only in part. Some of it is made by the seams that its thin wake crosses |
| Car, first flight at 0.5 mm: 18.6 cm² | 3.7 cm² of it were on the contact patches, most of that a pressure spike in the one-cell wedge under the wheels |
| Friction maps of the car before 27 December, 12:44 | They held only the slope of the mean speed and read 4 to 12 times too low at 1 mm |
| "At 0.5 mm the car's pressure map and its links agree (13.7 cm²)" | Chance: the spike under the wheels filled the gap. Without it they differ by 1.8 cm² |
| Ahmed car: 0.524 (1 mm) and 0.518 (0.5 mm), and "26 % too high" | Flown in trapped sound and with seams that push the wake |
| Ahmed car: 0.577 and 0.571 at 1 mm | The strip that swallowed sound also slowed the wind |
| Ahmed car: 0.526 at 1 mm with the yielding inlet | Seams that push the wake: the air's momentum was 16 % off |
| "The seams are worth less than 1 % on a blunt body" | The test did not move the seam in the wake |
| Fluctuations (`rms`) in the early files, "0.16 % in quiet air" | Fluctuation was invented wherever the mean flow has a slope |
| Round nose, first runs: bubble of 2.49 in "quiet" air | The air was full of sound |
| "The links read 1 to 3 % above the air, and 6 % on the car", with the leak of slanted walls as a suspect | Three faults in the account of the air: rounding, what the air stores, and cells that touch the road and a body |
| Channel at 45°: 5.6 % of the friction is pressure | The normals of the walls were kept in too few bits |
