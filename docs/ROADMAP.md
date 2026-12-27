# What to do next

27 December 2026. One plan from the specialist reports in `docs/ideas/`, the independent review and the coupled model. All times are for our car (`models/car.py`) with the paper's model unless stated: 1.040 s, at the 51.0 g and with the 1.5 g wheels that its owner weighed. Sizes: S, M, L.

## Where we stopped, and how to go on

Paused on 27 December 2026. Everything that is finished is on `main`, and the tests pass. Nothing runs in the background. Run these from the repository, one at a time, with nothing else heavy open: the Mac has one graphics chip and 24 GB of memory.

| Next | Command | Takes |
|---|---|---|
| **1. Take 3 grams out of the car.** It weighs 51.0 g and may weigh 48.0 | `.venv/bin/python -m sim4stem lightest` | worth 28 ms, more than anything below. Pockets from below give 2.8 g, the rear wing the rest ([geometry.md](ideas/geometry.md)). First weigh the bare body: the answer hangs on its density, assumed at 0.16 g/cm³. Strength is not checked |
| 2. The car with 0.25 mm cells on its whole surface: is 16.5 cm² the end? | `.venv/bin/python -m sim4stem.cfd.sparse_checks car 0.25 --wake 0.5 --start 1 --settle 3 --averaged 8 --tag third` | about 2 h 40 min, 9 GB (estimated) |
| 3. The shape search goes on where it stopped | `.venv/bin/python -m sim4stem search --try side_tail=-10 --try side_width=4 --try tail_length=5 --try back_height=-5 --shapes 40 --repeats 3 --prove 2` | about 3.5 hours; ctrl-C stops it, the same command goes on |
| 4. The car-like body with the repaired joins (published drag coefficient 0.412) | `.venv/bin/python -m sim4stem.cfd.sparse_checks ahmed 1` | not measured |
| 5. The pictures again from a new flight | `.venv/bin/python -m sim4stem.figures.blender --data out/NAME --tag third` | about a minute a picture |

## The question that decides everything: how much drag does the car have?

| Where | Drag area, cm² | Our car would need | How far to trust it |
|---|---:|---:|---|
| **Our fine wind tunnel** | 16.5 | 1.040 s | 0.25 mm cells on the wings, the guides and the sharp edges, 0.5 mm on the rest, walls from the CAD file, quiet air, 23.4 cm² of frontal area. **In doubt since 27 December, 21:55:** in that flight joins between fine and coarse cells cut through the wings and other thin parts, and such a join puts a false pressure on a thin wall. How much it is worth is not known; a flight with 0.25 mm cells on the whole surface, without such joins, is next in line. The best number we have, not a converged one: 1 mm cells give 19.4, 0.5 mm gave 16.7, and between the last two the wings lost what the wheels gained. The force on the car and the momentum that the air loses agree within 1.6 % (shown at 1 mm). On a plain cylinder it is right to 0.2 % when the air does not come back to the wall and 5.5 % high when it does ([cfd-sparse.md](ideas/cfd-sparse.md)) |
| Our old wind tunnel | 22.3 | 1.072 s | 1 mm cells, walls from a mask. Replaced |
| The paper's CFD inputs, other cars | 26.6 to 47 | 1.098 to 1.236 s | Not checked against a test. 40 cm² on our car's frontal area would be a drag coefficient of 1.7, and a cube has 1.05 |
| The website, every high-school car | 10.6 | 1.008 s | Assumed, from published World Finals cars at 6.3 to 10.7 |

A finish time alone cannot settle it. The paper's model, with much drag and almost no friction, and the website's, with little drag and 0.50 N of friction, gave one measured car the same time to 0.6 ms. The advice to a team differs: at 16.5 cm², 1 % of drag is worth 0.9 ms and 1 g is worth 9.2 ms; at 40 cm² the same 1 % is worth three times as much.

Friction is an unlikely source of 0.50 N. Everything we modelled on our car gives about 0.01 N or less in the nominal case and 0.15 N in the worst corner tried.

## On the track, in this order

| | Test | Needs | What it settles |
|---|---|---|---|
| 1 | Speed at the finish line, to ±0.1 m/s, with the time | Two light gates 1 m apart | High drag or high friction. Our car should cross the line at 21.8 m/s; with 40 cm² of drag it would be 15.6 |
| 2 | Push an empty car to about 4 m/s and to 12 m/s and film the coast, five times each | Phone at 240 frames/s, a mark every metre | Drag and friction separately, good to 3-5 ms of race time |
| 3 | Film two races from above, 5 to 10 m and 12 to 18 m from the start, and one from the floor beside the track, 8 to 12 m from the start | Phone | Whether the car weaves: the model says up to about 50 mm sideways and the nose 3 degrees off, worth 15 to 21 ms. If the car does weave, straight axles and guides with little friction are worth more than lighter wheels. **Whether the front wheels stay down**: the wind tunnel finds 9.9 cm² of lift at the front, not validated; if about 70 % of it is real they come up at 23 to 24 m/s, after the thrust ends |
| 4 | Weigh every cartridge before and after, and note its temperature | 0.01 g balance, thermometer | Most of the scatter between runs: 47 ms between two that differ by four standard uncertainties of the fill (0.48 g), 10 ms per °C |
| 5 | One thrust curve of a race cartridge | Load cell at 500 Hz or more | The cartridge model: on another car, 114 ms of doubt fell to about 32 |

Tests 1 to 3 fit in one session. Before any of them: put the front and the rear axle on scales, one after the other, with a full cartridge in the car. That gives the balance, which is still assumed.

## In the code

| | Work | Why | Size |
|---|---|---|---|
| 1 | ~~One body in 3D~~ **Done** (`mechanics/body.py`): forward motion, sway, bounce, roll, pitch, yaw and four wheels solved together | With every layer on, the weave costs our car 15 to 21 ms, because its light wheels roll and steer from the start; with wheels of 2.5 g it would be 4 to 5 | |
| 2 | ~~Fine cells only near the car~~ **Done** (`cfd/nested.py`): grids inside grids, each with half the cell and half the step | Spheres agree with published drag within 3 %, and a published 9.5 % gain of a hollow base comes out at 9.0 ± 1.5 %. The car-like body went from 67 to 19 % too high and still falls with every refinement, so an absolute drag is good to about 20 %. Next: finer grids on the nose and wheels alone | |
| 3 | ~~From track data to forces~~ **Done** (`mechanics/track.py`, `sim4stem track`, [how to test](TRACK-TESTS.md)) | On made-up sessions it finds the drag area to about 0.5 cm² and friction to about 0.001 N, and its stated errors match its real ones | |
| 4 | ~~Drag by part and along the car~~ **Done** | The rear wheels make 32 % of the drag, the front wheels 23 %, the front wing 11 %, the body and cartridge 10 %; 92 % of it is pressure. It arises in two steps, at the front wheels and from the rear wheels back | |
| 5 | ~~Drag with the jet on~~ **Estimated for our car** (`cfd/jet.py`, [air-forces.md](ideas/air-forces.md)) | About 6 ms, from published measurements on a cylinder carried over to the back of our car. No jet has been flown on the car, and the cartridge blows ten times harder than the jets that were measured, so it is not in any race time | |
| 6 | ~~Yaw in the air, on the real car~~ **Done** (`cfd/yaw.py`, [air-forces.md](ideas/air-forces.md)) | Flown at 0, 3 and 6 degrees and while turning, in 1 mm cells. The air pushes the car sideways and turns the nose further off, and resists the turning. It costs 2 ms while the car weaves; `simulate(crosswise=True)` adds it | |
| 7 | ~~Two versions of a car compared~~ **Done** (`geometry/versions.py`, `sim4stem versions`) | On a block with known volumes every region is within 1.2 % and the parts miss the full rerun by 0.003 ms of 9.5. Drag is an input or an assumption, never a result | |
| 8 | ~~Lightest body inside the rules~~ **Done** (`geometry/lightest.py`, `geometry/pockets.py`, `sim4stem lightest`) | Works on our car: hairline seams are accepted, real holes refused. Strength is not checked | |
| 9 | **Shape search on the real car** (`analysis/search.py`, `geometry/bend.py`, [shape-search.md](ideas/shape-search.md)) | Built and tested; three flights made, no faster shape yet. The nose 2.5 mm lower takes 12 % off the front lift and leaves the drag as it is, within the scatter: the first thing to prove in finer cells. A full search needs about 3.5 hours of a free computer | M |
| 10 | ~~The 3D wind tunnel in the browser~~ **Done** (`web/`) | The same scheme as the Metal solver, and as fast: drag agrees to 0.03 % on the same grid. For pictures and for comparing shapes. It is not in the website yet | |
| 11 | **The fine wind tunnel, last steps** (`cfd/sparse.py`) | Built and reviewed: cells only where the surface is, walls at their true place from the CAD file. Left: 0.25 mm cells on the whole surface, the car-like body with the repaired joins (target 0.412), the long cylinder with some turbulence in the wind | M |
| 12 | ~~Pictures and films in Blender~~ **Done** (`figures/blender/`) | Ten pictures and a film of the real car in its own paint with the simulated air round it, all from the flight with 0.25 mm cells | |

## Not worth doing

- **More layers of physics before the tests.** On the two cars of the paper with a measured time, the full model was no better than the paper's. The missing piece is data, not equations.
- **Races on the GPU.** One processor core already runs about 100 000 races a second.
- **Rolling hysteresis, wheel windage, drag that changes with speed:** 2 ms or less each.
- **Correcting the wind tunnel with one factor.** With fine cells its error is 1-3 % on a cube and 19-33 % on a rounded nose.

## How the results were checked

- The paper's printed results for both of its example cars come back from its equations alone.
- An independent reviewer rebuilt the main results with separate calculations: heat needed by the isothermal cartridge (710 against 707 J), the shell-limited time (1.331 s), the slopes and the split of the difference between two cars (to 0.1 ms), and the mass, inertia and lift-off thrust of a block on wheels.
- The same review found an error in the weave, inputs in wrong units that passed without a word, and tests that missed 14 of 20 planted bugs. All three are fixed, and every planted bug is now noticed (one of them as a run that never ends).
- Not checked by anyone yet: the published stand curve, guide-friction and spin-down data against their sources, and anything against a real car beyond its finish time.
