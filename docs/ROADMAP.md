# What to do next

27 December 2026. One plan from the five specialist reports in `docs/ideas/`, the independent review and the coupled model. Times are for car A of the paper unless stated. Sizes: S, M, L.

## The question that decides everything: how much drag do the cars have?

| Where | Drag area of the car, cm² | How far to trust it |
|---|---:|---|
| The paper's CFD input, car A | 40.4 | Its own CFD, not checked against a test |
| The paper's CFD input, car B | 26.6 | The same |
| Our wind tunnel, the real car from its CAD file | 22.3 | First run, 1 mm cells near the car, on 23.4 cm² of frontal area. The same solver reads 19 % too high on a car-like body even at 0.5 mm, so this is a baseline and not the answer. The fine solver (item 11) replaces it |
| Website, every high-school car | 10.6 | Assumed, from published World Finals cars at 6.3-10.7 |

The paper's cars and the car in the wind tunnel are not known to be the same, so the two cannot be compared one to one. But 40.4 cm² on this car's frontal area would be a drag coefficient of 1.7, and a cube has 1.05. With 22.3 cm² and everything else as for car A, the paper's model finishes in 1.077 s instead of 1.193, so something else would have to slow the car down.

The paper's model (high drag, almost no friction) and the website's (low drag, 0.50 N of friction) give car A the same time to 0.6 ms. Two differences of almost 0.3 s cancel, so finish times cannot tell them apart. The advice to a team can: in one, 1 % of drag is worth 2.8 ms, in the other 0.9 ms.

Friction is an unlikely source of 0.50 N. Every effect we modelled gives 0.02 N in a nominal car and 0.31 N in the worst corner tried.

## On the track, in this order

| | Test | Needs | What it settles |
|---|---|---|---|
| 1 | Speed at the finish line, to ±0.1 m/s, with the time | Two light gates 1 m apart | High drag or high friction. The paper's model says 15.4 m/s |
| 2 | Push an empty car to about 4 m/s and to 12 m/s and film the coast, five times each | Phone at 240 frames/s, a mark every metre | Drag and friction separately, good to 3-5 ms of race time |
| 3 | Film a race from above, 2 to 5 m from the start | Phone | Whether the car weaves: the model says about 3° and 25-40 mm, worth 14-49 ms |
| 4 | Weigh every cartridge before and after, and note its temperature | 0.01 g balance, thermometer | Most of the scatter between runs: 28 ms for a typical difference in fill, 11 ms per °C |
| 5 | One thrust curve of a race cartridge | Load cell at 500 Hz or more | The cartridge model: 114 ms of doubt falls to about 32 |

Tests 1 to 3 fit in one session. Before any of them: open the paper's CFD set-up and check half or full car, units and reference speed.

## In the code

| | Work | Why | Size |
|---|---|---|---|
| 1 | ~~One body in 3D~~ **Done** (`mechanics/body.py`): forward motion, sway, bounce, roll, pitch, yaw and four wheels solved together | The weave costs car A 28 ms (paper's thrust) or 13 ms (website's). The load that moves between left and right wheels makes up about 9 ms of the 28 | |
| 2 | ~~Fine cells only near the car~~ **Done** (`cfd/nested.py`): grids inside grids, each with half the cell and half the step | Spheres agree with published drag within 3 %, and a published 9.5 % gain of a hollow base comes out at 9.0 ± 1.5 %. The car-like body went from 67 to 19 % too high and still falls with every refinement, so an absolute drag is good to about 20 %. Next: finer grids on the nose and wheels alone | |
| 3 | ~~From track data to forces~~ **Done** (`mechanics/track.py`, `sim4stem track`, [how to test](TRACK-TESTS.md)) | On made-up sessions it finds the drag area to about 0.5 cm² and friction to about 0.001 N, and its stated errors match its real ones | |
| 4 | **Drag by part and along the car** | Comes out of the fine solver for each of the 17 parts, split into pressure and friction | S |
| 5 | **Drag with the jet on, on the real car** (`cfd/jet.py`) | The law and the published measurements stand: the jet adds 8 to 23 ms for car A, the low end likelier. The runs were made on a generated car that is no longer used and must be repeated | M |
| 6 | **Yaw in the air, on the real car** (`cfd/yaw.py`) | Until it is repeated, the race model still borrows the generated car's coefficients: 2 ms for car A, 5 at most | M |
| 7 | ~~Two versions of a car compared~~ **Done** (`geometry/versions.py`, `sim4stem versions`) | On a block with known volumes every region is within 1.2 % and the parts miss the full rerun by 0.003 ms of 9.5. Drag is an input or an assumption, never a result | |
| 8 | ~~Lightest body inside the rules~~ **Done** (`geometry/lightest.py`, `sim4stem lightest`) | Needs the real car's weights before it can say anything about it. Strength is not checked | |
| 9 | **Shape search on the real car** | The search itself is built (`analysis/surrogate.py`: it learns from each flight and picks the next). It must bend the real car's surface instead of a generator's dimensions, and fly in the fine solver | M |
| 10 | ~~The 3D wind tunnel in the browser~~ **Done** (`web/`) | The same scheme as the Metal solver, and as fast: drag agrees to 0.03 % on the same grid. For pictures and for comparing shapes. It is not in the website yet | |
| 11 | **A wind tunnel with cells of 0.2 mm or finer on the whole surface** | Cells only where the surface is, walls at their true place from the CAD file, pressure, friction and their fluctuations on every point of the car. Must first agree with published drag on a car-like body | L |
| 12 | **Pictures and films in Blender** | The real car in its own paint with the simulated air round it | M |

## Not worth doing

- **More layers of physics before the tests.** With every layer on, car A misses by 80 ms and car B by 18 ms; the paper's model misses by 58 and 19 ms. The missing piece is data, not equations.
- **Races on the GPU.** One processor core already runs about 100 000 races a second.
- **Rolling hysteresis, wheel windage, drag that changes with speed:** 2 ms or less each.
- **Correcting the wind tunnel with one factor.** With fine cells its error is 1-3 % on a cube and 19-33 % on a rounded nose.

## How the results were checked

- The paper's printed results for cars A and B come back from its equations alone.
- An independent reviewer rebuilt the main results with separate calculations: heat needed by the isothermal cartridge (710 against 707 J), the shell-limited time (1.331 s), the slopes and the split between cars A and B (to 0.1 ms), and the mass, inertia and lift-off thrust of a block on wheels.
- The same review found an error in the weave, inputs in wrong units that passed without a word, and tests that missed 14 of 20 planted bugs. All three are fixed, and every planted bug is now noticed (one of them as a run that never ends).
- Not checked by anyone yet: the published stand curve, guide-friction and spin-down data against their sources, and anything against a real car beyond its finish time.
