# What to do next

26 December 2026. One plan from the five specialist reports in `docs/ideas/`, the independent review and the coupled model. Times are for car A of the paper unless stated. Sizes: S, M, L.

## The question that decides everything: how much drag do the cars have?

| Where | Drag area of the car, cm² | How far to trust it |
|---|---:|---|
| The paper's CFD input, car A | 40.4 | Its own CFD, not checked against a test |
| The paper's CFD input, car B | 26.6 | The same |
| Our wind tunnel, plain test car | 18.8 | Another shape; this solver read 67 % too high on a car-like body with a known drag |
| Website, every high-school car | 10.6 | Assumed, from published World Finals cars at 6.3-10.7 |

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
| 2 | **Fine cells only near the car.** Nested grids, each half the cell and half the step | The only honest way to an absolute drag number: 0.5 mm cells for about 35 million cells instead of 353 million | L |
| 3 | ~~From track data to forces~~ **Done** (`mechanics/track.py`, `sim4stem track`, [how to test](TRACK-TESTS.md)) | On made-up sessions it finds the drag area to about 0.5 cm² and friction to about 0.001 N, and its stated errors match its real ones | |
| 4 | ~~Drag map on the 3D model~~ **Done** (`sim4stem pictures drag`) | On the test car the front wheels make 40 % of the pressure drag, the back of the body 18 %, the rear wheels 16 %. Indicative only: the wind tunnel is not validated for wheels | |
| 5 | **Drag with the jet on** | The gas leaves through the base while the car gains its speed. If drag changed by 20 % meanwhile, the race would change by 41 ms. Nobody's drag number includes it | M |
| 6 | **Yaw in the air.** Side force, yaw moment and extra drag of a car that points 2-5° off | Missing from the weave | M |
| 7 | ~~Two versions of a car compared~~ **Done** (`geometry/versions.py`, `sim4stem versions`, `sim4stem pictures versions`) | On the test car every region's volume is within 1.2 % of the closed form (all together within 0.1 %) and the parts miss the full rerun by 0.003 ms of 9.5. Drag is an input or an assumption, never a result | |
| 8 | ~~Lightest body inside the rules~~ **Done** (`geometry/lightest.py`, `sim4stem lightest`, `sim4stem pictures lightest`) | On the test car the rules keep 5.9 of the body's 31.7 g, but only 1.5 g (14 ms) can be used before the car is at 48.0 g. Strength is not checked | |
| 9 | **Shape search on the GPU** | 10 % of drag is 28 ms. Only after 2, because an optimiser finds the solver's errors first | M |
| 10 | **The 3D wind tunnel in the browser** | Replaces the website's 2D one, which has no wheels | L |

## Not worth doing

- **More layers of physics before the tests.** With every layer on, car A misses by 78 ms and car B by 19 ms; the paper's model misses by 58 and 19 ms. The missing piece is data, not equations.
- **Races on the GPU.** One processor core already runs about 100 000 races a second.
- **Rolling hysteresis, wheel windage, drag that changes with speed:** 2 ms or less each.
- **Correcting the wind tunnel with one factor.** Its error is 3 % on a cube and 67 % on a rounded nose.

## How the results were checked

- The paper's printed results for cars A and B come back from its equations alone.
- An independent reviewer rebuilt the main results with separate calculations: heat needed by the isothermal cartridge (710 against 707 J), the shell-limited time (1.331 s), the slopes and the split between cars A and B (to 0.1 ms), and the test car's mass, inertia and lift-off thrust.
- The same review found an error in the weave, inputs in wrong units that passed without a word, and tests that missed 14 of 20 planted bugs. All three are fixed, and every planted bug is now noticed (one of them as a run that never ends).
- Not checked by anyone yet: the published stand curve, guide-friction and spin-down data against their sources, and anything against a real car beyond its finish time.
