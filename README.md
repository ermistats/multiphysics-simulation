# Multiphysics Simulation

Coupled simulation of small vehicles driven by a high-pressure two-phase gas discharge: real-fluid thermodynamics, choked flow and vehicle dynamics, solved together and checked against exact solutions and published data. Around that core sit a boiling cartridge with wall heat transfer, a planar vehicle with slip, lift-off and tether dynamics, 3D model analysis, exact sensitivities and explanations of every result. CO2-powered model race cars are the first application and the source of its race data.

![The air round the car: streamlines coloured by speed](docs/images/car-streamlines.jpg)

## What it computes

**The air round a real car.** The car comes straight from its CAD file: 17 parts, wheels rolling on a moving road, 20 m/s. The air is solved on the GPU with a lattice Boltzmann method and drawn in Blender. The cells are 0.25 mm on the wings, the line guides and the sharp edges and 0.5 mm on the rest of the surface. The drag area is 16.5 cm², more than half of it from the wheels. It is the best number we have and not a settled one: this flight missed its own check, the momentum that the air loses, by 6 %, and a better flight is on its way ([ROADMAP](docs/ROADMAP.md), [cfd-sparse.md](docs/ideas/cfd-sparse.md)).

[![The wake in slow motion](docs/images/car-film.gif)](docs/images/car-film.mp4)

The wake, 521 times slower than life; every frame is one instant of the simulation. Click for the whole film.

![The car taken apart, with the drag of each part](docs/images/car-parts.jpg)

![Where along the car the drag arises](docs/images/car-along.jpg)

| | |
|---|---|
| ![Air through the front wing](docs/images/car-front-wing.jpg) | ![Where the air pushes and pulls](docs/images/car-pressure.jpg) |
| ![Vortices](docs/images/car-vortices.jpg) | ![The wake](docs/images/car-wake.jpg) |
| ![Cuts through the wake](docs/images/car-cuts.jpg) | ![Which way the air runs along the surface](docs/images/car-friction.jpg) |
| ![The air under the floor](docs/images/car-under-floor.jpg) | |

The vortices go on behind the car. They stop in the picture where the cells become too large to hold them. In the picture with the oil lines, trust the direction of the air more than the size of the friction.

**The cartridge.** CO2 that boils, cools and freezes while it leaves through a 1 mm hole, with heat from the steel shell.

![Thrust, pressure, temperature and gas left](docs/images/cartridge.png)

**The race, and why it takes as long as it does.** 20 m in **1.040 s** with the paper's model, for a car that weighs 51 g with wheels of 1.5 g.

**Expect a slower car on the track.** Real cars of this class are slower than our model says. At the 21 °C of the World Finals it gives our car 1.011 s; the car that won the fastest-car award there needed 1.073 s in a normal run (median of 8, published by an unofficial site). **Measured against that car, ours would need about 1.12 s**: 28 ms more for its 3 g, and more again if its drag is as high as our wind tunnel says (1.10 s if it is not; the winner's weight is assumed to be the least allowed). Which part of the model is wrong is the open question, and the push of the cartridge is the first suspect: real ones push hard and briefly, and the paper's pushes evenly and too long ([cartridge.md](docs/ideas/cartridge.md)). No number was changed to hide it: [evidence.md](docs/ideas/evidence.md) compares ours with everything published that we could open, and [ROADMAP.md](docs/ROADMAP.md) says which measurement would settle it.

**What goes in.** The shape is from the CAD file and the drag, 16.54 cm², from the wind tunnel above; its owner weighed the car, to the nearest gram, and a wheel; the friction is borrowed and the balance assumed until they are measured (`models/car.py`). At the 48.0 g that the rules allow the same car would need 1.012 s. Not included: the cartridge's jet adds to the drag, 1 to 10 ms by published tests on another shape ([air-forces.md](docs/ideas/air-forces.md)).

| | |
|---|---|
| ![Forces and speed along the track](docs/images/race.png) | ![Where the time goes](docs/images/time-budget.png) |

![Finish time of 40,000 virtual cars](docs/images/design-map.png)

**Where the grams can go.** The car is 3.0 g heavier than the rules ask for, and that costs 28 ms. Pockets milled from below give 2.8 g without changing the outside. The density of the block is assumed and strength is not checked.

![Pockets in the body, what each gives and what it does to the front axle](docs/images/car-grams.png)

**The car as a body in space.** Seventeen equations solved together: it moves, sways, bounces, rolls, pitches and yaws on four wheels that each have their own grip. The rear wheels skid at launch and the car weaves along its tether line.

![Load on each wheel, wheel slip and weave](docs/images/moving-car.png)

**Everything coupled.** One race with every layer, added one at a time.

![Finish time as physics is added](docs/images/layers.png)

The layers above the paper's model use assumed grip, balance and misalignment. They are predictions to test, not a better answer yet.

**The same air in a browser.** A page that simulates your car live. It shows your own car if `web/export.py car` has packed it, or any STL that you drop on it. Nothing is uploaded. Its drag number can only compare shapes.

```bash
PYTHONPATH=src .venv/bin/python web/export.py car
```

```bash
python3 -m http.server 8000 --bind 127.0.0.1 --directory web
```

Then open `http://localhost:8000` in Chrome, Edge or Safari; it needs WebGPU. `http://localhost:8000/check.html` repeats a run of the Metal solver and three known flows, and shows the differences.

**From track tests to forces.** Film a few coasts, note the speed at the line, and `sim4stem track` works out thrust, drag and friction together, with their errors. The picture uses invented data; how to run the tests is in [docs/TRACK-TESTS.md](docs/TRACK-TESTS.md).

![Races allow a band of drag and friction, coasts pick one point on it](docs/images/track-fit.png)

`sim4stem pictures` draws the six charts of the cartridge and the race again. The pictures of the air need the files of a flight and Blender (`python -m sim4stem.figures.blender`), and the last chart is drawn by `sim4stem track --picture`. What comes next, and why, is in [docs/ROADMAP.md](docs/ROADMAP.md).

## What is inside

| Module | What it does |
|---|---|
| `cartridge/blowdown.py` | Span & Wagner reference equation of state for CO2 in pure Python, and an adiabatic cartridge that empties through a flashing two-phase throat |
| `cartridge/hem.py` | The paper's isothermal cartridge with an exact search for the choked outlet |
| `cartridge/table.py` | Precomputed 4 g and 8 g thrust tables for fast runs |
| `dynamics/trajectory.py` | Coupled car, wheel and gas-mass equations, DOP853 with a finish-line event, full histories |
| `dynamics/fastrace.py` | Fast race time: RK4 under thrust, exact closed form while coasting |
| `cartridge/transient.py` | A cartridge that boils, cools and takes heat from its steel shell, with a real hole; the paper's and the website's cartridges are its two limits |
| `mechanics/body.py` | The whole car in space on four sprung contacts, with the wheels' gyroscopic effect and the tether line, as one system |
| `mechanics/` | The planar car and the weave on their own, which check it; bearings, track joints, bench tests |
| `geometry/` | A Blender, STL or OBJ file in, at its true size: volumes, balance, wheel inertia, frontal area, cartridge chamber and checks against the 2026 regulations; two versions compared; the lightest body the rules leave possible |
| `analysis/` | Why a time is what it is, why one car beats another, exact sensitivities, and the best changes for a given effort |
| `cfd/sparse.py`, `cfd/surface.py` | The fine wind tunnel: a 3D lattice Boltzmann method on the GPU (Metal) with cells only where they are needed, up to six sizes at once, and walls cut at their true place from the CAD file. Runs in 32-bit storage check their drag against the momentum that the air loses; the shape search and the car-like body fly in 16-bit and cannot |
| `cfd/` | The first wind tunnel, on plain and nested grids, which checks the new one; the side force on a car that points off its path; what the cartridge's jet adds to the drag |
| `web/` (outside the package) | The wind tunnel as a page: the same scheme in WebGPU, on one uniform grid. `web/export.py` packs your car and writes the reference run |
| `figures/` | The charts above, and in `figures/blender/` the scenes for the pictures of the air |
| `models/car.py` | Our car: what its CAD file gives, and what is still assumed |
| `models/full.py` | Every layer in one coupled race |
| `models/paper.py` | The manuscript's model. Nothing is fitted to race times |
| `models/site.py` | The website's two calibrated models, pinned as references |

## Your car

The wind tunnel and the pictures use the 3D file in `private/`, a folder that git ignores, or the one that `SIM4STEM_CAR` points to. A Blender file says how large a car was drawn, not how large it is, so the true size is read from the drawing itself: at the right scale its holes and edges come out in whole tenths of a millimetre (`geometry/blend.py`).

## Use

```bash
uv venv --python 3.12 && uv pip install -e ".[dev,gpu,geometry,plots]"
```

```bash
.venv/bin/python -m sim4stem race --mass 50 --drag 0.404
```

Each command below starts with `.venv/bin/python -m`, as above, or with `.venv/bin/`.

| Command | Answers |
|---|---|
| `sim4stem race` | How fast is this car? Whatever is not given is taken from our car |
| `sim4stem explain` | Where does its time go, and what is each input worth? |
| `sim4stem compare --with drag=0.8 --with mass=48` | Why is the changed car faster or slower? |
| `sim4stem mesh car.blend --density body=0.16 --density wheel=0.603 --density '*=0.742'` | What does the 3D model say? These densities make our car 51.0 g with wheels of 1.5 g. If a wheel is drawn as several bodies, as ours are, `--weighed wheel=1.5` would give 1.5 g to each of them |
| `sim4stem versions old.stl new.stl --density body=0.19 --density '*=1' --drag 0.404 --incline 2.25` | What did a redesign move, and what is each move worth? |
| `sim4stem lightest` | How light may the body get, and which grams should go first? Without a file it answers for our car: pockets that a cutter can reach, what each is worth and what it does to the balance |
| `sim4stem search --shapes 40 --repeats 3 --prove 2` | Which small changes of the car's own surface make it faster? Bends the CAD file, flies each shape, learns and goes on where it stopped ([shape-search.md](docs/ideas/shape-search.md)) |
| `sim4stem cartridge` | How much does the cartridge model matter? |
| `sim4stem effects` | What do slip, lift-off, weave, bearings and joints cost? |
| `sim4stem full` | What does each layer of physics do to the time? |
| `sim4stem track my-tests.toml` | What do my own track tests say about thrust, drag and friction? |
| `sim4stem pictures race` | Simulate again and draw one picture, or all of them |

`explain` and `compare` use the paper's model. The richer cartridge and mechanics are predictions that still need the tests described in `docs/ideas/`.

```bash
.venv/bin/python -m pytest -q
```

## Checked against

* **The manuscript (draft v6).** Written from its equations alone, the code returns the results printed in it for both of its example cars: finish times, peak and finish speeds, thrust, drag and the liquid run-out point (`tests/test_paper_model.py`).
* **What others have measured.** [docs/ideas/evidence.md](docs/ideas/evidence.md) sets our numbers beside every published one that we could open and says where they disagree. The largest gap: real cars are slower.
* **The website.** Both calibrated models return the website's own pinned times (`tests/test_site_models.py`).

## Rules of this repository

* Every number is marked measured, published, derived or assumed. A model result is never called a measurement.
* No team names, team CAD, race sheets or pupils' data. Private files go in `private/`, which git ignores.
* A more complicated model is kept only if it is checked against something it was not fitted to.
