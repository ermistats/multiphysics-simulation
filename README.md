# Multiphysics Simulation

Coupled simulation of small vehicles driven by a high-pressure two-phase gas discharge: real-fluid thermodynamics, choked flow and vehicle dynamics, solved together and checked against exact solutions and published data. Around that core sit a boiling cartridge with wall heat transfer, a planar vehicle with slip, lift-off and tether dynamics, 3D model analysis, exact sensitivities and explanations of every result. CO2-powered model race cars are the first application and the source of its race data.

![Vortices behind a car, solved and drawn on the GPU](docs/images/wake.png)

## What it computes

**The air.** 61 million cells of moving air around a 3D model, with rolling wheels on a moving road. The solver and the ray tracer that draws it both run on the GPU.

| | |
|---|---|
| ![The wake in slow motion](docs/images/wake.gif) | ![Pressure on the car](docs/images/pressure.png) |

![Cuts through the air](docs/images/air-cuts.png)

![Where the drag comes from, part by part](docs/images/drag-map.png)

**The cartridge.** CO2 that boils, cools and freezes while it leaves through a 1 mm hole, with heat from the steel shell.

![Thrust, pressure, temperature and gas left](docs/images/cartridge.png)

**The race, and why it takes as long as it does.**

| | |
|---|---|
| ![Forces and speed along the track](docs/images/race.png) | ![Where the time goes](docs/images/time-budget.png) |

![Finish time of 40,000 virtual cars](docs/images/design-map.png)

**The car as a body in space.** Seventeen equations solved together: it moves, sways, bounces, rolls, pitches and yaws on four wheels that each have their own grip. The rear wheels lift and bounce, skid, and the car weaves along its tether line.

![Load on each wheel, wheel slip and weave](docs/images/moving-car.png)

While it weaves, the car points up to three degrees off its path. The wind tunnel gives the side force, the turning moment and the extra drag of that, and the resistance of the air to the turning. On the paper's cars, with the generated test car's air borrowed, they nearly cancel.

![Side force and turning moment against the angle, the weave with them, and what each part costs](docs/images/yaw.png)

**The 3D model.** What a redesign moved, with every part's share of the time, and what of the body the rules ask for. Generated test car; densities are assumed.

| | |
|---|---|
| ![Two versions of a car compared](docs/images/versions.png) | ![What of the body must stay](docs/images/lightest.png) |

**Everything coupled.** One race with every layer, added one at a time and compared with the measured time.

![Finish time as physics is added](docs/images/layers.png)

The layers above the paper's model use assumed grip, balance and misalignment. They do not bring the cars closer to their measured times (car A 80 ms slow, car B 18 ms fast; the paper's model misses by 58 and 19 ms), so they are predictions to test, not a better answer yet. The air is a coarse simulation: it shows where the flow goes, but its drag number is not good enough for the race model (`docs/ideas/cfd.md`).

**The same air in a browser.** A page that simulates a car live, with your own STL if you drop one on it. Nothing is uploaded. Its drag number can only compare shapes.

![The wind tunnel page: vortices behind the test car, with the live numbers](docs/images/browser-tunnel.png)

```bash
python3 -m http.server 8000 --bind 127.0.0.1 --directory web
```

Then open `http://localhost:8000` in Chrome, Edge or Safari; it needs WebGPU. `http://localhost:8000/check.html` repeats a run of the Metal solver and three known flows, and shows the differences.

**The jet and the drag.** The gas that drives the car also pulls air along it and out of its wake. Measurements on a cylinder and our own runs agree that this adds drag; how much depends on how the jet starts to mix, which no solver of this kind can say for a CO₂ jet. The range is 8 to 23 ms for car A.

![The air behind the car with the jet off and on, and the drag that the jet adds](docs/images/jet.png)

**From track tests to forces.** Film a few coasts, note the speed at the line, and `sim4stem track` works out thrust, drag and friction together, with their errors. The picture uses invented data; how to run the tests is in [docs/TRACK-TESTS.md](docs/TRACK-TESTS.md).

![Races allow a band of drag and friction, coasts pick one point on it](docs/images/track-fit.png)

Draw the pictures again with `sim4stem pictures`. What comes next, and why, is in [docs/ROADMAP.md](docs/ROADMAP.md).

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
| `geometry/` | A 3D model in: volumes, balance, wheel inertia, frontal area, cartridge chamber and checks against the 2026 regulations; two versions compared; the lightest body the rules leave possible |
| `analysis/` | Why a time is what it is, why one car beats another, exact sensitivities, and the best changes for a given effort |
| `cfd/` | A 3D lattice Boltzmann wind tunnel on the GPU (Metal), with moving and spinning walls, fine grids nested round the car, a car that points off its path and a jet behind it |
| `web/` (outside the package) | The wind tunnel as a page: the same scheme in WebGPU, on one uniform grid. `web/export.py` writes its test car and its reference run |
| `figures/` | The pictures above, and the GPU ray tracer that draws the air |
| `models/full.py` | Every layer in one coupled race |
| `models/paper.py` | The manuscript's model. Nothing is fitted to race times |
| `models/site.py` | The website's two calibrated models, pinned as references |

## Use

```bash
uv venv --python 3.12 && uv pip install -e ".[dev,gpu,geometry,plots]"
```

```bash
.venv/bin/python -m sim4stem race --mass 49.26 --drag 0.985 --incline 2.25 --wheel 28.24 --inertia 2.816
```

| Command | Answers |
|---|---|
| `sim4stem race` | How fast is this car? |
| `sim4stem explain` | Where does its time go, and what is each input worth? |
| `sim4stem compare --with drag=0.8 --with mass=48` | Why is the changed car faster or slower? |
| `sim4stem mesh car.stl --density body=0.19 --weighed wheel=1.75` | What does the 3D model say? |
| `sim4stem versions old.stl new.stl --density body=0.19 --density '*=1' --drag 0.985 --incline 2.25` | What did a redesign move, and what is each move worth? |
| `sim4stem lightest car.stl --density body=0.19 --density '*=1' --drag 0.985 --incline 2.25` | How light may the body get, and which grams should go first? |
| `sim4stem cartridge` | How much does the cartridge model matter? |
| `sim4stem effects` | What do slip, lift-off, weave, bearings and joints cost? |
| `sim4stem full` | What does each layer of physics do to the time? |
| `sim4stem track my-tests.toml` | What do my own track tests say about thrust, drag and friction? |
| `sim4stem pictures wake` | Simulate again and draw one picture, or all of them |

`explain` and `compare` use the paper's model. The richer cartridge and mechanics are predictions that still need the tests described in `docs/ideas/`.

```bash
.venv/bin/python -m pytest -q
```

## Checked against

* **The manuscript (draft v6).** Written from its equations alone, the engine returns its printed results for cars A and B: finish times 1.1936 s and 1.0904 s, peak and finish speeds, thrust, drag and the liquid run-out point (`tests/test_paper_model.py`).
* **The website.** Both calibrated models return the website's own pinned times (`tests/test_site_models.py`).

## Rules of this repository

* Every number is marked measured, published, derived or assumed. A model result is never called a measurement.
* No team names, team CAD, race sheets or pupils' data. Private files go in `private/`, which git ignores.
* A more complicated model is kept only if it is checked against something it was not fitted to.
