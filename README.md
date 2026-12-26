# Multiphysics Simulation

Coupled simulation of small vehicles driven by a high-pressure two-phase gas discharge: real-fluid thermodynamics, choked flow and vehicle dynamics, solved together and checked against exact solutions and published data. CO2-powered model race cars are the first application and the source of its race data.

## What is inside

| Module | What it does |
|---|---|
| `cartridge/blowdown.py` | Span & Wagner reference equation of state for CO2 in pure Python, and an adiabatic cartridge that empties through a flashing two-phase throat |
| `cartridge/hem.py` | The paper's isothermal cartridge with an exact search for the choked outlet |
| `cartridge/table.py` | Precomputed 4 g and 8 g thrust tables for fast runs |
| `dynamics/trajectory.py` | Coupled car, wheel and gas-mass equations, DOP853 with a finish-line event, full histories |
| `dynamics/fastrace.py` | Fast race time: RK4 under thrust, exact closed form while coasting |
| `models/paper.py` | The manuscript's model. Nothing is fitted to race times |
| `models/site.py` | The website's two calibrated models, pinned as references |

## Use

```bash
uv venv --python 3.12 && uv pip install -e ".[dev,gpu,geometry,plots]"
```

```bash
.venv/bin/python -m sim4stem race --mass 49.26 --drag 0.985 --incline 2.25 --wheel 28.24 --inertia 2.816
```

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
