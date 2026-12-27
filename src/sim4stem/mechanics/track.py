# © 2026 Ermis Tatsis. All rights reserved.
"""From track measurements to forces: one fit of thrust, drag and friction to every test at once.

A finish time fixes one mixture of the three. A coast has no thrust, and its fast and slow parts weigh
drag (~ v^2) and friction (constant) differently, so together the tests take the mixture apart:

    coast    (m + m_rot) dv/dt = -(F + rho CdA v^2 / 2)
    race     (m(t) + m_rot) dv/dt = s_k S T(t) - (F + rho CdA v^2 / 2)

S is the size of the thrust against the chosen curve T, common to all races; s_k is the cartridge of race
k, with a mean of 1 and an assumed scatter. Unknown as well: when and how fast each coast starts, and when
each filmed race starts. Everything is found by weighted least squares, and the errors come from the
curvature at the solution (bench.covariance), so they hold only as far as the model does.

    sim4stem track --example > my-tests.toml        a file to fill in
    sim4stem track my-tests.toml --picture fit.png
    sim4stem track my-tests.toml --plan             what tests like these can resolve, before going to the track
"""

from dataclasses import dataclass, replace
from functools import lru_cache
import math
import tomllib

import numpy as np
from scipy.optimize import least_squares

from .. import air
from ..models import paper
from ..models.car import CAR
from . import bench

CARTRIDGE_SCATTER = 0.03        # of the thrust from one cartridge to the next: fill 0.23 g in 8 g (docs/ideas/cartridge.md)
STEPS = (1e-3, 1e-2, 1e-4)      # for differences in thrust, drag area (cm2) and friction (N)
CLAIMS = (("the paper's car A", 40.4), ("the paper's car B", 26.6), ("the website's cars", 10.6))       # drag areas, cm2

EXAMPLE = """# Fill in what you measured and delete the rest. The numbers here are invented.
# Lengths in metres, times in seconds, masses in grams. How to run each test: docs/TRACK-TESTS.md

[car]
mass_g = 49.3                   # without the cartridge
empty_cartridge_g = 21.6
wheel_diameter_mm = 28.2
wheel_inertia_g_cm2 = 2.8       # one wheel

[air]
temperature_c = 20
pressure_hpa = 1013
humidity_pct = 50

# One block for each coast: the car with an EMPTY cartridge, pushed and let go before the first mark.
# Do some fast and some slow. The slow ones decide between drag and friction.
[[coast]]
marks_m = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
times_s = [0.0, 0.0838, 0.1702, 0.2580, 0.3483, 0.4426, 0.5384, 0.6392, 0.7433, 0.8469, 0.9561, 1.0705, 1.1873]
frames_per_second = 240
mark_error_m = 0.005            # how exactly the tape was placed

[[coast]]
marks_m = [0, 1, 2, 3, 4, 5]
times_s = [0.0, 0.2592, 0.5462, 0.8756, 1.2655, 1.7618]
frames_per_second = 240

# One block for each race. Give the time, the speed at the line, or both.
[[race]]
time_s = 1.069
speed_m_s = 17.85
speed_error_m_s = 0.1
filled_cartridge_g = 29.6

[[race]]
time_s = 1.108
speed_m_s = 17.07
speed_error_m_s = 0.1
filled_cartridge_g = 29.4
"""


@dataclass(frozen=True)
class Coast:
    marks: tuple
    times: tuple
    sigma: object           # s, of the passing times: one number or one for each mark


@dataclass(frozen=True)
class Race:
    time: float | None = None
    speed: float | None = None      # m/s at the line
    speed_sigma: float = 0.1
    time_sigma: float = 2e-3        # of the timing itself; the cartridge's scatter is separate
    gas_g: float = 8.04
    marks: tuple = ()               # a filmed race, with its own clock
    times: tuple = ()
    sigma: object = bench.frame_error(240)


@dataclass(frozen=True)
class Tests:
    __test__ = False
    body_kg: float                  # car with its empty cartridge
    rotational_kg: float
    density: float
    coasts: tuple
    races: tuple
    track_m: float = 20.0


@dataclass
class Forces:
    thrust: float                   # size of the thrust against the curve used; nan without races
    drag_area_cm2: float
    friction_n: float
    errors: tuple                   # standard errors of the three
    cov: np.ndarray                 # of (thrust, drag area cm2, friction N)
    misfit: float                   # mean square of (measured - fitted) / error, about 1 when all is well
    curve: str


@lru_cache(maxsize=4)
def curve(name="stand", temperature_c=18.0):
    """(times, thrust N, share of the gas gone) of one 8 g cartridge: 'stand', fitted to the published test, or 'paper'."""
    if name == "stand":
        from ..cartridge.closures import STAND_FIT, cartridge
        c = cartridge(temperature_k=temperature_c + 273.15, **STAND_FIT)
        t, thrust, gas = c.t, c.thrust, c.gas
    else:
        from ..dynamics.trajectory import race
        run = race(CAR.with_(mass_g=400.0), paper.cartridge(temperature_c), track_m=20.0)     # a slow car sees all of it
        t, thrust, gas = run.t, run.thrust, run.gas
    grid = np.arange(0.0, 1.6, 1e-3)
    return grid, np.interp(grid, t, thrust, right=0.0), 1 - np.interp(grid, t, gas) / gas[0]


def run_race(tests, race, thrust, area_cm2, friction, shape):
    """(time at the line, speed there, times at the race's marks): RK4 with 1 ms steps."""
    grid, push, gone = shape
    step, k = grid[1], 0.5 * tests.density * area_cm2 * 1e-4
    x = v = 0.0
    xs, ts, vs = [0.0], [0.0], [0.0]
    base, gas = tests.body_kg + tests.rotational_kg, race.gas_g * 1e-3

    def rate(v, i):
        if i >= 2 * len(grid) - 2:
            force, mass = 0.0, base
        else:
            j = i // 2
            half = i % 2
            force = thrust * (push[j] if not half else 0.5 * (push[j] + push[j + 1]))
            mass = base + gas * (1 - (gone[j] if not half else 0.5 * (gone[j] + gone[j + 1])))
        a = (force - friction * (v > 0 or force > friction) - k * v * v) / mass
        return a if v > 0 or a > 0 else 0.0
    for n in range(6000):
        a1 = rate(v, 2 * n)
        a2 = rate(v + step * a1 / 2, 2 * n + 1)
        a3 = rate(v + step * a2 / 2, 2 * n + 1)
        a4 = rate(v + step * a3, 2 * n + 2)
        x += step * (v + step * (a1 + a2 + a3) / 6)
        v = max(v + step * (a1 + 2 * a2 + 2 * a3 + a4) / 6, 0.0)
        xs.append(x), ts.append((n + 1) * step), vs.append(v)
        if x >= tests.track_m or (v == 0.0 and n > 20):
            break
    if x < tests.track_m:
        return 10.0 + tests.track_m - x, 0.0, np.full(len(race.marks), 10.0)       # far off, but the fit can see which way to go
    def when(mark):
        i = max(int(np.searchsorted(xs, mark)), 1)
        gap, mean = mark - xs[i - 1], xs[i] - xs[i - 1]
        slope = (vs[i] - vs[i - 1]) / step              # constant over the step: solve x = v t + a t^2 / 2
        root = vs[i - 1] ** 2 + 2 * slope * gap
        late = 2 * gap / (vs[i - 1] + math.sqrt(max(root, 0.0))) if vs[i - 1] > 0 or root > 0 else step * gap / mean
        return ts[i - 1] + late, vs[i - 1] + slope * late
    end = when(tests.track_m)
    return end[0], end[1], np.array([when(m)[0] for m in race.marks])


def _starts(tests):
    """First guesses and difference steps of what is unknown besides (thrust, drag area, friction)."""
    values, steps = [], []
    for c in tests.coasts:
        first, second = np.diff(c.marks[:3]) / np.diff(c.times[:3])         # mean speeds; half a step earlier the car was faster
        values += [c.times[0], max(first + 0.5 * (first - second), first)]
        steps += [1e-6, 1e-4]
    for race in tests.races:
        values += [1.0]
        steps += [1e-3]
        if race.marks:
            values += [0.0]
            steps += [1e-6]
    return values, steps


def _blocks(tests, shape, scatter):
    """[(indices of the unknowns it depends on, its (measured - model) / error)], one for each run."""
    mass, at, blocks = tests.body_kg + tests.rotational_kg, 3, []
    for c in tests.coasts:
        def coast(q, c=c):
            _, area, friction, begin, speed = q
            marks = np.asarray(c.marks) - c.marks[0]
            k = max(0.5 * tests.density * area * 1e-4, 1e-9)
            try:
                passed = bench.coast_times(marks[1:], speed, friction, 0.0, k, mass, steps=4)
            except ValueError:      # it stops too early: late by the distance that is missing, so that the fit finds its way back
                reach = mass / (2 * k) * math.log(1 + k * speed ** 2 / max(friction, 1e-9))
                passed = 5.0 + marks[1:] + 5.0 * (marks[-1] - reach)
            return (np.asarray(c.times) - begin - np.concatenate([[0.0], passed])) / c.sigma
        blocks.append(([0, 1, 2, at, at + 1], coast))
        at += 2
    for r in tests.races:
        def race(q, r=r):
            time, speed, passed = run_race(tests, r, q[0] * q[3], q[1], q[2], shape)
            out = [(q[3] - 1) / scatter]
            if r.time is not None:
                out.append((r.time - time) / r.time_sigma)
            if r.speed is not None:
                out.append((r.speed - speed) / r.speed_sigma)
            if r.marks:
                out += list((np.asarray(r.times) - q[4] - passed) / r.sigma)
            return np.array(out)
        blocks.append(([0, 1, 2, at] + ([at + 1] if r.marks else []), race))
        at += 2 if r.marks else 1
    return blocks


def _residuals(p, blocks):
    return np.concatenate([block(p[which]) for which, block in blocks])


def _jacobian(p, blocks, steps):
    """Central differences, each run only against what it depends on."""
    rows = []
    for which, block in blocks:
        part = bench.sensitivities(block, p[which], steps[which])
        row = np.zeros((len(part), len(p)))
        row[:, which] = part
        rows.append(row)
    return np.vstack(rows)


def _covariance(jacobian, tests):
    """Of (thrust, drag area, friction); without a race nothing is known about the thrust."""
    if tests.races:
        return bench.covariance(jacobian, 1.0)[:3, :3]
    cov = np.full((3, 3), np.nan)
    cov[1:, 1:] = bench.covariance(np.delete(jacobian, 0, axis=1), 1.0)[:2, :2]
    return cov


def passing_error(marks, times, frames_per_second, mark_error_m=0.005):
    """Standard error of each passing time: the camera's frames, and tape that is not exactly on the metre."""
    marks, times = np.asarray(marks, float), np.asarray(times, float)
    return np.hypot(bench.frame_error(frames_per_second), mark_error_m / np.gradient(marks, times))


def fit(tests, thrust_curve="stand", scatter=CARTRIDGE_SCATTER):
    """The Forces that explain all tests best."""
    if not tests.coasts and not any(r.speed is not None or r.marks for r in tests.races):
        raise ValueError("Finish times alone cannot tell drag from friction. Add a coast, or the speed at the finish line.")
    blocks = _blocks(tests, curve(thrust_curve), scatter)
    own, own_steps = _starts(tests)
    steps = np.array([*STEPS, *own_steps])
    low = np.array([0.2, 0.0, 0.0] + [-np.inf if s == 1e-6 else 0.0 for s in own_steps])
    high = np.array([3.0, 200.0, 3.0] + [np.inf] * len(own))
    best = None
    for area, friction in ((15.0, 0.3), (35.0, 0.03)):       # from both stories, so that neither is favoured
        found = least_squares(_residuals, [1.0, area, friction, *own], lambda p, b: _jacobian(p, b, steps), args=(blocks,),
                              bounds=(low, high), x_scale="jac", xtol=1e-9, ftol=1e-9, gtol=1e-9, max_nfev=100)
        if best is None or found.cost < best.cost:
            best = found
        free = len(best.fun) - len(best.x)
        if 2 * best.cost < 3 * max(free, 1):        # already explains everything
            break
    cov = _covariance(_jacobian(best.x, blocks, steps), tests)
    misfit = float(2 * best.cost / free) if free > 0 else math.nan
    thrust = best.x[0] if tests.races else math.nan
    return Forces(thrust, best.x[1], best.x[2], tuple(np.sqrt(np.diag(cov))), cov, misfit, thrust_curve)


def plan(tests, truth=(1.0, 25.0, 0.1), scatter=CARTRIDGE_SCATTER, thrust_curve="stand"):
    """Standard errors that tests of this kind would give, whatever they measure: (thrust, drag area cm2, friction N)."""
    own, own_steps = _starts(tests)
    jacobian = _jacobian(np.array([*truth, *own]), _blocks(tests, curve(thrust_curve), scatter), np.array([*STEPS, *own_steps]))
    return tuple(np.sqrt(np.diag(_covariance(jacobian, tests))))


def worth(tests, forces, race=Race()):
    """Finish time of the fitted car (s), and ms per gram and per 1 % of drag."""
    shape = curve(forces.curve)
    def time(extra_kg=0.0, drag=1.0):
        car = replace(tests, body_kg=tests.body_kg + extra_kg)
        return run_race(car, race, forces.thrust, forces.drag_area_cm2 * drag, forces.friction_n, shape)[0]
    return time(), 1e3 * (time(1e-3) - time(-1e-3)) / 2, 1e3 * (time(drag=1.01) - time(drag=0.99)) / 2


def read(path):
    """Tests from a file like EXAMPLE."""
    with open(path, "rb") as file:
        given = tomllib.load(file)
    try:
        car, sky = given["car"], given.get("air", {})
        radius = 0.5e-3 * car["wheel_diameter_mm"]
        empty = car["empty_cartridge_g"]
        rho = air.density(sky.get("temperature_c", 20.0), sky.get("pressure_hpa", 1013.25), sky.get("humidity_pct", 50.0))
        def filmed(run):
            marks, times = tuple(run.get("marks_m", ())), tuple(run.get("times_s", ()))
            if not marks and not times:
                return (), (), 1.0
            if len(marks) != len(times) or len(marks) < 3:
                raise ValueError("Each filmed run needs as many times as marks, and at least three.")
            if (np.diff(marks) <= 0).any() or (np.diff(times) <= 0).any():
                raise ValueError("Marks and times must increase along the track.")
            return marks, times, passing_error(marks, times, run.get("frames_per_second", 240), run.get("mark_error_m", 0.005))
        coasts = tuple(Coast(*filmed(c)) for c in given.get("coast", []))
        races = tuple(Race(r.get("time_s"), r.get("speed_m_s"), r.get("speed_error_m_s", 0.1), r.get("time_error_s", 2e-3),
                           r["filled_cartridge_g"] - empty if "filled_cartridge_g" in r else 8.04, *filmed(r)) for r in given.get("race", []))
        tests = Tests((car["mass_g"] + empty) * 1e-3, 4 * car["wheel_inertia_g_cm2"] * 1e-7 / radius ** 2, rho, coasts, races)
    except KeyError as missing:
        raise ValueError(f"The file has no {missing}.") from None
    from .. import plausible
    plausible.check({"mass_g": car["mass_g"], "wheel_diameter_mm": car["wheel_diameter_mm"], "wheel_inertia_g_cm2": car["wheel_inertia_g_cm2"]})
    for race in races:
        if not 5.0 < race.gas_g < 10.0:
            raise ValueError(f"A cartridge cannot hold {race.gas_g:.1f} g of CO2. Check the filled and empty weights.")
    return tests


def describe(tests, forces):
    """What the tests say, in words."""
    f, (s_thrust, s_area, s_friction) = forces, forces.errors
    out = [f"Drag area   {f.drag_area_cm2:6.1f} +- {s_area:.1f} cm2",
           f"Friction    {f.friction_n:6.4f} +- {s_friction:.4f} N"]
    if tests.races:
        out.append(f"Thrust      {f.thrust:6.3f} +- {s_thrust:.3f} times the {'published stand curve' if f.curve == 'stand' else 'curve of the paper'}")
    out.append("")
    if s_area > 5 and s_friction > 0.05:
        out.append("These tests do not settle drag against friction yet. A slow coast (about 4 m/s) beside a fast one would.")
    else:
        for name, area in CLAIMS:
            off = abs(f.drag_area_cm2 - area) / s_area
            out.append(f"Drag of {name} ({area} cm2): " + ("fits" if off < 2 else f"does not fit, {off:.0f} standard errors away"))
    if math.isfinite(f.misfit) and f.misfit > 2.5:
        out.append(f"The model misses the measurements by {math.sqrt(f.misfit):.1f} times their error: check the marks and times, or something is missing in the model.")
    if tests.races:
        time, gram, percent = worth(tests, f)
        out += ["", f"With these forces the car needs {time:.3f} s with an average cartridge. 1 g is worth {gram:.1f} ms and 1 % of drag {percent:.1f} ms."]
    return "\n".join(out)


def picture(tests, forces, path):
    """Drag against friction: what each kind of test allows, and where all of them meet."""
    from ..figures.style import AQUA, BLUE, INK, ORANGE, SURFACE, head, plt, save
    figure, axis = plt.subplots(figsize=(10, 5.6))
    figure.subplots_adjust(left=0.065, right=0.975, top=0.82, bottom=0.105)
    head(figure, "How much is drag, how much is friction?", "Each area is what one kind of test allows, with 95 % confidence. The answer is where they cross.")
    def ellipse(cov, centre, colour, name):
        angle = np.linspace(0, 2 * np.pi, 400)
        values, vectors = np.linalg.eigh(cov / np.outer((1.0, 0.01), (1.0, 0.01)))
        ring = (vectors * 2.45 * np.sqrt(np.maximum(values, 0))) @ np.array([np.cos(angle), np.sin(angle)])
        axis.fill(centre[0] + ring[0], centre[1] + 0.01 * ring[1], color=colour, alpha=0.28, lw=0)
        axis.plot(centre[0] + ring[0], centre[1] + 0.01 * ring[1], color=colour, lw=1.6, label=name)
    centre = (forces.drag_area_cm2, forces.friction_n)
    truth = (forces.thrust if tests.races else 1.0, *centre)
    for part, colour, name in ((replace(tests, races=()), ORANGE, "Coasts"), (replace(tests, coasts=()), AQUA, "Races")):
        if not (part.coasts or part.races) or not (tests.coasts and tests.races):
            continue
        own, own_steps = _starts(part)
        jacobian = _jacobian(np.array([*truth, *own]), _blocks(part, curve(forces.curve), CARTRIDGE_SCATTER), np.array([*STEPS, *own_steps]))
        if not part.races:
            jacobian = np.delete(jacobian, 0, axis=1)
            cov = bench.covariance(jacobian, 1.0)[:2, :2]
        else:
            jacobian = np.vstack([jacobian, np.eye(1, jacobian.shape[1]) / 0.2])       # thrust known to 20 %
            cov = bench.covariance(jacobian, 1.0)[1:3, 1:3]
        ellipse(cov, centre, colour, name + (", thrust known to 20 %" if part.races else ""))
    ellipse(forces.cov[1:, 1:], centre, BLUE, "All tests together")
    axis.plot(*centre, "o", ms=9, color=BLUE, mec=SURFACE, mew=1.6)
    for name, area, friction in (("the paper, car A", 40.4, 0.017), ("the paper, car B", 26.6, 0.014), ("the website", 10.6, 0.504)):
        axis.plot(area, friction, "o", ms=7, color=INK, mec=SURFACE, mew=1.5)
        axis.annotate(name, (area, friction), (8, 5), textcoords="offset points", color=INK)
    axis.set_xlim(0, 50), axis.set_ylim(0, 0.6), axis.set_xlabel("drag area, cm²"), axis.set_title("Friction, N")
    axis.legend(loc="upper right", handlelength=1.4)
    save(figure, path)


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(prog="sim4stem track", description="Thrust, drag and friction from your own track tests.")
    parser.add_argument("file", nargs="?", help="your tests; --example prints one to fill in")
    parser.add_argument("--example", action="store_true", help="print a file to fill in")
    parser.add_argument("--plan", action="store_true", help="only say how well tests like these would work")
    parser.add_argument("--curve", choices=["stand", "paper"], default="stand", help="shape of the thrust curve")
    parser.add_argument("--picture", help="draw drag against friction into this file")
    given = parser.parse_args(argv)
    if given.example:
        print(EXAMPLE, end="")
        return 0
    if not given.file:
        parser.error("give a file with your tests, or --example")
    try:
        tests = read(given.file)
        if given.plan:
            thrust, area, friction = plan(tests)
            print(f"Tests like these would give the drag area to +-{area:.1f} cm2 and friction to +-{friction:.4f} N"
                  + (f", thrust to +-{100 * thrust:.0f} %." if tests.races else "."))
            return 0
        forces = fit(tests, given.curve)
        print(describe(tests, forces))
        if given.picture:
            picture(tests, forces, given.picture)
    except (OSError, ValueError) as problem:
        parser.error(str(problem))
    return 0


if __name__ == "__main__":
    main()
