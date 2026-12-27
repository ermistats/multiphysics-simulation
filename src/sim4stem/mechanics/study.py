# © 2026 Ermis Tatsis. All rights reserved.
"""What the body effects are worth on the car (models/car.py).

    python -m sim4stem.mechanics.study [ranking] [launch] [force] [bench]

ranking  the cost of each effect in milliseconds and the constant force that costs the same
launch   sliding, lift-off and the weave
force    what the website model's 0.50 N turns into with other drag areas, for two cars with a measured time
bench    what tests can resolve
The ranges are assumed unless a comment says otherwise.
"""

import argparse
from dataclasses import replace
from functools import cached_property
import math
from types import SimpleNamespace

import numpy as np
from scipy.optimize import brentq

from .. import air
from ..cartridge import table
from ..models import paper, site
from . import bench
from .lateral import Alignment, weave
from .resistance import BallBearing, HardWheel, Measured, PlainBush, TestedWheel, Toe, Together, TrackJoints, Windage
from .tether import Line
from .vehicle import GRAVITY, Chassis, TimedThrust, race

QUICK = {"step": 5e-3, "rtol": 1e-6, "atol": 1e-8, "samples": 800}      # within 0.01 ms of the default settings
GRIP = (0.36, 0.30)
SITE_CDA_CM2, SITE_SCALE, SITE_FORCE_N = 10.6, 1.2173, 0.504    # docs/reference/SECONDARY-MODEL.md
MEASURED_S = {"A": 1.1358, "B": 1.1090}                         # the manuscript's Table 3
LIGHT_OIL = 117.17 / 27.84      # published spin times of one wheel, factory lubricant / light machine oil
# (wheel grip, guide friction, resistance of an axle) for World.everything
NOMINAL = (GRIP, 0.3, TestedWheel())
WORST = ((0.6, 0.5), 0.5, Together((TestedWheel(LIGHT_OIL), TrackJoints(0.5), Toe(2.0))))
CREW = (Alignment(0.25, -0.10, 0.2, 0.1, 0.3), Alignment(-0.1, 0.30, -0.3, 0.2, -0.5),
        Alignment(0.1, 0.10, 0.1, -0.3, 0.6))


def grade(car, force_n):
    """The incline (percent) whose constant resistance is this force."""
    return 100 * math.tan(math.asin(force_n / (car.loaded_kg * GRAVITY)))


class World:
    """A car with the paper's propulsion and drag, or with the website's and a constant force."""

    def __init__(self, website_force=None, car=paper.CAR_A, chassis=Chassis()):
        self.car, self.chassis, self.supply, self.rho = car, chassis, paper.cartridge(), 1.22
        if website_force is not None:
            self.rho = air.density(18.0, humidity_pct=43.0)
            self.supply = TimedThrust(table.profile(18.0, SITE_SCALE, 101325, "8g"))
            car = self.car.with_(drag_ref_n=0.5 * self.rho * SITE_CDA_CM2 * 1e-4 * 400, drag_ref_density=self.rho)
            self.car = car.with_(incline_percent=grade(car, website_force))

    def run(self, car=None, supply=None, **settings):
        return race(car or self.car, supply or self.supply, air_density=self.rho, **{**QUICK, **settings})

    @cached_property
    def plain(self):
        return self.run().finish_time

    @cached_property
    def upright(self):
        """The planar car with grip, axle loads and a line, driving straight."""
        return self.run(chassis=self.chassis, grip=GRIP, line=Line())

    def cost(self, against=None, **settings):
        return 1e3 * (self.run(**settings).finish_time - (against or self.plain))

    def on_axles(self, law):
        return self.cost(front=law, rear=law)

    def pushed_back(self, extra_n):
        return self.cost(car=self.car.with_(incline_percent=grade(self.car, self.car.resistance_n + extra_n)))

    def tilted(self, **changes):
        return self.cost(self.upright.finish_time, chassis=self.chassis.with_(**changes), grip=GRIP, line=Line())

    @cached_property
    def force_curve(self):
        forces = np.array([0.0, 0.01, 0.03, 0.06, 0.1, 0.15, 0.2, 0.3, 0.45, 0.6, 0.7])          # the incline it stands for ends at the car's weight, 0.77 N
        return np.array([self.pushed_back(force) for force in forces]), forces

    def equivalent_force(self, cost_ms):
        """The constant force that costs the same time: a straight line below zero, nan above the largest force tried."""
        costs, forces = self.force_curve
        return float(np.interp(cost_ms, costs, forces, right=np.nan) if cost_ms > 0 else cost_ms * forces[1] / costs[1])

    def scaled_thrust(self, factor):
        """The same discharge with a thrust larger by this factor."""
        at = getattr(self.supply, "at", None) or (lambda t, gas: self.supply(gas)[:2])

        def scaled(t, gas):
            flow, thrust = at(t, gas)
            return flow, factor * thrust
        return SimpleNamespace(gas_kg=self.supply.gas_kg, at=scaled)

    def arms(self, chassis):
        """Centre of mass to the front axle, the rear axle and the rear guide (m)."""
        behind = chassis.balance(self.car.mass_g * 1e-3, self.car.cartridge_filled_g * 1e-3,
                                 0.5e-3 * self.car.wheel_diameter_mm)[0]
        return behind, 1e-3 * chassis.wheelbase_mm - behind, 1e-3 * chassis.rear_guide_behind_mm - behind

    def everything(self, grip, guide_friction, law):
        """Cost of slip, lift-off, weave and one resistance law at the same time."""
        line = Line(friction=guide_friction)
        parts = {"chassis": self.chassis, "grip": grip, "line": line, "front": law, "rear": law}
        side = weave(self.run(**parts), CREW[0], line, grip[1], *self.arms(self.chassis))
        return self.cost(**parts, side_drag=side.side_drag())

    def sideways(self, chassis=None, grip=GRIP, line=Line(), rolling=False):
        """(mean cost, its spread, mean guide load, yaw deg, sway mm) of the weave over CREW."""
        chassis = chassis or self.chassis
        parts = {"chassis": chassis, "grip": grip, "line": line}
        base = path = self.run(**parts)
        arms = self.arms(chassis)
        if rolling:     # the same journey with wheels that never slide and keep their standing load
            weight = path.mass * GRAVITY
            path = replace(path, front_rim=path.v, rear_rim=path.v, front_load=weight * arms[1] / sum(arms[:2]),
                           rear_load=weight * arms[0] / sum(arms[:2]))
        rows = []
        for alignment in CREW:
            side = weave(path, alignment, line, grip[1], *arms)
            rows.append((self.cost(base.finish_time, **parts, side_drag=side.side_drag()),
                         np.trapezoid(side.guide_load, side.t) / side.t[-1],
                         math.degrees(np.abs(side.heading).max()), 1e3 * np.abs(side.y).max()))
        mean = np.mean(rows, axis=0)
        return mean[0], np.std(rows, axis=0, ddof=1)[0], *mean[1:]


def ranking(world):
    """(effect with its low / high case, cost of each in ms), largest first."""
    incline, lifted = world.car.resistance_n, [0.3 * Line().lifted_load(height) for height in (1e-3, 5e-3)]
    rows = [
        ("Weave against the line, guide friction 0.15 / 0.5", world.sideways(line=Line(friction=0.15))[0],
         world.sideways(line=Line(friction=0.5))[0]),
        ("The same, wheel grip 0.15 / 0.5 at guide friction 0.3", world.sideways(grip=(0.18, 0.15))[0],
         world.sideways(grip=(0.6, 0.5))[0]),
        ("Ball bearings and wheel windage, published rig: best / light oil", world.on_axles(TestedWheel()),
         world.on_axles(TestedWheel(LIGHT_OIL))),
        ("Ball bearings alone, Palmgren, 10 / 100 mm2/s", world.on_axles(BallBearing(10.0)),
         world.on_axles(BallBearing(100.0))),
        ("Plain bush, 3 mm shaft, friction 0.05 / 0.25", world.on_axles(PlainBush(0.05, 0.05)),
         world.on_axles(PlainBush(0.25, 0.25))),
        ("Wheels slide at launch, grip 0.4 / 0.2, equal axle loads", world.cost(grip=(0.48, 0.4)),
         world.cost(grip=(0.24, 0.2))),
        ("The same with the thrust unloading the rear axle", world.cost(grip=(0.48, 0.4), chassis=world.chassis),
         world.cost(grip=(0.24, 0.2), chassis=world.chassis)),
        (f"Thrust line 30 / 40 mm high instead of {world.chassis.thrust_height_mm:g}", world.tilted(thrust_height_mm=30.0), world.tilted(thrust_height_mm=40.0)),
        ("Cartridge pointing 2 deg down / up", world.tilted(thrust_up_deg=-2.0), world.tilted(thrust_up_deg=2.0)),
        ("Rear aerodynamic lift area -5 / +5 cm2", world.tilted(lift_area_rear_cm2=-5.0), world.tilted(lift_area_rear_cm2=5.0)),
        ("Running friction 0.3 / 1.5 of the incline value", world.pushed_back(-0.7 * incline), world.pushed_back(0.5 * incline)),
        ("Guides hold the line 1.5 / 5 mm too high", world.tilted(guide_rise_mm=1.5), world.tilted(guide_rise_mm=5.0)),
        ("Line picked 1 / 5 mm off the track", *map(world.pushed_back, lifted)),
        ("Toe 0.25 / 2 deg on every wheel, scrub only", world.on_axles(Toe(0.25)), world.on_axles(Toe(2.0))),
        ("Track joints every 2 m, step 0.1 / 0.5 mm", world.on_axles(TrackJoints(0.1)), world.on_axles(TrackJoints(0.5))),
        ("Wheel windage, smooth disc", world.on_axles(Windage()), world.on_axles(Windage())),
        ("Rolling hysteresis, hard / rubbery track", world.on_axles(HardWheel()),
         world.on_axles(HardWheel(modulus_pa=1e7, loss=0.3))),
    ]
    return sorted(rows, key=lambda row: -max(abs(row[1]), abs(row[2])))


def force_needed(car, drag_area_cm2, scale=SITE_SCALE):
    """Constant force that makes the website model return the measured time, and its time without force."""
    def time(force):
        run = site.secondary(car.mass_g, 1e3 * car.rotational_kg, 1.0, drag_area_cm2, 0.0, force, efficiency=scale)
        return run["time_s"] or 9.0
    free = time(0.0)
    return (brentq(lambda force: time(force) - MEASURED_S[car.name], 0.0, 1.2) if free < MEASURED_S[car.name] else None), free


def race_gradient(world):
    """d(race time)/d(c0, c1, c2) in ms per N, N s/m, N s2/m2."""
    steps = ((2e-3, 0, 0), (0, 2e-4, 0), (0, 0, 1e-5))
    return np.array([(world.on_axles(Measured(*step)) - world.on_axles(Measured(*(-c for c in step)))) / (2 * max(step))
                     for step in steps])


def coast_errors(world, speeds, runs=1, fps=240, length=12.0, linear=True):
    """Standard errors of (c0, c1, c2) and of the race time (ms) from coasts filmed at marks 1 m apart.

    linear=False takes c1 as zero instead of finding it.
    """
    empty = world.car.loaded_kg - world.supply.gas_kg + world.car.rotational_kg
    truth = (0.03, 0.0, 0.5 * world.rho * world.car.drag_area_m2)
    marks = np.arange(1.0, length + 0.5)
    size, columns = len(marks) + 1, []
    for k, speed in enumerate(speeds):      # each coast has its own start time and speed
        def model(p):
            return np.concatenate([[p[0]], p[0] + bench.coast_times(marks, p[1], *p[2:], empty)])
        own = bench.sensitivities(model, (0.0, speed, *truth), (1e-6, 1e-4, 1e-4, 1e-5, 1e-6))
        block = np.zeros((size, 2 * len(speeds) + 3))
        block[:, 2 * k:2 * k + 2], block[:, -3:] = own[:, :2], own[:, 2:]
        columns.append(block)
    jacobian = np.vstack(columns)
    if linear:
        cov = bench.covariance(jacobian, bench.frame_error(fps))[-3:, -3:] / runs
    else:
        found = bench.covariance(np.delete(jacobian, -2, axis=1), bench.frame_error(fps))[-2:, -2:] / runs
        cov = np.zeros((3, 3))
        cov[np.ix_((0, 2), (0, 2))] = found
    return np.sqrt(np.diag(cov)), bench.race_error(race_gradient(world), cov)


def film_errors(world, fps=240, speed_only=False):
    """Standard errors of (thrust scale, constant force N, drag area cm2) from one filmed race.

    speed_only uses only the finish time (+-5 ms) and finish speed (+-0.1 m/s), drag area known.
    """
    marks = np.arange(1.0, 20.5)

    def model(p):
        car = world.car.with_(incline_percent=grade(world.car, p[1]), drag_ref_n=world.car.drag_ref_n * p[2]
                              / (1e4 * world.car.drag_area_m2))
        supply = TimedThrust(table.profile(18.0, p[0], 101325, "8g"))
        run = race(car, supply, air_density=world.rho, **{**QUICK, "samples": 2400})
        if speed_only:
            return np.array([run.finish_time / 5e-3, run.finish_speed / 0.1])
        return p[3] + np.interp(marks, run.x, run.t)
    values = (SITE_SCALE, world.car.resistance_n, 1e4 * world.car.drag_area_m2, 0.0)
    jacobian = bench.sensitivities(model, values, (0.01, 0.01, 0.3, 1e-4))
    if speed_only:
        return np.sqrt(np.diag(bench.covariance(jacobian[:, :2], 1.0)))
    return np.sqrt(np.diag(bench.covariance(jacobian, bench.frame_error(fps))))[:3]


def _own(website_force=None):
    from ..models.car import CAR, CHASSIS
    return World(website_force, CAR, CHASSIS)


def _worlds():
    """The car with the paper's propulsion, and with the website's and only the friction of the incline test."""
    ours = _own()
    return ours, _own(ours.car.resistance_n)


def show_ranking():
    ours, bare = _worlds()
    print(f"The car without the extra effects: paper {ours.plain:.4f} s, website propulsion with the incline force {bare.plain:.4f} s")
    print(f"{'effect: low / high case':68s}{'paper, ms':>16s}{'website, ms':>16s}{'same as, N':>17s}")
    theirs = {row[0]: row[1:] for row in ranking(bare)}
    for name, *costs in ranking(ours):
        cells = [f"{cost:+7.1f}" for cost in (*costs, *theirs[name])]
        cells += [f"{bare.equivalent_force(cost):+7.3f}" for cost in theirs[name]]
        print(f"{name:68s} {cells[0]} {cells[1]} {cells[2]} {cells[3]}  {cells[4]} {cells[5]}", flush=True)
    for name, setting in (("All at once, nominal: grip 0.3, guides 0.3, best bearings", NOMINAL),
                          ("All at once, worst: grip 0.5, guides 0.5, light oil, joints, toe", WORST)):
        costs = [world.everything(*setting) for world in (ours, bare)]
        print(f"{name:68s} {costs[0]:+15.1f} {costs[1]:+15.1f}  {bare.equivalent_force(costs[1]):+15.3f}")


def show_launch():
    for name, world in zip(("paper", "website"), _worlds()):
        up = world.upright
        early = np.searchsorted(up.x, 1.0)
        turned = np.trapezoid(up.rear_rim[:early], up.t[:early]) / up.x[early - 1]
        need = np.max((world.run().front_track + world.run().rear_track)[:200]) / (world.car.loaded_kg * GRAVITY)
        print(f"{name}: grip needed to roll {need:.2f}; at grip {GRIP[1]} the front rolls after "
              f"{up.sliding_until('front'):.2f} s, the rear after {up.sliding_until('rear'):.2f} s and turns {turned:.0%} "
              f"of a rolling wheel over the first metre; rear in the air {up.lifted_time:.2f} s, nose down "
              f"{math.degrees(up.pitch.max()):.1f} deg")
        for grip in (0.2, 0.3, 0.4):
            pair = (1.2 * grip, grip)
            slide = world.cost(chassis=world.chassis, grip=pair, line=Line())
            total = slide + world.sideways(grip=pair)[0]
            print(f"  grip {grip}: slide and lift-off {slide:+.1f} ms, with the weave {total:+.1f} ms", flush=True)
        for label, settings in (("as assumed", {}), ("thrust line 30 mm", {"chassis": world.chassis.with_(thrust_height_mm=30.0)}),
                                ("wheels never slide or unload", {"rolling": True})):
            cost, spread, load, yaw, sway = world.sideways(**settings)
            print(f"  weave, {label}: {cost:+.1f} ms (sd {spread:.1f}), guide load {load:.2f} N, yaw {yaw:.1f} deg, "
                  f"sway {sway:.0f} mm", flush=True)


def show_force():
    print("Force that the website model needs to return the measured time")
    for car in (paper.CAR_A, paper.CAR_B):
        for scale in (SITE_SCALE, 1.1):
            for area in (SITE_CDA_CM2, 15.0, 20.0, 1e4 * car.drag_area_m2):
                force, free = force_needed(car, area, scale)
                needed = f"{force:.3f} N" if force is not None else "none"
                print(f"  car {car.name}, thrust scale {scale}, drag area {area:4.1f} cm2: {needed}; "
                      f"{free:.4f} s without force, measured {MEASURED_S[car.name]} s")


def show_bench():
    for name, world in (("paper", _worlds()[0]), ("website, calibrated", _own(SITE_FORCE_N))):
        gradient = race_gradient(world)
        per_cm2 = 0.5 * world.rho * 1e-4
        print(f"{name}: {gradient[0]:.0f} ms/N, {gradient[1]:.0f} ms/(N s/m), {gradient[2] * per_cm2:.2f} ms/cm2; 5 ms is "
              f"{5 / gradient[0]:.4f} N, {5 / gradient[1]:.5f} N s/m, {5 / gradient[2] / per_cm2:.2f} cm2")
        thrust = world.cost(supply=world.scaled_thrust(1.01)) - world.cost(supply=world.scaled_thrust(0.99))
        spin = world.car.wheel_inertia_g_cm2
        inertia = world.cost(car=world.car.with_(wheel_inertia_g_cm2=1.1 * spin))
        print(f"  thrust {thrust / 2:.1f} ms per 1 %, wheel inertia {inertia:+.1f} ms per 10 %, mass "
              f"{world.cost(car=world.car.with_(mass_g=world.car.mass_g + 1)):+.1f} ms per g")
        for label, speeds, runs, linear in (("coast from 12 m/s, constant + drag", (12.0,), 1, False),
                                            ("coasts from 12 and 4 m/s, constant + drag", (12.0, 4.0), 1, False),
                                            ("coasts from 12 and 4 m/s, all three", (12.0, 4.0), 1, True),
                                            ("the pair five times, all three", (12.0, 4.0), 5, True)):
            errors, total = coast_errors(world, speeds, runs, linear=linear)
            print(f"  {label}: c0 +-{errors[0]:.4f} N, c1 +-{errors[1]:.5f} N s/m, drag area +-{errors[2] / per_cm2:.2f} cm2, "
                  f"race +-{total:.1f} ms", flush=True)
    world = _own(SITE_FORCE_N)
    print("One race, website propulsion: errors of thrust scale, constant force (N), drag area (cm2)")
    print("  filmed at 240 fps past a mark every metre:", *(f"{error:.3f}" for error in film_errors(world)))
    print("  finish time +-5 ms and finish speed +-0.1 m/s, drag area known:",
          *(f"{error:.3f}" for error in film_errors(world, speed_only=True)))


SECTIONS = {"ranking": show_ranking, "launch": show_launch, "force": show_force, "bench": show_bench}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m sim4stem.mechanics.study", description="What the body effects are worth on the car.")
    parser.add_argument("sections", nargs="*", metavar="section", help=f"{', '.join(SECTIONS)}; all of them if none is named")
    asked = parser.parse_args(argv).sections
    unknown = [name for name in asked if name not in SECTIONS]
    if unknown:
        parser.error(f"no section {', '.join(unknown)}; there is {', '.join(SECTIONS)}")
    for name in asked or SECTIONS:
        SECTIONS[name]()


if __name__ == "__main__":
    main()
