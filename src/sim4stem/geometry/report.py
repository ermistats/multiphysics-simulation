# © 2026 Ermis Tatsis. All rights reserved.
"""python -m sim4stem.geometry car.stl --density body=0.16 --density wheel=1 --density '*=0.527' --drag 0.404 --incline 2.25"""

import argparse

from .. import plausible
from ..models import paper
from . import rules
from .car import analyse, engine_car, missing


def describe(car, checks=()):
    """The analysis as plain text."""
    low, high = car.mesh.bounds
    lines = [f"Size          {1e3 * (high[0] - low[0]):.1f} x {1e3 * (high[1] - low[1]):.1f} x {1e3 * (high[2] - low[2]):.1f} mm (length, width, height), read in {car.unit}",
             f"Surface       {car.health.triangles} triangles, {len(car.bodies)} bodies, {'closed' if car.health.closed else 'NOT closed'}",
             f"Frontal area  {car.frontal_area * 1e4:.2f} cm2 (changes by {car.frontal_area_change * 1e4:.3f} cm2 at twice the resolution)",
             f"Wetted area   {car.wetted_area * 1e4:.1f} cm2 without the chamber; faces where bodies touch are counted",
             f"Wheelbase     {car.wheelbase * 1e3:.2f} mm", "",
             "Body                          role       volume cm3   mass g   centre x, y, z mm"]
    for b in car.bodies:
        mass = "     ?" if b.mass is None else f"{b.mass * 1e3:6.2f}"
        x, y, z = b.moments.centre * 1e3 + 0.0
        lines.append(f"{b.name[:28]:30s}{b.role:10s}{b.moments.volume * 1e6:11.3f}   {mass}   {x:.1f}, {y:.1f}, {z:.1f}")
    lines += ["", "Wheel          diameter mm   width mm   I g cm2   I/(m r^2)   run-out mm"]
    for w in car.wheels:
        turning = "      ?" if w.inertia is None else f"{w.inertia * 1e7:7.3f}"
        factor = "    ?" if w.inertia_factor is None else f"{w.inertia_factor:5.3f}"
        lines.append(f"{w.axle + ' ' + w.side:15s}{2e3 * w.radius:11.3f}{w.contact_width * 1e3:11.2f}   {turning}{factor:>12s}{w.run_out * 1e3:13.3f}")
    if car.mass_properties:
        mass, centre, tensor = car.mass_properties
        lines += ["", f"Mass          {mass * 1e3:.2f} g without a cartridge, centre {centre[0] * 1e3:.1f} mm behind the front axle, {centre[2] * 1e3:.1f} mm above the track",
                  "Inertia       roll {:.0f}, pitch {:.0f}, yaw {:.0f} g cm2".format(*(tensor[k, k] * 1e7 for k in range(3)))]
        if car.chamber:
            axle, thrust = car.lifting_thrust()
            lines += ["Axle loads    front {:.2f} N, rear {:.2f} N at rest with a full cartridge".format(*car.axle_loads()),
                      f"              the {axle} wheels would lift at a thrust of {thrust:.1f} N at launch"]
    if checks:
        lines += ["", f"Against the {rules.SOURCE} (a measurement of the model, not a ruling)"]
        for c in checks:
            limits = f"{'' if c.low is None else format(c.low, 'g')}..{'' if c.high is None else format(c.high, 'g')} {c.unit}"
            verdict = {True: "", False: "OUTSIDE", None: "cannot tell"}[c.inside]
            value = "?" if c.value is None else "nothing there" if c.value == float("inf") else f"{c.value:.2f}"
            lines.append(f"  {c.article:8s}{c.title:42s}{value:>14s}   {limits:16s}{verdict}")
        lines += ["  Not measured: " + ", ".join(rules.NOT_MEASURED)]
    lines += ["", *("Note: " + w for w in car.warnings), "", "Still needed from elsewhere:", *("  - " + m for m in missing(car))]
    return "\n".join(lines)


def _pairs(items):
    return {name: float(value) for name, _, value in (item.rpartition("=") for item in items or [])}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m sim4stem.geometry", description=__doc__)
    parser.add_argument("file", help="STL or OBJ of the assembled car, wheels as separate bodies")
    parser.add_argument("--unit", choices=["mm", "cm", "in", "m"])
    parser.add_argument("--density", action="append", metavar="NAME=G_PER_CM3", help="by body name or role (wheel, axle, body, part, *)")
    parser.add_argument("--weighed", action="append", metavar="NAME=G", help="mass of one such body on the scales")
    parser.add_argument("--mass", type=float, help="weighed car without its cartridge, g")
    parser.add_argument("--drag", type=float, help="drag at 20 m/s and 1.22 kg/m3, N")
    parser.add_argument("--incline", type=float, help="grade at which it starts to roll, percent")
    given = parser.parse_args(argv)
    try:
        car = analyse(given.file, given.unit, _pairs(given.density), _pairs(given.weighed))
    except ValueError as problem:
        parser.error(str(problem))
    print(describe(car, rules.check(car)))
    if given.drag is None or given.incline is None:
        print("\nNo finish time: give --drag and --incline.")
        return 0
    try:
        ready = engine_car(car, given.drag, given.incline, given.mass)
        for note in plausible.check(vars(ready)):
            print(f"Check this: {note}")
    except ValueError as problem:
        parser.error(str(problem))
    run = paper.simulate(ready)
    print(f"\nFinish time   {run.finish_time:.4f} s at {run.finish_speed:.2f} m/s (the paper's model; drag and incline as given)")
    return 0
