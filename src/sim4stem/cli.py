# © 2026 Ermis Tatsis. All rights reserved.
"""Physics engine for CO2-powered STEM Racing cars. Without options every command uses the car of models/car.py.

    sim4stem race       one car: finish time, speeds, thrust
    sim4stem explain    where its time goes and what each input is worth
    sim4stem compare    why one car beats another: --with drag=0.8 --with mass=48
    sim4stem mesh       a 3D model in, the engine's inputs and rule checks out
    sim4stem versions   two 3D models of one car: what moved, and what each move is worth
    sim4stem lightest   the lightest body the rules allow, and which grams to take out first
    sim4stem search     bend your own car, fly each shape in the fine wind tunnel and learn which is faster (GPU)
    sim4stem cartridge  the same race with every cartridge model, simplest to fullest
    sim4stem effects    what slip, lift-off, weave, bearings and joints cost
    sim4stem full       every layer of physics in one race, added one by one
    sim4stem track      thrust, drag and friction from your own track tests
    sim4stem pictures   simulate again and draw the pictures of the README (needs a Mac's GPU for the air)
"""

import argparse
from importlib import import_module

from . import plausible
from .models import car as real, paper

CAR = {     # option: (field of Car and of analysis.ensemble, help)
    "mass": ("mass_g", "car without cartridge, g"),
    "drag": ("drag_ref_n", "drag at 20 m/s and 1.22 kg/m3, N"),
    "incline": ("incline_percent", "grade at which it starts to roll, percent"),
    "wheel": ("wheel_diameter_mm", "wheel diameter, mm"),
    "inertia": ("wheel_inertia_g_cm2", "one wheel, g cm2"),
}
ELSEWHERE = {"mesh": ("geometry.report", "a 3D model in, the engine's inputs and rule checks out"),
             "versions": ("geometry.versions", "two 3D models of one car: what moved, and what each move is worth"),
             "lightest": ("geometry.lightest", "the lightest body the rules allow, and which grams to take out first"),
             "search": ("analysis.search", "bend your own car, fly each shape and learn which is faster"),
             "cartridge": ("cartridge.closures", "the same race with every cartridge model"),
             "effects": ("mechanics.study", "what slip, lift-off, weave, bearings and joints cost"),
             "full": ("models.full", "every layer of physics in one race, added one by one"),
             "track": ("mechanics.track", "thrust, drag and friction from your own track tests"),
             "pictures": ("figures.__main__", "simulate again and draw the pictures of the README")}


def _flat(given):
    from .analysis import ensemble
    return ensemble.inputs(**_given(given))


def _change(text):
    name, _, value = text.partition("=")
    if name != "temperature" and name not in CAR:
        raise argparse.ArgumentTypeError(f"{name!r} is not one of {', '.join([*CAR, 'temperature'])}")
    try:
        return ("temperature_c" if name == "temperature" else CAR[name][0]), float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} needs a number, as in drag=0.8") from None


def _usable(flat):
    for note in plausible.check(flat):
        print(f"Check this: {note}")


def _given(given):
    return {**{field: getattr(given, option) for option, (field, _) in CAR.items()}, "temperature_c": given.temperature}


def _race(given):
    car = paper.Car(*(getattr(given, option) for option in CAR))
    run = paper.simulate(car, temperature_c=given.temperature)
    print(f"finish      {run.finish_time:.4f} s at {run.finish_speed:.2f} m/s")
    print(f"peak speed  {run.peak_speed:.2f} m/s at {run.peak_speed_at:.2f} m")
    print(f"peak thrust {run.thrust.max():.2f} N, liquid gone at {run.knee_time:.4f} s ({run.knee_at:.2f} m)")


def _explain(given):
    from .analysis.explain import explain_run
    from .analysis.sensitivity import sensitivities
    flat = _flat(given)
    print("\n".join(explain_run(flat).sentences + [""] + sensitivities(flat).sentences()))


def _compare(given):
    from .analysis.explain import explain_difference
    first = _flat(given)
    _usable(dict(given.changes))
    print("\n".join(explain_difference(first, {**first, **dict(given.changes)}, names=("this car", "the changed car")).sentences))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="sim4stem", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, run, text in (("race", _race, "one car with the paper's untuned model"),
                            ("explain", _explain, "where its time goes and what each input is worth"),
                            ("compare", _compare, "why the changed car is faster or slower")):
        command = commands.add_parser(name, help=text, description=text)
        command.set_defaults(run=run)
        for option, (field, meaning) in CAR.items():
            command.add_argument(f"--{option}", type=float, default=getattr(real.CAR, field), help=meaning)
        command.add_argument("--temperature", type=float, default=18.0, help="cartridge, C")
    command.add_argument("--with", dest="changes", action="append", type=_change, required=True, metavar="NAME=VALUE",
                         help="what differs in the changed car; may be repeated")
    for name, (_, text) in ELSEWHERE.items():
        commands.add_parser(name, help=text, add_help=False)
    given, rest = parser.parse_known_args(argv)
    if given.command in ELSEWHERE:
        return import_module(f".{ELSEWHERE[given.command][0]}", __package__).main(rest) or 0
    if rest:
        parser.error(f"unrecognized arguments: {' '.join(rest)}")
    try:
        _usable(_given(given))
        given.run(given)
    except ValueError as problem:
        parser.error(str(problem))
    return 0
