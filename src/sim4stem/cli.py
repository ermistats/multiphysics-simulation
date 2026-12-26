# © 2026 Ermis Tatsis. All rights reserved.
"""sim4stem race --mass 49.26 --drag 0.985 --incline 2.25 --wheel 28.24 --inertia 2.816"""

import argparse

from .models import paper


def main(argv=None):
    parser = argparse.ArgumentParser(prog="sim4stem", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    race = commands.add_parser("race", help="one car with the paper's untuned model")
    a = paper.CAR_A
    race.add_argument("--mass", type=float, default=a.mass_g, help="car without cartridge, g")
    race.add_argument("--drag", type=float, default=a.drag_ref_n, help="CFD drag at 20 m/s and 1.22 kg/m3, N")
    race.add_argument("--incline", type=float, default=a.incline_percent, help="grade at which it starts to roll, percent")
    race.add_argument("--wheel", type=float, default=a.wheel_diameter_mm, help="wheel diameter, mm")
    race.add_argument("--inertia", type=float, default=a.wheel_inertia_g_cm2, help="one wheel, g cm2")
    race.add_argument("--temperature", type=float, default=18.0, help="cartridge, C")
    given = parser.parse_args(argv)
    run = paper.simulate(paper.Car(given.mass, given.drag, given.incline, given.wheel, given.inertia),
                         temperature_c=given.temperature)
    print(f"finish      {run.finish_time:.4f} s at {run.finish_speed:.2f} m/s")
    print(f"peak speed  {run.peak_speed:.2f} m/s at {run.peak_speed_at:.2f} m")
    print(f"peak thrust {run.thrust.max():.2f} N, liquid gone at {run.knee_time:.4f} s ({run.knee_at:.2f} m)")
    return 0
