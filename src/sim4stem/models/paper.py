# © 2026 Ermis Tatsis. All rights reserved.
"""The model of "A Physics-Based Simulator for CO2-Powered STEM Racing Cars" (draft v6).

Isothermal real-fluid cartridge, HEM outlet, external CFD drag, incline-start resistance and
CAD wheel inertia. No parameter is fitted to race times.
"""

from functools import lru_cache

from ..cartridge.hem import IsothermalHEM
from ..dynamics.trajectory import Car, race


@lru_cache(maxsize=8)
def cartridge(temperature_c=18.0, gas_g=8.038889, volume_ml=10.4, opening_mm=1.01, nodes=150):
    return IsothermalHEM(gas_g, volume_ml, temperature_c + 273.15, opening_mm, nodes=nodes)


# Printed in full in the manuscript (section 5). Car B's wheel diameter is not printed; only
# its equivalent rotational mass, 5.211 g, enters the equations, so any diameter with that mass does.
CAR_A = Car(mass_g=49.26, drag_ref_n=0.985, incline_percent=2.25, wheel_diameter_mm=28.24, wheel_inertia_g_cm2=2.816, name="A")
CAR_B = Car(mass_g=48.38, drag_ref_n=0.648, incline_percent=1.84, wheel_diameter_mm=28.30,
            wheel_inertia_g_cm2=5.211e-3 * (0.5 * 28.30e-3) ** 2 / 4 / 1e-7, name="B")


def simulate(car=CAR_A, **settings):
    return race(car, cartridge(**settings))
