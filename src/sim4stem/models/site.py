# © 2026 Ermis Tatsis. All rights reserved.
"""The two calibrated models that run on the STEM Racing Greece simulator.

Both use the adiabatic Span-Wagner blowdown tables (cartridge/table.py) and the fast
race solver. Unlike the paper's model (models/paper.py) each has one number fitted to
2025 race times: Primary its thrust efficiency, Secondary a constant mechanical force.
They are kept here as fixed references: tests/test_site_models.py pins their times.
"""

from .. import air
from ..cartridge import table
from ..dynamics import fastrace

TRACK_M = 20.0


def _race(cartridge, filled_g, efficiency, dry_mass_g, wheel_mass_g, wheel_inertia_factor, drag_area_cm2,
          rolling_coefficient, force_n, temperature_c, cartridge_temperature_c, pressure_hpa, humidity_pct, gas_constant):
    profile = table.profile(cartridge_temperature_c, efficiency, pressure_hpa * 100, cartridge)
    rho = air.density(temperature_c, pressure_hpa, humidity_pct, gas_constant)
    finished, time_s, finish_speed, peak_speed = fastrace.race_profile(
        profile, (dry_mass_g + filled_g) / 1000, profile.propellant_kg, wheel_mass_g * wheel_inertia_factor / 1000,
        0.5 * rho * drag_area_cm2 * 1e-4, rolling_coefficient, force_n, TRACK_M)
    return {"finished": finished, "time_s": time_s, "finish_speed": finish_speed, "peak_speed": peak_speed}


def primary(dry_mass_g=25.0, wheel_mass_g=6.0, wheel_inertia_factor=0.5, drag_area_cm2=12.0, rolling_coefficient=0.02,
            force_n=0.0, temperature_c=20.0, cartridge_temperature_c=20.0, pressure_hpa=1013.25, humidity_pct=50.0,
            efficiency=0.95300072):
    """primary-greece-v3: 4 g cartridge, thrust efficiency fitted to seven 2025 cars."""
    return _race("4g", 26.34, efficiency, dry_mass_g, wheel_mass_g, wheel_inertia_factor, drag_area_cm2,
                 rolling_coefficient, force_n, temperature_c, cartridge_temperature_c, pressure_hpa, humidity_pct, 287.05)


def secondary(dry_mass_g=48.0, wheel_mass_g=5.38, wheel_inertia_factor=0.812, drag_area_cm2=10.6,
              rolling_coefficient=0.005, force_n=0.504, temperature_c=18.0, cartridge_temperature_c=18.0,
              pressure_hpa=1013.25, humidity_pct=43.0, efficiency=1.2173):
    """secondary-greece-v2: 8 g cartridge, constant mechanical force fitted to seven 2025 cars."""
    return _race("8g", 29.2, efficiency, dry_mass_g, wheel_mass_g, wheel_inertia_factor, drag_area_cm2,
                 rolling_coefficient, force_n, temperature_c, cartridge_temperature_c, pressure_hpa, humidity_pct, 287.058)
