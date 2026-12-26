# © 2026 Ermis Tatsis. All rights reserved.
"""Moist-air density (Buck saturation pressure, ideal-gas mixture)."""

import math


def density(temperature_c, pressure_hpa=1013.25, humidity_pct=50.0, dry_gas_constant=287.058):
    saturation = 611.21 * math.exp((18.678 - temperature_c / 234.5) * temperature_c / (257.14 + temperature_c))
    vapour = humidity_pct / 100 * saturation
    kelvin = temperature_c + 273.15
    return (pressure_hpa * 100 - vapour) / (dry_gas_constant * kelvin) + vapour / (461.495 * kelvin)
