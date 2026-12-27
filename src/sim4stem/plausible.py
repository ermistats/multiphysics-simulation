# © 2026 Ermis Tatsis. All rights reserved.
"""Is this input a car? Wrong units and mixed-up quantities give a normal-looking time, so they are caught here.

Outside the first pair of limits the number cannot be meant and is refused. Outside the second pair it
is possible but unusual, and the caller gets a note to show. The limits are assumed, wide on purpose.
"""

import math

# input: (name, unit, refused below / above, noted below / above, what usually went wrong)
LIMITS = {
    "mass_g": ("Car mass", "g", 15, 300, 48, 72, "Is it in grams, and without the cartridge? The rules ask for 48.0 g at least."),
    "drag_ref_n": ("Air drag", "N", 1e-3, 10, 0.15, 1.6, "It is the force at 20 m/s and 1.22 kg/m3, in newtons."),
    "incline_percent": ("Start grade", "%", 0, 60, 0, 10, "It is the slope at which the loaded car starts to roll, in percent."),
    "wheel_diameter_mm": ("Wheel diameter", "mm", 5, 100, 25, 36, "Is it the diameter and not the radius, in millimetres?"),
    "wheel_inertia_g_cm2": ("Wheel inertia", "g cm2", 0, 200, 0.5, 8, "It is for one wheel, in g cm2."),
    "temperature_c": ("Cartridge temperature", "\u00b0C", -40, 30.5, 5, 28, "It is in degrees Celsius; CO2 has no liquid above 31."),
}


def check(flat):
    """Raise ValueError for an impossible input; return notes for the unusual ones. Unknown names are left alone."""
    notes = []
    for key, (name, unit, low, high, usual_low, usual_high, hint) in LIMITS.items():
        if key not in flat:
            continue
        value = flat[key]
        if not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f"{name} of {value:g} {unit} is not possible here. {hint}")
        if not usual_low <= value <= usual_high:
            notes.append(f"{name} of {value:g} {unit} is unusual. {hint}")
    return notes
