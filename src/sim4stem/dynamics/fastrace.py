# © 2026 Ermis Tatsis. All rights reserved.
"""Fast race-time solver for ensembles, sensitivity and what-if comparisons.

The thrust phase is integrated with RK4 exactly like the detailed simulation.
After burnout mass is constant and the only forces are quadratic drag and a
constant resistance (rolling plus bearings), so the remaining motion has an
exact closed form. With inertial mass M, drag factor c = ½ρCdA, resistance F,
a = √(F/c) and k = c·d/M for a remaining distance d:

    v_d² = v₀²·e^{−2k} + a²·(e^{−2k} − 1)          (energy along the track)
    t    = M/√(cF) · atan2(a(v₀ − v_d), a² + v₀·v_d) (from v = a·tan θ)

The car stops first when k ≥ ½·ln(1 + v₀²/a²). Written this way the formulas
stay accurate for tiny resistance or drag and never overflow; F → 0 uses the
limit t = (M/c)(1/v_d − 1/v₀) with v_d = v₀·e^{−k}.
"""

import math

GRAVITY = 9.80665
MAX_TIME_S = 15.0


def coast(distance_left, speed, inertial_mass, drag_factor, resistance):
    """Exact (time, finish speed) to cover distance_left, or None if the car stops."""
    if distance_left <= 0:
        return 0.0, speed
    if not (speed > 0 and math.isfinite(speed)) or not inertial_mass > 0:
        return None
    c, mass, force = max(drag_factor, 0.0), inertial_mass, max(resistance, 0.0)
    if c <= 1e-15:
        # No drag: constant deceleration F/M (or none at all).
        if force <= 1e-15:
            return distance_left / speed, speed
        final_sq = speed * speed - 2 * force * distance_left / mass
        if final_sq <= 0:
            return None
        final = math.sqrt(final_sq)
        return mass * (speed - final) / force, final
    k = c * distance_left / mass
    if force <= 1e-12:
        if k > 700:
            return None
        # (M/c)(1/v_d − 1/v₀) = M/(c·v₀)·(e^k − 1), with expm1 for accuracy at tiny k.
        return mass / (c * speed) * math.expm1(k), speed * math.exp(-k)
    a_sq = force / c
    if k >= 0.5 * math.log1p(speed * speed / a_sq):
        return None
    final_sq = speed * speed * math.exp(-2 * k) + a_sq * math.expm1(-2 * k)
    if final_sq <= 0:
        return None
    final = math.sqrt(final_sq)
    a = math.sqrt(a_sq)
    drop = (speed * speed - final_sq) / (speed + final)
    return mass / math.sqrt(c * force) * math.atan2(a * drop, a_sq + speed * final), final


def stopping_distance(speed, inertial_mass, drag_factor, resistance):
    """Distance covered before stopping from `speed` with no thrust."""
    if resistance <= 1e-12:
        return math.inf
    if drag_factor <= 1e-15:
        return inertial_mass * speed * speed / (2 * resistance)
    return inertial_mass / (2 * drag_factor) * math.log1p(drag_factor * speed * speed / resistance)


def breakaway_time(thrust_fn, knots, burn_time, resistance, impulse_factor=1.0):
    """First time thrust exceeds the resistance at rest (the launch kink), or None.

    Thrust is piecewise linear between knots, so the crossing is solved exactly.
    Adding it as a step boundary keeps RK4 accurate through the launch.
    """
    previous_t, previous_f = 0.0, thrust_fn(0.0)[0] * impulse_factor
    if previous_f > resistance:
        return None
    for knot in list(knots) + [burn_time]:
        if knot <= previous_t:
            continue
        force = thrust_fn(min(knot, burn_time) - 1e-12)[0] * impulse_factor
        if force > resistance:
            if force == previous_f:
                return knot
            return previous_t + (resistance - previous_f) * (knot - previous_t) / (force - previous_f)
        previous_t, previous_f = knot, force
    return None


def race(thrust_fn, knots, burn_time, loaded_mass, propellant_mass, rotational_mass, drag_factor,
         rolling_coefficient, bearing_force, track_length, impulse_factor=1.0, step=0.001):
    """Return (finished, race_time_s, finish_speed_mps, peak_speed_mps).

    thrust_fn(t) -> (thrust_N, expelled_fraction) for 0 ≤ t ≤ burn_time; thrust is
    multiplied by impulse_factor (cartridge-to-cartridge variation in effective
    exhaust velocity) while the expelled propellant mass is unchanged.
    knots are times where the thrust curve has corners; steps never cross them.
    """
    def accel(t, v):
        thrust, fraction = thrust_fn(t)
        mass = loaded_mass - propellant_mass * fraction
        thrust *= impulse_factor
        resistance = rolling_coefficient * mass * GRAVITY + bearing_force
        net = thrust - drag_factor * max(v, 0.0) ** 2 - resistance
        if v <= 0 and net <= 0:
            return 0.0
        return net / (mass + rotational_mass)

    def rk4(t, x, v, h):
        k1 = accel(t, v)
        k2 = accel(t + h / 2, v + h * k1 / 2)
        k3 = accel(t + h / 2, v + h * k2 / 2)
        k4 = accel(t + h, v + h * k3)
        new_v = max(0.0, v + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6)
        v2, v3, v4 = max(0.0, v + h * k1 / 2), max(0.0, v + h * k2 / 2), max(0.0, v + h * k3)
        return x + h * (v + 2 * v2 + 2 * v3 + v4) / 6, new_v

    rest_resistance = rolling_coefficient * loaded_mass * GRAVITY + bearing_force
    launch = breakaway_time(thrust_fn, knots, burn_time, rest_resistance, impulse_factor)
    boundaries = sorted(set(knots) | ({launch} if launch else set()))
    t = x = v = peak = 0.0
    index = 0
    while t < burn_time - 1e-12:
        while index < len(boundaries) and boundaries[index] <= t + 1e-12:
            index += 1
        limit = boundaries[index] if index < len(boundaries) else burn_time
        h = min(step, limit - t, burn_time - t)
        new_x, new_v = rk4(t, x, v, h)
        if new_x >= track_length:
            # Finishing under thrust: solve inside the step with the same RK4.
            lower, upper = 0.0, h
            for _ in range(40):
                middle = (lower + upper) / 2
                if rk4(t, x, v, middle)[0] < track_length:
                    lower = middle
                else:
                    upper = middle
            h = (lower + upper) / 2
            finish_speed = rk4(t, x, v, h)[1]
            return True, t + h, finish_speed, max(peak, finish_speed)
        t, x, v = t + h, new_x, new_v
        peak = max(peak, v)
    # Some propellant can stay in the cartridge when the flow ends.
    final_mass = loaded_mass - propellant_mass * thrust_fn(burn_time)[1]
    result = coast(track_length - x, v, final_mass + rotational_mass, drag_factor,
                   rolling_coefficient * final_mass * GRAVITY + bearing_force)
    if result is None or t + result[0] > MAX_TIME_S:
        return False, None, None, peak
    duration, finish_speed = result
    return True, t + duration, finish_speed, peak


def race_profile(profile, loaded_mass, propellant_mass, rotational_mass, drag_factor,
                 rolling_coefficient, bearing_force, track_length, impulse_factor=1.0):
    """race() specialised for a tabulated thrust profile (server/propulsion.Profile).

    The thrust and expelled share are linear inside each table step, so RK4's
    start, middle and end values come straight from the table. It computes the
    same scheme as race() with step = the table step (and as the detailed
    integrator in server/simulation.py), only without function calls in the
    inner loop, which makes ensembles several times faster.
    """
    thrusts, shares = profile.thrust, profile.expelled
    h = profile.knots[0] if profile.knots else profile.burn_time
    g = GRAVITY

    def step(x, v, fa, fb, ea, eb, dt):
        # RK4 with the acceleration written out: at the step's start (a), middle
        # (m, shared by k2 and k3) and end (b) the mass, thrust and resistance
        # are the same expressions as accel(force, share, speed) =
        #   (force·impulse − drag·max(speed, 0)² − (rolling·mass·g + bearing)) / (mass + rotational),
        # and 0 when the car is at rest and the net force cannot move it,
        # evaluated in the same order, so the results are identical to the bit.
        mass_a = loaded_mass - propellant_mass * ea
        mass_m = loaded_mass - propellant_mass * ((ea + eb) / 2)
        mass_b = loaded_mass - propellant_mass * eb
        push_m = ((fa + fb) / 2) * impulse_factor
        rest_m = rolling_coefficient * mass_m * g + bearing_force
        net = fa * impulse_factor - drag_factor * (v if v > 0 else 0.0) ** 2 - (rolling_coefficient * mass_a * g + bearing_force)
        k1 = 0.0 if v <= 0 and net <= 0 else net / (mass_a + rotational_mass)
        v2 = v + dt * k1 / 2
        net = push_m - drag_factor * (v2 if v2 > 0 else 0.0) ** 2 - rest_m
        k2 = 0.0 if v2 <= 0 and net <= 0 else net / (mass_m + rotational_mass)
        v3 = v + dt * k2 / 2
        net = push_m - drag_factor * (v3 if v3 > 0 else 0.0) ** 2 - rest_m
        k3 = 0.0 if v3 <= 0 and net <= 0 else net / (mass_m + rotational_mass)
        v4 = v + dt * k3
        net = fb * impulse_factor - drag_factor * (v4 if v4 > 0 else 0.0) ** 2 - (rolling_coefficient * mass_b * g + bearing_force)
        k4 = 0.0 if v4 <= 0 and net <= 0 else net / (mass_b + rotational_mass)
        new_v = v + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        new_x = x + dt * (v + (2 * v2 if v2 > 0.0 else 0.0) + (2 * v3 if v3 > 0.0 else 0.0) + (v4 if v4 > 0.0 else 0.0)) / 6
        return new_x, (new_v if new_v > 0 else 0.0)

    rest = rolling_coefficient * loaded_mass * g + bearing_force
    launch = breakaway_time(profile, profile.knots, profile.burn_time, rest, impulse_factor)
    t = x = v = peak = 0.0
    last = len(thrusts) - 1
    for k in range(last):
        fa, fb, ea, eb = thrusts[k], thrusts[k + 1], shares[k], shares[k + 1]
        segments = [(0.0, 1.0)]
        if launch is not None and t + 1e-12 < launch < t + h - 1e-12:
            split = (launch - t) / h
            segments = [(0.0, split), (split, 1.0)]
        for a, b in segments:
            sa, sb = fa + a * (fb - fa), fa + b * (fb - fa)
            qa, qb = ea + a * (eb - ea), ea + b * (eb - ea)
            dt = (b - a) * h
            new_x, new_v = step(x, v, sa, sb, qa, qb, dt)
            if new_x >= track_length:
                lower, upper = 0.0, 1.0
                for _ in range(40):
                    middle = (lower + upper) / 2
                    if step(x, v, sa, sa + middle * (sb - sa), qa, qa + middle * (qb - qa), middle * dt)[0] < track_length:
                        lower = middle
                    else:
                        upper = middle
                middle = (lower + upper) / 2
                finish_speed = step(x, v, sa, sa + middle * (sb - sa), qa, qa + middle * (qb - qa), middle * dt)[1]
                return True, t + middle * dt, finish_speed, max(peak, finish_speed)
            t, x, v = t + dt, new_x, new_v
            if v > peak:
                peak = v
    final_mass = loaded_mass - propellant_mass * shares[-1]
    result = coast(track_length - x, v, final_mass + rotational_mass, drag_factor,
                   rolling_coefficient * final_mass * g + bearing_force)
    if result is None or t + result[0] > MAX_TIME_S:
        return False, None, None, peak
    duration, finish_speed = result
    return True, t + duration, finish_speed, peak
