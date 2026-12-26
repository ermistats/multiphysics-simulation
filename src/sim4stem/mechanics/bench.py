# © 2026 Ermis Tatsis. All rights reserved.
"""What a bench or track test can tell about the resistance, and how well.

A coasting car obeys M v' = -(c0 + c1 v + c2 v^2), M = mass + rotating mass. With w = v^2

    dw/dx = -2 (c0 + c1 sqrt(w) + c2 w) / M,    dt = dx / v

gives the times at which it passes marks on the track. `fit_coast` turns such times into the
three coefficients. Their uncertainty, and that of any other set of parameters p, follows from
the timing error sigma through the sensitivities J = d(times)/dp:

    cov(p) = sigma^2 (J^T J)^-1,        sigma(race time)^2 = g^T cov(p) g,   g = d(race time)/dp

A phone at f frames per second that sees the car pass a mark has sigma = 1 / (f sqrt(12)).
"""

import math

import numpy as np
from scipy.optimize import least_squares


def frame_error(frames_per_second):
    return 1 / (frames_per_second * math.sqrt(12))


def coast_times(marks, speed, c0, c1, c2, mass_kg, steps=16):
    """Time to each mark (m, increasing) of a car that passes x = 0 at `speed`."""
    def slope(w):
        return -2 * (c0 + c1 * math.sqrt(max(w, 0.0)) + c2 * w) / mass_kg

    def advance(w, h):
        k1 = slope(w)
        k2 = slope(w + h * k1 / 2)
        k3 = slope(w + h * k2 / 2)
        return w + h * (k1 + 2 * k2 + 2 * k3 + slope(w + h * k3)) / 6

    times, x, w, t = [], 0.0, speed * speed, 0.0
    for mark in marks:
        h = (mark - x) / steps
        for _ in range(steps):
            middle = advance(w, h / 2)
            end = advance(middle, h / 2)
            if end <= 0:
                raise ValueError(f"The car stops before {mark:g} m.")
            t += h * (1 / math.sqrt(w) + 4 / math.sqrt(middle) + 1 / math.sqrt(end)) / 6      # Simpson
            w = end
        x = mark
        times.append(t)
    return np.array(times)


def sensitivities(model, values, steps):
    """d(model)/d(values) by central differences."""
    columns = []
    for k, step in enumerate(steps):
        above, below = np.array(values, float), np.array(values, float)
        above[k] += step
        below[k] -= step
        columns.append((np.asarray(model(above)) - np.asarray(model(below))) / (2 * step))
    return np.array(columns).T


def covariance(jacobian, sigma):
    """Covariance of the parameters; the columns are scaled first because their units differ."""
    scale = np.linalg.norm(jacobian, axis=0)
    inverse = np.linalg.pinv((jacobian / scale).T @ (jacobian / scale), hermitian=True)
    return sigma ** 2 * inverse / np.outer(scale, scale)


def fit_coast(marks, times, mass_kg, sigma=None):
    """Least-squares (c0, c1, c2) from the times at the marks, with the start time and speed free.

    Returns (coefficients, their covariance). sigma defaults to the scatter of the residuals.
    """
    marks, times = np.asarray(marks, float), np.asarray(times, float)
    first = marks[0]

    def model(p):
        return p[0] + np.concatenate([[0.0], coast_times(marks[1:] - first, p[1], *p[2:], mass_kg)])

    speed = (marks[1] - first) / (times[1] - times[0])
    scale = [1e-3, 1e-2, 1e-2, 1e-3, 1e-4]
    # The start: a constant deceleration read from the first and last intervals.
    last = (marks[-1] - marks[-2]) / (times[-1] - times[-2])
    force = max(mass_kg * (speed ** 2 - last ** 2) / (2 * (marks[-1] - first)), 0.0)
    found = least_squares(lambda p: model(p) - times, [times[0], speed, 0.5 * force, 0.0, 0.5 * force / speed ** 2],
                          x_scale=scale, xtol=1e-14, ftol=1e-14, gtol=1e-14)
    if sigma is None:
        sigma = math.sqrt(2 * found.cost / max(len(marks) - 5, 1))
    jacobian = sensitivities(model, found.x, [1e-6, 1e-5, 1e-5, 1e-6, 1e-7])
    return found.x[2:], covariance(jacobian, sigma)[2:, 2:]


def race_error(gradient, cov):
    """Standard error of the race time from the parameters' covariance."""
    gradient = np.asarray(gradient, float)
    return float(math.sqrt(gradient @ cov @ gradient))
