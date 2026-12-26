# © 2026 Ermis Tatsis. All rights reserved.
"""The tether line as a taut string and what its two guides feel.

A string under tension T is deflected by the guides from the shape it takes on its own.
With the rear guide a metres from the start anchor, the front guide b metres from the far
one, s metres between them and deflections Y_r, Y_f, it pulls back with

    P_r = T [Y_r / a + (Y_r - Y_f) / s],     P_f = T [Y_f / b + (Y_f - Y_r) / s]

(quasi-static: the car is much slower than the wave speed sqrt(T / lambda), about 130 m/s).
The hole of a guide is wider than the line, so the string is free inside +-play and Y solves
the smallest-energy problem with y - play <= Y <= y + play. The guides then rub with
mu (|P_r| + |P_f|), which is the Euler-Eytelwein law T (exp(mu phi) - 1) for small angles.

A line that rests on the track is lifted into two parabolas; the car carries their weight:

    sag = lambda g l^2 / (8 T),    load = 2 sqrt(2 T Y lambda g)   while the lift dies out before the anchors
"""

from dataclasses import dataclass
import math

GRAVITY = 9.81


@dataclass(frozen=True)
class Line:
    tension_n: float = 9.81             # 1 kg hung on the line
    kg_per_m: float = 5.7e-4            # 0.8 mm nylon (1140 kg/m3)
    behind_start_m: float = 1.0         # start anchor to the rear guide at x = 0
    beyond_finish_m: float = 3.0
    track_m: float = 20.0
    guide_spacing_m: float = 0.13
    play_mm: float = 1.1                # 3 mm hole, 0.8 mm line
    friction: float = 0.3

    @property
    def wave_speed(self):
        return math.sqrt(self.tension_n / self.kg_per_m)

    @property
    def length_m(self):
        return self.behind_start_m + self.guide_spacing_m + self.track_m + self.beyond_finish_m

    @property
    def sag_m(self):
        """Sag at the middle of a line that nothing supports."""
        return self.kg_per_m * GRAVITY * self.length_m ** 2 / (8 * self.tension_n)

    def lifted_load(self, height_m):
        """Weight of line that one car picks off the track by raising it this much."""
        return 2 * math.sqrt(2 * self.tension_n * height_m * self.kg_per_m * GRAVITY)

    def pull(self, x, rear_m, front_m):
        """(P_r, P_f): force of the line on each guide, positive back towards the free shape."""
        play = self.play_mm * 1e-3
        a = self.behind_start_m + max(x, 0.0)
        s = self.guide_spacing_m
        b = max(self.length_m - s - a, 0.1)
        if abs(rear_m) <= play and abs(front_m) <= play:
            return 0.0, 0.0
        k_aa, k_bb, k_ab = 1 / a + 1 / s, 1 / b + 1 / s, -1 / s
        lows, highs = (rear_m - play, front_m - play), (rear_m + play, front_m + play)
        best = None
        # The energy is convex: the feasible point with the smallest value among the box's
        # corners, its edges (one guide touching) is the solution.
        for held in (lows[0], highs[0]):
            other = min(max(-k_ab * held / k_bb, lows[1]), highs[1])
            best = self._lower(best, held, other, k_aa, k_bb, k_ab)
        for held in (lows[1], highs[1]):
            other = min(max(-k_ab * held / k_aa, lows[0]), highs[0])
            best = self._lower(best, other, held, k_aa, k_bb, k_ab)
        _, rear, front = best
        return (self.tension_n * (k_aa * rear + k_ab * front), self.tension_n * (k_bb * front + k_ab * rear))

    @staticmethod
    def _lower(best, rear, front, k_aa, k_bb, k_ab):
        energy = k_aa * rear * rear + 2 * k_ab * rear * front + k_bb * front * front
        return (energy, rear, front) if best is None or energy < best[0] else best

    def rub(self, x, rear_m, front_m):
        return self.friction * sum(abs(force) for force in self.pull(x, rear_m, front_m))
