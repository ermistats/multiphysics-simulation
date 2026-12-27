# © 2026 Ermis Tatsis. All rights reserved.
"""A costly, noisy function learnt from few readings, and where to read it next.

    model       f(x) = c + g(x),  g a Gaussian process with covariance s^2 k(r),
                k = (1 + a + a^2 / 3) exp(-a),  a = sqrt(5) r,  r^2 = sum ((x_i - x'_i) / l_i)^2  (Matern 5/2)
    readings    y = f(x) + e,  e ~ N(0, v). v is measured and given with each reading, never fitted
    constant    c has a flat prior: with b = 1' K^-1, c = b y / b 1, and its own doubt stays in the answer
    lengths     l and s are the most probable ones: the likelihood of the readings with c integrated out,
                times the prior log l ~ N(sqrt 2 + log(d) / 2, 3) of Hvarfner et al. (2024, arXiv:2402.02229),
                which takes a direction for flat until the readings say otherwise, and log(s / sd of y) ~ N(0, 1)
    gain        E max(best - f, 0) = (best - m) P(z) + sd p(z),  z = (best - m) / sd,  P and p of the normal
                law. `best` is the lowest m at a place already read, not the luckiest reading
    limits      a place is allowed while the room r_i(x) that each limit leaves is not below zero. Every limit that
                was ever broken gets a model of its own, and the gain is multiplied by the chance that there is
                room, the product of P(m_i / sd_i). Asking costs nothing but time, so the best place is asked and,
                if it is refused, the models learn from it and the next best is asked
    spare       some limits show only in a reading, such as lift. How much room it left is told with the reading and
                learnt by one more model; the gain is multiplied by the chance that it is not below zero, and a place
                where it was below zero by more than twice its error is never the best
    copies      a place closer than `apart` to one already read is that place. It is asked for once more, not twice:
                on a limit or a flat bottom the same place would else be asked for again and again

Places are in the unit cube. The search asks for the largest expected gain in the units of a `cost(x, f)`, so
whatever is known exactly (a mass) needs no learning.
"""

from dataclasses import dataclass, field
import math

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.stats import norm, qmc


def matern(a, b, lengths):
    r = math.sqrt(5) * cdist(a / lengths, b / lengths)
    return (1 + r + r * r / 3) * np.exp(-r)


class Surrogate:
    """The model of `y` read at the places `x` (n, d) with error variances `variance`."""

    def __init__(self, x, y, variance, lengths=None, scale=None):
        self.x, self.y = np.atleast_2d(np.asarray(x, float)), np.asarray(y, float)
        self.variance = np.broadcast_to(np.asarray(variance, float), self.y.shape)
        if len(self.y) < 2 or not (self.variance > 0).all():
            raise ValueError("The model needs two readings or more, each with an error above zero.")
        self.lengths, self.scale = (lengths, scale) if lengths is not None else self._fit()
        self.lengths = np.broadcast_to(np.asarray(self.lengths, float), self.x.shape[1:])
        self._solve(self.lengths, self.scale)

    def _solve(self, lengths, scale):
        """Everything that prediction needs. Returns the log likelihood with the constant integrated out."""
        n = len(self.y)
        self._factor = cho_factor(scale ** 2 * matern(self.x, self.x, lengths) + np.diag(self.variance), lower=True)
        self._ones = cho_solve(self._factor, np.ones(n))
        self.constant = float(self._ones @ self.y / self._ones.sum())
        self._weights = cho_solve(self._factor, self.y - self.constant)
        return float(-0.5 * (self.y - self.constant) @ self._weights - np.log(np.diag(self._factor[0])).sum()
                     - 0.5 * math.log(self._ones.sum()) - 0.5 * (n - 1) * math.log(2 * math.pi))

    def _fit(self):
        d, spread = self.x.shape[1], max(self.y.std(), self.variance.min() ** 0.5)
        middle = math.sqrt(2) + 0.5 * math.log(d)

        def improbable(theta):
            try:
                likely = self._solve(np.exp(theta[:d]), spread * math.exp(theta[d]))
            except np.linalg.LinAlgError:
                return 1e9
            return -likely + 0.5 * (((theta[:d] - middle) ** 2).sum() / 3 + theta[d] ** 2)
        starts = [np.append(np.full(d, value), 0.0) for value in (math.log(0.3), 0.0, middle)]
        limits = [(math.log(0.03), math.log(300))] * d + [(-4, 4)]
        found = min((minimize(improbable, start, method="L-BFGS-B", bounds=limits) for start in starts), key=lambda one: one.fun)
        return np.exp(found.x[:d]), spread * math.exp(found.x[d])

    def predict(self, places):
        """(mean, standard error) of f itself at `places` (m, d), without the error of a new reading."""
        cross = self.scale ** 2 * matern(np.atleast_2d(places), self.x, self.lengths)
        solved = cho_solve(self._factor, cross.T)
        left = 1 - cross @ self._ones                               # what the readings do not say about the constant
        spread = self.scale ** 2 - (cross * solved.T).sum(axis=1) + left ** 2 / self._ones.sum()
        return self.constant + cross @ self._weights, np.sqrt(np.maximum(spread, 0))

    def left_out(self):
        """(mean, standard error) of each reading predicted from all the others, the same lengths and scale kept."""
        whole = cho_solve(self._factor, np.eye(len(self.y))) - np.outer(self._ones, self._ones) / self._ones.sum()
        return self.y - self._weights / np.diag(whole), 1 / np.sqrt(np.diag(whole))


def expected_gain(mean, spread, best):
    """How much lower than `best` a place is expected to be, counting the places that turn out higher as nothing."""
    z = np.clip((best - mean) / np.maximum(spread, 1e-300), -30, 30)
    return np.maximum((best - mean) * norm.cdf(z) + spread * norm.pdf(z), 0.0)


@dataclass
class Search:
    """Asks for one place after another. `first` is read first, then `start` places that fill the space evenly.

    `cost(places, f)` turns values of the learnt function, (n) or (k, n) for n places, into what should be small.
    `limits(place)` gives the room {limit: number} and may be slow. What comes next depends only on the readings and the
    places `refused` so far, so a search that was stopped goes on as if it had not been.
    """

    dimensions: int
    start: int
    first: np.ndarray | None = None
    cost: object = staticmethod(lambda places, f: f)
    limits: object = staticmethod(lambda place: {})
    seed: int = 0
    pool: int = 1500
    x: list = field(default_factory=list)
    y: list = field(default_factory=list)
    variance: list = field(default_factory=list)
    refused: list = field(default_factory=list)
    spare: list = field(default_factory=list)
    looks: list = field(default_factory=list)
    apart: float = 0.0

    def tell(self, place, value, variance, spare=(np.inf, 1.0), looks=1):
        """`spare` is (the room left under a limit that only a reading shows, its variance), `looks` how many readings `value` is the mean of."""
        self.looks.append(looks)
        self.x.append(np.asarray(place, float)), self.y.append(float(value)), self.variance.append(float(variance)), self.spare.append(spare)

    @property
    def places(self):
        """The different places read so far."""
        return np.unique(np.array(self.x), axis=0)

    def ask(self):
        """(next place, the model that chose it, or None during the start)."""
        done = len(self.places) if self.x else 0
        extra = self.first is not None
        if extra and not done:
            return np.asarray(self.first, float), None
        if done < self.start + extra:
            return self._fill(done - extra), None
        model = Surrogate(self.x, self.y, self.variance)
        return self._best_gain(model, np.random.default_rng([self.seed, len(self.y)])), model

    def allowed(self, place):
        return all(room >= 0 for room in self.limits(place).values())

    def _fill(self, number):
        """The place `number` of the evenly spread ones that are allowed."""
        for place in qmc.Sobol(self.dimensions, seed=self.seed).random(1024):
            if self.allowed(place):
                number -= 1
                if number < 0:
                    return place
        raise ValueError("Hardly any place is allowed.")

    def costs(self, model, places):
        """(cost, its standard error) at `places` as the model sees them."""
        mean, spread = model.predict(places)
        low, middle, high = self.cost(places, np.stack([mean - spread, mean, mean + spread]))
        return middle, abs(high - low) / 2

    def best(self, model):
        """The place already read whose cost the model puts lowest among those with room to spare, and that cost."""
        places = np.unique(np.array(self.x)[[left >= -2 * variance ** 0.5 for left, variance in self.spare]], axis=0)
        places = places if len(places) else self.places
        cost = self.costs(model, places)[0]
        return places[np.argmin(cost)], float(cost.min())

    def _rooms(self):
        """A model of the room under each limit that was ever broken. Beyond 3 of its units a limit is only near or far."""
        known = [*self.places, *self.refused]
        rooms = [self.limits(place) for place in known]
        broken = sorted({name for room in rooms for name, value in room.items() if value < 0})
        return [Surrogate(known, np.clip([room.get(name, 3) for room in rooms], -3, 3), 0.02 ** 2) for name in broken]

    def _best_gain(self, model, random):
        leader, best = self.best(model)
        rooms, seen = self._rooms(), np.array(self.spare)
        late = [Surrogate(self.x, *seen.T)] if np.isfinite(seen).all() else []

        def gains(places):
            return expected_gain(*self.costs(model, places), best) + 1e-12

        def chances(places):
            found = [room.predict(places) for room in rooms + late]
            return np.prod([norm.cdf(mean / np.maximum(spread, 1e-6)) for mean, spread in found], axis=0) if found else np.ones(len(places))
        near = np.clip(leader + 0.1 * random.standard_normal((self.pool // 3, self.dimensions)), 0, 1)
        places = np.concatenate([random.random((self.pool, self.dimensions)), near])
        gain = gains(places)
        for width in (0.1, 0.05, 0.02):                             # look closer round the most promising ones
            top = places[np.argsort(-gain * chances(places))[:20]]
            closer = np.clip(np.repeat(top, self.pool // 60, axis=0) + width * random.standard_normal((20 * (self.pool // 60), self.dimensions)), 0, 1)
            places, gain = np.concatenate([places, closer]), np.concatenate([gain, gains(closer)])
        beside = cdist(places, np.array(self.x), "chebyshev") < self.apart
        gain = np.where(beside[:, np.array(self.looks) > 1].any(axis=1), 0.0, gain)
        for _ in range(30):
            pick = np.argmax(gain * chances(places))
            if beside[pick].any():
                return self.x[int(np.argmin(np.abs(np.array(self.x) - places[pick]).max(axis=1)))]
            place = places[pick]
            if self.allowed(place):
                return place
            self.refused.append(place)
            rooms = self._rooms()
        return self._fill(len(self.places))                         # nothing promising is allowed: go on filling the space
