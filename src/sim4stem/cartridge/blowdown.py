"""Physics-based thrust model for a punctured CO2 cartridge (STEM Racing / F1 in Schools).

Standard library only (no numpy).  Python 3.8+.  See docs/THRUST-MODEL.md for sources and validation.
© 2026 Ermis Tatsis. All rights reserved. PiForce Primary Simulator (offline research tool).

Model (lumped-parameter "blowdown" of a rigid vessel)
-----------------------------------------------------
State of the cartridge contents: CO2 mass ``m`` and internal energy ``U`` in the rigid
internal volume ``V`` (plus an optional lumped steel-shell temperature ``Tw``).  The
contents are in internal thermodynamic equilibrium, so (V/m, U/m) fixes phase, T and p:

* compressed liquid / dense fluid  (single phase, rho > rho_c)   -> reference EOS
* liquid + vapour                  (two-phase, T_triple<=T<T_c)  -> saturation table
* gas / supercritical              (single phase, rho < rho_c)   -> reference EOS
* solid + liquid + vapour          (triple point, 216.59 K, 5.18 bar)
* solid + vapour ("dry ice")       (sublimation line, Span-Wagner Eq. 3.12)

Properties: Span & Wagner (1996) reference EOS for CO2 (the one behind NIST REFPROP and
the NIST Chemistry WebBook), implemented here in pure Python; saturation p, rho, h agree
with NIST WebBook to <=1e-4 relative / 0.02 kJ/kg (tests/test_thrust_physics.py).

Outflow (default ``outlet='homogeneous'``): the punctured hole discharges the contents
with their bulk composition (well-mixed, violently flashing liquid; DIERS "homogeneous
vessel"), through a homogeneous-equilibrium (HEM) throat evaluated with Leung's omega
method (API 520 Part I, Annex C):

    omega = 9 (v9/v0 - 1)          v9: specific volume after isentropic flash to 0.9 p0
    eta_c solves  eta^2 + (w^2 - 2w)(1 - eta)^2 + 2 w^2 ln(eta) + 2 w^2 (1 - eta) = 0
    G   = sqrt(-2 [w ln eta + (w - 1)(1 - eta)] p0 / v0) / (w (1/eta - 1) + 1)
    phi = G^2 v_t + (p_t - p_a),   v_t = v0 (w (1/eta - 1) + 1),   p_t = eta p0
    (eta = max(eta_c, p_a/p0); subcooled liquid: Leung-Grolmes low/high subcooling forms)

    dm/dt = -A(t) G,     dU/dt = -A(t) G h0 + h_wall (Tw - T),     F(t) = eta_F A(t) phi
    A(t)  = A_eff (1 - exp(-t/tau_open)),   A_eff = pi d_eff^2 / 4   (Cd folded into d_eff)

``outlet='vapour'`` (only saturated vapour leaves; the textbook picture) or a vapour
enrichment chi in (0, 1) are available for comparison; both fit the measured 8 g curves
much worse (docs/THRUST-MODEL.md).  Below the triple point only vapour leaves (frozen real-gas
nozzle) and the remaining solid stays as dry ice.  The omega method reproduces an exact
HEM throat search on the EOS tables to ~1 % in G and phi.

Calibration: at most two numbers should be fitted to race times -- ``eta`` (thrust /
impulse efficiency, multiplies F only) and, only with a prior or a stand test, ``d_eff``.
``tau_open`` and the default ``d_eff`` come from the measured 8 g stand curves.

Fast use inside a race integrator
---------------------------------
With adiabatic contents (default ``h_wall = 0``) the state depends only on the progress
variable s = integral A(t) dt, so one integration per cartridge temperature
(``unit_curve``, ~0.1-0.2 s CPU, memoised) gives exact curves for ANY d_eff, tau_open,
eta, firing delay and (choked-flow) ambient pressure:

    s(t) = A_eff (t - tau (1 - exp(-t/tau))),   F(t) = eta A_eff (1 - exp(-t/tau)) phi(s)

``UnitCurve.force(t, ...)`` / ``co2_mass(t, ...)`` cost <1 us; ``ThrustFamily`` holds unit
curves on a temperature grid (linear interpolation in T0, ~1.6 us per call) and can be
saved to / loaded from JSON so a server never integrates the blowdown at request time.

Run ``python3 thrust_model.py`` for the summary table, ``--help`` for options.
"""

import argparse
import bisect
import functools
import json
import math

# ---------------------------------------------------------------------------
# 1. Constants
# ---------------------------------------------------------------------------
R_MOL = 8.31451            # J/(mol K), value used by Span & Wagner (1996)
M_CO2 = 0.0440098          # kg/mol
R = R_MOL / M_CO2          # 188.924 J/(kg K)
TC = 304.1282              # K, critical temperature
RHOC = 467.6               # kg/m3, critical density
PC = 7.3773e6              # Pa, critical pressure
TT = 216.592               # K, triple-point temperature
PT = 0.51795e6             # Pa, triple-point pressure
P_ATM = 101325.0           # Pa

# Solid CO2 (only matters for the low-pressure tail; values are approximate)
H_FUS = 9.02e3 / M_CO2     # J/kg, enthalpy of fusion at the triple point (CRC: 9.02 kJ/mol)
RHO_SOLID = 1530.0         # kg/m3 (1.51-1.56 g/cm3 between 216 and 195 K)
CP_SOLID = 1200.0          # J/(kg K) (approx. 1.1-1.3 kJ/kg/K, Giauque & Egan 1937)

STEEL_CP = 460.0           # J/(kg K), carbon steel near 250-300 K

# ---------------------------------------------------------------------------
# 2. Span & Wagner (1996) reference equation of state (J. Phys. Chem. Ref. Data
#    25, 1509).  Coefficients as distributed with CoolProp (CarbonDioxide.json).
#    Ideal part includes the IIR offset (h = 200 kJ/kg, s = 1 kJ/kg/K for the
#    saturated liquid at 0 C), the convention used by the NIST WebBook.
# ---------------------------------------------------------------------------
_A0_LEAD = (8.37304456 - 14.4979156224319, -3.70454304 + 8.82013935801453)
_A0_PE = ((1.99427042, 3.15163), (0.62105248, 6.1119), (0.41195293, 6.77708),
          (1.04028922, 11.32384), (0.08327678, 27.08792))
_PW = tuple(zip(
    (0.388568232032, 2.93854759427, -5.5867188535, -0.767531995925, 0.317290055804,
     0.548033158978, 0.122794112203, 2.16589615432, 1.58417351097, -0.231327054055,
     0.0581169164314, -0.553691372054, 0.489466159094, -0.0242757398435, 0.0624947905017,
     -0.121758602252, -0.370556852701, -0.0167758797004, -0.11960736638, -0.0456193625088,
     0.0356127892703, -0.00744277271321, -0.00173957049024, -0.0218101212895, 0.0243321665592,
     -0.0374401334235, 0.143387157569, -0.134919690833, -0.0231512250535, 0.0123631254929,
     0.00210583219729, -0.000339585190264, 0.00559936517716, -0.000303351180556),
    (1, 1, 1, 1, 2, 2, 3, 1, 2, 4, 5, 5, 5, 6, 6, 6, 1, 1, 4, 4, 4, 7, 8, 2, 3, 3, 5, 5, 6, 7,
     8, 10, 4, 8),
    (0, 0.75, 1, 2, 0.75, 2, 0.75, 1.5, 1.5, 2.5, 0, 1.5, 2, 0, 1, 2, 3, 6, 3, 6, 8, 6, 0, 7,
     12, 16, 22, 24, 16, 24, 8, 2, 28, 14),
    (0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 4, 4, 4, 4,
     4, 4, 5, 6)))
_GS = tuple(zip((-213.654886883, 26641.5691493, -24027.2122046, -283.41603424, 212.472844002),
                (2, 2, 2, 3, 3), (1, 0, 1, 3, 3), (25, 25, 25, 15, 20),
                (325, 300, 300, 275, 275), (1.16, 1.19, 1.19, 1.25, 1.22)))
_NA = tuple(zip((-0.666422765408, 0.726086323499, 0.0550686686128), (3.5, 3.5, 3.0),
                (0.875, 0.925, 0.875), (0.3, 0.3, 0.3), (0.7, 0.7, 0.7), (0.3, 0.3, 1.0),
                (10.0, 10.0, 12.5), (275.0, 275.0, 275.0)))


def _alphar(delta, tau):
    """Residual reduced Helmholtz energy and derivatives (ar, d, t, dd, tt, dt)."""
    ar = ad = at = add = att = adt = 0.0
    lnd = math.log(delta)
    lnt = math.log(tau)
    for n, d, t, l in _PW:
        if l:
            dl = delta ** l
            e = math.exp(-dl)
            k = d - l * dl
        else:
            dl = 0.0
            e = 1.0
            k = d
        base = n * math.exp(d * lnd + t * lnt) * e
        ar += base
        ad += base * k / delta
        add += base * (k * (k - 1.0) - l * l * dl) / (delta * delta)
        at += base * t / tau
        att += base * t * (t - 1.0) / (tau * tau)
        adt += base * k * t / (delta * tau)
    for n, d, t, eta, beta, gam in _GS:
        phi = n * delta ** d * tau ** t * math.exp(-eta * (delta - 1.0) ** 2 - beta * (tau - gam) ** 2)
        fd = d / delta - 2.0 * eta * (delta - 1.0)
        ft = t / tau - 2.0 * beta * (tau - gam)
        ar += phi
        ad += phi * fd
        add += phi * (fd * fd - d / (delta * delta) - 2.0 * eta)
        at += phi * ft
        att += phi * (ft * ft - t / (tau * tau) - 2.0 * beta)
        adt += phi * fd * ft
    dm1 = delta - 1.0
    if abs(dm1) < 1e-10:
        dm1 = 1e-10
    q = dm1 * dm1
    tm1 = tau - 1.0
    for n, a, b, bet, A, B, C, D in _NA:
        psi = math.exp(-C * q - D * tm1 * tm1)
        if psi == 0.0:
            continue
        psi_d = -2.0 * C * dm1 * psi
        psi_dd = (2.0 * C * q - 1.0) * 2.0 * C * psi
        psi_t = -2.0 * D * tm1 * psi
        psi_tt = (2.0 * D * tm1 * tm1 - 1.0) * 2.0 * D * psi
        psi_dt = 4.0 * C * D * dm1 * tm1 * psi
        e1 = 1.0 / (2.0 * bet)
        theta = -tm1 + A * q ** e1
        Delta = theta * theta + B * q ** a
        if Delta <= 0.0:
            continue
        D_d = dm1 * (A * theta * (2.0 / bet) * q ** (e1 - 1.0) + 2.0 * B * a * q ** (a - 1.0))
        D_dd = (D_d / dm1 + q * (4.0 * B * a * (a - 1.0) * q ** (a - 2.0)
                                 + 2.0 * (A / bet) ** 2 * (q ** (e1 - 1.0)) ** 2
                                 + A * theta * (4.0 / bet) * (e1 - 1.0) * q ** (e1 - 2.0)))
        Db = Delta ** b
        Dbm1 = Delta ** (b - 1.0)
        Dbm2 = Delta ** (b - 2.0)
        Db_d = b * Dbm1 * D_d
        Db_dd = b * (Dbm1 * D_dd + (b - 1.0) * Dbm2 * D_d * D_d)
        Db_t = -2.0 * theta * b * Dbm1
        Db_tt = 2.0 * b * Dbm1 + 4.0 * theta * theta * b * (b - 1.0) * Dbm2
        Db_dt = (-A * b * (2.0 / bet) * Dbm1 * dm1 * q ** (e1 - 1.0)
                 - 2.0 * theta * b * (b - 1.0) * Dbm2 * D_d)
        ar += n * Db * delta * psi
        ad += n * (Db * (psi + delta * psi_d) + Db_d * delta * psi)
        add += n * (Db * (2.0 * psi_d + delta * psi_dd) + 2.0 * Db_d * (psi + delta * psi_d)
                    + Db_dd * delta * psi)
        at += n * delta * (Db_t * psi + Db * psi_t)
        att += n * delta * (Db_tt * psi + 2.0 * Db_t * psi_t + Db * psi_tt)
        adt += n * (Db * (psi_t + delta * psi_dt) + delta * Db_d * psi_t
                    + Db_t * (psi + delta * psi_d) + Db_dt * delta * psi)
    return ar, ad, at, add, att, adt


def _alpha0(delta, tau):
    a0 = math.log(delta) + _A0_LEAD[0] + _A0_LEAD[1] * tau + 2.5 * math.log(tau)
    a0t = _A0_LEAD[1] + 2.5 / tau
    a0tt = -2.5 / (tau * tau)
    for n, th in _A0_PE:
        e = math.exp(-th * tau)
        a0 += n * math.log(1.0 - e)
        a0t += n * th * e / (1.0 - e)
        a0tt -= n * th * th * e / ((1.0 - e) * (1.0 - e))
    return a0, a0t, a0tt


def eos(rho, T):
    """Single-phase properties at density rho [kg/m3] and temperature T [K].

    Returns dict with p [Pa], u, h [J/kg], s [J/kg/K], cv, cp [J/kg/K], w [m/s],
    Z = p/(rho R T) and k = rho w^2 / p (isentropic exponent).
    """
    d = rho / RHOC
    t = TC / T
    ar, ad, at, add, att, adt = _alphar(d, t)
    a0, a0t, a0tt = _alpha0(d, t)
    p = rho * R * T * (1.0 + d * ad)
    u = R * T * t * (a0t + at)
    s = R * (t * (a0t + at) - a0 - ar)
    cv = -R * t * t * (a0tt + att)
    dpd = 1.0 + 2.0 * d * ad + d * d * add
    num = 1.0 + d * ad - d * t * adt
    cp = cv + R * num * num / dpd if dpd > 0 else float('inf')
    w2 = R * T * (dpd - num * num / (t * t * (a0tt + att)))
    w = math.sqrt(w2) if w2 > 0 else 0.0
    return {'p': p, 'u': u, 'h': u + p / rho, 's': s, 'cv': cv, 'cp': cp, 'w': w,
            'Z': p / (rho * R * T), 'k': rho * w2 / p if p > 0 else 1.3}


def _p_dp_g(rho, T):
    d = rho / RHOC
    ar, ad, _, add, _, _ = _alphar(d, TC / T)
    return (rho * R * T * (1.0 + d * ad), R * T * (1.0 + 2.0 * d * ad + d * d * add),
            R * T * (ar + d * ad + math.log(rho)))


# --- Span & Wagner (1996) ancillary equations (their Eqs. 3.12-3.15) -----------
def saturation_pressure(T):
    """Vapour pressure [Pa] of CO2, T in K, valid 216.592 K .. 304.128 K.

    ln(p/pc) = (Tc/T) * [-7.0602087 th + 1.9391218 th^1.5 - 1.6463597 th^2
                         - 3.2995634 th^4],  th = 1 - T/Tc
    (Span & Wagner 1996, Eq. 3.13; agrees with NIST WebBook to < 0.006 %).
    """
    if not TT - 0.01 <= T <= TC:
        raise ValueError('saturation_pressure: T outside triple..critical range')
    th = 1.0 - T / TC
    return PC * math.exp(TC / T * (-7.0602087 * th + 1.9391218 * th ** 1.5
                                   - 1.6463597 * th * th - 3.2995634 * th ** 4))


def saturated_liquid_density_anc(T):
    th = 1.0 - T / TC
    return RHOC * math.exp(1.9245108 * th ** 0.34 - 0.62385555 * th ** 0.5
                           - 0.32731127 * th ** (10.0 / 6.0) + 0.39245142 * th ** (11.0 / 6.0))


def saturated_vapour_density_anc(T):
    th = 1.0 - T / TC
    return RHOC * math.exp(-1.7074879 * th ** 0.34 - 0.82274670 * th ** 0.5 - 4.6008549 * th
                           - 10.111178 * th ** (7.0 / 3.0) - 29.742252 * th ** (14.0 / 3.0))


def sublimation_pressure(T):
    """Sublimation pressure [Pa] of solid CO2 (Span & Wagner 1996, Eq. 3.12), T <= 216.592 K."""
    th = 1.0 - T / TT
    return PT * math.exp(TT / T * (-14.740846 * th + 2.4327015 * th ** 1.9 - 5.3061778 * th ** 2.9))


def saturation_state(T, tol=1e-11):
    """Phase equilibrium from the EOS at T: (rho_liquid, rho_vapour, p)."""
    if not TT - 0.01 <= T < TC:
        raise ValueError('saturation_state: T outside triple..critical range')
    rl, rv = saturated_liquid_density_anc(T), saturated_vapour_density_anc(T)
    pl = pv = 0.0
    for _ in range(80):
        pl, dpl, gl = _p_dp_g(rl, T)
        pv, dpv, gv = _p_dp_g(rv, T)
        f1, f2 = pl - pv, gl - gv
        j11, j12, j21, j22 = dpl, -dpv, dpl / rl, -dpv / rv
        det = j11 * j22 - j12 * j21
        drl = (-f1 * j22 + f2 * j12) / det
        drv = (-j11 * f2 + j21 * f1) / det
        lam = 1.0
        while (rl + lam * drl <= rv + lam * drv or rv + lam * drv <= 0.0) and lam > 1e-6:
            lam *= 0.5
        rl += lam * drl
        rv += lam * drv
        if abs(drl) < tol * rl and abs(drv) < tol * rv:
            break
    return rl, rv, 0.5 * (pl + pv)


def _vapour_density_at(p, T, rho_guess):
    """Vapour-branch density for given p, T (Newton on the EOS)."""
    rho = rho_guess
    for _ in range(50):
        pp, dp, _ = _p_dp_g(rho, T)
        step = (pp - p) / dp
        rho_new = rho - step
        if rho_new <= 0:
            rho_new = 0.5 * rho
        if abs(rho_new - rho) < 1e-12 * rho:
            rho = rho_new
            break
        rho = rho_new
    return rho


# ---------------------------------------------------------------------------
# 3. Property tables (built once, lazily; ~0.1 s)
# ---------------------------------------------------------------------------
_SAT_DT = 0.2
_SAT_TMAX = 304.0          # two-phase table upper limit (Tc = 304.128 K)
_SUB_TMIN = 185.0
_SUB_DT = 0.25


class _Tables:
    built = False

    @classmethod
    def build(cls):
        if cls.built:
            return
        n = int((_SAT_TMAX - TT) / _SAT_DT) + 1
        cols = {k: [] for k in ('T', 'p', 'vl', 'vv', 'ul', 'uv', 'hl', 'hv', 'Z', 'k', 'sl', 'sv')}
        for i in range(n):
            T = TT + i * _SAT_DT
            rl, rv, p = saturation_state(T)
            L, V = eos(rl, T), eos(rv, T)
            for key, val in (('T', T), ('p', p), ('vl', 1.0 / rl), ('vv', 1.0 / rv), ('ul', L['u']),
                             ('uv', V['u']), ('hl', L['h']), ('hv', V['h']), ('Z', V['Z']),
                             ('k', V['k']), ('sl', L['s']), ('sv', V['s'])):
                cols[key].append(val)
        cls.sat = cols
        cls.sat_n = n
        # Sublimation line: vapour in equilibrium with solid (EOS extrapolated a little below TT,
        # acceptable for this dilute gas).
        m = int((TT - _SUB_TMIN) / _SUB_DT) + 1
        sub = {k: [] for k in ('T', 'p', 'vv', 'uv', 'hv', 'Z', 'k')}
        rho = 1.0 / cols['vv'][0]
        tmp = []
        for i in range(m):                      # from TT downwards (warm-started Newton)
            T = TT - i * _SUB_DT
            p = sublimation_pressure(T)
            rho = _vapour_density_at(p, T, rho)
            V = eos(rho, T)
            tmp.append((T, p, 1.0 / rho, V['u'], V['h'], V['Z'], V['k']))
        tmp.reverse()                           # ascending temperature
        for row in tmp:
            for key, val in zip(('T', 'p', 'vv', 'uv', 'hv', 'Z', 'k'), row):
                sub[key].append(val)
        cls.sub = sub
        cls.sub_n = m
        cls.sub_T0 = sub['T'][0]
        # Solid at the triple point
        vl_t, ul_t = cols['vl'][0], cols['ul'][0]
        cls.v_solid = 1.0 / RHO_SOLID
        cls.u_solid_tt = ul_t - (H_FUS - PT * (vl_t - cls.v_solid))
        cls.built = True


def _sat_interp(T, keys):
    s = _Tables.sat
    x = (T - TT) / _SAT_DT
    i = int(x)
    if i < 0:
        i = 0
    elif i > _Tables.sat_n - 2:
        i = _Tables.sat_n - 2
    f = x - i
    return [s[k][i] + f * (s[k][i + 1] - s[k][i]) for k in keys]


def _sub_interp(T, keys):
    s = _Tables.sub
    x = (T - _Tables.sub_T0) / _SUB_DT
    i = int(x)
    if i < 0:
        i = 0
    elif i > _Tables.sub_n - 2:
        i = _Tables.sub_n - 2
    f = x - i
    return [s[k][i] + f * (s[k][i + 1] - s[k][i]) for k in keys]


def saturation_properties(T):
    """Saturated-state properties at T [K] (two-phase table, 216.6-304.0 K).

    Returns dict: p [Pa], rho_l, rho_v [kg/m3], h_l, h_v, latent heat h_lv [J/kg].
    """
    _Tables.build()
    p, vl, vv, hl, hv = _sat_interp(T, ('p', 'vl', 'vv', 'hl', 'hv'))
    return {'p': p, 'rho_l': 1.0 / vl, 'rho_v': 1.0 / vv, 'h_l': hl, 'h_v': hv, 'h_lv': hv - hl}


def _invert_monotone(arr, value, increasing):
    """Fractional index where piecewise-linear table ``arr`` equals ``value``."""
    n = len(arr)
    if increasing:
        i = bisect.bisect_left(arr, value)
    else:
        lo, hi = 0, n
        while lo < hi:
            mid = (lo + hi) // 2
            if arr[mid] > value:
                lo = mid + 1
            else:
                hi = mid
        i = lo
    i = min(max(i, 1), n - 1)
    a, b = arr[i - 1], arr[i]
    return i - 1 + (value - a) / (b - a)


# ---------------------------------------------------------------------------
# 4. Vessel state from (specific volume, specific internal energy)
# ---------------------------------------------------------------------------
# phase codes
LIQ, GAS, LV, SLV, SV = 'L', 'G', 'LV', 'SLV', 'SV'


def _u_two_phase(T, v):
    vl, vv, ul, uv = _sat_interp(T, ('vl', 'vv', 'ul', 'uv'))
    x = (v - vl) / (vv - vl)
    return ul + x * (uv - ul), x


def _u_sub(T, v):
    vv, uv = _sub_interp(T, ('vv', 'uv'))
    us = _Tables.u_solid_tt - CP_SOLID * (TT - T)
    xv = (v - _Tables.v_solid) / (vv - _Tables.v_solid)
    return us + xv * (uv - us), xv


def _solve_monotone(f, lo, hi, target, guess=None, tol=1e-9):
    """Find T in [lo, hi] with f(T) = target for increasing f (Illinois regula falsi)."""
    flo, fhi = f(lo) - target, f(hi) - target
    if flo >= 0:
        return lo
    if fhi <= 0:
        return hi
    if guess is not None and lo < guess < hi:
        fg = f(guess) - target
        if fg > 0:
            hi, fhi = guess, fg
        else:
            lo, flo = guess, fg
        # second bracket point close to the guess (fast convergence in time-stepping)
        for g2 in (guess - 0.05, guess + 0.05):
            if lo < g2 < hi:
                f2 = f(g2) - target
                if f2 > 0:
                    hi, fhi = g2, f2
                else:
                    lo, flo = g2, f2
    side = 0
    x = lo
    for _ in range(100):
        x = (lo * fhi - hi * flo) / (fhi - flo)
        fx = f(x) - target
        if abs(fx) < tol * (abs(target) + 1.0) or hi - lo < 1e-10:
            return x
        if fx > 0:
            hi, fhi = x, fx
            if side == 1:
                flo *= 0.5
            side = 1
        else:
            lo, flo = x, fx
            if side == -1:
                fhi *= 0.5
            side = -1
    return x


def _single_phase_T(rho, u, T_guess):
    T = T_guess
    for _ in range(60):
        P = eos(rho, T)
        dT = (u - P['u']) / P['cv']
        dT = max(-20.0, min(20.0, dT))
        T += dT
        if abs(dT) < 1e-8:
            break
    return T


class VesselState(object):
    """Equilibrium state of the cartridge contents.

    phase: 'L' compressed liquid/dense fluid, 'G' gas/supercritical, 'LV' liquid+vapour,
    'SLV' triple point, 'SV' solid+vapour.  x = vapour mass fraction of the contents.
    Bulk-fluid properties (v, h, s, k) refer to the fluid (liquid+vapour) part.
    """
    __slots__ = ('phase', 'T', 'p', 'x', 'v', 'h', 's', 'k', 'liquid_frac', 'solid_frac')

    def __init__(self, phase, T, p, x, v, h, s, k, lf, sf=0.0):
        self.phase, self.T, self.p, self.x, self.v = phase, T, p, x, v
        self.h, self.s, self.k = h, s, k
        self.liquid_frac, self.solid_frac = lf, sf


def vessel_state(m, U, V, T_guess=None):
    """Equilibrium state of mass m [kg] with internal energy U [J] in volume V [m3]."""
    _Tables.build()
    s = _Tables.sat
    v = V / m
    u = U / m
    vc = 1.0 / RHOC
    # --- locate the liquid-vapour phase boundary at this specific volume
    if v < vc:
        if v <= s['vl'][0]:
            v = s['vl'][0] * (1.0 + 1e-9)
        fi = _invert_monotone(s['vl'], v, True)
        Tb = _SAT_TMAX if fi >= _Tables.sat_n - 1 else TT + fi * _SAT_DT
        ub = _sat_interp(Tb, ('ul',))[0]
        vapour_side = False
    else:
        if v >= s['vv'][0]:            # more dilute than vapour at the triple point
            Tb, ub = None, None
        else:
            fi = _invert_monotone(s['vv'], v, False)
            Tb = min(TT + fi * _SAT_DT, _SAT_TMAX)
            ub = _sat_interp(Tb, ('uv',))[0]
        vapour_side = True

    if Tb is not None and u >= ub:
        # single phase (compressed liquid, gas, or supercritical)
        rho = 1.0 / v
        T = _single_phase_T(rho, u, T_guess if (T_guess and T_guess > Tb) else Tb + 0.5)
        P = eos(rho, T)
        if vapour_side:
            return VesselState(GAS, T, P['p'], 1.0, v, P['h'], P['s'], P['k'], 0.0)
        return VesselState(LIQ, T, P['p'], 0.0, v, P['h'], P['s'], P['k'], 1.0)

    if Tb is not None:
        u_tt = _u_two_phase(TT, v)[0]
        if u >= u_tt:
            T = _solve_monotone(lambda T_: _u_two_phase(T_, v)[0], TT, Tb, u, T_guess)
            p, vl, vv, hl, hv, sl, sv, kv = _sat_interp(T, ('p', 'vl', 'vv', 'hl', 'hv', 'sl', 'sv', 'k'))
            x = (v - vl) / (vv - vl)
            return VesselState(LV, T, p, x, v, hl + x * (hv - hl), sl + x * (sv - sl), kv, 1.0 - x)
        # --- triple point: solve for solid/liquid/vapour mass fractions
        vl, vv, ul, uv, hl, hv, sl, sv, kv = _sat_interp(TT, ('vl', 'vv', 'ul', 'uv', 'hl', 'hv', 'sl',
                                                            'sv', 'k'))
        vs, us = _Tables.v_solid, _Tables.u_solid_tt
        a = ((1.0, 1.0, 1.0), (vs, vl, vv), (us, ul, uv))
        bvec = (1.0, v, u)
        det = _det3(a)
        fs = _det3(_repl(a, 0, bvec)) / det
        fl = _det3(_repl(a, 1, bvec)) / det
        fv = 1.0 - fs - fl
        if fl >= 0.0:
            return VesselState(SLV, TT, PT, fv, vv, hv, sv, kv, fl, fs)
    # --- solid + vapour on the sublimation line (or dilute vapour below the triple point)
    u_top = _u_sub(TT, v)[0]
    T = _solve_monotone(lambda T_: _u_sub(T_, v)[0], _Tables.sub_T0, TT, min(u, u_top), T_guess)
    p, hv, kv, vv = _sub_interp(T, ('p', 'hv', 'k', 'vv'))
    xv = (v - _Tables.v_solid) / (vv - _Tables.v_solid)
    if xv >= 1.0:
        rho = 1.0 / v
        Tg = _single_phase_T(rho, u, T_guess or T)
        P = eos(rho, Tg)
        return VesselState(GAS, Tg, P['p'], 1.0, v, P['h'], P['s'], P['k'], 0.0)
    return VesselState(SV, T, p, xv, vv, hv, 0.0, kv, 0.0, 1.0 - xv)


def _det3(a):
    return (a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
            - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
            + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]))


def _repl(a, col, b):
    return tuple(tuple(b[r] if c == col else a[r][c] for c in range(3)) for r in range(3))


def initial_internal_energy(m, V, T):
    """Internal energy [J] of m kg CO2 in V m3 at uniform temperature T [K]."""
    _Tables.build()
    v = V / m
    if TT <= T < _SAT_TMAX:
        vl, vv = _sat_interp(T, ('vl', 'vv'))
        if vl <= v <= vv:
            return m * _u_two_phase(T, v)[0]
    return m * eos(1.0 / v, T)['u']


# ---------------------------------------------------------------------------
# 5. Nozzle (outlet) model: homogeneous-equilibrium flow via Leung's omega method
#    (API 520 Part I, Annex C), with omega from an isentropic flash to 0.9 p0.
#    Checked against an exact HEM throat search on the EOS tables: G, phi within ~1 %.
# ---------------------------------------------------------------------------
_OMEGA_GRID = None


def _omega_eta_c(w):
    """Critical pressure ratio eta_c(omega) from
    eta^2 + (w^2-2w)(1-eta)^2 + 2 w^2 ln(eta) + 2 w^2 (1-eta) = 0  (tabulated)."""
    global _OMEGA_GRID
    if _OMEGA_GRID is None:
        lo, hi, n = math.log(0.02), math.log(50.0), 400
        grid = []
        for i in range(n):
            ww = math.exp(lo + (hi - lo) * i / (n - 1))
            f = lambda e: e * e + (ww * ww - 2 * ww) * (1 - e) ** 2 + 2 * ww * ww * math.log(e) \
                + 2 * ww * ww * (1 - e)
            a, b = 1e-9, 1.0 - 1e-12
            for _ in range(80):
                mid = 0.5 * (a + b)
                if f(mid) > 0:
                    b = mid
                else:
                    a = mid
            grid.append(0.5 * (a + b))
        _OMEGA_GRID = (lo, hi, n, grid)
    lo, hi, n, grid = _OMEGA_GRID
    x = (math.log(min(max(w, 0.02), 50.0)) - lo) / (hi - lo) * (n - 1)
    i = min(int(x), n - 2)
    f = x - i
    return grid[i] + f * (grid[i + 1] - grid[i])


def _flash_v(p, s0):
    """Specific volume after isentropic expansion to pressure p if it ends two-phase, else None."""
    sp = _Tables.sat['p']
    if p < sp[0] or p > sp[-1]:
        return None
    T = TT + _invert_monotone(sp, p, True) * _SAT_DT
    vl, vv, sl, sv = _sat_interp(T, ('vl', 'vv', 'sl', 'sv'))
    if sl <= s0 <= sv:
        x = (s0 - sl) / (sv - sl)
        return vl + x * (vv - vl)
    return None


def _omega_flux(p0, v0, w, p_amb):
    """(G, phi) for the saturated/gas omega model."""
    eta_a = p_amb / p0
    eta = _omega_eta_c(w)
    if eta < eta_a:                        # not choked: expand to ambient
        eta = eta_a
        choked = False
    else:
        choked = True
    arg = -2.0 * (w * math.log(eta) + (w - 1.0) * (1.0 - eta))
    vt = v0 * (w * (1.0 / eta - 1.0) + 1.0)
    G = math.sqrt(max(arg, 0.0) * p0 / v0) / (w * (1.0 / eta - 1.0) + 1.0)
    phi = G * G * vt + (eta * p0 - p_amb if choked else 0.0)
    return G, phi


def _frozen_gas_flux(p0, v0, k, p_amb):
    """Real-gas isentropic-exponent (frozen) choked/subsonic flux, used below the triple point."""
    k = max(k, 1.01)
    rcrit = (2.0 / (k + 1.0)) ** (k / (k - 1.0))
    r = p_amb / p0
    if r <= rcrit:
        # G* = rho0 * w0 * (2/(k+1))^((k+1)/(2(k-1))),  w0^2 = k p0 v0
        G = math.sqrt(k * p0 * v0) / v0 * (2.0 / (k + 1.0)) ** ((k + 1.0) / (2.0 * (k - 1.0)))
        phi = p0 * (k + 1.0) * rcrit - p_amb
    else:
        ZRT = p0 * v0
        term = r ** (2.0 / k) - r ** ((k + 1.0) / k)
        G = p0 * math.sqrt(max(2.0 * k / ((k - 1.0) * ZRT) * term, 0.0))
        ue = math.sqrt(max(2.0 * k / (k - 1.0) * ZRT * (1.0 - r ** ((k - 1.0) / k)), 0.0))
        phi = G * ue
    return G, phi


def _outlet_chi(outlet):
    if outlet == 'homogeneous':
        return 0.0
    if outlet == 'vapour':
        return 1.0
    return min(max(float(outlet), 0.0), 1.0)


def nozzle(st, p_amb=P_ATM, outlet='homogeneous'):
    """Outflow through the hole for vessel state ``st``.

    outlet = 'homogeneous' (= 0.0): the outflow has the bulk composition of the contents
             (well-mixed, flashing contents; DIERS 'homogeneous vessel' assumption);
    outlet = 'vapour' (= 1.0): only saturated vapour leaves while a vapour space exists;
    outlet = chi in (0, 1): outflow quality x_out = x + chi (1 - x) (vapour enrichment).

    Returns (G [kg/m2/s], phi [Pa], h_out [J/kg]): mass flux and thrust per unit
    effective area (momentum + pressure thrust at the throat), outflow stagnation enthalpy.
    """
    p0 = st.p
    if p0 <= p_amb:
        return 0.0, 0.0, st.h
    ph = st.phase
    if ph == LV:
        chi = _outlet_chi(outlet)
        if chi > 0.0:
            vl, vv, hl, hv, sl, sv = _sat_interp(st.T, ('vl', 'vv', 'hl', 'hv', 'sl', 'sv'))
            xo = st.x + chi * (1.0 - st.x)       # vapour-enriched outflow quality
            v0, s0, h0 = vl + xo * (vv - vl), sl + xo * (sv - sl), hl + xo * (hv - hl)
        else:
            v0, s0, h0 = st.v, st.s, st.h
        v9 = _flash_v(0.9 * p0, s0)
        if v9 is None:                       # flash below the triple point (end of burn)
            G, phi = _frozen_gas_flux(p0, v0, st.k, p_amb)
            return G, phi, h0
        w = 9.0 * (v9 / v0 - 1.0)
        G, phi = _omega_flux(p0, v0, w, p_amb)
        return G, phi, h0
    if ph == GAS:
        v9 = _flash_v(0.9 * p0, st.s)
        if v9 is None:
            v9 = st.v * (1.0 / 0.9) ** (1.0 / max(st.k, 1.01))
        w = 9.0 * (v9 / st.v - 1.0)
        G, phi = _omega_flux(p0, st.v, w, p_amb)
        return G, phi, st.h
    if ph == LIQ:
        if st.T < _SAT_TMAX:
            # subcooled (compressed) liquid: Leung & Grolmes / API 520 Annex C
            ps, vl, sl = _sat_interp(st.T, ('p', 'vl', 'sl'))
            v9 = _flash_v(0.9 * ps, sl)
            ws = 9.0 * (v9 / vl - 1.0) if v9 else 2.0
            eta_s = min(ps / p0, 1.0)
            rho_l = 1.0 / st.v
            if eta_s >= 2.0 * ws / (1.0 + 2.0 * ws):          # low subcooling: flashes upstream of throat
                eta_c = eta_s * (2.0 * ws / (2.0 * ws - 1.0)) * (
                    1.0 - math.sqrt(max(1.0 - (2.0 * ws - 1.0) / (2.0 * ws * eta_s), 0.0)))
                eta_c = max(eta_c, p_amb / p0)
                num = 2.0 * (1.0 - eta_s) + 2.0 * (ws * eta_s * math.log(eta_s / eta_c)
                                                   - (ws - 1.0) * (eta_s - eta_c))
                den = ws * (eta_s / eta_c - 1.0) + 1.0
                G = math.sqrt(max(num, 0.0) * p0 * rho_l) / den
                vt = st.v * den
            else:                                             # high subcooling: liquid to p_sat
                eta_c = max(eta_s, p_amb / p0)
                G = math.sqrt(2.0 * rho_l * p0 * (1.0 - eta_c))
                vt = st.v
            return G, G * G * vt + eta_c * p0 - p_amb, st.h
        v9 = _flash_v(0.9 * p0, st.s)
        if v9 is None:
            v9 = st.v * (1.0 / 0.9) ** (1.0 / max(st.k, 1.01))
        w = 9.0 * (v9 / st.v - 1.0)
        G, phi = _omega_flux(p0, st.v, w, p_amb)
        return G, phi, st.h
    # triple point or solid+vapour: only vapour can leave (solid stays as 'dry ice')
    G, phi = _frozen_gas_flux(p0, st.v, st.k, p_amb)
    return G, phi, st.h


# ---------------------------------------------------------------------------
# 6. Default parameters (see docs/THRUST-MODEL.md for sources/uncertainties)
# ---------------------------------------------------------------------------
CARTRIDGES = {
    # 8 g (standard F1 in Schools / STEM Racing cartridge, about 18 mm x 65-66 mm): organiser:
    #      29.2 g filled -> shell 21.2 g (AU 2025 regs: charged cylinder 29 g +/- 0.5 g); internal
    #      volume 10.25-10.57 mL measured by water fill (two forum measurements) -> 10.4 mL, i.e.
    #      769 kg/m3, liquid-full from about 20.4 C.  The 4 g fill density (385 kg/m3) would need
    #      20.8 mL, more than the whole 18 x 66 mm body, so the measured volume is used.
    '8g': {'m_co2': 0.008, 'volume': 10.4e-6, 'm_shell': 0.0212},
    # 4 g (Greek Primary): organiser: 26.34 g filled, 4 g gas -> shell 22.34 g.  Volume NOT
    #      published; ASSUMED equal to the 8 g shell (Pitsco sells 4 g and 8 g dragster
    #      cartridges with the same 3/4" x 2-1/2" body).  Measure it (water fill) if possible.
    '4g': {'m_co2': 0.004, 'volume': 10.4e-6, 'm_shell': 0.02234},
}

# d_eff and tau_open: least-squares fit of the default model (homogeneous outlet, adiabatic,
# T0 = 20 C assumed) to the mean of the 4 measured a 2022 World Finals portfolio 8 g stand curves
# (research fit, variant A: RMS 0.24 N; see docs/THRUST-MODEL.md).  The same fit gives eta = 1.25; eta is
# left at 1.0 here (pure physics) and is the first thing to calibrate against race data.
DEFAULTS = {
    'd_eff': 1.311e-3,      # m, effective hole diameter (Cd folded in): A_eff = pi d_eff^2/4
    'tau_open': 0.0178,     # s, puncture/opening time constant (fixes the 0-50 ms rise)
    'eta': 1.0,             # thrust (impulse) efficiency multiplier (calibrate)
    'delay': 0.0,           # s, trigger-to-puncture delay (unknown; measure by video)
    'h_wall': 0.0,          # W/K, CO2 <-> steel conductance (0 = adiabatic contents)
    'p_amb': P_ATM,         # Pa
    'outlet': 'homogeneous',
}
STAND_FIT_8G = {'d_eff': 1.311e-3, 'tau_open': 0.0178, 'eta': 1.251, 'T0_C': 20.0,
                'rms_N': 0.24, 'source': 'a 2022 World Finals portfolio 8 g stand curves (4 trials), see docs/THRUST-MODEL.md'}


def _p(name, value):
    return DEFAULTS[name] if value is None else value


# ---------------------------------------------------------------------------
# 7. Blowdown integration
# ---------------------------------------------------------------------------
class ThrustCurve(object):
    """Thrust-time result on a uniform grid; O(1) look-ups for race integration."""

    def __init__(self, dt, t, force, co2_mass, pressure, temperature, phase, meta,
                 wall_temperature=None):
        self.dt = dt
        self.t = t
        self.F = force
        self.m = co2_mass
        self.p = pressure
        self.T = temperature
        self.Tw = wall_temperature
        self.phase = phase
        self.meta = meta
        self.impulse = sum(0.5 * (force[i] + force[i + 1]) * dt for i in range(len(force) - 1))

    def _lin(self, arr, t, after):
        if t <= 0.0:
            return arr[0]
        x = t / self.dt
        i = int(x)
        if i >= len(arr) - 1:
            return after
        f = x - i
        return arr[i] + f * (arr[i + 1] - arr[i])

    def force(self, t):
        """Thrust [N] at time t [s] after the trigger (0 after the end of the curve)."""
        return self._lin(self.F, t, 0.0)

    def co2_mass(self, t):
        """CO2 remaining in the cartridge [kg] at time t."""
        return self._lin(self.m, t, self.m[-1])

    def expelled_mass(self, t):
        return self.m[0] - self.co2_mass(t)

    def summary(self, threshold=0.02):
        """peak, time to peak, burn time (first time after the peak with F < threshold*peak),
        impulse, expelled/residual CO2, mean effective exhaust velocity, final temperature."""
        Fpk = max(self.F)
        ipk = self.F.index(Fpk)
        tb = self.t[-1]
        for i in range(ipk, len(self.F)):
            if self.F[i] < threshold * Fpk:
                tb = self.t[i]
                break
        out = self.m[0] - self.m[-1]
        return {'peak_N': Fpk, 't_peak_s': self.t[ipk], 'burn_s': tb, 'impulse_Ns': self.impulse,
                'expelled_g': out * 1e3, 'residual_g': self.m[-1] * 1e3,
                'c_eff_ms': self.impulse / max(out, 1e-12), 'T_end_C': self.T[-1] - 273.15}


def _check_T0(T0_C):
    if not (-50.0 <= T0_C <= 60.0):
        raise ValueError('initial temperature outside supported range (-50..60 C)')


def simulate(m_co2=0.008, volume=10.4e-6, T0_C=20.0, d_eff=None, cd=1.0, d_hole=None,
             h_wall=None, m_shell=0.021, tau_open=None, eta=None, p_amb=None, outlet=None,
             dt_out=1e-3, substeps=4, t_max=2.0):
    """Reference time-domain integration (RK4) of the cartridge blowdown -> ThrustCurve.

    m_co2 [kg], volume [m3], T0_C initial uniform temperature [C]; d_eff effective hole
    diameter [m] (Cd folded in) or d_hole [m] with discharge coefficient cd; h_wall [W/K]
    CO2-shell conductance (0 = adiabatic); m_shell [kg]; tau_open [s]; eta thrust efficiency;
    p_amb [Pa]; outlet 'homogeneous' | 'vapour' | chi in [0, 1].  Output every dt_out.
    """
    _Tables.build()
    _check_T0(T0_C)
    A_eff = (cd * math.pi * d_hole ** 2 / 4.0 if d_hole is not None
             else math.pi * _p('d_eff', d_eff) ** 2 / 4.0)
    h_wall, tau_open, eta = _p('h_wall', h_wall), _p('tau_open', tau_open), _p('eta', eta)
    p_amb, outlet = _p('p_amb', p_amb), _p('outlet', outlet)
    Cw = max(m_shell, 1e-9) * STEEL_CP
    T0 = T0_C + 273.15
    m = m_co2
    U = initial_internal_energy(m, volume, T0)
    Tw = T0
    h = dt_out / substeps

    def rates(t, m_, U_, Tw_, Tg):
        st = vessel_state(m_, U_, volume, Tg)
        G, phi, h_out = nozzle(st, p_amb, outlet)
        a = A_eff * (1.0 - math.exp(-t / tau_open)) if tau_open > 0 else A_eff
        mdot = a * G
        Q = h_wall * (Tw_ - st.T)
        return -mdot, -mdot * h_out + Q, -Q / Cw, eta * a * phi, st

    ts, Fs, ms, ps, Ts, Tws, phs = [], [], [], [], [], [], []
    t = 0.0
    dm, dU, dTw, F, st = rates(t, m, U, Tw, T0)
    Fmax = 0.0
    for n in range(int(t_max / dt_out) + 1):
        ts.append(round(n * dt_out, 10))
        Fs.append(F)
        ms.append(m)
        ps.append(st.p)
        Ts.append(st.T)
        Tws.append(Tw)
        phs.append(st.phase)
        Fmax = max(Fmax, F)
        if n > 0 and (st.p <= p_amb * 1.0005 or (n * dt_out > 0.05 and F < 1e-3 * Fmax)):
            break
        for _ in range(substeps):
            k1 = (dm, dU, dTw)
            Tg = st.T
            r2 = rates(t + 0.5 * h, m + 0.5 * h * k1[0], U + 0.5 * h * k1[1], Tw + 0.5 * h * k1[2], Tg)
            r3 = rates(t + 0.5 * h, m + 0.5 * h * r2[0], U + 0.5 * h * r2[1], Tw + 0.5 * h * r2[2], Tg)
            r4 = rates(t + h, m + h * r3[0], U + h * r3[1], Tw + h * r3[2], Tg)
            m += h / 6.0 * (k1[0] + 2 * r2[0] + 2 * r3[0] + r4[0])
            U += h / 6.0 * (k1[1] + 2 * r2[1] + 2 * r3[1] + r4[1])
            Tw += h / 6.0 * (k1[2] + 2 * r2[2] + 2 * r3[2] + r4[2])
            t += h
            m = max(m, 1e-7)
            dm, dU, dTw, F, st = rates(t, m, U, Tw, st.T)
    meta = {'m_co2': m_co2, 'volume': volume, 'T0_C': T0_C, 'A_eff': A_eff, 'h_wall': h_wall,
            'm_shell': m_shell, 'tau_open': tau_open, 'eta': eta, 'p_amb': p_amb, 'outlet': outlet}
    return ThrustCurve(dt_out, ts, Fs, ms, ps, Ts, phs, meta, Tws)


class UnitCurve(object):
    """Blowdown per unit effective area (adiabatic contents => exact similarity).

    With s = integral of A_eff(t) dt  [m2 s], the state of an adiabatic cartridge depends on s
    only:  dm/ds = -G(state),  dU/ds = -G h_out.  For A_eff(t) = A (1 - exp(-t/tau)):
        s(t) = A (t - tau (1 - exp(-t/tau))),   F(t) = eta A (1 - exp(-t/tau)) phi(s(t)).
    So d_eff, tau_open, eta and the firing delay can be changed without re-integrating.
    """

    def __init__(self, ds, phi, m, p, T, meta):
        self.ds, self.phi, self.m, self.p, self.T, self.meta = ds, phi, m, p, T, meta
        self.s_end = ds * (len(phi) - 1)

    def _lin(self, arr, s, after):
        x = s / self.ds
        i = int(x)
        if i >= len(arr) - 1:
            return after
        return arr[i] + (x - i) * (arr[i + 1] - arr[i])

    def state_at(self, s):
        """(phi [Pa], CO2 mass [kg], p [Pa], T [K]) at progress variable s."""
        return (self._lin(self.phi, s, 0.0), self._lin(self.m, s, self.m[-1]),
                self._lin(self.p, s, self.p[-1]), self._lin(self.T, s, self.T[-1]))

    def force(self, t, d_eff=None, tau_open=None, eta=None, delay=None, p_amb=None):
        """Thrust [N] at time t [s] after the trigger.  O(1)."""
        t = t - _p('delay', delay)
        if t <= 0.0:
            return 0.0
        A = math.pi * _p('d_eff', d_eff) ** 2 / 4.0
        tau = _p('tau_open', tau_open)
        e = math.exp(-t / tau) if tau > 0 else 0.0
        s = A * (t - tau * (1.0 - e))
        if s >= self.s_end:
            return 0.0
        phi = self._lin(self.phi, s, 0.0)
        pa = _p('p_amb', p_amb)
        if pa != self.meta['p_amb'] and self._lin(self.p, s, 0.0) > 2.0 * self.meta['p_amb']:
            phi += self.meta['p_amb'] - pa      # choked flow: phi is exactly linear in p_amb
        return _p('eta', eta) * A * (1.0 - e) * phi

    def co2_mass(self, t, d_eff=None, tau_open=None, delay=None):
        """CO2 remaining in the cartridge [kg] at time t.  O(1)."""
        t = t - _p('delay', delay)
        if t <= 0.0:
            return self.m[0]
        A = math.pi * _p('d_eff', d_eff) ** 2 / 4.0
        tau = _p('tau_open', tau_open)
        s = A * (t - tau * (1.0 - math.exp(-t / tau))) if tau > 0 else A * t
        return self._lin(self.m, s, self.m[-1])

    def to_curve(self, d_eff=None, tau_open=None, eta=None, delay=None, p_amb=None, dt=1e-3,
                 t_max=2.0):
        A = math.pi * _p('d_eff', d_eff) ** 2 / 4.0
        tau = _p('tau_open', tau_open)
        dly = _p('delay', delay)
        ts, Fs, ms, ps, Ts = [], [], [], [], []
        for n in range(int(t_max / dt) + 1):
            t = n * dt
            tt = t - dly
            if tt > 0:
                s = A * (tt - tau * (1.0 - math.exp(-tt / tau))) if tau > 0 else A * tt
            else:
                s = 0.0
            phi_, m_, p_, T_ = self.state_at(s)
            ts.append(round(t, 10))
            Fs.append(self.force(t, d_eff, tau_open, eta, delay, p_amb))
            ms.append(m_)
            ps.append(p_)
            Ts.append(T_)
            if s >= self.s_end:
                break
        meta = dict(self.meta)
        meta.update({'A_eff': A, 'tau_open': tau, 'eta': _p('eta', eta), 'delay': dly,
                     'p_amb': _p('p_amb', p_amb), 'h_wall': 0.0})
        return ThrustCurve(dt, ts, Fs, ms, ps, Ts, ['?'] * len(ts), meta)


def unit_simulate(m_co2=0.008, volume=10.4e-6, T0_C=20.0, outlet=None, p_ref=P_ATM, nsteps=1000):
    """Integrate the adiabatic blowdown in the progress variable s (RK4) -> UnitCurve."""
    _Tables.build()
    _check_T0(T0_C)
    outlet = _p('outlet', outlet)
    T0 = T0_C + 273.15
    m, U = m_co2, initial_internal_energy(m_co2, volume, T0)
    st = vessel_state(m, U, volume, T0)
    G0 = nozzle(st, p_ref, outlet)[0]
    ds = m_co2 / max(G0, 1.0) / nsteps * 2.0

    def rates(m_, U_, Tg):
        st_ = vessel_state(m_, U_, volume, Tg)
        G, phi, h_out = nozzle(st_, p_ref, outlet)
        return -G, -G * h_out, phi, st_

    dm, dU, phi, st = rates(m, U, T0)
    PHI, M, P, TT_ = [phi], [m], [st.p], [st.T]
    phimax = phi
    for n in range(40 * nsteps):
        k1 = (dm, dU)
        r2 = rates(m + 0.5 * ds * k1[0], U + 0.5 * ds * k1[1], st.T)
        r3 = rates(m + 0.5 * ds * r2[0], U + 0.5 * ds * r2[1], st.T)
        r4 = rates(m + ds * r3[0], U + ds * r3[1], st.T)
        m += ds / 6.0 * (k1[0] + 2 * r2[0] + 2 * r3[0] + r4[0])
        U += ds / 6.0 * (k1[1] + 2 * r2[1] + 2 * r3[1] + r4[1])
        m = max(m, 1e-7)
        dm, dU, phi, st = rates(m, U, st.T)
        PHI.append(phi)
        M.append(m)
        P.append(st.p)
        TT_.append(st.T)
        phimax = max(phimax, phi)
        if st.p <= p_ref * 1.0005 or phi < 1e-3 * phimax:
            PHI[-1] = 0.0
            break
    meta = {'m_co2': m_co2, 'volume': volume, 'T0_C': T0_C, 'outlet': outlet, 'p_amb': p_ref}
    return UnitCurve(ds, PHI, M, P, TT_, meta)


@functools.lru_cache(maxsize=512)
def _unit_cached(m_co2, volume, T0_C, outlet, p_ref):
    return unit_simulate(m_co2, volume, T0_C, outlet, p_ref)


def unit_curve(cartridge='4g', T0_C=20.0, m_co2=None, volume=None, outlet=None,
               t_resolution_C=0.1):
    """Memoised UnitCurve for a named cartridge; T0 rounded to t_resolution_C (Monte Carlo)."""
    c = CARTRIDGES[cartridge]
    return _unit_cached(c['m_co2'] if m_co2 is None else m_co2,
                        c['volume'] if volume is None else volume,
                        round(round(T0_C / t_resolution_C) * t_resolution_C, 6),
                        _p('outlet', outlet), P_ATM)


def thrust_curve(cartridge='4g', T0_C=20.0, d_eff=None, tau_open=None, eta=None, delay=None,
                 p_amb=None, h_wall=None, m_co2=None, volume=None, m_shell=None, outlet=None,
                 dt=1e-3):
    """ThrustCurve (1 ms grid) for a named cartridge ('4g'/'8g') with optional overrides.

    Uses the fast unit-area path when the contents are adiabatic (h_wall == 0, default),
    otherwise the reference time-domain integration.
    """
    c = CARTRIDGES[cartridge]
    if _p('h_wall', h_wall) == 0.0:
        uc = unit_curve(cartridge, T0_C, m_co2, volume, outlet)
        return uc.to_curve(d_eff, tau_open, eta, delay, p_amb, dt)
    cur = simulate(c['m_co2'] if m_co2 is None else m_co2, c['volume'] if volume is None else volume,
                   T0_C, d_eff=d_eff, h_wall=h_wall,
                   m_shell=c['m_shell'] if m_shell is None else m_shell, tau_open=tau_open,
                   eta=eta, p_amb=p_amb, outlet=outlet, dt_out=dt)
    return cur


class ThrustFamily(object):
    """Unit curves on a temperature grid: force(t, T0) with linear interpolation in T0.

    d_eff, tau_open, eta, delay and p_amb remain free at look-up time (exact similarity).
    Build once (e.g. at deployment) and save with ``to_json``; ``from_json`` loads in ms.
    """

    def __init__(self, temps_C, units, cartridge):
        self.temps = [float(t) for t in temps_C]
        self.units = units
        self.cartridge = cartridge

    @classmethod
    def build(cls, cartridge='4g', temps_C=None, **kw):
        temps_C = temps_C or [float(x) for x in range(-5, 41)]
        return cls(temps_C, [unit_curve(cartridge, T, **kw) for T in temps_C], cartridge)

    def _bracket(self, T0_C):
        temps = self.temps
        if T0_C <= temps[0]:
            return 0, 0, 0.0
        if T0_C >= temps[-1]:
            return len(temps) - 1, len(temps) - 1, 0.0
        j = bisect.bisect_right(temps, T0_C)
        return j - 1, j, (T0_C - temps[j - 1]) / (temps[j] - temps[j - 1])

    def force(self, t, T0_C, d_eff=None, tau_open=None, eta=None, delay=None, p_amb=None):
        i, j, w = self._bracket(T0_C)
        a = self.units[i].force(t, d_eff, tau_open, eta, delay, p_amb)
        if w == 0.0:
            return a
        return a + w * (self.units[j].force(t, d_eff, tau_open, eta, delay, p_amb) - a)

    def co2_mass(self, t, T0_C, d_eff=None, tau_open=None, delay=None):
        i, j, w = self._bracket(T0_C)
        a = self.units[i].co2_mass(t, d_eff, tau_open, delay)
        if w == 0.0:
            return a
        return a + w * (self.units[j].co2_mass(t, d_eff, tau_open, delay) - a)

    def to_json(self, path, stride=3):
        """Save (every ``stride``-th point of each unit curve; stride 3 keeps |dF| < ~0.02 N)."""
        units = []
        for u in self.units:
            idx = list(range(0, len(u.phi), stride))
            if idx[-1] != len(u.phi) - 1:
                idx.append(len(u.phi) - 1)
            # resample onto a uniform grid of step stride*ds (the last point is the end of flow)
            n = idx[-1] // stride + (1 if idx[-1] % stride else 0)
            ds = u.s_end / n if n else u.ds
            pick = lambda arr: [arr[0]] + [u._lin(arr, k * ds, arr[-1]) for k in range(1, n)] + [arr[-1]]
            units.append({'ds': ds, 'meta': u.meta, 'phi': [round(v, 1) for v in pick(u.phi)],
                          'm': [round(v, 9) for v in pick(u.m)], 'p': [round(v, -2) for v in pick(u.p)],
                          'T': [round(v, 2) for v in pick(u.T)]})
        with open(path, 'w') as fh:
            json.dump({'cartridge': self.cartridge, 'temps_C': self.temps, 'units': units}, fh,
                      separators=(',', ':'))

    @classmethod
    def from_json(cls, path):
        with open(path) as fh:
            d = json.load(fh)
        units = [UnitCurve(u['ds'], u['phi'], u['m'], u['p'], u['T'], u['meta']) for u in d['units']]
        return cls(d['temps_C'], units, d['cartridge'])


# ---------------------------------------------------------------------------
# 8. CLI
# ---------------------------------------------------------------------------
def summary_table(temps=(10.0, 20.0, 30.0), cartridges=('4g', '8g'), **overrides):
    rows = []
    for c in cartridges:
        for T in temps:
            cur = thrust_curve(c, T, **overrides)
            s = cur.summary()
            s.update({'cartridge': c, 'T0_C': T, 'p0_bar': max(cur.p) / 1e5})
            rows.append(s)
    return rows


def _print_table(rows):
    hdr = ('cart', 'T0[C]', 'p0[bar]', 'peak[N]', 't_pk[ms]', 'burn[s]', 'I[N s]', 'out[g]',
           'left[g]', 'c_eff[m/s]')
    print(' '.join('%9s' % h for h in hdr))
    for r in rows:
        print('%9s %9.1f %9.1f %9.2f %9.0f %9.3f %9.3f %9.2f %9.2f %9.0f' % (
            r['cartridge'], r['T0_C'], r['p0_bar'], r['peak_N'], r['t_peak_s'] * 1e3, r['burn_s'],
            r['impulse_Ns'], r['expelled_g'], r['residual_g'], r['c_eff_ms']))


def main(argv=None):
    ap = argparse.ArgumentParser(description='CO2 cartridge thrust model (Span-Wagner EOS, '
                                             'homogeneous-equilibrium blowdown).')
    ap.add_argument('--temps', default='10,20,30', help='comma-separated cartridge temperatures [C]')
    ap.add_argument('--d-eff', type=float, default=None, help='effective hole diameter [mm]')
    ap.add_argument('--tau-open', type=float, default=None, help='opening time constant [ms]')
    ap.add_argument('--eta', type=float, default=None, help='thrust efficiency (default 1.0)')
    ap.add_argument('--h-wall', type=float, default=None, help='wall conductance [W/K] (default 0)')
    ap.add_argument('--outlet', default=None, help="'homogeneous' (default), 'vapour' or chi 0..1")
    ap.add_argument('--curve', default=None, help='print the full curve, e.g. 4g@20')
    ap.add_argument('--build-family', default=None, metavar='JSON',
                    help='precompute 4 g unit curves for -5..40 C and save them as JSON')
    a = ap.parse_args(argv)
    ov = {}
    if a.d_eff is not None:
        ov['d_eff'] = a.d_eff * 1e-3
    if a.tau_open is not None:
        ov['tau_open'] = a.tau_open * 1e-3
    if a.eta is not None:
        ov['eta'] = a.eta
    if a.h_wall is not None:
        ov['h_wall'] = a.h_wall
    if a.outlet is not None:
        ov['outlet'] = a.outlet if a.outlet in ('homogeneous', 'vapour') else float(a.outlet)
    if a.build_family:
        kw = {'outlet': ov['outlet']} if 'outlet' in ov else {}
        ThrustFamily.build('4g', **kw).to_json(a.build_family)
        print('saved', a.build_family)
        return
    if a.curve:
        c, T = a.curve.split('@')
        cur = thrust_curve(c, float(T), **ov)
        print('t[s]\tF[N]\tm_co2[g]\tp[bar]\tT[C]')
        for i in range(len(cur.t)):
            print('%.3f\t%.4f\t%.4f\t%.3f\t%.2f' % (cur.t[i], cur.F[i], cur.m[i] * 1e3,
                                                   cur.p[i] / 1e5, cur.T[i] - 273.15))
        print('# impulse %.4f N s' % cur.impulse)
        return
    temps = tuple(float(x) for x in a.temps.split(','))
    p = dict(DEFAULTS)
    p.update(ov)
    print('Parameters: d_eff=%.3f mm, tau_open=%.1f ms, eta=%.3f, h_wall=%.1f W/K, outlet=%s, '
          'p_amb=%.0f Pa' % (p['d_eff'] * 1e3, p['tau_open'] * 1e3, p['eta'], p['h_wall'],
                             p['outlet'], p['p_amb']))
    for c, v in CARTRIDGES.items():
        print('  %s: m_CO2=%.1f g, V=%.2f mL, shell=%.2f g (fill density %.0f kg/m3)' % (
            c, v['m_co2'] * 1e3, v['volume'] * 1e6, v['m_shell'] * 1e3, v['m_co2'] / v['volume']))
    _print_table(summary_table(temps, **ov))
    print('Thrust and impulse scale linearly with eta (stand-fit value for 8 g: %.2f).'
          % STAND_FIT_8G['eta'])


if __name__ == '__main__':
    main()
