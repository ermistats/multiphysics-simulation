# CO2 cartridge thrust model

16 October 2026. Model v3 (`primary-greece-v3-co2-physics`). © 2026 Ermis Tatsis.

The simulator's thrust no longer comes from a hand-drawn curve. It comes from a physical model of the punctured CO2 cartridge emptying, so the cartridge temperature, the burn duration and the shape of the push follow from thermodynamics. One number, the thrust efficiency η, is fitted to race times.

| File | Role |
|---|---|
| `scripts/thrust_model.py` | Full physics, offline (standard library only): equation of state, vessel phase solver, nozzle, blowdown integrators, CLI |
| `scripts/thrust_reference_data.py` | Published measurements used for checks (digitised stand curves) |
| `scripts/build-thrust-table.py` | Integrates a cartridge from −10 to 40 °C (1 °C steps, 0.25 °C where the fill leaves the liquid–vapour dome) and writes its table: `--cartridge 4g` (default, 0.25 °C across 29–33 °C near the critical point) → `server/data/thrust-primary-4g.json`; `--cartridge 8g` (0.25 °C across 19–22 °C) → `server/data/thrust-8g.json`; `--cartridge all` both |
| `server/propulsion.py` | Run time: picks the run's cartridge table (the 8 g one is read on first use), interpolates it in temperature, scales by η, applies the ambient-pressure correction (exact while the flow is choked; the unchoked tail it omits is worth at most about 2 ms of race time across 850–1050 hPa) |
| `tests/test_thrust_physics.py` | NIST agreement, conservation, temperature trend, measured-curve regression, table ↔ model consistency |

Each number below is marked **[M]** measured or published, **[D]** derived from published data, or **[A]** assumed or fitted.

## Physics

The cartridge contents have mass m and internal energy U in a fixed internal volume V. With V/m and U/m the phase, temperature and pressure follow from the **Span & Wagner (1996) reference equation of state for CO2**, the one behind NIST REFPROP and the NIST WebBook. It is implemented in pure Python and checked against NIST saturation data to ≤ 1e-4 relative.

The puncture discharges the contents with their bulk composition (violently flashing liquid, "homogeneous vessel"). Flow is through a homogeneous-equilibrium choked throat evaluated with **Leung's omega method** (API 520 Part I, Annex C). Pressure thrust is included:

    dm/dt = −A(t)·G,   dU/dt = −A(t)·G·h₀,   F(t) = η·A(t)·φ,   φ = G²v_t + (p_t − p_a)
    A(t) = (π d_eff²/4)·(1 − e^(−t/τ_open))

Why thrust decays: every kilogram that leaves lowers the internal energy, the remaining liquid boils and cools, and the vapour pressure falls with it (57 bar at 20 °C, 20 bar at −20 °C, 5.2 bar at the −57 °C triple point). Why temperature matters: a warm cartridge starts at a higher vapour pressure (45 bar at 10 °C, 72 bar at 30 °C). Above CO2's critical temperature (31 °C) the gain flattens.

The textbook "only vapour leaves" model was tested and rejected. For the 8 g cartridge it predicts a 0.75 N plateau out to about 1.3 s and leaves about 31 % of the CO2 as dry ice (for the 4 g: flow until 0.64 s, 24 % left), which is incompatible with measured 8 g cartridges that are empty in about 0.5 s.

With adiabatic contents the state depends only on s = ∫A dt, so the hole size, opening time, η and ambient pressure can change without re-integration. The server stores η = 1 curves at fixed d_eff and τ.

## Parameters

| Parameter | Value | Status and source |
|---|---|---|
| CO2 fill | 4 g | [M] organiser |
| Filled cartridge | 26.34 g (shell 22.34 g) | [M] organiser; shell [D] |
| Internal volume | 10.4 mL | **[A]**. 8 g shells measure 10.25–10.57 mL by water fill [M]; the 4 g shell (same 22 g steel body as an 8 g) is assumed equal. ±1 mL changes impulse by about ±3 % |
| Effective hole d_eff | 1.311 mm | [A] fitted to measured 8 g stand curves (a 2022 World Finals portfolio, 4 trials) |
| Opening time τ_open | 17.8 ms | [A] same fit |
| Efficiency η | **0.95300** | Fitted to the seven 2025 Greek team median times, cartridges assumed at 20 °C (`scripts/calibrate-primary.py`) |
| Firing delay | 0 | Unknown (estimate 5–20 ms); absorbed by η until measured |
| Wall heat | 0 (adiabatic) | [A]; 15 / 30 / 60 W/K would add 8.5 / 11.2 / 13.8 % impulse, absorbed by η |

At 20 °C and η = 1 the 4 g cartridge gives a peak of 6.90 N at 42 ms and delivers 1.030 N·s, expelling 3.88 g (0.12 g stays). Thrust falls below 2 % of its peak at 0.36 s; the flow ends at 0.40 s, which is the burn time the simulator reports. At 10 °C: 5.54 N and 0.932 N·s. At 30 °C: 8.58 N and 1.144 N·s.

## The optional 8 g cartridge

19 October 2026. The organiser asked for a future option: a cartridge with 8 g of gas, 29.2 g in total. A run chooses it with `"cartridge": "8g"` (default `"4g"`); the simulator shows it in Advanced as «Αμπούλα: 4 g (Δημοτικά) / 8 g · 29,2 g συνολικά». Sign-up (guest) accounts always race the 4 g. Its thrust comes from the same physics and the same script, with the 8 g cartridge's own fill and volume; everything else is shared with the 4 g model.

| Parameter | 8 g value | Status and source |
|---|---|---|
| CO2 fill | 8 g | [M] organiser |
| Filled cartridge | 29.2 g | [M] organiser. Matches the Australian 2025 regulations (charged cylinder 29 ± 0.5 g) |
| Empty shell | 21.2 g | [D] 29.2 − 8. **Lighter than the 4 g Primary shell (22.34 g)**, so after the burn an 8 g car is 1.14 g lighter than the same car with a 4 g; the organiser should confirm both masses |
| Body | about 18 mm × 65–66 mm | standard F1 in Schools / STEM Racing 8 g cartridge; used only as a plausibility check |
| Internal volume | 10.4 mL (fill density 769 kg/m³) | [M] two water-fill measurements of 8 g shells, 10.25–10.57 mL. The 4 g model's fill density (385 kg/m³) would need 20.8 mL, more than the whole 18 × 66 mm body (about 16.8 mL outside, 2.7 mL of it steel), so the measured volume is used, not the 4 g density. Across 10.25–10.57 mL the impulse changes by −0.7 to +0.4 % at 20 °C and about ±1 % at 30 °C |
| Effective hole d_eff, opening time τ_open | 1.311 mm, 17.8 ms | [A] the 4 g model's values, which were fitted to the measured 8 g stand curves in the first place; the puncture is assumed to be the same |
| Efficiency η | 0.95300 | **[A]** fitted to the 4 g Greek races and assumed for 8 g (see below) |
| Run-to-run scatter (prediction range) | 3.0 % impulse plus 8 % slow launches | [A] the 4 g repeat-run spread (CALIBRATION.md), assumed for 8 g |
| Temperature range | −10 to 40 °C table; 0–35 °C in the form | as the 4 g |

**Physics at η = 1** (`python3 scripts/thrust_model.py`): at 20 °C a peak of 7.49 N at 54 ms, 1.720 N·s, 7.84 g expelled (0.16 g stays); thrust below 2 % of the peak at 0.51 s, flow over at 0.55 s. At 10 °C: 5.96 N and 1.572 N·s. At 30 °C: 8.13 N and 1.780 N·s. Twice the CO2 gives 1.67 times the 4 g impulse: the 8 g's mean effective exhaust velocity is lower (219 against 265 m/s at 20 °C), because its contents are almost all liquid (the 4 g's are about a third vapour by mass at 20 °C) and a flashing liquid jet carries less momentum per kilogram.

**Liquid-full above about 20.4 °C.** At 769 kg/m³ the liquid fills the whole cartridge from 20.4 °C (19.3–21.5 °C across the measured volumes). Below that both cartridges start at CO2's vapour pressure (57 bar at 20 °C). Above it the 8 g starts as compressed liquid, at 99 bar at 30 °C and 121 bar at 35 °C; the model's short compressed-liquid phase (the first 10–20 ms, Leung's subcooled-liquid forms) is not validated by any measurement, but the impulse grows only slowly through it (1.780 N·s at 30 °C, 1.802 N·s at 35 °C). The table is 0.25 °C apart across 19–22 °C; elsewhere, between 1 °C steps, the impulse is within 0.1 % of the physics, and above 31 °C single milliseconds of the early transient can be off by up to 1 N with no measurable effect on race times.

**Why the same η.** η = 0.953 absorbs whatever the race loses against the model: tether and guide friction, the launch, track and timing, as well as the 4 g model's own unknowns (its assumed volume). The first group is the same for an 8 g car on the same track; the second is not, and no Greek race has been run with 8 g cartridges. The 8 g stand curves alone fit η ≈ 1.25 on a test fixture. A weak cross-check: a World-Finals-like car (50 g without cartridge, CdA 8 cm², Crr 0.01) runs 1.174 s with η = 0.953; the 2022 portfolio's 50 g test cars ran 1.18 s. Treat η for 8 g as uncertain by at least ±10 % until 8 g race times exist: on the default car that is 0.982 s at −10 % and 0.830 s at +10 % (0.899 s as installed; 0.863 s at η = 1, 0.720 s at the stand value 1.25). Every 8 g result carries the warning `cartridge_extrapolation` and its model block lists these assumptions (`model.thrust_model.assumptions`).

**Results, default car** (25 g without cartridge, CdA 12 cm², Crr 0.02, 20 °C, η = 0.953):

| | 4 g | 8 g |
|---|---|---|
| Mass at the start → at the end | 51.34 → 47.46 g | 54.20 → 46.36 g |
| Peak thrust, impulse | 6.58 N, 0.982 N·s | 7.14 N, 1.639 N·s |
| Thrust ends | 0.396 s | 0.548 s |
| 20 m time | 1.340 s | 0.899 s |
| Peak / finish speed | 17.7 / 14.0 m/s | 27.6 / 23.6 m/s |
| 80 % prediction range | 1.265–1.482 s | 0.858–0.980 s |

A 30 g car: 1.444 s against 0.960 s. With 10 °C cartridges: 1.491 s against 0.992 s; at 30 °C: 1.201 s against 0.862 s. The 8 g cars reach almost 100 km/h, well beyond the 2025 cars (about 16–18 m/s in the model), so drag, rolling and tether losses at those speeds are extrapolated too.

**For the organiser to confirm:** the exact 8 g cartridge (maker, and a spent one to measure its volume by water fill); that 29.2 g includes the 8 g of gas; the 4 g and 8 g shell masses (22.34 g against 21.2 g); that the puncture and start system are the same; the track, tether and timing for 8 g races; and, when they exist, 8 g race times to fit or check η.

## Checks against measurements

* **8 g stand curves** (a World Finals team's portfolio, 2022, 4 trials at 1 ms; mean 2.13 N·s): with only d_eff and τ fitted, the model reproduces the timing and shape (peak at 54 ms vs 55–65 ms measured; empty at about 0.5 s). Its amplitude is 17–19 % low at η = 1; η = 1.25 matches with RMS 0.24 N. WhiteBox/Pitsco reports about 2.10 N·s for an 8 g cartridge, consistent in impulse.
* **Greek race data** (7 team medians): η = 1 with nothing fitted gives RMSE 0.084 s; fitting η gives **η = 0.953, RMSE 0.0550 s**, marginally worse than the previous synthetic curve (0.0541 s; leave-one-team-out 0.0644 vs 0.0634 s). Finish times alone cannot tell the two curve shapes apart, and cannot separate η from d_eff (over 1.0–2.0 mm the RMSE moves only between 0.053 and 0.058 s).
* **8 g World-Finals-class sanity check:** a 50 g car gives 1.10–1.15 s at η = 1; the 2022 portfolio's 50 g test cars ran 1.18 s.

The stand reads about 31 % more impulse than races imply (η ≈ 1.25 vs 0.95). Fixture confinement, the tether, pitch and thrust misalignment are possible reasons; the data do not say which.

## Known limitations and the measurements that would remove them

1. **The 4 g volume is assumed.** Weigh a spent cartridge, fill it with water, weigh again (5 minutes).
2. **Outflow composition** is inferred from 8 g stand data only. One 4 g thrust curve on a load cell at ≥ 1 kHz, or the burn duration from high-speed video, would test it.
3. **The temperature effect is large and unvalidated:** about −14 ms of race time per +1 °C for a 25 g car. Log cartridge temperatures at events; an A/B test at 10 °C and 30 °C would validate or correct it.
4. **Firing delay** is unknown. Film the start box at 240–1000 fps.
5. **Race-day temperature** of the 2025 final is unknown; η was fitted assuming 20 °C. If the cartridges were warmer, the true η is lower, and vice versa.
6. Near the end of the burn the model briefly holds the triple point (dry ice forming at 5.18 bar) as a short thrust plateau (0.74 N from 0.279 to 0.298 s at 20 °C). This treatment is crude and measured 8 g curves do not show it; the plateau carries 0.014 N·s, about 1.4 % of the impulse.
7. Drag, rolling and tether losses are unmeasured for Greek cars and trade off against η.

## Sources

* Span, R. & Wagner, W. (1996). *J. Phys. Chem. Ref. Data* 25, 1509. doi:10.1063/1.555991. Coefficients as distributed in CoolProp.
* NIST Chemistry WebBook, CO2 fluid data (SRD 69).
* Leung, J. C. (1986), *AIChE J.* 32(10):1743; API Standard 520 Part I, Annex C (omega method).
* Engineering portfolio of a 2022 World Finals team, canister force chart (link kept in private notes)
* WhiteBox Learning, "Cartridge Force" (Pitsco 8 g), archived 2020.
* Australian Technical Regulations 2025 (charged cylinder 29 ± 0.5 g); UK Professional Class regulations 2016–17.
* Organiser, October 2026: the 8 g option, «αμπούλα με 8 g αερίου (συνολικό βάρος 29,2 g)».
* Greek STEM Racing 2025–26 competition regulations (24 m track, 20 m timed, 1 kg tether tension).
* Infinitude and UiTM JAEDS 2024 CFD and wind-tunnel drag results (CdA 6.3–10.7 cm² for World Finals cars).
