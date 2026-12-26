# The high-school (secondary) class

Model id `secondary-greece-v2`. Status on every time: **"Calibrated to 7 Greek cars, one event. Not independently validated."**

This file holds no team, school or per-car data, and none may be added without that team's permission. The fit's inputs stay outside the repository. No number here comes from a CFD solver of ours: our own CFD failed validation for cars, so no car CdA exists from it.

## What is here

| Where | What |
|---|---|
| `server/secondary.py` | Constants, the three ridge pairs, the force shapes, `FLEET_2025`, the own-times posterior, what-ifs, sources, warnings |
| `server/simulation.py` | `CATEGORIES`, `validate_inputs`, `model_for`, `resistance_force`, `_secondary_calibration`, `_secondary_analysis` |
| `server/uncertainty.py` | `improvements` with the optional `pairs` and `hold_limit`; Primary's calls are unchanged. This class no longer uses its band |
| `simulator/category.js`, `category.css` | The page of this class, loaded only for it. `index.html` stays the Primary page |
| `simulator/simulator.js` | Thin gates on `secondary()`: limits, the run request, the results |
| `simulator/team-session.js` | The account's class: `classFor`, the event `piforce:category` |
| `tests/test_primary_lock.py` | Seven golden digests that keep Primary byte-identical |

## The model in short

- A 48 g minimum car on the 8 g cartridge (29.2 g filled, 8.00 g CO₂) over 20.0 m. Race solver `server/fastrace.py` and thrust table `server/data/thrust-8g.json` are Primary's, unchanged.
- **One number was fitted**: a constant mechanical force F_m = 0.504 N, with the scale on the thrust table held at η₈ = 1.2173 (not an efficiency) and the cartridge at 18 °C.
- **J and F_m are a pair.** Race times hold them along a ridge and cannot separate them, so a what-if runs at three pairs:

| Pair | η₈ | J18, N·s | F_m, N |
|---|---:|---:|---:|
| low | 1.0652 | 1.800 | 0.145 |
| v1 | 1.2173 | 2.057 | 0.504 |
| high | 1.2799 | 2.163 | 0.650 |

- Neither number was measured and F_m has no named cause. The page shows no split of F_m.
- **Guides, bearings and rolling are model assumptions, as in v1** (restored in v2 without a new id: every default time is unchanged). F_m = 0.408 N (unattributed) + μ_guide × 0.25 N + the bearing force, with μ_guide polymer 0.30, ceramic 0.15, titanium 0.5 (`GUIDE_FRICTION`, `GUIDE_LOAD_N`) and the bearing force ball 0.021, hybrid 0.008, bush 0.025 N (`BEARING_FORCE_N`). Polymer guides on ball bearings are the fitted 0.504 N exactly (`option_force` adds 0), so every golden below is identical. Another choice is a fixed difference from the default at every pair, on a calibrated force and in every shape (`mechanical_force`). The rolling coefficient Crr is an input (`rolling_coefficient`, 0–0.05, default 0.005, the fit's value): rolling = Crr × mass × g in every outcome, and the mass shape's μ_p (fitted at 0.005) adds the difference. Only the total force was identified; none of these was measured.
- A lighter option can take the speed² shape's 0.015 N constant part below zero. The constant force then stops where rolling still holds the car at rest (−Crr × the car without its cartridge × g), because a negative total resistance would push a car at rest. So in that shape a second lighter option may change nothing: hybrid bearings on ceramic guides read −7 ms (0 to −8).
- **The force has three shapes, and the times cannot separate them.** Constant (the model), growing with mass (F_m = 0, a rolling coefficient μ_p) or growing with speed² (0.015 N static plus an extra CdA X_p). Each is fitted so that the default 48 g car takes the constant-force time at that pair:

| Pair | μ_p | X_p, cm² |
|---|---:|---:|
| low | 0.2129 | 7.214 |
| v1 | 0.7276 | 25.196 |
| high | 0.9370 | 31.804 |

  Three shapes × three pairs give the nine outcomes (`OUTCOMES`) every what-if is raced over. The model's own answer is constant force at v1.
- Default car: CdA 10.6 cm² (flagged, tested by nothing), wheels 5.38 g, k 0.812, ΣI/r² 4.37 g, Crr 0.005, polymer guides, ball bearings, air 18 °C, 43 %, 1013.25 hPa. No reaction time: the event's times exclude it.

Race golden values (the nominal time at the v1 pair), ±0.5 ms: 48.0 g 1.1521 s; 49.0 g 1.1660 s; 60.0 g 1.3243 s; T_c 21 °C 1.1130 s; CdA 9 cm² 1.1370 s; ΣI/r² 3.2 g 1.1359 s; ceramic guides 1.1339 s (F_m 0.4665 N); hybrid bearings 1.1456 s; titanium guides on bushes 1.1807 s (0.558 N); Crr 0.05 1.1683 s; Crr 0 1.1503 s (`tests/test_secondary.py`; the guides, bearings and Crr also against an independent integrator in `tests/test_secondary_independent.py`).

## Inputs

Sent by the page, all of them on show in the setup pane (no «Προχωρημένα»), by section:

| Section | Input | Range | Changes |
|---|---|---|---|
| Αυτοκίνητο | `dry_mass_g`, mass without cartridge | 48–150 g | the time |
| Τροχοί και άξονες | `wheel_mass_g` (all 4) | 0.4–30 g | the time (mass and inertia) |
| | `wheel_diameter_mm` | 26–40 mm | the T7.5 warning and the rear-load check only |
| | `wheel_inertia_factor` k: thin rim 0.78, solid disc 0.50, typed, or the CAD dialog | 0–1 | the time (inertia) |
| | `bearing_type`: ball, hybrid, bush | option | the time, by the model's assumption |
| | `rolling_coefficient` Crr | 0–0.05 | the time, by the model's assumption |
| Οδηγοί γραμμής | `guide_material`: polymer, ceramic, titanium | option | the time, by the model's assumption |
| Αεροδυναμική | `drag_area_cm2` with `cda_source` (none, cfd_checked, coast) and the CFD dialog | 5–19 cm² | the time; the source is a label |
| Αμπούλα και συνθήκες | `cartridge_temperature_c`, `temperature_c`, `pressure_hpa`, `humidity_pct` | 5–35 °C, 5–35 °C, 850–1050 hPa, 0–100 % | the time |
| Διαστάσεις (κανονισμοί) | `wheelbase_mm` (T7.3), `thrust_line_height_mm` (T5.2), `centre_of_mass_height_mm` (T3.5), `centre_of_mass_behind_front_axle_mm`; optional, empty by default, sent only when filled | rules' limits | the rear-load warning only, with all four |

`wheel_source` (default, mass_only, cad, cad_weighed) follows the wheels: typed or preset wheels are `mass_only` (both back at 5.38 g and 0.812: `default`), the CAD dialog's figures `cad` or `cad_weighed` until a wheel number is typed. Typing a CFD CdA by hand makes it `none` (not measured); a coast-test CdA counts once typed. A saved v1 run keeps its guides and bearings and loses only `cartridge_temperature_source` (`RETIRED_INPUTS`); a run saved before Crr, guides and bearings were inputs raced their defaults and restores with them.

## The expected time and its ±

The page gives **one expected time with a ±**, never a band. The statistic is the median of a car's runs at the conditions entered; the defaults are the 2025 final's (20 m, cartridge 18 °C, air 18 °C, 43 %, 1013.25 hPa). v1's 5–95 % band (1.03–1.37 s on the default car) is gone: 64 % of its variance came from a 4.5 % common impulse and a 3 °C cartridge spread that no data support, and its CdA and wheel widths counted the car-to-car spread a second time.

**No own times (or only 1–2).** The time is the nominal race time at the v1 pair (48.0 g: 1.152 s; 50.0 g: 1.180 s) and the ± is a fixed **±0.09 s** (`FLEET_HALF_WIDTH_S`): the smallest hundredth that held all 7 cars of 2025, each left out of the fit in turn. "7 of 7" therefore holds by construction; the fair figure is the largest miss, 80.1 ms (81.5 ms from the centre rounded to 0.01 s). With no times of its own a car's time is close to the 2025 fleet average, corrected for mass. The fleet predictive (the dialog's one-run range and chart middle) is moved so its median is the headline: the nominal time was fitted to car medians, which already hold the slow runs, so the prior's own median sits about 4 ms high. The dialog's chart ends at the stated time ± 0.09 s, not at the model's tails.

Times in `expected` keep 6 decimals, so the page rounds them once (48.2 g races 1.15481 s: 1,15 s, not 1.155 and then 1,16 s).

**Three or more own times** (`MIN_OWN_RUNS`), behind the page's «Βαθμονόμηση» button. In short (`secondary.calibrate`):

1. Prior: a t distribution (6 df, scale 0.0427 × √(1 + 1/7) s) centred on the nominal time of the car the times were measured with, at the conditions they were taken in.
2. Each run: with probability 0.091 a slow run, 5–18 % slower, as in 2025; with probability 0.02 (`OUTLIER_SHARE`, not a 2025 figure) an outlier, anything from 5 % slower up to the 2.50 s input limit (a bad launch, a snag, a typo); otherwise a normal scatter σ_j × b around the car's level b. At most one run of a set may be the outlier (`_cell`), so one bad run is called slow («αργή;») instead of moving the level, while a whole set far from the model is still the car's. σ_j takes 9 equal-weight nodes of a lognormal (median 2.003 %, log SD 0.506). Future runs (step 3) are drawn as in 2025, without the outlier.
3. A grid over b (0.001 s steps) × the 9 nodes gives the posterior; a fixed table of 4000 × 8 future runs (seed `uncertainty.FIXED_SEED`) gives the predictive of an 8-run median.
4. The expected time is its median. The ± is the larger of its 95 % and 5 % distances, rounded up to 0.01 s, at least 0.03 s (the race's own 8-run noise).
5. The force is recalibrated per pair (bisection on 0–2 N) and the shapes refitted, so the trace, the what-ifs and the logged time all use the car's own force.
6. If the setup or the conditions changed since the times (car, air and cartridge temperature, pressure, humidity), the model's change is added and the ± widened by how far the nine outcomes disagree on it. Times at 1.18–1.20 s with an 18 °C cartridge give 1.191 s ± 0.03; raced at 10 °C, 1.350 s ± 0.10 (the nine outcomes disagree by 66 ms), not the 1.196 s of the same times read as if taken at 10 °C.
7. The times are used only if the model reproduces them on that car (`reproducing_pairs`): at the v1 pair the calibrated force and the three refitted shapes give the target within 1 ms, and the car still finishes with 0.003 N more force. Otherwise the page keeps the fleet basis and ±0.09 s and says `own_far_from_model`: times so fast the force would be clipped at 0 N, or so slow the car is near a stall (the default car cannot go slower than about 1.88 s). Another pair that cannot reach the times (the low pair below about 1.0955 s on the default car) is ruled out by them and leaves the what-ifs' range; its force at 0 N does not make the times far.
8. `own_off_median`: the calibrated level is further from the median of the times than the ± they give. On runs drawn from the 2025 model this happens for about 1 % of sets of 3–4 times and none of 5 or 8; it means several slow runs or a mistyped time, and the page says to check them.

All constants are fleet-level (`FLEET_2025`); no per-car number enters the repository.

**How it was checked.** One event, leave-one-car-out: every fleet constant re-estimated on the other 6 cars, the range tested exactly as the page shows it, with the outlier share and the at-most-one rule as shipped (without them: 0.92/0.70, 0.88/0.76, 0.84/0.62, 21.2/21.2/22.9 ms; none got worse).

| Own times | ± held (displayed range) | Worst car | Mean miss | Typical ± |
|---:|---:|---:|---:|---:|
| 0 | 7 of 7 cars (by construction); largest miss 80 ms | — | 43.6 ms | 0.09 s |
| 3 | 0.93 | 0.71 | 21.3 ms | 0.04 s |
| 4 | 0.89 | 0.76 | 21.2 ms | 0.04 s |
| 5 | 0.84 | 0.62 | 22.9 ms | 0.04 s |

The fleet average alone misses by 46 ms. At 5 times the target was the median of only 2–3 remaining runs, which understates race coverage. Below 3 times the worst car falls to 0.62–0.68, and one of two runs can be a slow one, so 1–2 times change nothing.

Limits: one event, one track, one day; all coverage is within it. Run order was not kept, so whether practice runs predict race runs is untested. The absolute level has no second event to test it; the only out-of-sample number is still the blind miss of −96 ms before the fit. Another day or track can move every car together, by an amount we do not know.

**Other times**, in the dialog only: the scored time (C9.6, mean of the 2nd to 5th quickest of 8 race times, a time that the organiser then turns into points) is the time − 9 ms, a fleet offset; one run is a range (48 g: 1.05–1.29 s); the 2025 cars' mean is 1.16 s with SD 0.05 s, with no minimum, maximum or rank.

## What-ifs

`WHAT_IFS`: 1 g lighter car, 20 % less CdA, wheels 1 g lighter (a car at 48 g is held there and only the inertia drops), wheels with the mass nearer the axle (ΣI/r² 3.2 g), ceramic guides and hybrid bearings (the last two only for a car that does not have them, `ASSUMED_WHAT_IFS`, marked «υπόθεση» on the page). `what_ifs(inputs)` keeps every label true: the wheels' row only for wheels above ΣI/r² 3.2 g (below it, it would add inertia), and a car between 48.05 and 49 g gets «Ελαφρύτερο, ως τα 48,0 g» (down to the T3.6 minimum) in place of the 1 g row. Each is raced over the nine outcomes: the number is the model's (constant force, v1), the range in brackets is the fastest and slowest of the nine. For a gram of mass that range spans a factor of 2 (−9 to −20 ms on a 50 g car); CdA and wheels agree far better. A difference between common factors cancels: the −1 g change stays −11.5 to −19.4 ms across the whole of v1's band. Ceramic guides on the default car: −18.1 ms (−6.6…−19.1), hybrid bearings −6.4 ms (−4.9…−6.8), both v1's assumption raced over the same nine outcomes; the low end is the speed² shape, whose constant part is small. Removed: heavier cars, the cartridge temperature and any force row. "Runs each to see it" (`RUNS_TO_SEE`) is unchanged.

## Own times

- Sent as `own_run_1_s` … `own_run_8_s` (0.90–2.50 s each, without reaction, any subset, used in key order) and, when the car or the conditions changed since, `own_setup_dry_mass_g`, `own_setup_wheel_mass_g`, `own_setup_wheel_inertia_factor`, `own_setup_rolling_coefficient`, `own_setup_guide_material`, `own_setup_bearing_type`, `own_setup_drag_area_cm2`, `own_setup_temperature_c`, `own_setup_cartridge_temperature_c`, `own_setup_pressure_hpa`, `own_setup_humidity_pct` (the page sends all eleven then; the guides and bearings as named options, `OWN_SETUP_CHOICES`, validated as `optional_choices`). A setup key without a time is refused; a missing one means the same as the request.
- Guides, bearings and Crr changed since the times are the model's change with its margin, as the car is: the force is calibrated net of the options the times were taken on. Times 1.18–1.20 s on polymer guides, raced on ceramic: 1.170 s ± 0.04 (margin 13.7 ms), against 1.191 s ± 0.03.
- The conditions are frozen with the times: a later change of the cartridge or air temperature, pressure or humidity is the model's change with its margin, as a change of the car is. Without the `own_setup_*` conditions the times are taken to be at the request's conditions.
- Stored with the run's inputs, alongside the team's other runs; never shown to another team. They never change the car's `setup_key`, and a restored run brings its times back.
- The result names the slow-looking runs (`expected.own.slow_runs`, an outlier included), the car's mean scatter, whether the times sit more than 0.15 s from the model, and the calibrated level at the times' setup (`expected.own.level_s`) for `own_off_median`.

## What the page may say

Binding for every piece of student text. Greek first, with an English mirror where the page has English. Times to 0,01 s, the ± in seconds, what-ifs in ms.

| Claim | May say | May not say |
|---|---|---|
| Race time | «Αναμενόμενος χρόνος 1,15 s ± 0,09». Always with its ± and the status pill | A time with no ±. The words "nominal" or "band" on the card |
| Accuracy, no times | «±: στον τελικό 2025, με κάθε ένα από τα 7 αυτοκίνητα υπολογισμένο από τα υπόλοιπα, το μοντέλο έπεσε έξω το πολύ 80 ms.» In the dialog: when each 2025 car was computed from the other 6, the model missed by 44 ms on average and at most 80 ms; the fleet average alone, 46 ms, almost the same | That all 7 cars were inside the ± (true by construction: ±0.09 is the smallest hundredth that held them). "90 %". "Accuracy X ms" without its condition. That it holds at another event. Rounding the two misses to 0,04 and 0,05 s (it reads as 20 % better; it is 6 %). A second time in seconds on the card |
| Accuracy, own times | «± από τις {n} δοκιμές σου, στην πίστα όπου μέτρησες.» In the dialog: with 3–4 times the remaining runs fell inside the ± about 9 times in 10, 7 in 10 on the least steady car, on the same track and day | That it predicts the final or another track. A ± from 1–2 times. "Verified" |
| Call to action (no times) | «Γράψε 3 χρόνους από την πίστα σου: το ± γίνεται περίπου 0,04 s.» | A promise of a specific ± |
| Conditions and day | «Στις συνθήκες του τελικού 2025: 20 m, αμπούλα 18 °C.» Another day or track can make every car faster or slower together, by an amount we don't know yet; the differences from a change stay | A size for that shift as data |
| Why cars differ | Without own times the time is almost the 2025 fleet average, corrected for mass. Mass, wheels and start-of-motion slope did not explain the differences; no car had a measured CdA | Any named cause. That CdA does not matter |
| A change | «1 g ελαφρύτερο: −14 ms (−9 έως −20), στο μοντέλο». Footnote: in the model; in brackets, every way the model fits the 2025 times. Plus the runs-each line | That a change was measured. A promised gain. A gain from "less force" |
| Guides, bearings, Crr | «Κεραμικοί οδηγοί: −18 ms · υπόθεση μοντέλου», a «υπόθεση» badge on their what-if rows, and «Η διαφορά … είναι υπόθεση του μοντέλου, όχι μέτρηση.» in their help; Crr: «≈ 4 ms ανά 0,01 · υπόθεση μοντέλου» | That the difference was measured. That the guides cause the force («οδηγοί ευθύνονται»). F_m's split (0,408 N) as data |
| Mass | "About 9–20 ms per g, in the model". "The slope seen across cars is unresolved" | A measured slope |
| CdA | "About 7–10 ms per cm², in the model" (the nine outcomes of −20 % on the default car). "Compare changes, not the absolute time" (entered CdA) | A CdA from any page tool. A CFD number of ours |
| Force | "A large mechanical force slows the cars; where it comes from we do not know. In the model, 0.01 N ≈ 5 ms" (dialog only) | That 0.50 N was measured. Any cause or split. Force as advice |
| J and η | J and F_m as a pair, "model scale" | That η is an efficiency. That J was measured |
| Cartridge temperature | "Colder is slower: model only, ≈ {per_c} ms per °C". The C9.12 21 °C note with what to enter: «Άφησε 18 °C: σε αυτό βαθμονομήθηκε το μοντέλο. Άλλαξέ το μόνο αν ο διοργανωτής δώσει τη θερμοκρασία του αγώνα.» | A validated slope. Advice to warm cartridges. 21 °C as the value to enter |
| Scatter and slow runs | "A car's runs usually differ 2–3 %, with the odd slow one". A chip «αργή;», also on a run far slower than the rest. `own_off_median`: «Ο βαθμονομημένος χρόνος απέχει {d} s από τη διάμεσο των χρόνων σου, περισσότερο από το ±. Έλεγξε ότι τους έγραψες σωστά.» | A cause for a slow run. That a time was mistyped |
| Scored time | «Χρόνος βαθμολόγησης (C9.6: μέσος όρος της 2ης έως 5ης πιο γρήγορης από 8 δοκιμές)» / "Scored time (C9.6: mean of the 2nd to 5th quickest of 8 runs)": about 0.01 s less | "Score" or «Βαθμός» for a time (the time becomes points only in the organiser's formula). "Best" |
| Fleet | "2025 cars: mean 1.16 s, standard deviation 0.05 s" (dialog) | Fastest or slowest 2025 time. Any team. Any rank. "Would win" |
| Ranking | «Το μοντέλο δεν κατατάσσει αυτοκίνητα» | Which of two teams' cars is faster |
| Speeds, thrust | "Modelled, not measured" | Measured wording |
| Legality | A rule's limit with its article, e.g. «T7.5: 28,0–32,0 mm», per wheel for CAD wheels (an axle outside it is named even when the mean is inside) | That a car is legal or illegal. Penalty points for a car |
| Teams | Fleet-level figures | Named results, per-car data or CAD |

So this class has no best-time badge, no leaderboard, no "would win N times in 100", no gap to the best, no sector times and no stopwatch intro. The car view, the wind tunnel and the explanations are hidden: they describe the Primary template car. A CdA from the wind tunnel is ignored. The Additional Challenge is Primary's sheet: pupils and teachers of this class do not see it, its API answers `eligible: false, reason: "class"` and refuses writes with `other_class`, and the staff list leaves these teams out.

## Asking teams for CdA and wheels

Keep the same questions on the organiser's sheet. A source is now a label (and a check that its value was sent); it sets no width.

**CdA.** Ask for the drag force and the speed it was computed at, never a reduced Cd: `CdA = 2 F / (ρ v²)`. Example: 0.2542 N at 20 m/s and 1.199 kg/m³ gives 10.60 cm². The page refuses a result outside 5–19 cm² as a unit error and warns outside 7–15; no rule sets a CdA limit, so this is a plausibility check only. A CFD value counts only with these answered: whole car or half model doubled, rotating wheels, moving floor, cartridge tail in the model, guides and line in the model, cell count, solver and yaw 0. Reference speed 18–22 m/s is preferred. The answers stay on the page and are not stored.

Treat an entered CdA as relative for now. F_m was fitted at CdA 10.6 on all cars, so a CFD bias against 10.6 moves the absolute time for no physical reason. When all cars report CdA, refit F_m and bump the model id.

| `cda_source` | Means |
|---|---|
| `none` | Default 10.6 |
| `cfd_checked` | CFD, every question answered |
| `coast` | Two-speed coast test |

**Wheels.** Per axle: real mass, rolling diameter, and I about the axle from CAD. I_real = I_CAD × (m_real / m_CAD), m_w = 2(m_f + m_r), ΣI/r² = 2(I_f/r_f² + I_r/r_r²). I is accepted in g·mm² or kg·m² (200 g·mm² = 2.0e-7 kg·m²) and refused outside 0.5–2 times a solid disc as a unit error. Only what spins counts: tyre and bearing outer race; parts on the inner race of a fixed axle do not, a turning axle does. CAD density is usually wrong, so weigh the real wheel. Worked check, of no real car: 2(200 + 240) g·mm² / (14.00 mm)² = 4.49 g.

| `wheel_source` | Means |
|---|---|
| `default` | 5.38 g, k 0.812 |
| `mass_only` | Weighed mass, k by shape: thin rim 0.78, solid disc 0.5 |
| `cad` | CAD mass and I |
| `cad_weighed` | CAD I scaled by real masses |

## Rules

The Greek regular class (Gymnasia and Lykeia) builds to the **World Finals Technical Regulations**: the Greek 2025-26 Competition Regulations say so (C2.4.1, C14). WF 2026 (10 Feb 2026) and STEM Racing UK Professional 2026/27 (1 Jun 2026) have the same limits. The separate Entry Class (organiser's kit wheels and axles) is not modelled. **UNCONFIRMED:** the Greek 2026-27 national rules and the WF 2027 Technical Regulations were not found; until they appear, WF26 = UK Pro 2026/27 is the rule set.

| Rule | Limit | In the simulator |
|---|---|---|
| T3.6 car mass without cartridge | ≥ 48.0 g; under it the judges add 0.2 g of ballast per 0.1 g missing, so the car races heavier | Refused under 48 g; the help says why |
| T7.5 wheel diameter | 28.0–32.0 mm across the contact width, per wheel | Accepted 26–40 mm, warned outside 28–32 with the rule (the diameter does not change the time; owner decision D2). CAD wheels are checked per axle: an axle outside 28–32 is warned by name, one outside 26–40 cannot be used |
| T5.2 thrust line | 30.0–40.0 mm above the track | `thrust_line_height_mm` 30–40 |
| T3.5 total height | ≤ 65.0 mm with cartridge | `centre_of_mass_height_mm` 0–65 |
| T7.3 wheelbase | 120.0–140.0 mm | `wheelbase_mm` 120–140; the centre of mass must sit at or ahead of the rear axle |
| C9.6 Fastest Car | Mean of the 2nd–5th best of 8 car race times | The scored figure, time − 9 ms (fleet offset) |
| C9.10 track | 20 m start gate to finish gate | 20.0 m |
| C9.12 cartridges | Organiser's 8 g, stored at 21 °C, 28.9–29.4 g filled | 29.2 g; default 18 °C, the fitted event's sheet. Ask the organiser what is logged on race day; do not move the default without a refit |

The page may quote a rule's limit and its article; it never says a car is legal or illegal.

## Golden values of v2

From the spec's reference implementation (`tests/test_secondary.py`, `GOLDENS` and `WhatIfTests`). Default inputs unless stated; times in s, what-ifs in ms (negative = faster; brackets: fastest…slowest of the nine outcomes). Tolerances: time ±0.001 s, quantiles and one run ±0.002 s, what-ifs ±0.3 ms, ± exact.

| # | Request | Time | ± | Other |
|---|---|---:|---:|---|
| G1 | default 48 g | 1.152 | 0.09 | fleet; one run 1.052–1.294, predictive median 1.152; CdA −20 % −19.9 (−21.5…−15.7); ceramic guides −18.1 (−19.1…−6.6); wheels nearer the axle −16.2 (−17.0…−10.4); wheels −1 g −11.2 (−11.8…−7.3); hybrid bearings −6.4 (−6.8…−4.9); no 1 g lighter row; 13.9 ms/g, 9.7 ms/cm², −15.2 ms/°C, 3.5 ms per 0.01 of Crr |
| G2 | 50 g | 1.180 | 0.09 | 1 g lighter −14.0 (−20.2…−9.0); wheels −1 g −25.3 (−32.1…−16.2); ceramic guides −19.2 (−21.0…−6.8); hybrid bearings −6.8 (−7.5…−5.1) |
| G3 | times 1.18, 1.19 | 1.152 | 0.09 | fleet; `own_runs_too_few` |
| G4 | 1.18, 1.19, 1.20 | 1.1906 | 0.03 | force 0.5754 N; scatter 1.64 %; raw ± 0.0253 |
| G5 | 1.18, 1.19, 1.33 | 1.1851 | 0.04 | third run slow; raw ± 0.0328 |
| G6 | 1.10, 1.11, 1.12 | 1.1143 | 0.03 | |
| G7 | 8 times, last 1.29 | 1.1507 | 0.03 | floor applies (raw 0.0188); last run slow |
| G8 | 1.08, 1.15, 1.22, 1.12 | 1.1336 | 0.06 | `own_scatter_high` (3.27 %); raw ± 0.0547 |
| G9 | 49 g, times at 50 g | 1.1775 | 0.04 | margin 5.9 ms; `own_setup_differs` |
| G10 | 1.40, 1.41, 1.42 | 1.4086 | 0.05 | `own_far_from_model`; force 0.8240 N |
| G11 | 1.18, 1.19, 1.50 | 1.1851 | 0.04 | third run slow (was 1.289 s ± 0.06 before the outlier share) |
| G12 | 1.15, 1.16, 1.17, 2.40 | 1.1619 | 0.03 | last run slow; force 0.5234 N (was 1.470 s, not slow, 0.86 N) |
| G13 | 1.08, 1.09, 1.10 | 1.0948 | 0.03 | low pair ruled out, not `own_far_from_model` |
| G14 | 1.14, 1.15, 1.16, 1.29, 1.30, 1.31 | 1.1531 | 0.05 | last three slow; `own_off_median` (0.07 s from the median 1.225) |

Titanium guides on bushes: ceramic guides −44.9 (−47.6…−28.2), hybrid bearings −9.4 (−10.0…−7.0). The G4 times raced on ceramic guides (timed on polymer): 1.1696 s ± 0.04, margin 13.7 ms.

## How a team lands here

`teams.category` is set by the admin (`docs/SIMULATOR-ACCOUNTS.md`). The account bar reads it: a pupil's team, a teacher's chosen team; the admin and an organiser pick a class in the bar, since they test both; a sign-up account and the classroom password stay Primary. A run names `category` only when it is not Primary, and the server refuses a mismatch with 409 `category_mismatch`, using no run. The bar then reads the account again and the page follows. `piforce.category.v1` in the browser only draws the right page at once. A saved run keeps its class: a team's page refuses one of another class, with a message.

## What would change this

- Finish speed on 3–5 cars (marks every metre, 240 fps) would pick the ridge pair: on the default car the model predicts 17.7, 15.5 and 14.6 m/s at the 20 m line for the low, v1 and high pairs (constant force; all three take 1.151–1.153 s).
- A push-coast test on the line would separate the force shapes, and narrow the mass what-if from 9–20 ms per g.
- A second Greek event, as a blind test before any refit, would size the day-to-day shift and test whether ±0.09 s and the own-times ± survive it.
- Runs stored in launch order would test whether practice runs predict race runs.

Any of these bumps the model id. Times alone settle none of them.
