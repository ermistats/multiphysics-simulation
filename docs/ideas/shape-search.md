# A search for a faster shape

`analysis/search.py` bends your own car, flies the bent car in the fine wind tunnel, learns from every flight and chooses the next shape. **No faster shape has been found yet.** The search is ready and tested; on its first day it flew the car itself twice and one changed shape.

```bash
.venv/bin/python -m sim4stem.analysis.search --shapes 40 --repeats 3 --prove 2
```

This starts the search or goes on with it. Everything is kept in `out/search/the-car.json`, which is written anew after every flight, so it can be stopped at any second (ctrl-C) and loses one flight at most. Without options the command prints what is known so far. `--try nose=-2.5` flies the car with that slider alone, and the search learns from it too. The file describes a private car: leave it in `out/`, which git ignores.

## What it may change

Eight sliders (`geometry/bend.py`) move the surface of the CAD file itself. The wheels, axles, helmet, halo, line guides, the cartridge's chamber and 3.2 mm round it stay exactly as they are.

| Slider | What moves | Limits, mm | Can 1 mm cells judge it? |
|---|---|---|---|
| `front_ramp` | rear edge of the ramps ahead of the front wheels, up | -5 to 2.5 | poorly: the ramp is under 2 mm thick |
| `front_ends` | outer ends of the front wing at the wheels, outwards | -3 to 3 | poorly, for the same reason |
| `wing_angle` | rear edge of the front wing's planes, up | -2 to 2 | **no**: the planes are thinner than one cell |
| `nose` | tip of the nose, up | -2.5 to 0.5 | probably |
| `side_width` | sides of the body, outwards | 0 to 4 | yes |
| `side_tail` | where the sides close in ahead of the rear wheels, to the rear | -10 to 2.5 | yes |
| `back_height` | body behind the driver, up | -5 to 4 | yes |
| `tail_length` | bodies behind the rear wheels, longer | -6 to 5 | yes |

- **Why these.** The wheels make more than half of the drag, and they may not change. What can change is the air that the front wing and the body send at them. The rear wing makes 2 % of the drag and is too thin for these cells, so it has no slider.
- **Narrower sides are not possible:** the virtual cargo of the rules needs their width.
- **"Yes" means** that the part is several cells thick. It does not mean that the answer is right: that is what the proof in finer cells is for.

One flight of the car itself in 1 mm cells, beside the fine flight of the same car (0.25 mm on the wings, guides and sharp edges), shows which numbers can be used. Drag areas in cm², computed:

| Part | 1 mm | Fine | 1 mm reads |
|---|---:|---:|---|
| Rear wheels with caps | 5.70 | 5.25 | 9 % more |
| Front wheels with caps | 3.95 | 3.77 | 5 % more |
| Body with cartridge | 1.80 | 1.71 | 6 % more |
| Halo and helmet | 0.97 | 0.86 | 13 % more |
| Front wing and nose | 3.19 | 1.80 | **77 % more** |
| Rear wing | 0.62 | 0.33 | **88 % more** |
| Line guides | 1.17 | 0.85 | **38 % more** |
| Whole car | 19.43 | 16.54 | 17 % more |

So 1 mm cells can follow what a bend does to the wheels and the body. What they say about the front wing's own drag is not to be believed, and a gain found there needs the proof most. They also read less lift on the front axle, 7.7 against 10.0 cm².

## What is checked before a flight

- **The surface stays whole.** All sliders together are one smooth map of space. As long as it squeezes no place to nothing, a closed surface stays closed, cannot cut itself and cannot run into another part. A shape that squeezes any place to under a fifth is refused: 6 of the first 64 evenly spread ones, at least one of which would really have folded. The CAD file itself has some 9,000 open edges at tiny seams; the bent car that was counted had exactly as many.
- **The rules.** Every result of `geometry/rules.py` is compared with the car as it is. One that was inside its limits must stay inside, and one that was outside may not get worse. **Two are outside already:** the front wing reaches 41.4 mm ahead (40 allowed) and the wall of the chamber is 2.995 mm (3.0 asked). The search leaves both as they are.
- **Rules that nobody checks here:** span, chord and thickness of the wings, and the 5 mm of clear air round them, because the file does not say which surface is a wing. `nose` down together with `wing_angle` up narrows the gap between the nose and the front wing, and `tail_length` stretches the bodies under the rear wing. Measure these by hand before building a shape.
- **Mass.** The change of volume times the assumed densities is added to the assumed 48.0 g. Below 48.0 g the car carries ballast, so taking material away wins nothing until the car is weighed.

## What counts as faster

- **Only the ratio** of the drag to that of the car itself counts, on the same grid and by the same solver. If the solver's files change, the shapes are kept and flown again.
- **Lift of the front axle.** The simulation says that the car's front wheels leave the track at about 25 m/s. That needs about two thirds of the computed lift, and the solver's lift has not been checked against any measurement. To be safe, every flight keeps the lift and the load on both axles, and a shape with more front lift than the car has is marked and never chosen, however little drag it has.
- **Errors.** Until flights show better, a repeated flight is assumed to scatter by 1 % and 1 mm cells to misjudge a shape by 3 %. The second number comes from another car in an older solver. Three flights of the car itself, one with the grid moved by half a cell, and the proof correct both.
- **Proof.** `--prove 2` flies the car and the two best shapes twice each in 0.5 mm cells. Only a gain there of more than twice its error is called one. Two flights in 0.5 mm cells still do not say how much finer cells would change it.

## How long a full search takes

One flight in 1 mm cells takes **2 minutes on a free computer** (measured: 122 s for ten car lengths and 2.3 million cells, 96 s of it on the GPU, M4 Pro) and took 4.2 to 4.5 minutes while other programs kept the computer busy. Bending, checking and handing over the next shape takes about half a minute more (estimated). One flight in 0.5 mm cells has 10.7 times as many cell updates, so about 18 minutes (an estimate from that ratio).

| Step | Flights | Time |
|---|---:|---:|
| The car itself, two more flights of it, 39 shapes | 42 | about 1.8 hours |
| Proof: the car and two shapes, twice each | 6 | about 1.8 hours |
| All | 48 | **about 3.5 hours** |

These are times on a free computer; count on twice as much beside other work. The search can be spread over any number of evenings.

**What 40 shapes can find.** With a made-up drag whose best shape is known (34 ms faster), 40 shapes found 26 to 32 ms of it in five tries, and the 17 shapes before the model took over found 15 to 28. A real car is less smooth than the made-up one, so expect less.

## State on 27 December 2026

Three flights in 1 mm cells, none in 0.5 mm cells:

| Shape | Drag area, cm² | Against the car | Lift of the front axle, cm² |
|---|---:|---:|---:|
| The car itself | 19.43 | | 7.69 |
| The car itself again, other disturbances, grid moved by half a cell | 19.71 | +1.4 % | 7.35 |
| Tip of the nose 2.5 mm lower | 19.61 | +0.2 % of the mean of the two | 6.60 |

- **The car differs from itself by 1.4 %.** No difference in drag smaller than about 3 % means anything at 1 mm, even before the error of the grid.
- **The lower nose changes the drag by less than that scatter.** It takes 0.9 cm² off the lift of the front axle, 12 %, where the two flights of the car differ by 0.3. That makes it the first thing to prove in finer cells, not a result.
- **No gain is claimed.** Nothing has been flown in 0.5 mm cells, and the evenly spread start has not begun.
