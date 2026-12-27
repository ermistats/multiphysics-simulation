# A search for a faster shape

`analysis/search.py` bends your own car, flies the bent car in the fine wind tunnel, learns from every flight and chooses the next shape. **No faster shape has been found yet.** The search is ready and tested; on its first day it flew the car itself twice and one changed shape.

```bash
.venv/bin/python -m sim4stem.analysis.search --shapes 40 --repeats 3 --try side_floor=5,back_height=-5,tail_length=-5 --prove 2
```

This starts the search or goes on with it. Everything is kept in `out/search/the-car.json`, which is written anew after every flight, so it can be stopped at any second (ctrl-C) and loses one flight at most. Without options the command prints what is known so far. `--try` flies one shape of your own choice, and the search learns from it too. `--check 7` measures every rule on the whole of shape 7, in a minute or two and without a flight: do that before anyone cuts it. The file describes a private car: leave it in `out/`, which git ignores.

**It can be left alone for a night.** A flight that fails is tried once more after a pause, and then its shape is passed over. Four failed flights in a row end the search with a message. A flight that the GPU's queue holds still is waited for. Two searches cannot use the same file. Closing the terminal or ending the program ends its flight too. This was rehearsed with made-up flights: one in twelve crashed, and the program was killed on the way, five times and in three different ways.

## What it may change

Eight sliders (`geometry/bend.py`) move the surface of the CAD file itself. The wheels, axles, helmet, halo, line guides, the cartridge's chamber and 3.2 mm round it stay exactly as they are.

**The car weighs 51.0 g and the rules ask for 48.0,** so the first 3 g that a shape takes away are worth 9.2 ms each. The sliders were chosen anew for that. Grams are for the slider alone at its two ends, with assumed densities.

| Slider | What moves | Limits, mm | Mass, g | Can 1 mm cells judge its drag? |
|---|---|---:|---:|---|
| `front_ramp` | rear edge of the ramps ahead of the front wheels, up | -5 to 2.5 | -0.25 to +0.12 | poorly: the ramp is under 2 mm thick |
| `nose` | tip of the nose, up | -2.5 to 0.5 | 0 | probably |
| `side_width` | sides of the body, outwards | 0 to 3 | 0 to +1.55 | yes |
| `side_floor` | underside of the sides, up | 0 to 8 | 0 to -2.13 | yes |
| `side_tail` | where the sides close in ahead of the rear wheels, to the rear | -14 to 2.5 | -1.35 to +0.24 | yes |
| `back_height` | body behind the driver, up | -9 to 2 | -0.99 to +0.22 | yes |
| `tail_length` | bodies behind the rear wheels, longer | -10 to 4 | -2.43 to +0.97 | yes |
| `tail_width` | outer sides of those bodies, outwards | -5 to 1.5 | -1.18 to +0.35 | yes |

- **Why these.** The wheels make more than half of the drag, and they may not change. What can change is the air that the front wing and the body send at them, and the weight behind it.
- **What went.** Two sliders of the front wing, because 1 mm cells cannot judge them and they weigh next to nothing. The rear wing makes 2 % of the drag, is too thin for these cells and has no slider.
- **Narrower sides are not possible:** the virtual cargo of the rules needs their width. Under the cargo there is material to take away, which is what `side_floor` does.
- **"Yes" means** that the part is several cells thick. It does not mean that the answer is right: that is what the proof in finer cells is for.
- **Not looked at: strength.** A body with less material under the sides and behind the wheels breaks sooner. Check that before cutting one.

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

- **The surface stays whole.** All sliders together are one smooth map of space. As long as it squeezes no place to nothing, a closed surface stays closed, cannot cut itself and cannot run into another part. A shape that squeezes any place to under a fifth is refused: 16 of 256 evenly spread ones. The CAD file itself has some 9,000 open edges at tiny seams; the bent car that was counted had exactly as many.
- **The rules.** Every result of `geometry/rules.py` is compared with the car as it is. One that was inside its limits must stay inside, and one that was outside may not get worse. **Two are outside already:** the front wing reaches 41.4 mm ahead (40 allowed) and the wall of the chamber is 2.995 mm (3.0 asked). The search leaves both as they are.
- **Rules that nobody checks here:** span, chord and thickness of the wings, and the 5 mm of clear air round them, because the file does not say which surface is a wing. `nose` down narrows the gap between the nose and the front wing, by 2.5 mm at most, and `tail_length` moves the feet of the rear wing. Measure these by hand before building a shape.
- **Mass.** The change of volume times the density is added to the weighed 51.0 g. The densities are assumed: 0.16 g/cm³ for the body block and 0.74 for the printed parts, which includes the bodies behind the rear wheels. If those are hollow, `tail_length` and `tail_width` win less than the search believes. Weigh one of them.

## What counts as faster

- **Time by the air and time by mass are shown apart.** The air part is what the flights are for. The mass part is as uncertain as the densities, so it is given twice: with the assumed ones, and as if every part that bends were as light as the body block. For `tail_length` at its shortest that is 22 ms or 5 ms. Scales decide this, not the wind tunnel. Below 48.0 g the car carries ballast, so nothing more is won there.
- **Only the ratio** of the drag to that of the car itself counts, on the same grid and by the same solver. If anything changes that a reading depends on, in the solver or in the settings of a flight, the shapes are kept and flown again. A new weight, new limits of the sliders or a new comment in the code cost no flight. Another 3D file needs another search file.
- **Lift of the front axle.** The simulation says that the car's front wheels leave the track at about 25 m/s. That needs about two thirds of the computed lift, and the solver's lift has not been checked against any measurement. To be safe, every flight keeps the lift and the load on both axles.
  - A coasting car slows down, and that presses its nose down by 0.177 times its drag (moments of `models/car.py`). So a shape with less drag also gets less of that help, and it is counted.
  - One flight knows the front lift to 0.4 cm² (assumed, and corrected by the repeats). A shape that lifts more than the car by over twice the error of the difference is marked MORE and never chosen, however little drag it has. In between, the report says that it cannot tell.
- **No place is flown twice alike.** Shapes whose sliders all lie within 3 % of their range count as one. If the model asks for such a place again, it is flown once more with other disturbances and the grid moved by half a cell, and then never again.
- **Errors.** A repeated flight is assumed to scatter by 1 % and 1 mm cells to misjudge a shape by 3 %. The second number comes from another car in an older solver. Repeats of the car itself and the proof correct both as they come in.
- **Proof.** `--prove 2` flies the car and the two best shapes twice each in 0.5 mm cells, the second time with the grid moved by half a cell. 0.5 mm cells are not exact either: they are **assumed** to misjudge a shape by half as much as 1 mm cells do, 1.5 %. No finer flight of a bent shape has tested that. A gain by the air is called proven only if it is more than twice the error with all of this in it, which takes about 4 % less drag. If the fine cells were wrong by 3 %, it would take 6 %.

## How long a full search takes

One flight in 1 mm cells takes **2 minutes on a free computer** (measured: 122 s for ten car lengths and 2.3 million cells, 96 s of it on the GPU, M4 Pro) and took 4.2 to 4.5 minutes while other programs kept the computer busy. Bending, checking and handing over the next shape takes about half a minute more (estimated). One flight in 0.5 mm cells has 10.7 times as many cell updates, so about 18 minutes (an estimate from that ratio).

| Step | Flights | Time |
|---|---:|---:|
| The car itself, two more flights of it, 39 flights of shapes | 42 | about 1.8 hours |
| Proof: the car and two shapes, twice each | 6 | about 1.8 hours |
| All | 48 | **about 3.5 hours** |

These are times on a free computer; count on twice as much beside other work. The search can be spread over any number of evenings.

A 1 mm flight needs up to 1.9 GB of memory while it starts (measured) and about 0.7 GB in the air. A 0.5 mm flight needs about as much while it starts (1.6 GB measured) and about 2 GB in the air (estimated: its buffers on the GPU alone are 1.5 GB). The search itself needs up to 1.1 GB between flights and under 0.1 GB during one.

**What 40 flights can find,** with a made-up car whose true drag is known:

- With a strong and smooth drag (best shape 67 ms faster, by air and mass) they found 65 to 66 ms in four tries out of four. The spread start alone found 39 to 56.
- With a weak drag, 0.8 % of scatter and 1 mm cells that misjudge by up to 2 %, the two shapes it chose were truly 30 to 33 ms faster in four tries. One made by hand was 30.5 and the best of 1,500 random ones 32.4.
- A rehearsal had shown a fault first: the model was told the 3 % of the grid as noise, took differences of 7 % for chance, and proposed shapes that were slower than the one made by hand (26 to 30 ms). Now it is told only the scatter of a repeat. The error of the grid is still in the error of every gain.

A real car is less smooth than these, so expect less.

## State on 27 December 2026, before the night

Three flights in 1 mm cells, none in 0.5 mm cells:

| Shape | Drag area, cm² | Against the car | Lift of the front axle, cm² |
|---|---:|---:|---:|
| The car itself | 19.43 | | 7.69 |
| The car itself again, other disturbances, grid moved by half a cell | 19.71 | +1.4 % | 7.35 |
| Tip of the nose 2.5 mm lower | 19.61 | +0.2 % of the mean of the two | 6.60 |

- **The car differs from itself by 1.4 %.** No difference in drag smaller than about 3 % means anything at 1 mm, even before the error of the grid.
- **The lower nose changes the drag by less than that scatter.** It takes 0.9 cm² off the lift of the front axle, 12 %, where the two flights of the car differ by 0.3. That makes it the first thing to prove in finer cells, not a result.
- **No gain is claimed.** Nothing has been flown in 0.5 mm cells, and the evenly spread start has not begun. The outer wheel discs turned with the wheels in all three; in the CAD file they sit on the axles and stand still. The solver will let them stand (`cfd-sparse.md`), which changes its tag, so all three are flown again.
