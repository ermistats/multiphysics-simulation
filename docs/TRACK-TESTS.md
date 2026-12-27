# Track tests: how much is drag, how much is friction?

One session, one car, two people. You need the track with its line, a phone that films at 240 frames a second, tape, a 0.01 g balance, a room thermometer and, if you can, two pairs of light gates.

Why: finish times cannot tell high drag from high friction. These tests can, and `sim4stem track` does the arithmetic. There is a second reason: real cars of this class are slower than our model says ([evidence.md](ideas/evidence.md)), and only tests of a real car can show which part is wrong.

**Has your car raced already?** Then start with its times. Split times are worth even more.

## Before you start

1. Weigh the car without a cartridge, to 0.1 g, and one empty cartridge.
2. **Put the front axle on the scale,** with the rear axle on something of the same height and the empty cartridge in the car. The model expects 15.7 g. That gives the balance, which is only assumed so far.
3. **Take off one front wheel, one rear wheel and one outer disc and weigh each alone.** Write down whether the bearing is in the wheel. Spin a wheel by hand: does the outer disc turn with it? In the drawing it does not.
4. The file below asks for the inertia of one wheel, `wheel_inertia_g_cm2`. The example says 2.8. For our car write **1.66** (`models/car.py`; 1.5 g wheels that turn with their discs) until step 3 gives a better number. With 2.8 left in the file, thrust, drag and friction all come out about 3 % too high.
5. Note the air temperature, pressure and humidity.
6. Put a strip of tape across the track every metre. Measure from the same end each time; 5 mm of error is acceptable.

## 1. Coasts, 20 minutes

The car carries an **empty** cartridge and runs on its line, as in a race.

1. Push it by hand and let go before the first mark.
2. **Three fast ones**, as fast as you can push.
3. **Three slow ones**, about walking to jogging speed, so that the car nearly stops by itself on the track. These matter most.
4. Film from the side so that every mark is visible, or walk the phone along a rail. For each mark write the frame in which the front axle passes it. Time = frame / 240.

Give at least three marks for each run. If the car stops early, give the marks it passed.

## 2. Speed at 12 m and at the finish, with your normal races

**This is the test that matters most.** Put two light gates 1.000 m apart, the second one at the finish line. Speed = 1.000 / (time between them); strictly this is the speed half a metre before the line, which is close enough. An error of 1 mm in the spacing is 0.02 m/s. If you have a second pair, put it at 11.5 and 12.5 m.

What to expect for our car (computed; the drag is what we want to find out):

| Drag area | Speed at 12 m | Speed at the line | Lost in between |
|---:|---:|---:|---:|
| 10 cm² | 24.8 m/s | 23.2 m/s | 1.6 m/s |
| **16.5 cm²** | 23.5 m/s | 21.0 m/s | 2.5 m/s |
| 22 cm² | 22.4 m/s | 19.3 m/s | 3.1 m/s |

(Cartridge fitted to a published thrust curve, 21 °C. The speeds themselves hang on the push, the loss mostly on the drag.)

If all four gates run on one clock, write their times into the file as a coast as well, because the cartridge is empty by then:

```toml
[[coast]]
marks_m = [11.5, 12.5, 19.0, 20.0]
times_s = [0.6058, 0.6484, 0.9397, 0.9869]
frames_per_second = 2000        # as exact as your gates: 2000 stands for 0.14 ms
mark_error_m = 0.001
```

One such race and one slow coast gave the drag of an invented car back as 17.0 ± 0.6 cm², where 16.5 was true.

**No gates?** Film the last metre from the side at 240 frames a second. At the line the car crosses one metre in 11 frames, so two marks 1 m apart give the speed only to about ±0.8 m/s: put `speed_error_m_s = 0.8`. Better: lay a ruler along the last metre and read the car's place in every frame. If you can read it to 5 or 10 mm, that gives about ±0.1 to 0.25 m/s.

For every race write the time, the speed, the weight of the filled cartridge and its temperature.

## 3. From above, 2 minutes

Hold the phone above the track and film two races, one 5 to 10 m from the start and one 12 to 18 m. Does the car swing from side to side? The model says 25 to 50 mm on the first film and 10 to 30 mm on the second, with the nose up to 3 degrees off (computed for three crooked cars). How far depends on how straight the wheels and the thrust are, which is assumed, so note the side and the size if you can.

- **Yes:** straight axles and guides that slide well are worth more than lighter wheels.
- **No, less than about 10 mm:** the model's weave, 15 to 20 ms, is not there. Either the car is straighter than we assumed, or its wheels skid at the start.

## 4. The front wheels, 5 minutes

Our wind tunnel says that the air lifts the front of the car, strongly enough to raise the front wheels after the thrust ends. No measurement confirms it, and nothing that others have published supports so strong a lift. Only a film can tell.

Put the phone on the floor beside the track, 8 to 12 m from the start, level with the wheels, close to the car and with good light: at 24 m/s the car moves 10 cm from one frame to the next.

| Share of the computed lift that is real | Gap under the front wheels at 8 to 12 m (computed, three crooked cars) |
|---:|---:|
| all of it | 4 to 5 mm |
| 80 % | 3.5 to 4 mm |
| 75 % | about 3 mm |
| 70 % | under 2 mm |
| 65 % or less | none |

- **You see a gap:** the lift is real. Then the front needs about 3 cm² less of it ([mechanics.md](ideas/mechanics.md)).
- **You see none:** that does not prove that there is no lift. It says that less than about three quarters of it is real, or that the front is heavier than we assumed. With about 27 g on the front axle instead of 15.7 (empty cartridge) the front stays down even with all of the lift.

## Then

```bash
.venv/bin/python -m sim4stem track --example > my-tests.toml
```

Fill in the file.

```bash
.venv/bin/python -m sim4stem track my-tests.toml --picture fit.png
```

To see what a set of tests could tell before you do it, fill in rough numbers and run:

```bash
.venv/bin/python -m sim4stem track my-tests.toml --plan
```

## What to keep in mind

- The errors it prints hold only if the model does. If it says that the model misses the measurements, believe that first.
- Friction means everything that does not grow with speed. Bearings that drag more at speed end up partly in the drag area.
- Cartridges differ by about 3 % in thrust from one to the next, which is why the speed at the line is worth more than one more finish time.
