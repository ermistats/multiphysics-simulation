# Track tests: how much is drag, how much is friction?

One session, one car, two people. You need the track with its line, a phone that films at 240 frames a second, tape, a 0.01 g balance, a room thermometer and, if you can, two light gates.

Why: finish times cannot tell high drag from high friction. These tests can, and `sim4stem track` does the arithmetic.

## Before you start

1. Weigh the car without a cartridge, and one empty cartridge.
2. Note the air temperature, pressure and humidity.
3. Put a strip of tape across the track every metre. Measure from the same end each time; 5 mm of error is acceptable.

## 1. Coasts, 20 minutes

The car carries an **empty** cartridge and runs on its line, as in a race.

1. Push it by hand and let go before the first mark.
2. **Three fast ones**, as fast as you can push.
3. **Three slow ones**, about walking to jogging speed, so that the car nearly stops by itself on the track. These matter most.
4. Film from the side so that every mark is visible, or walk the phone along a rail. For each mark write the frame in which the front axle passes it. Time = frame / 240.

Give at least three marks for each run. If the car stops early, give the marks it passed.

## 2. Speed at the finish, with your normal races

Put two light gates 1.000 m apart, the second one at the finish line. Speed = 1.000 / (time between them); strictly this is the speed half a metre before the line, which is close enough. An error of 1 mm in the spacing is 0.02 m/s.

No gates? Film the last metre from the side at 240 frames a second and use the frames. That gives about ±0.3 m/s for one run, so put `speed_error_m_s = 0.3`.

For every race write the time, the speed and the weight of the filled cartridge.

## 3. From above, 2 minutes

Hold the phone above the track and film two races, one 5 to 10 m from the start and one 12 to 18 m. Does the car swing from side to side? The model says 25 to 50 mm, with the nose up to 3 degrees off. It swings that much because its wheels are light: they roll and steer from the start. How far depends on how straight the wheels and the thrust are, which is assumed, so note the side and the size if you can. Yes or no is enough.

## 4. The front wheels, 1 minute

Put the phone on the floor beside the track, 8 to 12 m from the start, level with the wheels, and film one race. Do the front wheels stay on the track? The wind tunnel gives the car lift at the front. If about 70 % of it is real, the front wheels come up at 23 to 24 m/s, after the thrust ends. Lift has not been checked against any measurement, so only the film can tell. Yes or no is enough.

## Then

```bash
sim4stem track --example > my-tests.toml
```

Fill in the file.

```bash
sim4stem track my-tests.toml --picture fit.png
```

To see what a set of tests could tell before you do it, fill in rough numbers and run:

```bash
sim4stem track my-tests.toml --plan
```

## What to keep in mind

- The errors it prints hold only if the model does. If it says that the model misses the measurements, believe that first.
- Friction means everything that does not grow with speed. Bearings that drag more at speed end up partly in the drag area.
- A few cartridges differ by about 3 % in thrust, which is why the speed at the line is worth more than one more finish time.
